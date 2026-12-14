"""Frozen behavior measurements and a monitored, unchanged PPO update on a copy."""
from contextlib import contextmanager
from pathlib import Path
import math,json,random,statistics
import torch
from torch.distributions import Categorical
from tr023_models import construct,state_digest
from tr023_scenarios import CONDITIONS
from tr023_support import RecordingEnv,audit_env,atomic_json
from tr023_trace_audit import trace_rows
from tr024_views import make_env,sample_episode
from ubisched_device_bridge import attach,unwrap,digest
from tr025_audit import read,sha
import tr023_ppo_update as original_ppo

def load_snapshot(source,n,policy,seed,endpoint,device):
    folder=Path(source)/f'uav{n}_{policy}_seed{seed}';file=folder/f'episode_{endpoint:06d}.pt'
    cp=torch.load(file,map_location='cpu',weights_only=True)
    assert cp['protocol']=='TR023-expanded-development-v1' and cp['n_agents']==n and cp['policy']==policy and cp['train_seed']==seed and cp['trained_episodes']==endpoint
    algo=construct(policy,seed,n);algo.actor.load_state_dict(cp['actor'],strict=True);algo.critic.load_state_dict(cp['critic'],strict=True)
    identities={file.relative_to(source).as_posix():sha(file)}
    resume=None
    if endpoint:
        file=folder/'latest_resume.pt';resume=torch.load(file,map_location='cpu',weights_only=True)
        assert resume['trained_episodes']==endpoint and resume['signature']==cp['signature']
        assert all(resume[k]==cp[k] for k in ('n_agents','policy','train_seed','protocol'))
        for part in ('actor','critic'):assert state_digest(cp[part])==state_digest(resume[part])
        identities[file.relative_to(source).as_posix()]=sha(file)
    if device!='cpu':algo=attach(algo,device)
    if resume:algo.optimizer.load_state_dict(resume['optimizer'])
    initial=digest(algo)
    for part in ('actor','critic'):assert initial[part]==state_digest(cp[part])
    algo.actor.eval();algo.critic.eval()
    return algo,identities,initial

def batch_inputs(algo,episodes):
    steps=[s for e in episodes for s in e.transitions]
    flat=torch.stack([s.observations for s in steps]);inputs=algo._batch_actor_inputs(steps)
    states=torch.stack([s.global_state for s in steps]);masks=torch.stack([s.masks for s in steps])
    actions=torch.stack([s.actions for s in steps]);oldlp=torch.stack([s.old_logprobs for s in steps])
    return steps,flat,inputs,states,masks,actions,oldlp

def distribution(algo,flat,inputs,masks):return Categorical(logits=algo._actor_logits(flat,inputs).masked_fill(~masks,-1e9))

def variance_explained(target,predicted):
    v=float(target.var(unbiased=False));residual=float((target-predicted).var(unbiased=False))
    return None if v<=1e-12 else 1.-residual/v

def behavior_statistics(algo,episodes,context,output_file):
    steps,flat,inputs,states,masks,actions,oldlp=batch_inputs(algo,episodes)
    with torch.no_grad():
        dist=distribution(algo,flat,inputs,masks);entropy=dist.entropy();count=masks.sum(-1);choice=count>1
        assert float((dist.log_prob(actions)-oldlp).abs().max())<=1e-3
        maximum=dist.probs.max(-1).values
        normalized=torch.where(choice,entropy/count.clamp_min(2).float().log(),torch.zeros_like(entropy))
        nonwait=masks[:,:,:-1].sum(-1);task_choices=(masks[:,:,:-1].reshape(*masks.shape[:2],algo.max_tasks,algo._resources_per_uav).any(-1)).sum(-1)
        chosen_wait=actions==algo.action_dim-1
        record=dict(**context,steps=len(steps),agent_decisions=int(count.numel()),choice_agent_decisions=int(choice.sum()),
            forced_wait_decisions=int(((count==1)&masks[:,:,-1]).sum()),forced_assignment_decisions=int(((count==1)&~masks[:,:,-1]).sum()),
            multiple_task_choice_decisions=int((task_choices>1).sum()),wait_with_feasible_decisions=int((chosen_wait&(nonwait>0)).sum()),
            entropy_all_agent_mean=float(entropy.mean()),entropy_choice_mean=float(entropy[choice].mean()) if choice.any() else None,
            normalized_entropy_choice_mean=float(normalized[choice].mean()) if choice.any() else None,
            high_probability_choice_fraction=float((maximum[choice]>.95).float().mean()) if choice.any() else None,
            max_logprob_replay_error=float((dist.log_prob(actions)-oldlp).abs().max()))
        records=[];position=0
        for ei,episode in enumerate(episodes):
            for si,_ in enumerate(episode.transitions):
                for ai in range(masks.shape[1]):
                    records.append(dict(**context,episode_index=ei,step_index=si,agent_index=ai,
                        feasible_actions=int(count[position,ai]),feasible_tasks=int(task_choices[position,ai]),
                        action=int(actions[position,ai]),entropy=float(entropy[position,ai]),
                        normalized_entropy=float(normalized[position,ai]),max_probability=float(maximum[position,ai]),
                        wait_with_feasible=bool(chosen_wait[position,ai] and nonwait[position,ai]>0)))
                position+=1
        with Path(output_file).open('a',encoding='utf-8') as f:
            for row in records:f.write(json.dumps(row,allow_nan=False)+'\n')
    return record

def value_statistics(episodes):
    gae_targets=[];mc_targets=[];values=[];advantages=[]
    for episode in episodes:
        next_value=episode.bootstrap_value;gae=0.;mc=episode.bootstrap_value;gaes=[];mcs=[]
        for step in reversed(episode.transitions):
            delta=step.reward+.99*next_value-step.old_value;gae=delta+.99*.95*gae
            gaes.append(gae);mc=step.reward+.99*mc;mcs.append(mc);next_value=step.old_value
        gaes.reverse();mcs.reverse()
        for step,a,m in zip(episode.transitions,gaes,mcs):
            advantages.append(a);gae_targets.append(a+step.old_value);mc_targets.append(m);values.append(step.old_value)
    a=torch.tensor(advantages);g=torch.tensor(gae_targets);m=torch.tensor(mc_targets);v=torch.tensor(values)
    return dict(samples=len(values),raw_advantage_mean=float(a.mean()),raw_advantage_positive_fraction=float((a>0).float().mean()),
        value_mean=float(v.mean()),GAE_target_mean=float(g.mean()),GAE_target_std=float(g.std(unbiased=False)),
        GAE_RMSE=float((g-v).square().mean().sqrt()),GAE_explained_variance=variance_explained(g,v),
        MC_RMSE=float((m-v).square().mean().sqrt()),MC_explained_variance=variance_explained(m,v))

def gradient_norm(parameters):return math.sqrt(sum(float(p.grad.detach().double().square().sum()) for p in parameters if p.grad is not None))

@contextmanager
def monitor_update(algo,records):
    original_clip=original_ppo.clip_model_gradients;original_step=algo.optimizer.step
    actor=list(unwrap(algo.actor).parameters());critic=list(unwrap(algo.critic).parameters())
    def clip(actor_module,critic_module,*,separate_clip):
        assert not separate_clip
        a=gradient_norm(actor);c=gradient_norm(critic);assert math.isfinite(a+c)
        row=dict(epoch=len(records)+1,actor_gradient_before=a,critic_gradient_before=c,joint_gradient_before=math.hypot(a,c),
            actor_gradient_includes_entropy=True,critic_gradient_includes_value_coef=True)
        original_clip(actor_module,critic_module,separate_clip=separate_clip)
        row.update(actor_gradient_after=gradient_norm(actor),critic_gradient_after=gradient_norm(critic))
        row['actor_gradient_scale']=row['actor_gradient_after']/a if a else None
        row['expected_joint_clip_scale']=min(1.,.5/(math.hypot(a,c)+1e-6));records.append(row)
    def step(*args,**kwargs):
        active={part:[p for p in parameters if p.grad is not None] for part,parameters in [('actor',actor),('critic',critic)]}
        before={part:[p.detach().clone() for p in parameters] for part,parameters in active.items()}
        result=original_step(*args,**kwargs)
        for part,parameters in active.items():
            total=sum(p.numel() for p in parameters)
            change=sum(float((p.detach().double()-old.double()).square().sum()) for p,old in zip(parameters,before[part]))
            records[-1][part+'_parameter_delta_RMS']=math.sqrt(change/max(1,total))
        return result
    original_ppo.clip_model_gradients=clip;algo.optimizer.step=step
    try:yield
    finally:original_ppo.clip_model_gradients=original_clip;algo.optimizer.step=original_step

def update_probe(algo,episodes):
    _,flat,inputs,states,masks,actions,oldlp=batch_inputs(algo,episodes)
    with torch.no_grad():
        old=distribution(algo,flat,inputs,masks);old_probs=old.probs.clone();old_logps=old.logits.clone()
    before=digest(algo);records=[]
    named=[('actor',name,p) for name,p in unwrap(algo.actor).named_parameters()]+[('critic',name,p) for name,p in unwrap(algo.critic).named_parameters()]
    initial_steps={(part,name):float(algo.optimizer.state.get(p,{}).get('step',0)) for part,name,p in named}
    algo.actor.train();algo.critic.train()
    with monitor_update(algo,records):metrics,audits=original_ppo.update_advantage_mode(algo,episodes,epochs=2,normalize=False,separate_clip=False)
    assert all(a['raw_advantage']==a['applied_advantage'] for a in audits)
    inactive=0;step_audit=[]
    for part,name,p in named:
        state=algo.optimizer.state.get(p,{})
        if part=='actor' and algo.tr023_variant=='message_off' and name.startswith('message_mlp.'):
            assert p.grad is None and not state;inactive+=p.numel()
        else:assert float(state['step'])-initial_steps[part,name]==2
        assert bool(torch.isfinite(p).all())
        step_audit.append(dict(part=part,name=name,parameter_values=p.numel(),before_step=initial_steps[part,name],
            after_step=float(state.get('step',0)),has_gradient=p.grad is not None,optimizer_state_present=bool(state)))
    assert inactive==(3136 if algo.tr023_variant=='message_off' else 0)
    with torch.no_grad():
        new=distribution(algo,flat,inputs,masks);kl=(old_probs*(old_logps-new.logits)).sum(-1);ratio=(new.log_prob(actions)-oldlp).exp()
        choices=masks.sum(-1)>1
        policy_change=dict(KL_all_agent_mean=float(kl.mean()),KL_choice_mean=float(kl[choices].mean()) if choices.any() else None,
            chosen_ratio_clip_fraction_all=float(((ratio<.8)|(ratio>1.2)).float().mean()),
            chosen_ratio_clip_fraction_choice=float(((ratio[choices]<.8)|(ratio[choices]>1.2)).float().mean()) if choices.any() else None)
    return dict(metrics=metrics,gradient_epochs=records,policy_change=policy_change,before_hashes=before,after_hashes=digest(algo),
        initial_Adam_step=max(initial_steps.values()),Adam_step_audit=step_audit,raw_GAE_checked=True,inactive_actor_parameter_values=inactive),audits

def collect_snapshot(algo,n,greedy,context,assignment_file):
    random.seed(242024);torch.manual_seed(242024);episodes=[];rows=[]
    for i,condition in enumerate(CONDITIONS):
        seed=2420000+i;env=RecordingEnv(make_env(seed,n,condition));episode=sample_episode(algo,env,greedy=greedy)
        assert episode.status=='completed' and episode.completion_rate==1 and episode.conflicts==0
        check=audit_env(env,seed,n,condition);assert math.isclose(episode.team_reward,sum(env.reward_parts.values()),abs_tol=1e-8)
        row=dict(**context,case_seed=seed,condition=condition,reward=episode.team_reward,**check,
            **{'reward_'+k:v for k,v in env.reward_parts.items()})
        rows.append(row);episodes.append(episode)
        with Path(assignment_file).with_name('value_step_records.jsonl').open('a',encoding='utf-8') as f:
            for step_index,step in enumerate(episode.transitions):
                f.write(json.dumps(dict(**context,episode_index=i,step_index=step_index,reward=step.reward,old_value=step.old_value,
                    bootstrap_value=episode.bootstrap_value),allow_nan=False)+'\n')
        with Path(assignment_file).open('a',encoding='utf-8') as f:
            for trace in trace_rows(env,row):f.write(json.dumps(trace,allow_nan=False)+'\n')
    return episodes,rows
