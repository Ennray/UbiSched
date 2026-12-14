"""Train the civil acquisition/detection/localization/statistics workflow.

Original MAPPO PPO/GAE/ValueNorm and original dependency-aware Actor modules.
No UE connection or flight command is made by this training entry point.
"""
import argparse, copy, hashlib, json, random, sys, time, traceback
from pathlib import Path
import numpy as np
import torch
from frozen_paths import ROOT,FROZEN
import tr031_official_base as base
from tr032_adapter import Layout,UnifiedActor,observation_packet
from civil_env import CONFIG,CONFIG_HASH,SCALE,make_env,metrics,audit
from tr023_scenarios import ideal_communication

SCHEMA='FV037-civil-22-business-policy-v1'

class CivilActor(UnifiedActor):
    def logits(self,obs):
        x=torch.as_tensor(obs,dtype=torch.float32,device=self.device)
        valid=self.layout.unpack(x)['task_valid'].bool().any(-1)
        # A state with no published work has only the waiting action. Do not
        # reveal a future task merely to satisfy the legacy encoder precondition.
        if bool(valid.all()):return super().logits(x)
        result=torch.zeros((x.shape[0],self.layout.T*self.layout.R+1),device=self.device)+next(self.parameters()).sum()*0.
        if bool(valid.any()):result[valid]=super().logits(x[valid])
        return result

    def evaluate_actions(self,obs,rnn_states,action,masks,available_actions=None,active_masks=None):
        if available_actions is None:
            return super().evaluate_actions(obs,rnn_states,action,masks,available_actions,active_masks)
        x=torch.as_tensor(obs,dtype=torch.float32,device=self.device)
        available=torch.as_tensor(available_actions,dtype=torch.bool,device=self.device)
        actions=torch.as_tensor(action,device=self.device).long().reshape(-1,1)
        if not bool(available.gather(1,actions).all()):raise ValueError('Unavailable replay action')
        choice=available.sum(-1)>1
        zero=next(self.parameters()).sum()*0.
        logp=torch.zeros((len(x),1),device=self.device)+zero
        entropy=torch.zeros(len(x),device=self.device)+zero
        if bool(choice.any()):
            d=self.distribution(self.logits(x[choice]),available[choice])
            logp[choice]=d.log_probs(actions[choice]);entropy[choice]=d.entropy()
        if active_masks is not None and self.active_masks:
            m=torch.as_tensor(active_masks,dtype=torch.float32,device=self.device).reshape(-1)
            ent=(entropy*m).sum()/m.sum().clamp_min(1.)
        else:ent=entropy.mean()
        return logp,ent

def select(policy,args,env,obs,deterministic=False,first=False):
    local,share=observation_packet(env,obs,policy.layout);n=len(env.agents)
    available=np.asarray([obs[a]['action_mask'] for a in env.agents],np.float32)
    hidden=np.zeros((n,args.recurrent_N,args.hidden_size),np.float32)
    masks=np.full((n,1),0. if first else 1.,np.float32)
    eligible=[i for i in range(n) if available[i,:-1].any()];last=eligible[-1] if eligible else None
    can_wait=bool(env.arrival_stream_open or env.state.active_assignments())
    claimed=set();assigned=False;actions=[];logprobs=[]
    with torch.no_grad():
        logits=policy.actor.logits(local)
        for i in range(n):
            for task in claimed:available[i,task*env.max_resources_per_uav:(task+1)*env.max_resources_per_uav]=0
            if not can_wait and not assigned and i==last and available[i,:-1].any():available[i,-1]=0
            d=policy.actor.distribution(logits[i:i+1],available[i:i+1]);action=d.mode() if deterministic else d.sample()
            a=int(action.item());actions.append(a);logprobs.append(float(d.log_probs(action).item()))
            if a!=env.noop_index:assigned=True;claimed.add(a//env.max_resources_per_uav)
        values=policy.get_values(share,hidden,masks).cpu().numpy()
    return dict(local=local,share=share,available=available,actions=np.asarray(actions,np.float32)[:,None],
                logprobs=np.asarray(logprobs,np.float32)[:,None],values=values,masks=masks,policy_active=(available.sum(axis=1)>1).astype(np.float32))

def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def setup(device,seed,architecture='graph_transformer',warmstart=True):
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no silent CPU fallback')
    torch.set_num_threads(1);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    if device=='cuda':
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
    args=base.get_config().parse_args([])
    for k,v in dict(algorithm_name='mappo',env_name='FV029_civil',n_rollout_threads=1,n_eval_rollout_threads=1,
                    n_training_threads=1,episode_length=1,use_recurrent_policy=False,use_naive_recurrent_policy=False,use_wandb=False).items():setattr(args,k,v)
    args.gamma=CONFIG['learning']['gamma'];args.gae_lambda=CONFIG['learning']['gae_lambda']
    args.lr=CONFIG['learning']['actor_lr'];args.critic_lr=CONFIG['learning']['critic_lr'];args.ppo_epoch=CONFIG['learning']['ppo_epochs']
    args.use_value_active_masks=False  # Critic learns all states; Actor masks forced actions.
    with ideal_communication():env=make_env(CONFIG['case_split']['train_start']);obs,_=env.reset()
    layout=Layout(env,obs);layout.allow_event_wait=True
    local,share=observation_packet(env,obs,layout)
    policy=base.R_MAPPOPolicy(args,base.Box((layout.size,)),base.Box((share.shape[1],)),base.Discrete(env.action_dim),device=torch.device(device))
    policy.actor=CivilActor(args,layout,env.action_dim,architecture,device)
    policy.layout=layout;transfer=dict(enabled=False,loaded=[],not_loaded=[])
    if warmstart and architecture=='graph_transformer':
        from warmstart import load_actor
        transfer=load_actor(policy.actor,CONFIG)
    policy.actor_optimizer=torch.optim.Adam(policy.actor.parameters(),lr=args.lr,eps=args.opti_eps,weight_decay=args.weight_decay)
    policy.critic_optimizer=torch.optim.Adam(policy.critic.parameters(),lr=args.critic_lr,eps=args.opti_eps,weight_decay=args.weight_decay)
    trainer=base.R_MAPPO(args,policy,device=torch.device(device))
    return args,policy,trainer,(layout.size,share.shape[1],env.action_dim),transfer

def rules(env,obs,method):
    if method=='published_search_expert':
        from expert_search import expert
        return expert(env,obs,rules)
    choices=[];taken_tasks=set();taken_owners=set();joint={v:env.noop_index for v in env.agents}
    for v in env.agents:
        for action,ok in enumerate(obs[v]['action_mask'][:-1]):
            if not ok:continue
            tid,rid=obs[v]['action_labels'][action];task=env.state.get_subtask(tid);resource=env.state.get_resource(rid)
            scorer=env.env._base.scorer;scorer.current_state=env.state
            latency=scorer.estimate_execution(task,resource,env.state.now).latency
            if method=='edf':key=(task.deadline,-task.priority,latency,tid,v,rid)
            elif method in ('eft','eft_sequential'):key=(latency,task.deadline,-task.priority,tid,v,rid)
            else:raise ValueError(method)
            choices.append((key,v,tid,action))
    for _,v,tid,action in sorted(choices):
        if tid not in taken_tasks and v not in taken_owners:
            joint[v]=action;taken_tasks.add(tid);taken_owners.add(v)
            if method=='eft_sequential':break
    return joint

def episode(policy,args,case,deterministic=False,method='actor',nominal=False):
    with ideal_communication():
        env=make_env(case,nominal);obs,_=env.reset();records=[];reward_sum=0.;planning=[]
        while True:
            if method=='actor':
                s=select(policy,args,env,obs,deterministic=deterministic,first=not records)
                joint=dict(zip(env.agents,s['actions'][:,0].astype(int).tolist()))
            elif method in ('guarded_actor','rule_guard'):
                from published_rollout import choose
                actor_joint=None
                if method=='guarded_actor':
                    proposal=select(policy,args,env,obs,True)
                    actor_joint=dict(zip(env.agents,proposal['actions'][:,0].astype(int).tolist()))
                joint,stats=choose(env,obs,rules,actor_joint);planning.append(stats);s=None
            else:s=None;joint=rules(env,obs,method)
            obs,reward,term,trunc,info=env.step(joint);reward_sum+=reward
            if s is not None:s.update(reward=float(reward),done=bool(term or trunc));records.append(s)
            if term or trunc:break
        from business_reward import completed_objective
        audit_result=audit(env);result=metrics(env)
        finished={a.subtask_id:a.actual_end_time*SCALE for a in env.state.assignments if a.status=='finished'}
        closed=completed_objective(env.env.scenario,finished,CONFIG['reward'])
        if info['status']=='completed' and info['conflicts_total']==0:
            assert abs(reward_sum-closed)<1e-6,(reward_sum,closed)
        result['business_objective']=reward_sum
        from energy_accounting import account
        energy=account(env);result['energy_estimate']=energy
        for field,key in (('modeled_uav_energy_J','uav_total_J'),('modeled_host_energy_J','host_total_J'),('modeled_total_energy_J','total_J')):
            result[field]=energy.get(key) if energy['available'] else None
        if planning:
            result['planning']=dict(decisions=len(planning),candidate_budget=5,
                actor_unique_selected=sum(r['actor_unique_selected'] for r in planning),
                selected_counts={k:sum(r['selected']==k for r in planning) for k in sorted({r['selected'] for r in planning})},
                mean_planning_s=float(np.mean([r['planning_s'] for r in planning])))
        result.update(case_seed=case,method=method,reward=reward_sum,status=info['status'],
                      conflicts=int(info['conflicts_total']),audit=audit_result)
    return records,result

def make_buffer(args,trainer,episodes,dims):
    records=[s for e in episodes for s in e];n=records[0]['local'].shape[0]
    settings=copy.copy(args);settings.episode_length=len(records);local_dim,share_dim,actions=dims
    buffer=base.SharedReplayBuffer(settings,n,base.Box((local_dim,)),base.Box((share_dim,)),base.Discrete(actions))
    for t,s in enumerate(records):
        buffer.obs[t,0]=s['local'];buffer.share_obs[t,0]=s['share'];buffer.actions[t,0]=s['actions']
        buffer.action_log_probs[t,0]=s['logprobs'];buffer.value_preds[t,0]=s['values'];buffer.rewards[t,0,:,0]=s['reward']
        buffer.active_masks[t,0,:,0]=s['policy_active']
        buffer.available_actions[t,0]=s['available'];buffer.masks[t,0]=s['masks'];buffer.masks[t+1,0]=0. if s['done'] else 1.
    assert records[-1]['done']
    buffer.compute_returns(np.zeros((1,n,1),np.float32),trainer.value_normalizer)
    values=trainer.value_normalizer.denormalize(buffer.value_preds[:-1]);expected=np.zeros_like(buffer.returns[:-1])
    gae=np.zeros((1,n,1),np.float32);next_value=np.zeros((1,n,1),np.float32)
    for t in range(len(records)-1,-1,-1):
        end=buffer.masks[t+1];delta=buffer.rewards[t]+args.gamma*next_value*end-values[t]
        gae=delta+args.gamma*args.gae_lambda*end*gae;expected[t]=gae+values[t];next_value=values[t]
    assert np.allclose(expected,buffer.returns[:-1],atol=3e-5,rtol=1e-6)
    flat=lambda x:x[:-1].reshape(-1,*x.shape[3:])
    with torch.no_grad():
        _,lp,_=trainer.policy.evaluate_actions(flat(buffer.share_obs),flat(buffer.obs),flat(buffer.rnn_states),flat(buffer.rnn_states_critic),
                    buffer.actions.reshape(-1,1),flat(buffer.masks),flat(buffer.available_actions),flat(buffer.active_masks))
    error=float(np.max(np.abs(lp.cpu().numpy()-buffer.action_log_probs.reshape(-1,1))))
    assert error<=(1e-3 if trainer.device.type=='cuda' else 2e-5),error
    choice_samples=int(buffer.active_masks[:-1].sum())
    if choice_samples==0:raise ValueError('Rollout has no actual policy choices')
    return buffer,dict(policy_choice_agent_samples=choice_samples,policy_choice_fraction=choice_samples/(len(records)*n),agent_count=n,records=len(records),agent_samples=len(records)*n,GAE_recomputed=True,logprob_replay_max_error=error)

def evaluate(policy,args,seeds,method='actor'):
    policy.actor.eval();policy.critic.eval();rows=[]
    for seed in seeds:
        _,result=episode(policy,args,seed,True,method);rows.append(result)
        if len(rows)%16==0 or len(rows)==len(seeds):print('EVAL',method,len(rows),'/',len(seeds),flush=True)
    names=('completion_rate','deadline_met_rate','mean_response_s','all_reports_finish_s','total_tardiness_s','node_completion_rate','business_objective','modeled_uav_energy_J','modeled_host_energy_J','modeled_total_energy_J')
    result={k:float(np.mean([r[k] for r in rows if r[k] is not None])) if any(r[k] is not None for r in rows) else None for k in names}
    return dict(method=method,cases=len(rows),rows=rows,actual_UE_results=False,**result)

def checkpoint(path,policy,trainer,args,episode_count,seed,validation,architecture,transfer,stage='ppo'):
    torch.save(dict(initialization_stage=stage,schema=SCHEMA,workflow_sha256=CONFIG_HASH,architecture=architecture,seed=seed,adaptation_episodes=episode_count,
        actor={k:v.detach().cpu() for k,v in policy.actor.state_dict().items()},
        critic={k:v.detach().cpu() for k,v in policy.critic.state_dict().items()},
        value_normalizer={k:v.detach().cpu() for k,v in trainer.value_normalizer.state_dict().items()},
        parameter_hashes=dict(actor=base.state_hash(policy.actor),critic=base.state_hash(policy.critic)),
        input_contract=dict(tasks=CONFIG['training']['max_tasks'],resources_per_agent=3,agents=['HOST','UAV1','UAV2','UAV3'],layout=policy.layout.describe()),
        transfer=transfer,validation={k:v for k,v in validation.items() if k!='rows'},actual_UE_validation=False),path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['train','smoke','pilot'],default='train');p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--architecture',choices=['graph_transformer','transformer','mlp'],default='graph_transformer')
    p.add_argument('--from-scratch',action='store_true');p.add_argument('--episodes',type=int,default=CONFIG['training']['episodes'])
    p.add_argument('--seed',type=int,default=71);p.add_argument('--batch-episodes',type=int,default=8)
    p.add_argument('--validation-cases',type=int,default=32);p.add_argument('--test-cases',type=int,default=64)
    p.add_argument('--validation-every',type=int,default=128);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--teacher-episodes',type=int,default=CONFIG['imitation']['episodes']);p.add_argument('--imitation-epochs',type=int,default=CONFIG['imitation']['epochs'])
    p.add_argument('--no-imitation',action='store_true');p.add_argument('--patience',type=int,default=4)
    cli=p.parse_args()
    if cli.mode=='smoke':cli.episodes=8;cli.validation_cases=2;cli.test_cases=2;cli.validation_every=8;cli.teacher_episodes=2;cli.imitation_epochs=2;cli.patience=0
    if cli.mode=='pilot':cli.validation_cases=4;cli.test_cases=4;cli.validation_every=16;cli.patience=0
    if not (1<=cli.episodes<=20000 and 1<=cli.batch_episodes<=16 and 1<=cli.validation_cases<=10000 and 1<=cli.test_cases<=10000 and cli.validation_every>=1 and 1<=cli.teacher_episodes<=1000 and 1<=cli.imitation_epochs<=200 and cli.patience>=0):raise ValueError('Invalid training budget')
    cli.output.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    try:
        upstream=base.upstream_integrity();assert upstream['unmodified']
        args,policy,trainer,dims,transfer=setup(cli.device,cli.seed,cli.architecture,not cli.from_scratch)
        initial_hash=base.state_hash(policy.actor)
        import zipfile
        with zipfile.ZipFile(cli.output/'executed_source.zip','w',zipfile.ZIP_DEFLATED) as z:
            for source in sorted(ROOT.rglob('*')):
                if source.is_file() and 'validation' not in source.relative_to(ROOT).parts and '__pycache__' not in source.parts and (source.suffix in ('.py','.json') or source.name=='LICENSE'):
                    z.write(source,source.relative_to(ROOT))
        test_start=CONFIG['case_split']['test_start'] if cli.mode=='train' else CONFIG['case_split']['development_start']
        save(cli.output/'request.json',dict(schema=SCHEMA,arguments={**vars(cli),'output':str(cli.output)},workflow_sha256=CONFIG_HASH,
            runtime_source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.rglob('*.py')) if '__pycache__' not in p.parts},
            input_shape=[4,dims[0]],action_dimension=dims[2],critic_dimension=dims[1],transfer=transfer,
            original_MAPPO=upstream,device=str(trainer.device),torch_version=torch.__version__,
            gpu_name=torch.cuda.get_device_name(0) if cli.device=='cuda' else None,initial_actor_hash=initial_hash,
            case_split=CONFIG['case_split'],test_cases_start=test_start,learning_hyperparameters=CONFIG['learning'],
            actor_active_mask='Only rows with more than one available action; Critic uses all rows',
            guard_candidates=5,training_teacher_budget='five rules plus canonical feasible single assignments',
            numerical_workflow_model=True,actual_UE_results=False,task_classes=CONFIG['business_types']))
        save(cli.output/'civil_workflow.json',CONFIG)
        vs=CONFIG['case_split']['validation_start'];validation_seeds=range(vs,vs+cli.validation_cases);test_seeds=range(test_start,test_start+cli.test_cases)
        print('DEVICE',cli.device,'torch',torch.__version__,'initial validation cases',cli.validation_cases,flush=True)
        initial_raw=evaluate(policy,args,validation_seeds);save(cli.output/'validation_initial_raw.json',initial_raw)
        initial=evaluate(policy,args,validation_seeds,'guarded_actor');save(cli.output/'validation_initial.json',initial)
        rank=lambda val:(-val['deadline_met_rate'],-val['completion_rate'],val['mean_response_s'] if val['mean_response_s'] is not None else float('inf'))
        best=rank(initial);checkpoint(cli.output/'best.pt',policy,trainer,args,0,cli.seed,initial,cli.architecture,transfer,'source')
        checkpoint(cli.output/'source_actor.pt',policy,trainer,args,0,cli.seed,initial,cli.architecture,transfer,'source')
        if not cli.no_imitation:
            from imitation import initialize
            begin=CONFIG['case_split']['teacher_train_start']
            initialize(policy,range(begin,begin+cli.teacher_episodes),range(vs,vs+min(8,cli.validation_cases)),rules,
                       cli.imitation_epochs,CONFIG['imitation']['batch_size'],CONFIG['imitation']['learning_rate'],lambda r:save(cli.output/'imitation_report.json',r))
            bc_raw=evaluate(policy,args,validation_seeds);save(cli.output/'validation_imitation_raw.json',bc_raw)
            bc=evaluate(policy,args,validation_seeds,'guarded_actor');save(cli.output/'validation_imitation.json',bc)
            checkpoint(cli.output/'imitation_only.pt',policy,trainer,args,0,cli.seed,bc,cli.architecture,transfer,'imitation')
            if rank(bc)<best:best=rank(bc);checkpoint(cli.output/'best.pt',policy,trainer,args,0,cli.seed,bc,cli.architecture,transfer,'imitation')
        ppo_start_hash=base.state_hash(policy.actor);updates=0;progress=[];next_validation=cli.validation_every;stale=0;count=0;early_stop=False
        for begin in range(0,cli.episodes,cli.batch_episodes):
            trainer.prep_rollout();batch=[];results=[]
            for ep in range(begin,min(begin+cli.batch_episodes,cli.episodes)):
                records,result=episode(policy,args,CONFIG['case_split']['train_start']+ep);batch.append(records);results.append(result)
                print('EPISODE',ep+1,'of',cli.episodes,'deadline',round(result['deadline_met_rate'],4),'elapsed_s',round(time.monotonic()-start,1),flush=True)
            buffer,check=make_buffer(args,trainer,batch,dims);trainer.prep_training();info=trainer.train(buffer);updates+=1
            info={k:float(v.detach().cpu()) if isinstance(v,torch.Tensor) else float(v) for k,v in info.items()}
            if not all(math_isfinite(v) for v in info.values()):raise RuntimeError('Non-finite PPO output')
            count=min(begin+cli.batch_episodes,cli.episodes)
            progress.append(dict(episodes=count,updates=updates,wall_s=time.monotonic()-start,buffer_check=check,
                batch_completion_rate=float(np.mean([r['completion_rate'] for r in results])),batch_deadline_met_rate=float(np.mean([r['deadline_met_rate'] for r in results])),
                batch_business_objective=float(np.mean([r['business_objective'] for r in results])),PPO=info))
            save(cli.output/'training_progress.json',progress)
            print('UPDATE',updates,'episodes',count,'completion',round(progress[-1]['batch_completion_rate'],4),flush=True)
            if count>=next_validation or count==cli.episodes:
                raw=evaluate(policy,args,validation_seeds);save(cli.output/('validation_raw_%05d.json'%count),raw)
                val=evaluate(policy,args,validation_seeds,'guarded_actor');save(cli.output/('validation_%05d.json'%count),val)
                if rank(val)<best:
                    best=rank(val);stale=0;checkpoint(cli.output/'best.pt',policy,trainer,args,count,cli.seed,val,cli.architecture,transfer)
                else:stale+=1
                checkpoint(cli.output/'last.pt',policy,trainer,args,count,cli.seed,val,cli.architecture,transfer)
                print('TRAIN',count,'updates',updates,'deadline',round(val['deadline_met_rate'],4),'response',val['mean_response_s'],'device',cli.device,flush=True)
                next_validation+=cli.validation_every
                if cli.patience and stale>=cli.patience:early_stop=True;break
        last_actor_hash=base.state_hash(policy.actor)
        if last_actor_hash==ppo_start_hash:raise RuntimeError('No PPO Actor parameter update detected')
        best_cp=torch.load(cli.output/'best.pt',map_location='cpu',weights_only=True)
        policy.actor.load_state_dict(best_cp['actor'],strict=True);policy.critic.load_state_dict(best_cp['critic'],strict=True)
        comparison={'trained_actor':evaluate(policy,args,test_seeds),'ubisched_guarded':evaluate(policy,args,test_seeds,'guarded_actor'),'rule_guard':evaluate(policy,args,test_seeds,'rule_guard')}
        _,initial_policy,_,_,_=setup(cli.device,cli.seed,cli.architecture,not cli.from_scratch)
        comparison['initial_network']=evaluate(initial_policy,args,test_seeds);comparison['initial_guarded']=evaluate(initial_policy,args,test_seeds,'guarded_actor')
        if not cli.no_imitation:
            bc_cp=torch.load(cli.output/'imitation_only.pt',map_location='cpu',weights_only=True);initial_policy.actor.load_state_dict(bc_cp['actor'],strict=True);initial_policy.critic.load_state_dict(bc_cp['critic'],strict=True)
            comparison['imitation_only']=evaluate(initial_policy,args,test_seeds);comparison['imitation_guarded']=evaluate(initial_policy,args,test_seeds,'guarded_actor')
        for method in ('edf','eft','eft_sequential','published_search_expert'):comparison[method]=evaluate(policy,args,test_seeds,method)
        from export_tables import export_tables
        export_tables(cli.output,comparison)
        from comparison_report import build_report
        from energy_sensitivity import summarize
        save(cli.output/'paired_comparison.json',build_report(comparison,candidate='ubisched_guarded'))
        save(cli.output/'energy_sensitivity.json',summarize(comparison))
        save(cli.output/'heldout_workflow_comparison.json',dict(methods=comparison,test_used_for_selection=False,
            actual_UE_results=False,deadline_parameter_source='configured assumptions, not a measured SLA',
            candidate='ubisched_guarded',equal_K5_control='rule_guard',teacher_reference_has_larger_search_budget=True))
        summary=dict(completed=True,schema=SCHEMA,mode=cli.mode,device=cli.device,training_updates=updates,episodes=count,budget_episodes=cli.episodes,early_stop=early_stop,
            teacher_episodes=0 if cli.no_imitation else cli.teacher_episodes,imitation_epochs=0 if cli.no_imitation else cli.imitation_epochs,
            best_initialization_stage=best_cp['initialization_stage'],best_adaptation_episodes=best_cp['adaptation_episodes'],last_actor_weights_changed=True,
            selected_actor_weights_changed=best_cp['parameter_hashes']['actor']!=initial_hash,
            heldout={k:{a:b for a,b in v.items() if a!='rows'} for k,v in comparison.items()},
            workflow_nodes=42,businesses=22,regional_businesses=20,shared_host_count=1,flight_commands_sent=0,actual_UE_validation=False,
            wall_s=time.monotonic()-start,energy=dict(kind='uncalibrated phase power estimates',measured=False,reward_coefficient=0.))
    except BaseException as exc:
        (cli.output/'error_traceback.txt').write_text(traceback.format_exc(),encoding='utf-8')
        summary=dict(completed=False,error=type(exc).__name__+': '+str(exc),mode=cli.mode,actual_UE_validation=False)
    save(cli.output/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    if not summary['completed']:raise SystemExit(1)

def math_isfinite(value):return bool(np.isfinite(value))
if __name__=='__main__':main()
