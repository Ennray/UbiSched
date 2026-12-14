"""Reusable CPU/CUDA short-training routines with the original PPO objective."""
import random,time,math
from pathlib import Path
import torch
from tr023_models import construct
from tr023_ppo_update import update_advantage_mode
from tr023_scenarios import CONDITIONS
from tr023_support import audit_env,atomic_json
from tr023_trace_audit import trace_rows
from ubisched_device_bridge import attach,unwrap,digest,move_tree,sync
from tr023_fast_env import make_env as reference_env
from tr024_views import make_env,sample_episode

def create(policy,n,device):
    algo=construct(policy,11,n)
    return attach(algo,device) if device!='cpu' else algo

def update_checked(algo,episodes):
    named={part:dict(unwrap(getattr(algo,part)).named_parameters()) for part in ('actor','critic')}
    before={(part,name):float(algo.optimizer.state.get(p,{}).get('step',0)) for part in named for name,p in named[part].items()}
    metrics,records=update_advantage_mode(algo,episodes,epochs=2,normalize=False,separate_clip=False)
    assert all(r['raw_advantage']==r['applied_advantage'] for r in records)
    inactive=0;steps=[]
    for part in named:
        for name,p in named[part].items():
            state=algo.optimizer.state.get(p,{})
            if part=='actor' and algo.tr023_variant=='message_off' and name.startswith('message_mlp.'):
                assert p.grad is None and not state;inactive+=p.numel()
            else:
                assert float(state['step'])-before[part,name]==2;steps.append(float(state['step']))
            assert bool(torch.isfinite(p).all())
    assert inactive==(3136 if algo.tr023_variant=='message_off' else 0)
    return dict(**metrics,raw_GAE_checked=True,inactive_actor_parameter_values=inactive,
        active_parameter_Adam_steps=int(max(steps)),optimizer_steps_this_batch=2),records

def collect(algo,n,*,optimized,case_base=2402000,rng_seed=240024):
    random.seed(rng_seed);torch.manual_seed(rng_seed)
    episodes=[];environments=[]
    for i,condition in enumerate(CONDITIONS):
        env=(make_env if optimized else reference_env)(case_base+i,n,condition)
        episode=sample_episode(algo,env) if optimized else algo.sample_episode(env)
        assert episode.status=='completed' and episode.completion_rate==1 and episode.conflicts==0
        episodes.append(episode);environments.append((env,case_base+i,condition))
    return episodes,environments

def audit_collection(environments,n,context,trace_file):
    result=[]
    import json
    for env,seed,condition in environments:
        audit=audit_env(env,seed,n,condition)
        row=dict(**context,case_seed=seed,condition=condition,n_agents=n,**audit);result.append(row)
        with Path(trace_file).open('a',encoding='utf-8') as f:
            for assignment in trace_rows(env,row):f.write(json.dumps(assignment,allow_nan=False)+'\n')
    return result

def timed(function,device):
    sync(device);start=time.perf_counter();value=function();sync(device)
    return value,time.perf_counter()-start

def checkpoint(path,algo,context):
    payload=dict(**context,actor={k:v.detach().cpu().clone() for k,v in unwrap(algo.actor).state_dict().items()},
        critic={k:v.detach().cpu().clone() for k,v in unwrap(algo.critic).state_dict().items()},
        optimizer=move_tree(algo.optimizer.state_dict(),'cpu'),python_rng=random.getstate(),
        torch_rng=torch.random.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if next(algo.actor.parameters()).is_cuda else [],
        parameter_hashes=digest(algo),final_test_executed=False,deployed=False)
    tmp=Path(path).with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(path)

def training_smoke(out,n,policy,device):
    folder=Path(out)/f'uav{n}_{policy}';folder.mkdir(parents=True,exist_ok=True)
    algo=create(policy,n,device);initial=digest(algo);rows=[];adv=[]
    context=dict(protocol='TR024-runtime-readiness-v1',n_agents=n,policy=policy,device=device,train_seed=11,trained_episodes=0)
    checkpoint(folder/'initial.pt',algo,context)
    for batch_index in range(2):
        (episodes,envs),sampling=timed(lambda:collect(algo,n,optimized=True,case_base=2403000+4*batch_index,rng_seed=240324+batch_index),device)
        (metrics,records),updating=timed(lambda:update_checked(algo,episodes),device)
        checks=audit_collection(envs,n,dict(stage='training_smoke',policy=policy,batch=batch_index+1),Path(out)/'assignment_audit.jsonl')
        assert metrics['active_parameter_Adam_steps']==(batch_index+1)*2
        rows.append(dict(batch=batch_index+1,trained_episodes=(batch_index+1)*4,sampling_seconds=sampling,update_seconds=updating,
            team_reward=sum(e.team_reward for e in episodes),assignment_count=sum(c['assignment_records'] for c in checks),**metrics))
        adv.extend(dict(batch=batch_index+1,**r) for r in records)
    final=digest(algo);assert all(initial[p]!=final[p] for p in initial)
    context['trained_episodes']=8;checkpoint(folder/'final.pt',algo,context)
    atomic_json(folder/'updates.json',rows);atomic_json(folder/'advantage_audit.json',adv)
    report=dict(n_agents=n,policy=policy,device=device,trained_episodes=8,optimizer_batches=2,
        active_parameter_Adam_steps=4,initial_hashes=initial,final_hashes=final,
        actual_parameters_on_cuda=all(p.is_cuda for m in (algo.actor,algo.critic) for p in m.parameters()),
        assignment_count=sum(r['assignment_count'] for r in rows),completed=True)
    atomic_json(folder/'progress.json',report);return report
