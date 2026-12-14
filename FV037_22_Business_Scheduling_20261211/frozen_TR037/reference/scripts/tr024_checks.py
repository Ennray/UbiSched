"""Exact CPU trajectory/update equivalence and independent assignment audits."""
from pathlib import Path
from dataclasses import asdict,is_dataclass,fields
from copy import deepcopy
import random,json
import torch
from tr023_fast_env import make_env as reference_env
from tr023_scenarios import CONDITIONS,PROFILES
from tr023_models import construct,train_batch
from tr023_support import atomic_json,audit_env
from tr024_views import make_env,sample_episode
from tr024_runtime import update_checked,collect,audit_collection
from ubisched_device_bridge import digest
from ubisched.experiments.evaluation import choose_rule_actions

def equal(a,b,path='root'):
    if isinstance(a,torch.Tensor):assert isinstance(b,torch.Tensor) and torch.equal(a,b),path
    elif is_dataclass(a):
        for f in fields(a):equal(getattr(a,f.name),getattr(b,f.name),path+'.'+f.name)
    elif isinstance(a,dict):
        assert a.keys()==b.keys(),path
        for k in a:equal(a[k],b[k],path+'.'+str(k))
    elif isinstance(a,(list,tuple)):
        assert type(a)==type(b) and len(a)==len(b),path
        for i,(x,y) in enumerate(zip(a,b)):equal(x,y,path+'.'+str(i))
    else:assert a==b,(path,a,b)

def environment_checks(out):
    rows=[]
    for n in (3,5,10):
        for index,condition in enumerate(CONDITIONS):
            seed=2401000+index;a=reference_env(seed,n,condition);b=make_env(seed,n,condition)
            x,ia=a.reset();y,ib=b.reset();equal(x,y);equal(ia,ib);count=0
            while True:
                equal(a.state_vector(),b.global_view(y));equal(a.observe(),b.observe())
                before=deepcopy(y)
                actions=choose_rule_actions(a,x,policy='earliest_deadline')
                ar=a.step(actions);br=b.step(actions);equal(ar,br);equal(y,before)
                x=ar[0];y=br[0];count+=1
                if ar[2] or ar[3]:break
            equal(asdict(a.state),asdict(b.state));check=audit_env(b,seed,n,condition)
            rows.append(dict(n_agents=n,condition=condition,steps=count,**check,passed=True))
            print(f'Equivalent environment: UAV{n} {condition}, {count} decisions',flush=True)
    # Padded capacity, external mutation and reset stay fresh; no state cache.
    a=reference_env(2401000,3,capacity=PROFILES[10]);b=make_env(2401000,3,capacity=PROFILES[10]);a.reset();b.reset()
    for env in (a,b):env.state.get_resource('UAV1_cpu').online=False
    equal(a.observe(),b.observe());equal(a.state_vector(),b.global_view(b.observe()))
    x,_=a.reset();y,_=b.reset();equal(x,y);equal(a.state_vector(),b.global_view(y))
    # Fresh returned observations neither alias other agents nor future calls.
    agents=list(b.agents);fresh=b.observe();saved=deepcopy(fresh[agents[1]])
    fresh[agents[0]]['task_features'][0][0]=-1234;equal(fresh[agents[1]],saved)
    equal(a.observe(),b.observe())
    # Invalid actions are still handled by the same executor/reward definitions.
    for bad in (-1,True,b.action_dim+1):
        a.reset();b.reset();actions={agent:a.noop_index for agent in a.agents};actions[a.agents[0]]=bad
        equal(a.step(actions),b.step(actions))
    # Forced no-op truncation exercises the bootstrap branch of both collectors.
    a=reference_env(2401000,5);b=make_env(2401000,5);a.env._base.max_steps=1;b.env._base.max_steps=1
    model=construct('message_on',11,5);random.seed(240024);torch.manual_seed(240024);x=model.sample_episode(a)
    random.seed(240024);torch.manual_seed(240024);y=sample_episode(model,b)
    equal(x,y);assert x.status=='step_limit'
    report=dict(passed=True,trajectories=rows,padding_external_mutation_reset=True,observation_ownership=True,
        invalid_actions=True,truncation_bootstrap=True,retained_state_cache=False,global_config_changed=False)
    atomic_json(Path(out)/'environment_equivalence.json',report);return report

def update_equivalence(out,n,policy):
    old=construct(policy,11,n);new=construct(policy,11,n);assert digest(old)==digest(new)
    reference,reference_envs=collect(old,n,optimized=False)
    optimized,optimized_envs=collect(new,n,optimized=True)
    equal(reference,optimized)
    for (a,_,_),(b,_,_) in zip(reference_envs,optimized_envs):equal(asdict(a.state),asdict(b.state))
    checks=audit_collection(optimized_envs,n,dict(stage='CPU_equivalence',policy=policy),Path(out)/'assignment_audit.jsonl')
    expected,er=train_batch(old,reference,audit=True);actual,ar=update_checked(new,optimized)
    equal(er,ar)
    for name in ('actor_loss','critic_loss','entropy','samples'):equal(expected[name],actual[name])
    equal(old.actor.state_dict(),new.actor.state_dict());equal(old.critic.state_dict(),new.critic.state_dict())
    equal(old.optimizer.state_dict(),new.optimizer.state_dict())
    row=dict(n_agents=n,policy=policy,trajectory_tensors_equal=True,assignments_equal=True,
        raw_GAE_equal=True,updated_weights_equal=True,Adam_state_equal=True,
        episodes=4,samples=actual['samples'],assignments=sum(c['assignment_records'] for c in checks),passed=True)
    print(f'Equivalent CPU trajectories and update: UAV{n} {policy}',flush=True);return row
