"""Atomic files, isolated evaluation and independent assignment reconstruction."""
from contextlib import contextmanager
from pathlib import Path
import csv,json,random,statistics,math
import torch
from tr023_fast_env import make_env
from tr023_trace_audit import trace_rows,audit_assignments
from ubisched.experiments.evaluation import choose_rule_actions,run_episode,POLICIES

def atomic_json(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)

def atomic_csv(path,rows):
    if not rows:return
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
    tmp.replace(path)

def read_csv(path):
    path=Path(path)
    if not path.exists():return []
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

@contextmanager
def isolated_evaluation(algo=None):
    py=random.getstate();cpu=torch.random.get_rng_state()
    gpu=torch.cuda.get_rng_state_all() if algo and next(algo.actor.parameters()).is_cuda else None
    modes=(algo.actor.training,algo.critic.training) if algo else None
    try:
        if algo:algo.actor.eval();algo.critic.eval()
        with torch.no_grad():yield
    finally:
        random.setstate(py);torch.random.set_rng_state(cpu)
        if gpu is not None:torch.cuda.set_rng_state_all(gpu)
        if modes:algo.actor.train(modes[0]);algo.critic.train(modes[1])

class RecordingEnv:
    def __init__(self,env):self.env=env;self.reward_parts={};self.last_info={}
    def __getattr__(self,name):return getattr(self.env,name)
    def step(self,actions):
        result=self.env.step(actions);self.last_info=result[-1]
        for k,v in self.last_info['reward_parts'].items():self.reward_parts[k]=self.reward_parts.get(k,0.)+v
        return result

def audit_env(env,seed,n_agents,condition):
    traces=trace_rows(env,{})
    return audit_assignments(traces,seed,n_agents,condition)

def evaluate_case(policy,case,n_agents,condition,*,algo=None,seed=None,count=0,split='development',audit_file=None):
    env=RecordingEnv(make_env(case,n_agents,condition));rng=random.Random(case+101)
    def choose(e,obs):
        if algo is None:return choose_rule_actions(e,obs,policy=policy,rng=rng)
        _,_,actions,_=algo.select_actions(e,obs,greedy=True)
        return {a:int(actions[i]) for i,a in enumerate(e.agents)}
    with isolated_evaluation(algo):row=run_episode(env,choose,policy=policy,scenario=condition,scenario_seed=case,train_seed=seed).to_dict()
    check=audit_env(env,case,n_agents,condition)
    assert row['status']=='completed' and row['completion_rate']==1 and row['conflicts']==0
    assert math.isclose(row['reward'],sum(env.reward_parts.values()),abs_tol=1e-9)
    context=dict(policy=policy,n_agents=n_agents,train_seed=seed,trained_episodes=count,condition=condition,case_seed=case,split=split)
    context['case_id']=f'{n_agents}_{policy}_{seed}_{count}_{split}_{condition}_{case}'
    row.update(context);row.update({'reward_'+k:v for k,v in env.reward_parts.items()})
    for k in ('deadline_met_rate','makespan','total_energy','total_lateness'):assert math.isclose(row[k],check[k],abs_tol=1e-8)
    if audit_file:
        for r in trace_rows(env,context):audit_file.write(json.dumps(r,allow_nan=False)+'\n')
    return row

def aggregate(rows):
    names=('completion_rate','deadline_met_rate','reward','makespan','total_energy','conflicts','total_lateness')
    return dict(samples=len(rows),**{k+'_mean':statistics.mean(float(r[k]) for r in rows) for k in names})
