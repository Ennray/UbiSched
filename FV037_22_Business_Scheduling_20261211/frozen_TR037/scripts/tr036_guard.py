"""Retain complete feasible schedules; replace only with a verified improvement.

The guarantee applies to this deterministic, fully registered static workload.
It does not cover execution-time uncertainty or unregistered future arrivals.
"""
import copy,hashlib,pickle,json,time
from dataclasses import asdict
from tr027_rollout_reference import rank,terminal_metrics
from tr035_candidates import controller as old_controller
from tr028_rules import earliest_finish
from ubisched.experiments.evaluation import choose_rule_actions

def state_key(env):
    return hashlib.sha256(json.dumps(dict(state=asdict(env.state),steps=env.env._base.steps),sort_keys=True,separators=(',',':')).encode()).hexdigest()

class PlanCache:
    def __init__(self,enabled):self.enabled=enabled;self.values={};self.hits=0;self.misses=0
    def plan(self,env,first,case,condition):
        key=None
        if self.enabled:
            key=hashlib.sha256(pickle.dumps((type(env).__module__,type(env).__name__,env.env,tuple((a,first[a]) for a in env.agents),case,condition),protocol=5)).digest()
            if key in self.values:self.hits+=1;return copy.deepcopy(self.values[key])
        self.misses+=1;clone=type(env)(copy.deepcopy(env.env));steps=[];joint=first
        while True:
            steps.append(dict(state=state_key(clone),time=clone.state.now,joint=dict(joint)))
            obs,_,term,trunc,info=clone.step(joint)
            if term or trunc:break
            joint=choose_rule_actions(clone,obs,policy='earliest_deadline')
        assert info['status']=='completed' and info['conflicts_total']==0
        result=dict(metrics=terminal_metrics(clone,case,condition),steps=steps)
        if key is not None:self.values[key]=copy.deepcopy(result)
        return result
    def evaluate(self,env,joint,case,condition):return self.plan(env,joint,case,condition)['metrics']

class BaselineContinuation:
    """Exact complete continuations of the unchanged reference controller.

    Cache scope is one fixed model, case and condition. The semantic state key
    includes every task/resource/assignment field and the environment step count.
    All remaining observation constants are fixed by the unchanged make_env.
    """
    def __init__(self,adapter,case,condition,edf_cache,baseline):
        self.adapter=adapter;self.case=case;self.condition=condition;self.edf_cache=edf_cache;self.values={}
        self.choose=old_controller('old3' if adapter is not None else 'rule_wait3',adapter,case,condition,edf_cache)
        for i,s in enumerate(baseline['steps']):self.values[s['state']]=dict(metrics=copy.deepcopy(baseline['metrics']),steps=copy.deepcopy(baseline['steps'][i:]))
    def plan(self,env,first,case,condition):
        assert case==self.case and condition==self.condition
        clone=type(env)(copy.deepcopy(env.env));first_step=dict(state=state_key(clone),time=clone.state.now,joint=dict(first))
        obs,_,term,trunc,info=clone.step(first);visited=[]
        while not (term or trunc):
            key=state_key(clone)
            if key in self.values:
                tail=copy.deepcopy(self.values[key]);break
            joint,_=self.choose(clone,obs)
            visited.append(dict(state=key,time=clone.state.now,joint=dict(joint)))
            obs,_,term,trunc,info=clone.step(joint)
        else:
            assert info['status']=='completed' and info['conflicts_total']==0
            tail=dict(metrics=terminal_metrics(clone,case,condition),steps=[])
        for step in reversed(visited):
            tail=dict(metrics=copy.deepcopy(tail['metrics']),steps=[step]+tail['steps'])
            self.values[step['state']]=copy.deepcopy(tail)
        return dict(metrics=tail['metrics'],steps=[first_step]+tail['steps'])

def proposals(env,obs,adapter):
    p=[('earliest_deadline',choose_rule_actions(env,obs,policy='earliest_deadline')),('greedy_score',choose_rule_actions(env,obs,policy='greedy_score'))]
    if adapter is not None:
        actions=adapter.select_actions(env,obs,greedy=True)[2].tolist();p.append(('actor',dict(zip(env.agents,actions))))
    else:p.append(('earliest_finish',earliest_finish(env,obs)))
    if env.env._base.executor.next_event_time(env.state) is not None:p.append(('event_wait',{a:env.noop_index for a in env.agents}))
    assert len(p)<=4
    return p

class CompletePlanController:
    def __init__(self,adapter,case,condition,cache,incumbent,energy_fraction=.03,use_base=True):
        self.adapter=adapter;self.case=case;self.condition=condition;self.cache=cache
        self.incumbent=copy.deepcopy(incumbent);self.baseline=copy.deepcopy(incumbent['metrics']);self.energy_cap=self.baseline['total_energy']*(1+energy_fraction)
        self.continuation=BaselineContinuation(adapter,case,condition,cache,incumbent) if use_base else cache
        self.accepted=0
    def __call__(self,env,obs):
        began=time.perf_counter();assert self.incumbent['steps']
        assert self.incumbent['steps'][0]['state']==state_key(env),'Execution diverged from retained complete plan'
        incumbent_metrics=copy.deepcopy(self.incumbent['metrics'])
        candidates=[dict(name='retained_complete_plan',joint=self.incumbent['steps'][0]['joint'],feasible_energy=True,**incumbent_metrics)]
        best=self.incumbent;selected='retained_complete_plan';seen=set()
        for label,joint in proposals(env,obs,self.adapter):
            key=tuple(joint[a] for a in env.agents)
            if key in seen:continue
            seen.add(key);used=[]
            for a,act in joint.items():
                assert obs[a]['action_mask'][act]
                if act!=env.noop_index:used.append(obs[a]['action_labels'][act][0])
            assert len(used)==len(set(used))
            plan=self.continuation.plan(env,joint,self.case,self.condition);m=plan['metrics'];allowed=m['total_energy']<=self.energy_cap+1e-9
            candidates.append(dict(name=label,joint=joint,feasible_energy=allowed,**m))
            if allowed and rank(m)>rank(best['metrics']):best=plan;selected=label
        assert len(candidates)<=5 and rank(best['metrics'])>=rank(incumbent_metrics)
        if selected!='retained_complete_plan':self.accepted+=1
        self.incumbent=copy.deepcopy(best);step=self.incumbent['steps'].pop(0)
        return step['joint'],dict(selected=selected,candidates=candidates,retained_metrics_before=incumbent_metrics,retained_metrics_after=copy.deepcopy(best['metrics']),energy_cap=self.energy_cap,decision_seconds=time.perf_counter()-began)

def replan_controller(adapter,case,condition,cache):
    def choose(env,obs):
        began=time.perf_counter();candidates=[];seen=set()
        for label,joint in proposals(env,obs,adapter):
            key=tuple(joint[a] for a in env.agents)
            if key in seen:continue
            seen.add(key);candidates.append(dict(name=label,joint=joint,**cache.evaluate(env,joint,case,condition)))
        best=max(candidates,key=rank)
        return best['joint'],dict(selected=best['name'],candidates=candidates,decision_seconds=time.perf_counter()-began)
    return choose
