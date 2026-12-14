"""Fixed-budget candidate ablations. Forecast continuation and objective unchanged."""
import copy,hashlib,pickle,time
from tr027_rollout_reference import forecast,rank
from ubisched.experiments.evaluation import choose_rule_actions
from tr028_heft import StaticHEFT

def reservation(env,obs):
    """Plan ready tasks on free/busy resources, emit only currently legal starts.

    Downstream deadlines propagate backwards using optimistic physical durations.
    Waiting reservations are advisory and rebuilt at every event. They never
    bypass feasibility or create actual queues inside the execution environment.
    """
    state=env.state;now=state.now;scorer=env.env._base.executor.scorer
    tasks={t.subtask_id:t for t in state.task_graph.subtasks};resources=state.resource_graph.resources
    durations={};compatible={}
    for tid,t in tasks.items():
        future=copy.copy(t);future.state='ready';future.arrival_time=0.;future.deadline=0.
        options=[]
        for r in resources:
            free=copy.copy(r);free.occupied=False;free.release_time=now
            if scorer.score(future,free,now).feasible:
                est=scorer.estimate_execution(future,free,now);options.append((r.resource_id,est.latency,est.energy))
        compatible[tid]=options;durations[tid]=min((v[1] for v in options),default=120.)
    children={tid:[] for tid in tasks}
    for e in state.task_graph.edges:children[e.src_subtask_id].append(e.dst_subtask_id)
    effective={};visiting=set()
    def deadline(tid):
        if tid in effective:return effective[tid]
        assert tid not in visiting;visiting.add(tid)
        d=tasks[tid].deadline if tasks[tid].deadline>0 else float('inf')
        for child in children[tid]:
            if tasks[child].state!='finished':d=min(d,deadline(child)-durations[child])
        visiting.remove(tid);effective[tid]=d;return d
    for tid in tasks:deadline(tid)
    free_at={r.resource_id:max(now,r.release_time) for r in resources}
    ready=[t for t in tasks.values() if t.state=='ready' and t.arrival_time<=now]
    ready.sort(key=lambda t:(effective[t.subtask_id]-now-durations[t.subtask_id]<-1e-9,effective[t.subtask_id]-now-durations[t.subtask_id],-t.priority,t.subtask_id))
    joint={a:env.noop_index for a in env.agents};mapping={}
    for a in env.agents:
        for act,label in enumerate(obs[a]['action_labels'][:-1]):
            if label is not None:mapping[tuple(label)]=(a,act)
    for t in ready:
        options=[(free_at[rid]+duration,energy,rid,duration) for rid,duration,energy in compatible[t.subtask_id]]
        if not options:continue
        end,energy,rid,duration=min(options);start=free_at[rid];free_at[rid]=end
        action=mapping.get((t.subtask_id,rid))
        if start<=now+1e-9 and action is not None:
            a,act=action
            if joint[a]==env.noop_index and obs[a]['action_mask'][act]:joint[a]=act
    if all(v==env.noop_index for v in joint.values()) and env.env._base.executor.next_event_time(state) is None:
        return choose_rule_actions(env,obs,policy='earliest_deadline')
    return joint

class ForecastCache:
    """Exact serialized clone state, scoped to one case/condition. No latency claim."""
    def __init__(self,enabled=False):self.enabled=enabled;self.values={};self.hits=0;self.misses=0
    def evaluate(self,env,joint,case,condition):
        key=None
        if self.enabled:
            # forecast clones precisely env.env. Include the complete serialized
            # clone, wrapper class and ordered actions, never rounded features.
            raw=pickle.dumps((type(env).__module__,type(env).__name__,env.env,tuple((a,joint[a]) for a in env.agents),case,condition),protocol=5)
            key=hashlib.sha256(raw).digest()
            if key in self.values:self.hits+=1;return copy.deepcopy(self.values[key])
        self.misses+=1;result=forecast(env,joint,case,condition)
        if key is not None:self.values[key]=copy.deepcopy(result)
        return result

def controller(variant,algo,case,condition,cache):
    heft=StaticHEFT()
    def choose(env,obs):
        start=time.perf_counter()
        if variant=='heft':return heft(env,obs),dict(selected='heft',candidates=[],decision_seconds=time.perf_counter()-start)
        proposals=[('earliest_deadline',choose_rule_actions(env,obs,policy='earliest_deadline'))]
        if variant!='reserve3':proposals.append(('greedy_score',choose_rule_actions(env,obs,policy='greedy_score')))
        if variant in ('reserve3','reserve4','rule_reserve3','rule_waitreserve4'):proposals.append(('reservation',reservation(env,obs)))
        if algo is not None:
            _,_,actions,_=algo.select_actions(env,obs,greedy=True);proposals.append(('actor',dict(zip(env.agents,actions.tolist()))))
        if variant in ('wait4','rule_wait3','rule_waitreserve4') and env.env._base.executor.next_event_time(env.state) is not None:
            proposals.append(('event_wait',{a:env.noop_index for a in env.agents}))
        bound=4 if variant in ('wait4','reserve4','rule_waitreserve4') else 3
        assert len(proposals)<=bound
        seen=set();candidates=[]
        for name,joint in proposals:
            key=tuple(joint[a] for a in env.agents)
            if key in seen:continue
            seen.add(key);claimed=[]
            for a,act in joint.items():
                assert obs[a]['action_mask'][act]
                if act!=env.noop_index:claimed.append(obs[a]['action_labels'][act][0])
            assert len(claimed)==len(set(claimed))
            candidates.append(dict(name=name,joint=joint,**cache.evaluate(env,joint,case,condition)))
        best=max(candidates,key=rank)
        return best['joint'],dict(selected=best['name'],candidates=candidates,decision_seconds=time.perf_counter()-start)
    return choose
