"""Read-only policy proposals from published work and verified execution feedback.

The caller supplies measured state. This module never invokes a device or
promotes an estimated finish into a completed task.
"""
import argparse,copy,hashlib,json,math
from pathlib import Path
import torch
from frozen_paths import ROOT
from civil_env import CONFIG,CONFIG_HASH,SCALE,Scenario,CivilEnv,PublishedViews
from civil_train import SCHEMA,setup,rules,save,select
from tr023_scenarios import ideal_communication
from ubisched.scheduling.scheduling_state import AssignmentRecord

REQUEST_SCHEMA='FV031-published-workflow-snapshot-v1'
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def export_snapshot(env):
    state=env.state;scenario=env.env.scenario
    visible=[j for j in scenario.jobs if j['arrival_s']<=state.now*SCALE+1e-7]
    assignments=[]
    for a in state.assignments:
        assignments.append(dict(task_id=a.subtask_id,resource_id=a.resource_id,status=a.status,
            dispatch_s=a.start_time*SCALE,estimated_finish_s=a.completion_time*SCALE,
            actual_finish_s=a.actual_end_time*SCALE if a.actual_end_time is not None else None,
            completion_feedback_verified=a.status=='finished'))
    resources={r.resource_id:{k:copy.deepcopy(getattr(r,k)) for k in ('location','online','remaining_energy','queue_length')} for r in state.resource_graph.resources}
    points={str(p):scenario.points[str(p)] for j in visible for p in j['point_ids']}
    return dict(schema=REQUEST_SCHEMA,workflow_sha256=CONFIG_HASH,source='numerical_surrogate',
        task_clock_s=state.now*SCALE,jobs=copy.deepcopy(visible),points_world_ned_m=points,
        payloads=copy.deepcopy(scenario.payloads),resources=resources,assignments=assignments,
        airborne=copy.deepcopy(env.env.model.airborne),airport_free_s=env.env.model.airport_free_s,
        arrival_stream_open=bool(env.arrival_stream_open),model_timing_factor=scenario.timing)

def from_snapshot(request):
    if request.get('schema')!=REQUEST_SCHEMA or request.get('workflow_sha256')!=CONFIG_HASH:raise ValueError('Snapshot contract differs')
    if request.get('source') not in ('numerical_surrogate','UE_actual_feedback'):raise ValueError('Explicit snapshot source required')
    now=float(request['task_clock_s'])
    if not math.isfinite(now) or now<0:raise ValueError('Invalid task clock')
    jobs=copy.deepcopy(request['jobs']);ids=[j['id'] for j in jobs]
    if not 1<=len(jobs)<=32 or len(set(ids))!=len(ids):raise ValueError('Invalid published task table')
    for j in jobs:
        if j['kind'] not in ('sense','compute') or j['business'] not in (*CONFIG['business_types'],'global_statistics'):raise ValueError('Unsupported task class')
        if not 0<=j['arrival_s']<=now+1e-7 or not math.isfinite(j['deadline_s']) or j['deadline_s']<=0:raise ValueError('Future/unbounded task in published input')
        if not all(parent in ids for parent in j['parents']):raise ValueError('Published parent records are required')
    timing=float(request['model_timing_factor'])
    if not math.isfinite(timing) or timing<=0:raise ValueError('Invalid timing factor')
    scenario=Scenario(0,True);scenario.timing=timing;scenario.jobs=jobs;scenario.byid={j['id']:j for j in jobs}
    scenario.points=copy.deepcopy(request['points_world_ned_m']);scenario.payloads=copy.deepcopy(request['payloads'])
    if set(scenario.payloads)!=set(CONFIG['payloads']):raise ValueError('This checkpoint expects three sensing vehicles')
    scenario.edges=[dict(src_subtask_id=p,dst_subtask_id=j['id'],data_size_mb=0.) for j in jobs for p in j['parents']]
    env=PublishedViews(CivilEnv(scenario));env.reset();state=env.state;state.current_time=now/SCALE
    if set(request['resources'])!={r.resource_id for r in state.resource_graph.resources}:raise ValueError('Resource identities do not match current payloads')
    for r in state.resource_graph.resources:
        item=request['resources'][r.resource_id]
        position=item['location']
        if len(position)!=3 or not all(math.isfinite(float(v)) for v in position):raise ValueError('Invalid measured position')
        for k in ('location','online','remaining_energy','queue_length'):setattr(r,k,copy.deepcopy(item[k]))
        r.occupied=False;r.release_time=state.now
    owners=set();task_seen=set()
    for row in request['assignments']:
        tid=row['task_id'];rid=row['resource_id'];status=row['status']
        if tid not in scenario.byid or tid in task_seen:raise ValueError('Unknown or repeated task feedback')
        task_seen.add(tid);task=state.get_subtask(tid);r=state.get_resource(rid)
        if status not in ('running','finished'):raise ValueError('Only pending/running/verified-finished states are currently supported')
        start=float(row['dispatch_s'])
        if not task.arrival_time*SCALE-1e-7<=start<=now+1e-7:raise ValueError('Invalid recorded dispatch time')
        if status=='finished':
            if row.get('completion_feedback_verified') is not True or row.get('actual_finish_s') is None:raise ValueError('Completion must have actual feedback')
            end=float(row['actual_finish_s'])
            if not start<=end<=now+1e-7:raise ValueError('Actual completion lies in the future')
        else:
            if row.get('actual_finish_s') is not None:raise ValueError('Running task cannot carry completed feedback')
            end=max(now+.1,float(row['estimated_finish_s']))
            if r.owner_uav_id in owners:raise ValueError('Owner has overlapping running work')
            owners.add(r.owner_uav_id)
            for own in state.resource_graph.resources:
                if own.owner_uav_id==r.owner_uav_id:own.occupied=True;own.release_time=end/SCALE
        job=scenario.byid[tid]
        if (job['kind']=='compute')!=(r.owner_uav_id=='HOST'):raise ValueError('Task/resource type mismatch')
        if job['requires_depth'] and 'depth' not in scenario.capabilities.get(rid,[]):raise ValueError('Depth acquisition assigned to incompatible resource')
        record=AssignmentRecord(tid,rid,start/SCALE,end/SCALE,(end-start)/SCALE,0.,status=status,
                                actual_end_time=end/SCALE if status=='finished' else None)
        state.assignments.append(record);task.state=status
    state.task_graph.update_ready_states(state.now)
    byid={a.subtask_id:a for a in state.assignments}
    for a in state.assignments:
        for parent in scenario.byid[a.subtask_id]['parents']:
            p=byid.get(parent)
            if p is None or p.status!='finished' or p.actual_end_time>a.start_time+1e-8:raise ValueError('Task started without completed parent feedback')
    env.env.model.airborne=copy.deepcopy(request['airborne'])
    env.env.model.airport_free_s=float(request['airport_free_s'])
    if not isinstance(request.get('arrival_stream_open'),bool):raise ValueError('Publisher stream-open flag is required')
    env.stream_open_override=request['arrival_stream_open']
    return env

class Planner:
    def __init__(self,checkpoint,device='cpu'):
        cp=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if cp.get('schema')!=SCHEMA or cp.get('workflow_sha256')!=CONFIG_HASH:raise ValueError('Checkpoint and workflow differ')
        self.args,self.policy,_,_,_=setup(device,cp['seed'],cp['architecture'],False)
        self.policy.actor.load_state_dict(cp['actor'],strict=True);self.policy.critic.load_state_dict(cp['critic'],strict=True)
        self.policy.actor.eval();self.policy.critic.eval();self.checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
        self.identity=base_identity(self.policy)
    def decide(self,request,method='guarded_actor'):
        if request.get('jobs')==[]:
            if request.get('schema')!=REQUEST_SCHEMA or request.get('workflow_sha256')!=CONFIG_HASH:raise ValueError('Snapshot contract differs')
            if request.get('source') not in ('numerical_surrogate','UE_actual_feedback') or not math.isfinite(float(request['task_clock_s'])) or request['task_clock_s']<0:raise ValueError('Invalid empty snapshot')
            return dict(schema='FV031-policy-proposal-v1',method=method,snapshot_sha256=digest(request),
                checkpoint_sha256=self.checkpoint_sha256,source=request['source'],task_clock_s=request['task_clock_s'],
                proposals=[],actor_forward_calls=0,training_updates=0,execution_performed=False,actual_feedback_preserved=True)
        with ideal_communication():
            env=from_snapshot(request);obs=env.observe()
            if method=='actor':
                packet=select(self.policy,self.args,env,obs,deterministic=True)
                joint=dict(zip(env.agents,packet['actions'][:,0].astype(int).tolist()))
            elif method in ('guarded_actor','rule_guard'):
                from published_rollout import choose
                actor_joint=None
                if method=='guarded_actor':
                    packet=select(self.policy,self.args,env,obs,deterministic=True)
                    actor_joint=dict(zip(env.agents,packet['actions'][:,0].astype(int).tolist()))
                joint,_=choose(env,obs,rules,actor_joint)
            elif method in ('edf','eft','eft_sequential'):joint=rules(env,obs,method)
            else:raise ValueError('Unknown planner method')
            result=[]
            for owner,action in joint.items():
                if action==env.noop_index:continue
                if not obs[owner]['action_mask'][action]:raise ValueError('Illegal returned action')
                tid,rid=obs[owner]['action_labels'][action]
                result.append(dict(task_id=tid,resource_id=rid,owner=owner,stage=env.env.scenario.byid[tid]['stage'],
                                   capabilities=env.env.scenario.capabilities.get(rid,[])))
            assert len({a['task_id'] for a in result})==len(result)
            assert self.identity==base_identity(self.policy)
            return dict(schema='FV031-policy-proposal-v1',method=method,snapshot_sha256=digest(request),
                checkpoint_sha256=self.checkpoint_sha256,source=request['source'],task_clock_s=request['task_clock_s'],
                proposals=result,training_updates=0,execution_performed=False,actual_feedback_preserved=True)

def base_identity(policy):
    from tr031_official_base import state_hash
    return state_hash(policy.actor),state_hash(policy.critic)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--method',choices=['guarded_actor','rule_guard','actor','edf','eft','eft_sequential'],default='guarded_actor')
    a=p.parse_args();request=json.loads(a.snapshot.read_text(encoding='utf-8-sig'))
    result=Planner(a.checkpoint,a.device).decide(request,a.method);save(a.output,result)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
