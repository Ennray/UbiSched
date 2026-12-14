"""Independent reconstruction from persisted TR023 logs; never reruns model inference."""
from pathlib import Path
from collections import defaultdict
import csv,json,math,hashlib
from tr023_scenarios import build_case,PROFILES,CONDITIONS,fingerprint

def trace_rows(env,context):
    rows=[]
    for a in env.state.assignments:
        rows.append(dict(**context,subtask_id=a.subtask_id,resource_id=a.resource_id,status=a.status,start_time=a.start_time,end_time=a.actual_end_time,quality=a.estimated_quality,energy=a.estimated_energy,latency=a.estimated_latency,communication_latency=a.communication_latency,communication_energy=a.communication_energy,communication_queue_wait=a.communication_queue_wait,compute_start_time=a.compute_start_time,communication_hops=a.communication_hops))
    return rows

def audit_assignments(rows,seed,n_agents,condition):
    tasks,resources,_=build_case(seed,n_agents,condition);tm={t.subtask_id:t for t in tasks.subtasks};rm={r.resource_id:r for r in resources.resources}
    actual={a['subtask_id']:a for a in rows};assert len(actual)==len(rows)==len(tm)
    intervals=defaultdict(list);late=0;energy=0.;lateness=0.
    for aid,a in actual.items():
        t=tm[aid];r=rm[a['resource_id']];start=float(a['start_time']);end=float(a['end_time'])
        assert a['status']=='finished' and r.online and start+1e-9>=t.arrival_time and end>=start
        parents=[e.src_subtask_id for e in tasks.edges if e.dst_subtask_id==aid]
        assert all(float(actual[k]['end_time'])<=start+1e-9 for k in parents)
        assert all(float(a[k])==0 for k in ('communication_latency','communication_energy','communication_queue_wait'))
        assert not a['communication_hops'] and math.isclose(float(a['compute_start_time']),start,abs_tol=1e-10)
        duration=1. if t.task_type=='sense' else t.compute_cycles/r.cpu_frequency
        assert math.isclose(end-start,duration,abs_tol=1e-9)
        assert math.isclose(float(a['energy']),r.power*duration,abs_tol=1e-9)
        assert end-start<=t.max_latency+1e-9 and float(a['quality'])+1e-9>=t.min_quality
        if t.task_type=='sense':
            assert r.resource_type=='sensor' and any(m in r.modalities and r.sensing_quality.get(m,0)+1e-9>=t.min_quality for m in t.required_modalities_any)
        else:assert r.resource_type=='compute' and r.cpu_frequency>0
        intervals[r.resource_id].append((start,end));late+=end>t.deadline+1e-9;lateness+=max(0.,end-t.deadline);energy+=float(a['energy'])
    for rid,part in intervals.items():
        ordered=sorted(part);assert all(a[1]<=b[0]+1e-9 for a,b in zip(ordered,ordered[1:]));assert sum(float(a['energy']) for a in rows if a['resource_id']==rid)<=rm[rid].remaining_energy+1e-9
    return dict(assignment_records=len(rows),deadline_met_rate=1-late/len(tm),makespan=max(float(a['end_time']) for a in rows),total_energy=energy,total_lateness=lateness)
