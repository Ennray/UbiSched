"""Forecast only already-published jobs. This never edits the execution state."""
import copy,math,time
from civil_env import CONFIG,SCALE

def snapshot(env,obs):
    s=env.state;sc=env.env.scenario;ids=obs[env.agents[0]]['task_ids'];jobs={}
    for tid in ids:
        j=copy.deepcopy(sc.byid[tid]);t=s.get_subtask(tid)
        j.update(priority=t.priority,deadline_s=t.deadline*SCALE,arrival_s=t.arrival_time*SCALE,state=t.state)
        if not all(p in ids for p in j['parents']):raise ValueError('Unpublished parent')
        jobs[tid]=j
    now=s.now*SCALE
    resources={r.resource_id:dict(owner=r.owner_uav_id,online=r.online,location=list(r.location),depth='depth' in sc.capabilities.get(r.resource_id,[])) for r in s.resource_graph.resources}
    running={s.get_resource(a.resource_id).owner_uav_id:(a.subtask_id,a.resource_id,max(now+1e-6,a.completion_time*SCALE)) for a in s.active_assignments()}
    blocked={r.owner_uav_id for r in s.resource_graph.resources if r.occupied and r.owner_uav_id not in running}
    return dict(jobs=jobs,now=now,resources=resources,running=running,blocked=blocked,
        finished={a.subtask_id:a.actual_end_time*SCALE for a in s.assignments if a.status=='finished' and a.subtask_id in jobs},
        points={str(p):copy.deepcopy(sc.points[str(p)]) for j in jobs.values() for p in j['point_ids']},
        homes=copy.deepcopy(sc.homes),airborne=copy.deepcopy(env.env.model.airborne),airport=env.env.model.airport_free_s,
        model=copy.deepcopy(sc.config['model']),timing=sc.timing,
        terminals={t for t in sc.business_terminals if t in jobs},reward=copy.deepcopy(CONFIG['reward']))

def duration(p,tid,rid):
    j=p['jobs'][tid]
    if j['kind']=='compute':return j['compute_s'],0.
    m=p['model'];r=p['resources'][rid];v=r['owner'];pos=list(r['location']);t=0.;first=None
    launch=not p['airborne'][v]
    if launch:t+=m['launch_s']*p['timing'];pos[2]=-30+p['homes'][v][2]
    for point in j['point_ids']:
        target=p['points'][str(point)];d=math.dist(pos,target);near=m['approach_distance_m']
        segment=((d-near)/m['transit_m_s']+near/m['approach_m_s']+m['segment_overhead_s']) if d>near+2 else d/m['approach_m_s']+m['short_segment_overhead_s']
        t+=segment*p['timing']
        if first is None:first=t
        t+=m['frames_per_point']*m['capture_seconds_per_frame']*p['timing'];pos=target
    wait=max(0.,p['airport']-p['now']) if launch else 0.
    return t+wait,first or t

def choices(p):
    started={a[0] for a in p['running'].values()};out=[]
    for tid,j in p['jobs'].items():
        if tid in p['finished'] or tid in started or j['state'] not in ('pending','ready'):continue
        if j['arrival_s']>p['now']+1e-7 or not all(k in p['finished'] for k in j['parents']):continue
        for rid,r in p['resources'].items():
            owner=r['owner']
            if not r['online'] or owner in p['running'] or owner in p['blocked']:continue
            if (owner=='HOST')!=(j['kind']=='compute'):continue
            if j['kind']=='sense' and bool(j['requires_depth'])!=r['depth']:continue
            eta,_=duration(p,tid,rid);out.append((eta,j['deadline_s'],-j['priority'],tid,owner,rid))
    return sorted(out)

def greedy(p):
    tasks=set();owners=set();out=[]
    for _,_,_,tid,owner,rid in choices(p):
        if tid in tasks or owner in owners:continue
        out.append((owner,tid,rid));tasks.add(tid);owners.add(owner)
    return out

def advance(p,actions):
    if actions:
        for owner,tid,rid in sorted(actions,key=lambda a:(p['jobs'][a[1]]['deadline_s'],-p['jobs'][a[1]]['priority'],a[0])):
            eta,first=duration(p,tid,rid)
            if p['jobs'][tid]['kind']=='sense' and not p['airborne'][owner]:
                p['airport']=max(p['now'],p['airport'])+first;p['airborne'][owner]=True
            p['running'][owner]=(tid,rid,p['now']+eta)
        return True
    if not p['running']:return False
    p['now']=min(a[2] for a in p['running'].values())
    for owner,(tid,rid,end) in list(p['running'].items()):
        if end>p['now']+1e-8:continue
        p['finished'][tid]=end;del p['running'][owner]
        j=p['jobs'][tid]
        if j['kind']=='sense':
            target=p['points'][str(j['point_ids'][-1])]
            for r in p['resources'].values():
                if r['owner']==owner:r['location']=list(target)
    return True

def score(p):
    reward=p['reward'];result=0.
    for tid in sorted(p['terminals']):
        if tid not in p['finished']:return -1e30
        j=p['jobs'][tid];end=p['finished'][tid]
        result+=reward['regional_completion']+reward['priority_completion_bonus']*j['priority']/3.
        if end<=j['deadline_s']+1e-7:result+=reward['on_time_completion']
        result-=reward['response_cost_per_30s']*max(0.,end-j['arrival_s'])/30.
    return result

def forecast(plan,first):
    p=copy.deepcopy(plan);advance(p,first)
    for _ in range(150):
        if len(p['finished'])==len(p['jobs']):break
        if not advance(p,greedy(p)):break
    return score(p)

def decode(env,obs,joint):
    return [(owner,*obs[owner]['action_labels'][int(action)]) for owner,action in joint.items() if int(action)!=env.noop_index]

def encode(env,obs,rows):
    joint={owner:env.noop_index for owner in env.agents}
    for owner,tid,rid in rows:
        index=obs[owner]['action_labels'].index((tid,rid)) if (tid,rid) in obs[owner]['action_labels'] else obs[owner]['action_labels'].index([tid,rid])
        if not obs[owner]['action_mask'][index]:raise ValueError('Unavailable search action')
        joint[owner]=index
    return joint

def single_rule(plan,env,obs,priority=False):
    options=choices(plan)
    key=(lambda a:(a[2],a[1],a[0],a[3:])) if priority else (lambda a:(a[1]-plan['now']-a[0],a[2],a[0],a[3:]))
    if not options:return {owner:env.noop_index for owner in env.agents}
    a=min(options,key=key);return encode(env,obs,[(a[4],a[3],a[5])])

def proposals(env,obs,rule,plan,actor_joint=None):
    return [('eft',rule(env,obs,'eft')),('edf',rule(env,obs,'edf')),('eft_sequential',rule(env,obs,'eft_sequential')),
            ('least_slack',single_rule(plan,env,obs)),
            ('actor',actor_joint) if actor_joint is not None else ('priority',single_rule(plan,env,obs,True))]

def choose(env,obs,rule,actor_joint=None):
    start=time.monotonic();plan=snapshot(env,obs);candidates=proposals(env,obs,rule,plan,actor_joint)
    scored=[forecast(plan,decode(env,obs,j)) for _,j in candidates]
    index=max(range(len(candidates)),key=lambda i:(round(scored[i],8),-i));name,joint=candidates[index]
    return joint,dict(selected=name,predicted_known_work_score=scored[index],candidates=5,
        actor_unique_selected=int(name=='actor' and all(joint!=j for _,j in candidates[:-1])),
        planning_s=time.monotonic()-start,only_published_tasks=True,estimated_outcomes_only=True)
