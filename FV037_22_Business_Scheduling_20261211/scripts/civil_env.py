"""Workflow-aligned civil inspection surrogate using the original UbiSched core.

Three sensing vehicles and one shared HOST service; no AirSim connection.
"""
import copy, hashlib, json, math, random
import numpy as np
from frozen_paths import ROOT
from ubisched.graph.task_graph import TaskGraph
from ubisched.graph.resource_graph import ResourceGraph
from ubisched.graph.match_matrix import RuleBasedScorer
from ubisched.graph.dependency_features import build_dependency_features
from ubisched.scheduling.assignment_executor import AssignmentExecutor
from ubisched.scheduling.multi_agent_env import MultiAgentSchedulerEnv
from ubisched.scheduling.scheduler_env import RewardConfig
from ubisched.config import SCORING
from business_reward import compute_reward
from tr024_views import ObservationViewsEnv

CONFIG_PATH=ROOT/'config/civil_workflow.json'
CONFIG=json.loads(CONFIG_PATH.read_text(encoding='utf-8-sig'))
CONFIG_HASH=hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()
SCALE=float(CONFIG['model']['time_scale_s'])

def dist(a,b):return math.sqrt(sum((float(x)-float(y))**2 for x,y in zip(a,b)))

class Scenario:
    def __init__(self,seed,nominal=False):
        self.seed=seed;self.nominal=nominal;self.config=copy.deepcopy(CONFIG)
        rng=random.Random(seed);m=self.config['model']
        condition=self.config['deadline_conditions'][0 if nominal else seed%len(self.config['deadline_conditions'])]
        self.condition=condition['name'];deadline_scale=condition['scale']
        factor=1. if nominal else rng.uniform(.9,1.1)
        self.timing=1. if nominal else rng.uniform(.9,1.1)
        self.points={k:[factor*v for v in p] for k,p in self.config['points_world_ned_m'].items()}
        self.homes=copy.deepcopy(self.config['homes_world_ned_m'])
        self.payloads=copy.deepcopy(self.config['payloads'])
        if not nominal:
            values=list(self.payloads.values());rng.shuffle(values)
            self.payloads=dict(zip(sorted(self.payloads),values))
        self.jobs=[];self.edges=[];self.region_terminals={}
        for region in self.config['regions']:
            g=region['id'];count=len(region['point_ids'])*m['frames_per_point']
            release={k:float(v) for k,v in region['release_s'].items()}
            if not nominal:
                release=dict(release)  # Fixed arrivals; scenario variation is in geometry, duration and payload only.
            # A child is never published before its declared parent can be published.
            release['localization']=max(release['localization'],release['detection'])
            release['observation_statistics']=max(release['observation_statistics'],release['detection'])
            priority=int(region['priority'])
            offsets=m['deadline_offsets_s']
            deadlines={k:release[k]+offsets[k]*deadline_scale for k in release}
            specs=[('observe','sense','detection',[],False),
                   ('detect','compute','detection',[g+'_observe'],False),
                   ('depth_observe','sense','localization',[g+'_detect'],True),
                   ('localize_detect','compute','localization',[g+'_depth_observe'],False),
                   ('locate','compute','localization',[g+'_localize_detect'],False),
                   ('statistics','compute','observation_statistics',[g+'_detect'],False),
                   ('update_observe','sense','detection_update',[],False),
                   ('update_detect','compute','detection_update',[g+'_update_observe'],False)]
            for stage,kind,business,parents,depth in specs:
                seconds={'detect':count*m['detection_seconds_per_frame'],
                         'localize_detect':count*m['detection_seconds_per_frame'],
                         'update_detect':count*m['detection_seconds_per_frame'],
                         'locate':count*m['localization_seconds_per_frame'],
                         'statistics':count*m['statistics_seconds_per_frame']}.get(stage,0.)*self.timing
                job=dict(id=g+'_'+stage,region=g,stage=stage,kind=kind,business=business,
                         arrival_s=release[business],deadline_s=deadlines[business],priority=priority,
                         point_ids=region['point_ids'],parents=parents,requires_depth=depth,compute_s=seconds)
                self.jobs.append(job)
                self.edges.extend(dict(src_subtask_id=p,dst_subtask_id=job['id'],data_size_mb=0.) for p in parents)
            self.region_terminals[g]={k:g+'_'+v for k,v in [('detection','detect'),('detection_update','update_detect'),('localization','locate'),('observation_statistics','statistics')]}
        release=self.config['global_statistics_release_s']
        job=dict(id='GLOBAL_statistics',region=None,stage='global_statistics',kind='compute',business='global_statistics',
                 arrival_s=release,deadline_s=release+m['deadline_offsets_s']['global_statistics']*deadline_scale,priority=3,
                 point_ids=[],parents=[g+'_statistics' for g in self.region_terminals],requires_depth=False,
                 compute_s=m['global_statistics_seconds']*self.timing)
        self.jobs.append(job)
        self.edges.extend(dict(src_subtask_id=p,dst_subtask_id=job['id'],data_size_mb=0.) for p in job['parents'])
        release=self.config['global_report_release_s']
        report=dict(id='GLOBAL_report',region=None,stage='global_report',kind='compute',business='global_report',arrival_s=release,
                    deadline_s=release+m['deadline_offsets_s']['global_report']*deadline_scale,priority=3,point_ids=[],requires_depth=False,
                    parents=['GLOBAL_statistics']+[g+'_locate' for g in self.region_terminals]+[g+'_update_detect' for g in self.region_terminals],
                    compute_s=m['global_report_seconds']*self.timing)
        self.jobs.append(report)
        self.edges.extend(dict(src_subtask_id=p,dst_subtask_id=report['id'],data_size_mb=0.) for p in report['parents'])
        self.business_terminals=[t for kinds in self.region_terminals.values() for t in kinds.values()]+['GLOBAL_statistics','GLOBAL_report']
        if not nominal:rng.shuffle(self.jobs)
        self.byid={j['id']:j for j in self.jobs}

    def world_points(self,jid):return [self.points[str(p)] for p in self.byid[jid]['point_ids']]

    def resources(self):
        rows=[];self.capabilities={}
        for v,payload in sorted(self.payloads.items()):
            for mod in sorted(set(payload)&{'rgb','ir'}):
                bundles=[[mod]]+([[mod,'depth']] if 'depth' in payload else [])
                for bundle in bundles:
                    rid=v+'_'+'_'.join(bundle);self.capabilities[rid]=bundle
                    rows.append(dict(resource_id=rid,owner_uav_id=v,resource_type='sensor',location=self.homes[v],
                                     modalities=[mod],sensing_quality={mod:1.},remaining_energy=500.,power=0.,link_rate=100.))
        rows.append(dict(resource_id='HOST_cpu',owner_uav_id='HOST',resource_type='compute',location=[0.,0.,0.],
                         cpu_frequency=1.,remaining_energy=500.,power=0.,link_rate=100.))
        return rows

class ExecutionModel:
    def __init__(self,scenario):self.scenario=scenario;self.reset()
    def reset(self):
        self.airborne={v:False for v in self.scenario.payloads};self.airport_free_s=0.;self.launch_records=[]
    def flight(self,jid,vehicle,position):
        m=self.scenario.config['model'];launch=not self.airborne[vehicle];p=list(position);total=0.
        if launch:total+=m['launch_s']*self.scenario.timing;p[2]=-30+self.scenario.homes[vehicle][2]
        first=None
        for target in self.scenario.world_points(jid):
            d=dist(p,target);near=m['approach_distance_m']
            segment=((d-near)/m['transit_m_s']+near/m['approach_m_s']+m['segment_overhead_s']) if d>near+2 else d/m['approach_m_s']+m['short_segment_overhead_s']
            total+=segment*self.scenario.timing
            if first is None:first=total
            total+=m['frames_per_point']*m['capture_seconds_per_frame']*self.scenario.timing;p=target
        return total,first or total
    def estimate(self,state,jid,resource):
        job=self.scenario.byid[jid]
        if job['kind']=='compute':return job['compute_s']/SCALE
        if resource.owner_uav_id not in self.airborne:return 1.
        v=resource.owner_uav_id;total,first=self.flight(jid,v,resource.location)
        wait=max(0.,self.airport_free_s-state.now*SCALE) if not self.airborne[v] else 0.
        return (total+wait)/SCALE
    def reserve(self,state,jid,resource):
        v=resource.owner_uav_id
        if not self.airborne[v]:
            _,first=self.flight(jid,v,resource.location)
            start=max(state.now*SCALE,self.airport_free_s);self.airport_free_s=start+first
            self.airborne[v]=True;self.launch_records.append(dict(vehicle=v,job=jid,start_s=start,first_arrival_s=self.airport_free_s))

class CivilScorer(RuleBasedScorer):
    def __init__(self,model):
        super().__init__(copy.deepcopy(SCORING));self.strict_deadlines=False;self.model=model;self.current_state=None
    def _latency(self,subtask,resource,current_time,include_legacy_transmission=True):
        return self.model.estimate(self.current_state,subtask.subtask_id,resource)
    def _is_feasible(self,**kw):
        if not super()._is_feasible(**kw):return False
        task=kw['subtask'];r=kw['resource'];job=self.model.scenario.byid[task.subtask_id]
        if job['kind']=='compute':return r.resource_id=='HOST_cpu'
        bundle=self.model.scenario.capabilities.get(r.resource_id,[])
        return ('depth' in bundle) if job['requires_depth'] else ('depth' not in bundle)

class CivilExecutor(AssignmentExecutor):
    def __init__(self,scorer,model):super().__init__(scorer);self.model=model
    def build_match_matrix(self,state):self.scorer.current_state=state;return super().build_match_matrix(state)
    def score_assignment(self,state,tid,rid):self.scorer.current_state=state;return super().score_assignment(state,tid,rid)
    def assign(self,state,tid,rid):
        self.scorer.current_state=state;r=state.get_resource(rid);v=r.owner_uav_id;job=self.model.scenario.byid[tid]
        if job['kind']=='sense':assert not any(state.get_resource(a.resource_id).owner_uav_id==v for a in state.active_assignments())
        result=super().assign(state,tid,rid)
        if job['kind']=='sense':
            self.model.reserve(state,tid,r)
            for item in state.resource_graph.resources:
                if item.owner_uav_id==v:item.occupied=True;item.release_time=result.completion_time
        return result
    def advance_time(self,state,new_time):
        completed=super().advance_time(state,new_time)
        for a in completed:
            if self.model.scenario.byid[a.subtask_id]['kind']=='sense':
                v=state.get_resource(a.resource_id).owner_uav_id;point=self.model.scenario.world_points(a.subtask_id)[-1]
                for r in state.resource_graph.resources:
                    if r.owner_uav_id==v:r.location=list(point)
        active={state.get_resource(a.resource_id).owner_uav_id:a for a in state.active_assignments()}
        for r in state.resource_graph.resources:
            r.occupied=r.owner_uav_id in active
            if r.occupied:r.release_time=active[r.owner_uav_id].completion_time
        return completed

class CivilEnv(MultiAgentSchedulerEnv):
    def __init__(self,scenario):
        self.scenario=scenario;self.model=ExecutionModel(scenario);rows=[]
        for j in scenario.jobs:
            points=scenario.world_points(j['id'])
            rows.append(dict(subtask_id=j['id'],task_type='sense' if j['kind']=='sense' else 'classify',
                priority=j['priority'],arrival_time=j['arrival_s']/SCALE,deadline=j['deadline_s']/SCALE,
                location=points[0] if points else [0.,0.,0.],required_modalities_any=['rgb','ir'] if j['kind']=='sense' else [],
                min_quality=0.,data_size=0.,compute_cycles=j['compute_s']/SCALE,max_latency=0.,state='pending'))
        resources=scenario.resources();scorer=CivilScorer(self.model)
        super().__init__(TaskGraph.from_dict(dict(task_graph_id='FV029_civil',subtasks=rows,edges=scenario.edges)),
            ResourceGraph.from_dict(dict(resource_graph_id='FV029_three_aircraft_shared_host',resources=resources)),
            scorer,max_tasks=CONFIG['training']['max_tasks'],max_resources_per_uav=3,max_agents=4,max_steps=CONFIG['training']['max_steps'],
            reward_config=RewardConfig(completion=0.,priority_bonus=0.,on_time_bonus=0.,quality_bonus=0.,energy_cost=0.,elapsed_time_cost=0.,late_fixed_penalty=0.,late_time_penalty=0.),
            include_deadline_features=True,include_dependency_features=True)
        self._base.executor=CivilExecutor(scorer,self.model)
    def reset(self,**kwargs):self.model.reset();return super().reset(**kwargs)
    def observe(self):
        cached=getattr(self,'_next_observation',None)
        if cached is not None:
            self._next_observation=None
            return copy.deepcopy(cached)
        return super().observe()
    def step(self,joint,_snapshot=None):
        t0=self.state.now*SCALE
        finished_before={a.subtask_id:a.actual_end_time*SCALE for a in self.state.assignments if a.status=='finished'}
        stable=self.agents;obs=self.observe() if _snapshot is None else _snapshot
        def key(v):
            a=joint[v];label=obs[v]['action_labels'][a] if isinstance(a,(int,np.integer)) and 0<=a<self.action_dim else None
            j=self.scenario.byid[label[0]] if label else None
            return (j['deadline_s'],-j['priority'],v) if j else (float('inf'),0,v)
        self.agents=tuple(sorted(stable,key=key))
        # Reuse only the entry snapshot for the core's FIRST read. Never reuse
        # after assignments or time advancement. No persistent observation cache.
        self._next_observation=copy.deepcopy(obs)
        for i,v in enumerate(self.agents):self._next_observation[v]['agent_index']=i
        try:after,_,term,trunc,info=super().step(joint)
        finally:self.agents=stable;self._next_observation=None
        after={v:after[v] for v in stable}
        for i,v in enumerate(stable):after[v]['agent_index']=i
        finished_after={a.subtask_id:a.actual_end_time*SCALE for a in self.state.assignments if a.status=='finished'}
        reward,parts,check=compute_reward(self.scenario,t0,self.state.now*SCALE,finished_before,finished_after,
            CONFIG['reward'],info['reward_parts'],budget_ended=bool(trunc or (term and info['status']!='completed')))
        info['reward_parts']=parts;info['business_reward_check']=check
        return after,reward,term,trunc,info

class PublishedViews(ObservationViewsEnv):
    @property
    def arrival_stream_open(self):
        if hasattr(self,'stream_open_override'):return self.stream_open_override
        return self.state.now*SCALE+1e-7<max(j['arrival_s'] for j in self.env.scenario.jobs)

    def _augment_owned(self,observations):
        first=observations[self.agents[0]];ids=first['task_ids'];index={tid:i for i,tid in enumerate(ids)}
        visible=[tid for tid in ids if self.state.get_subtask(tid).arrival_time<=self.state.now+1e-9]
        allowed=set(visible)
        graph=copy.copy(self.state.task_graph)
        graph.subtasks=[self.state.get_subtask(tid) for tid in visible]
        graph.edges=[e for e in self.state.task_graph.edges if e.src_subtask_id in allowed and e.dst_subtask_id in allowed]
        if visible:features,adj=build_dependency_features(graph,self.state.now,self.max_tasks)
        else:features,adj=[[0.]*4 for _ in range(self.max_tasks)],[[0.]*self.max_tasks for _ in range(self.max_tasks)]
        for local in observations.values():
            original=dict(local);n=len(visible);R=self.max_resources_per_uav
            local['task_ids']=list(visible)
            local['task_features']=[original['task_features'][index[tid]] for tid in visible]+[[0.]*len(original['task_features'][0]) for _ in range(self.max_tasks-n)]
            local['match_features']=[original['match_features'][index[tid]] for tid in visible]+[[[0.]*7 for _ in range(R)] for _ in range(self.max_tasks-n)]
            local['task_valid']=[1]*n+[0]*(self.max_tasks-n)
            local['dependency_features']=copy.deepcopy(features);local['dependency_matrix']=copy.deepcopy(adj)
            local['action_mask']=[0]*self.action_dim;local['action_mask'][-1]=1
            local['action_labels']=[None]*self.action_dim;local['urgency_features']=[0.]*(self.max_tasks*R)
            for i,tid in enumerate(visible):
                for j in range(R):
                    old=index[tid]*R+j;new=i*R+j
                    local['action_mask'][new]=original['action_mask'][old]
                    local['action_labels'][new]=original['action_labels'][old]
                    local['urgency_features'][new]=original['urgency_features'][old]
        observations=super()._augment_owned(observations)
        scenario=self.env.scenario
        terminals=set(scenario.business_terminals)
        published_pending=[scenario.byid[tid] for tid in visible
            if scenario.byid[tid]['requires_depth'] and self.state.get_subtask(tid).state in ('pending','ready')]
        online_depth={r.owner_uav_id for r in self.state.resource_graph.resources if r.online
            and 'depth' in scenario.payloads.get(r.owner_uav_id,[])}
        pressure=sum(j['priority']/3. for j in published_pending)/max(1,len(online_depth))
        for owner,local in observations.items():
            original_tasks=local['task_features']
            local['task_features']=[]
            for i in range(self.max_tasks):
                if i<n:
                    tid=visible[i];job=scenario.byid[tid]
                    extra=[float(job['requires_depth']),float(tid in terminals),max(0.,self.state.now*SCALE-job['arrival_s'])/30.]
                else:extra=[0.,0.,0.]
                local['task_features'].append(list(original_tasks[i])+extra)
            has_depth='depth' in scenario.payloads.get(owner,[])
            local['resource_features']=[list(row)+[float(has_depth and local['resource_valid'][i])]
                for i,row in enumerate(local['resource_features'])]
            local['match_features']=[[list(cell)+[pressure if i<n and local['resource_valid'][j] and has_depth
                and scenario.byid[visible[i]]['kind']=='sense' and not scenario.byid[visible[i]]['requires_depth'] else 0.]
                for j,cell in enumerate(row)] for i,row in enumerate(local['match_features'])]
        # Append only published job geometry and current peer resource state.
        endpoints={owner:[0.,0.,0.] for owner in self.agents}
        for owner in self.agents:
            rs=[r for r in self.state.resource_graph.resources if r.owner_uav_id==owner]
            if owner!='HOST' and rs:endpoints[owner]=list(rs[0].location)
        for assignment in self.state.active_assignments():
            tid=assignment.subtask_id
            if tid in allowed and scenario.byid[tid]['kind']=='sense':
                owner=self.state.get_resource(assignment.resource_id).owner_uav_id
                endpoints[owner]=scenario.world_points(tid)[-1]
        for owner,local in observations.items():
            for i in range(self.max_tasks):
                job=scenario.byid[visible[i]] if i<n else None
                extra=([v/100. for v in scenario.world_points(job['id'])[-1]]+[len(job['point_ids'])/4.]
                       if job is not None and job['kind']=='sense' else [0.]*4)
                local['task_features'][i]=list(local['task_features'][i])+extra
                peer=[]
                for other in self.agents:
                    if other==owner:continue
                    other_obs=observations[other]
                    feasible=[cell[2] for cell in other_obs['match_features'][i] if cell[0]] if i<n else []
                    rs=[r for r in self.state.resource_graph.resources if r.owner_uav_id==other]
                    wait=max([0.]+[max(0.,r.release_time-self.state.now) for r in rs])
                    peer.extend([float(bool(feasible)),min(feasible) if feasible else 0.,wait,
                                 float('depth' in scenario.payloads.get(other,[])),
                                 *[v/100. for v in endpoints[other]]])
                for j in range(self.max_resources_per_uav):
                    local['match_features'][i][j]=list(local['match_features'][i][j])+(peer if i<n else [0.]*21)
        return observations

    def step(self,actions):
        raw=self.env.observe();public=self._augment_owned(copy.deepcopy(raw));translated={}
        for owner,action in actions.items():
            if action==self.noop_index:translated[owner]=action;continue
            if not isinstance(action,(int,np.integer)) or not 0<=action<self.noop_index or not public[owner]['action_mask'][action]:
                raise ValueError('Invalid published-task action')
            tid,rid=public[owner]['action_labels'][action]
            translated[owner]=raw[owner]['task_ids'].index(tid)*self.max_resources_per_uav+raw[owner]['resource_ids'].index(rid)
        obs,reward,term,trunc,info=self.env.step(translated,_snapshot=raw)
        return self._augment_owned(obs),reward,term,trunc,info

def make_env(seed,nominal=False):return PublishedViews(CivilEnv(Scenario(seed,nominal)))

def audit(env):
    state=env.state;rows=[a for a in state.assignments if a.status=='finished'];seen=set()
    for a in rows:
        assert a.subtask_id not in seen;seen.add(a.subtask_id);job=env.env.scenario.byid[a.subtask_id]
        assert a.start_time*SCALE+1e-7>=job['arrival_s']
        for parent in job['parents']:
            p=next(p for p in rows if p.subtask_id==parent)
            assert p.actual_end_time<=a.start_time+1e-8
        r=state.get_resource(a.resource_id)
        assert (r.owner_uav_id=='HOST')==(job['kind']=='compute')
        if job['requires_depth']:assert 'depth' in env.env.scenario.capabilities[a.resource_id]
    for owner in env.agents:
        selected=sorted([a for a in rows if state.get_resource(a.resource_id).owner_uav_id==owner],key=lambda a:a.start_time)
        assert all(a.actual_end_time<=b.start_time+1e-8 for a,b in zip(selected,selected[1:]))
    launches=env.env.model.launch_records
    assert all(a['first_arrival_s']<=b['start_s']+1e-7 for a,b in zip(launches,launches[1:]))
    return dict(assignments=len(rows),dependencies_valid=True,owner_exclusion_valid=True,launch_queue_valid=True)

def metrics(env):
    state=env.state;scenario=env.env.scenario
    finished={a.subtask_id:a for a in state.assignments if a.status=='finished'}
    terminals=scenario.business_terminals
    def summarize(ids):
        selected=[finished[t] for t in ids if t in finished]
        ontime=sum(a.actual_end_time*SCALE<=scenario.byid[a.subtask_id]['deadline_s']+1e-7 for a in selected)
        return dict(total=len(ids),completed=len(selected),on_time=ontime,completion_rate=len(selected)/len(ids),deadline_met_rate=ontime/len(ids))
    all_summary=summarize(terminals);regional=[t for t in terminals if scenario.byid[t]['region'] is not None]
    done=[finished[t] for t in terminals if t in finished]
    by_business={k:summarize([t for t in terminals if scenario.byid[t]['business']==k]) for k in sorted({scenario.byid[t]['business'] for t in terminals})}
    by_region={region:summarize(list(kinds.values())) for region,kinds in scenario.region_terminals.items()}
    stage_rows={}
    for tid,a in finished.items():
        j=scenario.byid[tid];ready=max([j['arrival_s']]+[finished[p].actual_end_time*SCALE for p in j['parents']])
        stage_rows.setdefault(j['stage'],[]).append((a.start_time*SCALE-ready,(a.actual_end_time-a.start_time)*SCALE))
    stage_breakdown={k:dict(nodes=len(v),mean_ready_to_dispatch_s=float(np.mean([x[0] for x in v])),mean_execution_s=float(np.mean([x[1] for x in v]))) for k,v in stage_rows.items()}
    return dict(condition=scenario.condition,businesses=22,regional_businesses=20,completion_rate=all_summary['completion_rate'],deadline_met_rate=all_summary['deadline_met_rate'],
        business_counts=all_summary,regional_counts=summarize(regional),global_counts=summarize(['GLOBAL_statistics','GLOBAL_report']),
        business_breakdown=by_business,region_breakdown=by_region,stage_breakdown=stage_breakdown,
        completion_definition='Modeled completion of all declared internal prerequisites; perception correctness assumed, not measured',
        scenario_fingerprint=hashlib.sha256(json.dumps(dict(jobs=scenario.jobs,points=scenario.points,payloads=scenario.payloads,timing=scenario.timing),sort_keys=True).encode()).hexdigest(),
        mean_response_s=sum(a.actual_end_time*SCALE-scenario.byid[a.subtask_id]['arrival_s'] for a in done)/len(done) if done else None,
        latency_scope='Mean over completed business jobs only; inspect completion_rate alongside latency',
        all_reports_finish_s=max(a.actual_end_time*SCALE for a in done) if len(done)==22 else None,
        total_tardiness_s=sum(max(0.,a.actual_end_time*SCALE-scenario.byid[a.subtask_id]['deadline_s']) for a in done),
        global_statistics_completed='GLOBAL_statistics' in finished,global_report_completed='GLOBAL_report' in finished,
        node_completion_rate=len(finished)/len(scenario.jobs),actual_UE_measurements=False,energy=None,
        assignments=[dict(task_id=a.subtask_id,resource_id=a.resource_id,owner=state.get_resource(a.resource_id).owner_uav_id,dispatch_s=a.start_time*SCALE,finish_s=a.actual_end_time*SCALE) for a in finished.values()],
        business_rows=[dict(task_id=t,business=scenario.byid[t]['business'],region=scenario.byid[t]['region'],release_s=scenario.byid[t]['arrival_s'],deadline_s=scenario.byid[t]['deadline_s'],finish_s=finished[t].actual_end_time*SCALE if t in finished else None,on_time=t in finished and finished[t].actual_end_time*SCALE<=scenario.byid[t]['deadline_s']+1e-7) for t in terminals])
