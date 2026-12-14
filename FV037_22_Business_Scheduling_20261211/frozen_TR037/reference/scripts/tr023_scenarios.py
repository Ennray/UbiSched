"""TR023 fixed-capacity research training: unchanged TR022 generator and constraints."""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
import hashlib,json,random
from ubisched.config import make_scorer,observation_contract as original_contract
from ubisched.graph.task_graph import TaskGraph
from ubisched.graph.resource_graph import ResourceGraph
from ubisched.graph.data_transfer import DataTransferEstimate
from ubisched.scheduling.multi_agent_env import MultiAgentSchedulerEnv
from ubisched.scheduling.scheduler_env import RewardConfig

PROFILES={3:dict(max_agents=3,max_tasks=8,max_resources_per_uav=3),5:dict(max_agents=5,max_tasks=16,max_resources_per_uav=3),10:dict(max_agents=10,max_tasks=32,max_resources_per_uav=3)}
CONDITIONS=('normal','task_load','tight_deadline','sensor_unavailable')
PEER_FEATURES=('peer_available','best_peer_latency_cost','best_peer_energy_cost','feasible_peer_resource_fraction')

def ideal_transfer(state,subtask_id,target_resource_id):
    state.get_resource(target_resource_id)
    incoming=[e for e in state.task_graph.edges if e.dst_subtask_id==subtask_id]
    complete={a.subtask_id for a in state.assignments if a.status=='finished'}
    if any(e.src_subtask_id not in complete for e in incoming):return DataTransferEstimate(feasible=False,has_data_edges=True)
    return DataTransferEstimate(feasible=True,has_data_edges=bool(incoming))

@contextmanager
def ideal_communication():
    import ubisched.graph.data_transfer as transport
    import ubisched.graph.match_matrix as matching
    import ubisched.scheduling.assignment_executor as execution
    old=[(m,m.estimate_data_transfer) for m in (transport,matching,execution)]
    try:
        for m,_ in old:m.estimate_data_transfer=ideal_transfer
        yield
    finally:
        for m,f in old:m.estimate_data_transfer=f

def sensor_feasible(task,res):
    return res['resource_type']=='sensor' and res.get('online',True) and any(m in res['modalities'] and res['sensing_quality'].get(m,0)>=task['min_quality'] for m in task['required_modalities_any'])

def build_case(seed,n_agents,condition='normal'):
    if n_agents not in PROFILES or condition not in CONDITIONS:raise ValueError('Unknown TR022 profile/condition')
    pairs=PROFILES[n_agents]['max_tasks']//2 if condition=='task_load' else n_agents
    rng=random.Random(seed+190019);resources=[]
    for i in range(n_agents):
        role=i%3;owner=f'UAV{i+1}';mods=[['rgb'],['ir'],['rgb','ir']][role]
        quality={m:round(([.90,.78,.96][role] if m=='rgb' else [.76,.95,.86][role])+rng.uniform(-.01,.01),4) for m in mods}
        resources.append(dict(resource_id=owner+'_sensor',owner_uav_id=owner,resource_type='sensor',modalities=mods,sensing_quality=quality,power=[1.,.8,1.2][role],remaining_energy=500.,link_rate=100.))
        resources.append(dict(resource_id=owner+'_cpu',owner_uav_id=owner,resource_type='compute',cpu_frequency=round([2.5,5.,8.][role]*rng.uniform(.9,1.1),4),power=[.9,2.,4.][role],remaining_energy=500.,link_rate=100.))
    tasks=[];edges=[]
    for i in range(pairs):
        case_rng=random.Random(seed*1009+i*97+19)
        arrival=[0.,.4,1.,1.5][i] if i<4 else .5*i
        mods=[['rgb'],['ir'],['rgb','ir']][case_rng.randrange(3)]
        quality=round(case_rng.uniform(.72,.90),4);priority=case_rng.randint(4,10);cycles=round(case_rng.uniform(5.,12.),3)
        sd=arrival+case_rng.uniform(1.6,3.5);cd=sd+case_rng.uniform(.8,2.);scale=.65 if condition=='tight_deadline' else 1.
        tasks.append(dict(subtask_id=f'capture_{i}',task_type='sense',priority=priority,arrival_time=arrival,deadline=arrival+(sd-arrival)*scale,max_latency=40.,min_quality=quality,required_modalities_any=mods,data_size=0.))
        tasks.append(dict(subtask_id=f'infer_{i}',task_type='classify',priority=priority,arrival_time=0.,deadline=cd*scale,max_latency=40.,compute_cycles=cycles,data_size=0.))
        edges.append(dict(src_subtask_id=f'capture_{i}',dst_subtask_id=f'infer_{i}',data_size_mb=round(case_rng.uniform(8.,12.),3)))
        if i>0 and case_rng.random()<.6:edges.append(dict(src_subtask_id=f'capture_{case_rng.randrange(i)}',dst_subtask_id=f'infer_{i}',data_size_mb=4.))
    sensing=[t for t in tasks if t['task_type']=='sense'];disabled=None
    if condition=='sensor_unavailable':
        candidates=sorted([r for r in resources if r['resource_type']=='sensor'],key=lambda r:(-sum(sensor_feasible(t,r) for t in sensing),r['resource_id']))
        for res in candidates:
            res['online']=False
            if all(any(sensor_feasible(t,r) for r in resources) for t in sensing):disabled=res['resource_id'];break
            res['online']=True
        assert disabled is not None
    assert all(any(sensor_feasible(t,r) for r in resources) for t in sensing)
    rng.shuffle(tasks)
    links=[dict(source_uav_id=f'UAV{i+1}',target_uav_id=f'UAV{j+1}',bandwidth_mb_s=100.,latency_s=0.,energy_per_mb=0.,online=True) for i in range(n_agents) for j in range(n_agents) if i!=j]
    # Same IDs as the original generator at 3 UAVs for development-only regression.
    tg=TaskGraph.from_dict(dict(task_graph_id=f'TR019_{seed}_{condition}',subtasks=tasks,edges=edges))
    rg=ResourceGraph.from_dict(dict(resource_graph_id=f'TR019_resources_{seed}_{condition}',resources=resources,communication_links=links))
    return tg,rg,dict(seed=seed,n_agents=n_agents,condition=condition,tasks=len(tasks),edges=len(edges),disabled_sensor=disabled,graph_depth=1)

def contract(capacity):
    c=original_contract();c['schema']='ubisched-TR023-expanded-development-v1';c['capacities']=deepcopy(capacity)
    c['features']['pair']=11;c['features']['peer_features']=list(PEER_FEATURES)
    c['features']['peer_fraction_denominator']=(capacity['max_agents']-1)*capacity['max_resources_per_uav']
    c['communication']={'model':'ideal after all predecessors finish','latency':0.,'energy':0.,'queue':0.}
    c['purpose']='separate training at each capacity; development results only'
    return c

class PeerEnv:
    def __init__(self,env):self.env=env
    def __getattr__(self,name):return getattr(self.env,name)
    def augment(self,observations):
        matrix=self.env.executor.build_match_matrix(self.env.state);owners=[self.env.state.get_resource(r).owner_uav_id for r in matrix.resource_ids]
        result=deepcopy(observations);den=max(1,(self.max_agents-1)*self.max_resources_per_uav)
        for agent,local in result.items():
            extras=[]
            for ti in range(self.max_tasks):
                candidates=[(e.latency_cost,e.energy_cost,matrix.resource_ids[ri]) for ri,e in enumerate(matrix.entries[ti]) if owners[ri]!=agent and e.feasible] if ti<len(matrix.entries) else []
                if candidates:
                    latency,energy,_=min(candidates);extras.append([1.,latency,energy,min(1.,len(candidates)/den)])
                else:extras.append([0.]*4)
            local['match_features']=[[list(cell)+extras[ti] for cell in row] for ti,row in enumerate(local['match_features'])]
        return result
    def reset(self,**kwargs):
        obs,info=self.env.reset(**kwargs);return self.augment(obs),info
    def observe(self):return self.augment(self.env.observe())
    def step(self,actions):
        obs,r,t,x,info=self.env.step(actions);return self.augment(obs),r,t,x,info

def from_graphs(tasks,resources,capacity):
    return PeerEnv(MultiAgentSchedulerEnv(tasks,resources,make_scorer(),**capacity,max_steps=max(120,8*capacity['max_tasks']+20),reward_config=RewardConfig(late_fixed_penalty=.3,late_time_penalty=.05),include_deadline_features=True,include_dependency_features=True))

def make_env(seed,n_agents,condition='normal',capacity=None):
    t,r,_=build_case(seed,n_agents,condition);return from_graphs(t,r,capacity or PROFILES[n_agents])

def blueprint(seed,n_agents,condition):
    t,r,m=build_case(seed,n_agents,condition);return dict(tasks=asdict(t),resources=asdict(r),metadata=m)

def fingerprint(value):return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()
