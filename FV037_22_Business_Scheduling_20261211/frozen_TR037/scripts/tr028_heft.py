"""HEFT from Topcuoglu, Hariri & Wu (TPDS 2002), plus explicit capability adapter.

Core: upward mean-cost ranks; descending rank list; insertion-based minimum EFT.
Task compatibility, release times and resource energy budgets are adapters; they
are not claimed to be the original paper's extensions or optimality guarantees.
"""
from collections import defaultdict
import math

def first_gap(intervals,ready,duration):
 t=float(ready)
 for start,end,*_ in sorted(intervals):
  if t+duration<=start+1e-10:return t
  t=max(t,end)
 return t

def plan_heft(costs,edges,*,arrivals=None,energies=None,budgets=None):
 arrivals=arrivals or {};energies=energies or {};remaining=dict(budgets or {})
 tasks=list(costs);succ=defaultdict(list);pred=defaultdict(list)
 for (a,b),comm in edges.items():
  assert a in costs and b in costs and comm>=0
  succ[a].append(b);pred[b].append(a)
 ranks={};visiting=set()
 def rank(t):
  if t in ranks:return ranks[t]
  if t in visiting:raise ValueError('Cyclic task graph')
  visiting.add(t);values=[v for v in costs[t].values() if math.isfinite(v)]
  if not values:raise ValueError('No compatible resource for '+str(t))
  ranks[t]=sum(values)/len(values)+max((edges[t,v]+rank(v) for v in succ[t]),default=0.)
  visiting.remove(t);return ranks[t]
 for t in tasks:rank(t)
 # The original permits alternative tie-breaks; stable IDs are used here.
 order=sorted(tasks,key=lambda t:(-round(ranks[t],12),str(t)))
 calendars=defaultdict(list);scheduled={}
 for t in order:
  if any(a not in scheduled for a in pred[t]):raise AssertionError('Rank order must respect precedence')
  choices=[]
  for r,duration in costs[t].items():
   if not math.isfinite(duration):continue
   energy=energies.get((t,r),0.)
   if energy>remaining.get(r,math.inf)+1e-10:continue
   ready=max([arrivals.get(t,0.)]+[scheduled[a]['end']+(edges[a,t] if scheduled[a]['resource']!=r else 0.) for a in pred[t]])
   start=first_gap(calendars[r],ready,duration);choices.append((start+duration,start,str(r),r,energy))
  if not choices:raise ValueError('No budget-feasible HEFT placement')
  end,start,_,r,energy=min(choices);scheduled[t]=dict(resource=r,start=start,end=end,rank=ranks[t])
  calendars[r].append((start,end,t))
  if r in remaining:remaining[r]-=energy
 return dict(tasks=scheduled,order=order,ranks=ranks,makespan=max(x['end'] for x in scheduled.values()))

def make_sensor_heft(env):
 state=env.state;resources=state.resource_graph.resources;costs={};energies={}
 for t in state.task_graph.subtasks:
  costs[t.subtask_id]={}
  for r in resources:
   valid=r.online
   if t.task_type=='sense':valid=valid and r.resource_type=='sensor' and any(m in r.modalities and r.sensing_quality.get(m,0)>=t.min_quality for m in t.required_modalities_any);dt=1.
   else:valid=valid and r.resource_type=='compute' and r.cpu_frequency>0;dt=t.compute_cycles/r.cpu_frequency if r.cpu_frequency>0 else math.inf
   valid=valid and (t.max_latency<=0 or dt<=t.max_latency) and r.power*dt<=r.remaining_energy
   costs[t.subtask_id][r.resource_id]=dt if valid else math.inf;energies[t.subtask_id,r.resource_id]=r.power*dt
 edges={(e.src_subtask_id,e.dst_subtask_id):0. for e in state.task_graph.edges}
 plan=plan_heft(costs,edges,arrivals={t.subtask_id:t.arrival_time for t in state.task_graph.subtasks},energies=energies,budgets={r.resource_id:r.remaining_energy for r in resources})
 return plan

class StaticHEFT:
 def __init__(self):self.plan=None
 def __call__(self,env,obs):
  if self.plan is None:self.plan=make_sensor_heft(env)
  joint={a:env.noop_index for a in env.agents};claimed=set()
  for agent in env.agents:
   candidates=[]
   for action,valid in enumerate(obs[agent]['action_mask'][:-1]):
    if not valid:continue
    tid,rid=obs[agent]['action_labels'][action];slot=self.plan['tasks'][tid]
    if slot['resource']==rid and slot['start']<=env.state.now+1e-9 and tid not in claimed:candidates.append((slot['start'],-slot['rank'],tid,action))
   if candidates:
    _,_,tid,action=min(candidates);joint[agent]=action;claimed.add(tid)
  return joint

def verify_paper_example():
 # Original paper Figure 3, Table 1 and Figure 4(a), printed pp.264-265.
 matrix=[[14,16,9],[13,19,18],[11,13,19],[13,8,17],[12,13,10],[13,16,9],[7,15,11],[5,11,14],[18,12,20],[21,7,16]]
 costs={i+1:{j+1:float(v) for j,v in enumerate(row)} for i,row in enumerate(matrix)}
 edges={(1,2):18,(1,3):12,(1,4):9,(1,5):11,(1,6):14,(2,8):19,(2,9):16,(3,7):23,(4,8):27,(4,9):23,(5,9):13,(6,8):15,(7,10):17,(8,10):11,(9,10):13}
 p=plan_heft(costs,edges)
 assert p['order']==[1,3,4,2,5,6,9,7,8,10],p['order']
 assert p['makespan']==80.,p
 assert p['tasks'][1]['resource']==3 and p['tasks'][10]['resource']==2
 assert first_gap([(0,2,'a'),(6,8,'b')],2,3)==2
 q=plan_heft({'capture':{'sensor':1.,'cpu':math.inf},'infer':{'sensor':math.inf,'cpu':2.}},{('capture','infer'):0.},arrivals={'capture':4.})
 assert q['tasks']['capture']['start']==4. and q['tasks']['infer']['end']==7.
 return dict(paper='10.1109/71.993206',example_makespan=p['makespan'],expected_makespan=80.,example_order=p['order'],insertion_gap_check=True,capability_and_release_check=True)
