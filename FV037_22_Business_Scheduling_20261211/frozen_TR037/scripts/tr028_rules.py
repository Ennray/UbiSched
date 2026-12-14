"""Three-UAV development benchmark: paper-checked HEFT and matched screening.
No training or final-test use. All original checkpoints are frozen and hashed.
"""
from pathlib import Path
import sys,json,hashlib,time,csv,math,argparse,random
import torch
PACK=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PACK/'reference/scripts'),str(PACK/'reference'),str(PACK/'scripts')]
from tr023_models import construct,state_digest
from tr023_scenarios import CONDITIONS,ideal_communication
from tr024_views import make_env
from tr023_trace_audit import trace_rows,audit_assignments
from ubisched.experiments.evaluation import run_episode,choose_rule_actions
from tr027_rollout_reference import forecast,rank
from tr028_heft import StaticHEFT,verify_paper_example

def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def atomic_json(p,x):
 q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,indent=2,allow_nan=False));q.replace(p)
def csv_save(p,rows):
 keys=list(dict.fromkeys(k for r in rows for k in r));q=p.with_suffix(p.suffix+'.tmp')
 with q.open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
 q.replace(p)
def earliest_finish(env,obs):
 candidates=[]
 for a in env.agents:
  for action,ok in enumerate(obs[a]['action_mask'][:-1]):
   if not ok:continue
   tid,rid=obs[a]['action_labels'][action];t=env.state.get_subtask(tid);r=env.state.get_resource(rid);duration=1. if t.task_type=='sense' else t.compute_cycles/r.cpu_frequency
   candidates.append((duration,-t.priority,t.deadline,tid,a,action))
 joint={a:env.noop_index for a in env.agents};claimed=set()
 for _,_,_,tid,a,act in sorted(candidates):
  if joint[a]==env.noop_index and tid not in claimed:joint[a]=act;claimed.add(tid)
 return joint

def controller(policy,algo=None):
 static=StaticHEFT()
 def choose(env,obs):
  if policy=='heft_adapter':return static(env,obs),None
  if policy in ['earliest_deadline','greedy_score']:return choose_rule_actions(env,obs,policy=policy),None
  if policy=='original':
   _,_,actions,_=algo.select_actions(env,obs,greedy=True);return dict(zip(env.agents,actions.tolist())),None
  proposals=[('earliest_deadline',choose_rule_actions(env,obs,policy='earliest_deadline')),('greedy_score',choose_rule_actions(env,obs,policy='greedy_score'))]
  if policy=='rule_screen3':proposals.append(('earliest_finish',earliest_finish(env,obs)))
  elif policy=='screened':
   _,_,actions,_=algo.select_actions(env,obs,greedy=True);proposals.append(('actor',dict(zip(env.agents,actions.tolist()))))
  elif policy!='rule_screen2':raise ValueError(policy)
  candidates=[];seen=set()
  for label,joint in proposals:
   key=tuple(joint[a] for a in env.agents)
   if key in seen:continue
   seen.add(key);candidates.append(dict(name=label,joint=joint,**forecast(env,joint,int(env.tr028_case),env.tr028_condition)))
  best=max(candidates,key=rank);return best['joint'],dict(selected=best['name'],candidates=candidates)
 return choose,static

def run(args):
 out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
 if any(out.iterdir()):raise ValueError('Use an empty output directory')
 assert args.case_start>=2840000 and args.case_start+args.case_count<=2850000,'Only TR028 development range is permitted'
 torch.set_num_threads(1);random.seed(28028);torch.manual_seed(28028)
 specs=json.loads((PACK/'reference/frozen_inputs.json').read_text())['checkpoints'];roots={'TR019':Path(args.tr019_output).resolve(),'TR020':Path(args.tr020_output).resolve()};inputs={}
 for spec in specs:
  file=roots[spec['source_group']]/spec['relative_path'];assert sha(file)==spec['file_sha256'],str(file);inputs[str(file)]=spec['file_sha256']
 protocol=dict(protocol='TR028-three-UAV-baseline-and-screening-development-v1',case_start=args.case_start,case_count=args.case_count,conditions=list(CONDITIONS),checkpoint_episodes=4000,training_updates=0,final_test_accessed=False,device='cpu',input_hashes=inputs,models=['mappo_mlp','mappo_transformer','message_on','message_off'],screening='same deadline+score+one-Actor candidate bound, same EDF continuation and lexicographic goal',matched_rule_control='deadline+score+earliest-finish, maximum three candidates',heft='mean-compatible upward rank + insertion-based minimum EFT, static complete-DAG schedule',known_information='registered task DAG and fixed resource descriptions, ideal communication; Actor consumes its configured local/peer observation',metrics=['deadline_met_rate','makespan','total_lateness','total_energy','decision_seconds'],heldout='not used')
 atomic_json(out/'protocol.json',protocol);atomic_json(out/'heft_paper_check.json',verify_paper_example())
 rows=[];identities=[];total_assignments=0;index=0
 with (out/'decisions.jsonl').open('w') as decisions,(out/'assignments.jsonl').open('w') as assignments:
  def evaluate(policy,model_name,seed,algo=None):
   nonlocal total_assignments,index
   for case in range(args.case_start,args.case_start+args.case_count):
    for condition in CONDITIONS:
     env=make_env(case,3,condition);env.tr028_case=case;env.tr028_condition=condition;choose,static=controller(policy,algo);times=[]
     cid=f'{model_name}_{policy}_{seed}_{case}_{condition}'
     def measured(e,obs):
      t=time.perf_counter();joint,extra=choose(e,obs);elapsed=time.perf_counter()-t;times.append(elapsed)
      used=[]
      for agent,act in joint.items():
       assert obs[agent]['action_mask'][act]
       if act!=e.noop_index:used.append(obs[agent]['action_labels'][act][0])
      assert len(set(used))==len(used)
      record=dict(case_id=cid,step=e.env._base.steps,time=e.state.now,joint=joint,decision_seconds=elapsed)
      if extra:record.update(extra)
      decisions.write(json.dumps(record)+'\n');return joint
     row=run_episode(env,measured,policy=policy,scenario=condition,scenario_seed=case,train_seed=seed).to_dict();row.update(case_id=cid,model=model_name,case_seed=case,condition=condition,mean_decision_seconds=sum(times)/len(times),max_decision_seconds=max(times))
     traces=trace_rows(env,dict(case_id=cid));audit=audit_assignments(traces,case,3,condition)
     for k in ['deadline_met_rate','makespan','total_energy','total_lateness']:assert math.isclose(row[k],audit[k],abs_tol=1e-9)
     assert row['completion_rate']==1 and row['conflicts']==0
     if policy=='heft_adapter':
      for tr in traces:
       target=static.plan['tasks'][tr['subtask_id']];assert tr['resource_id']==target['resource'] and math.isclose(tr['start_time'],target['start'],abs_tol=1e-8) and math.isclose(tr['end_time'],target['end'],abs_tol=1e-8)
     for tr in traces:assignments.write(json.dumps(tr)+'\n')
     rows.append(row);total_assignments+=len(traces);index+=1
    if (case-args.case_start+1)%10==0:print(model_name,policy,seed,'cases',case-args.case_start+1,flush=True)
   csv_save(out/'records.csv',rows)
  with ideal_communication():
   for policy in ['earliest_deadline','greedy_score','heft_adapter','rule_screen2','rule_screen3']:evaluate(policy,policy,None)
   for spec in specs:
    file=roots[spec['source_group']]/spec['relative_path'];cp=torch.load(file,map_location='cpu',weights_only=True)
    assert cp['training_episodes']==4000 and cp['train_seed']==spec['seed']
    model=construct(spec['policy'],spec['seed'],3);model.actor.load_state_dict(cp['actor'],strict=True);model.critic.load_state_dict(cp['critic'],strict=True);model.actor.eval();model.critic.eval();model.optimizer=None
    for module in (model.actor,model.critic):
     for param in module.parameters():param.requires_grad_(False)
    before={k:state_digest(getattr(model,k).state_dict()) for k in ['actor','critic']}
    assert before['actor']==spec['actor_hash'] and before['critic']==spec['critic_hash']
    evaluate('original',spec['policy'],spec['seed'],model);evaluate('screened',spec['policy'],spec['seed'],model)
    assert before=={k:state_digest(getattr(model,k).state_dict()) for k in ['actor','critic']} and sha(file)==spec['file_sha256'];identities.append(dict(model=spec['policy'],seed=spec['seed'],unchanged=True,hashes=before))
 assert all(sha(k)==v for k,v in inputs.items())
 atomic_json(out/'verification.json',dict(finished=True,evaluations=len(rows),assignment_records=total_assignments,frozen_models=len(identities),model_integrity=identities,training_updates=0,all_inputs_unchanged=True,final_test_accessed=False));print('COMPLETE',len(rows),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--tr019-output',required=True);ap.add_argument('--tr020-output',required=True);ap.add_argument('--output',required=True);ap.add_argument('--case-start',type=int,default=2840000);ap.add_argument('--case-count',type=int,default=30);run(ap.parse_args())
