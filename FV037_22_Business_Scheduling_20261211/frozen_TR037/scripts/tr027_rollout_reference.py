"""Frozen three-UAV candidate screening. No training, deployment, or final-test use."""
from pathlib import Path
import sys,json,csv,time,copy,hashlib,math,argparse,statistics
import torch
PACK=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PACK/'reference/scripts'),str(PACK/'reference')]
from tr023_models import construct,state_digest
from tr023_scenarios import CONDITIONS,ideal_communication
from tr024_views import make_env
from tr023_trace_audit import audit_assignments,trace_rows
from ubisched.experiments.evaluation import choose_rule_actions,run_episode

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def identity(model):return {k:state_digest(getattr(model,k).state_dict()) for k in ['actor','critic']}
def terminal_metrics(env,case,cond):
 m=audit_assignments(trace_rows(env,{}),case,3,cond)
 m['completion_rate']=sum(t.state=='finished' for t in env.state.task_graph.subtasks)/len(env.state.task_graph.subtasks)
 return m

def rank(m):
 return (m['completion_rate'],round(m['deadline_met_rate'],10),-round(m['total_lateness'],10),-round(m['makespan'],10),-round(m['total_energy'],10))

def forecast(env,first,case,cond,verify_clone=False):
 cloned=type(env)(copy.deepcopy(env.env))
 if verify_clone:assert cloned.observe()==env.observe()
 obs,_,term,trunc,info=cloned.step(first)
 while not (term or trunc):
  joint=choose_rule_actions(cloned,obs,policy='earliest_deadline');obs,_,term,trunc,info=cloned.step(joint)
 assert info['status']=='completed' and info['conflicts_total']==0
 return terminal_metrics(cloned,case,cond)

def chooser(algo,case,cond,seed,records):
 def choose(env,obs):
  start=time.perf_counter();proposals=[('earliest_deadline',choose_rule_actions(env,obs,policy='earliest_deadline')),('greedy_score',choose_rule_actions(env,obs,policy='greedy_score'))]
  if algo is not None:
   _,_,a,_=algo.select_actions(env,obs,greedy=True);proposals.append(('actor',dict(zip(env.agents,a.tolist()))))
  seen=set();candidates=[]
  for name,joint in proposals:
   key=tuple(joint[a] for a in env.agents)
   if key in seen:continue
   seen.add(key);used=[]
   for agent,act in joint.items():
    assert obs[agent]['action_mask'][act]
    if act!=env.noop_index:used.append(obs[agent]['action_labels'][act][0])
   assert len(set(used))==len(used)
   candidates.append((name,joint,forecast(env,joint,case,cond,verify_clone=not records)))
  best=max(candidates,key=lambda v:rank(v[2]))
  records.append(dict(case=case,condition=cond,train_seed=seed,step=env.env._base.steps,time=env.state.now,selected=best[0],candidate_count=len(candidates),decision_seconds=time.perf_counter()-start,candidates=[dict(name=n,joint=j,**m) for n,j,m in candidates],chosen_joint=best[1]))
  return best[1]
 return choose

def save_csv(path,records):
 if not records:return
 names=list(dict.fromkeys(k for x in records for k in x))
 with path.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=names);w.writeheader();w.writerows(records)

def validate_sources():
 manifest=PACK/'reference_manifest.json'
 if manifest.exists():
  m=json.loads(manifest.read_text());assert all(sha(PACK/k)==v for k,v in m.items()),'Reference source changed'
 return sha(manifest) if manifest.exists() else None

def run(args):
 out=Path(args.output).resolve()
 if out.exists() and any(out.iterdir()):raise ValueError('Choose a new empty output directory; existing data will not be replaced')
 out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
 assert args.case_start>=2740000 and args.case_start+args.case_count<=2750000,'Only TR027 development diagnostic ranges are allowed'
 source=Path(args.checkpoint_root).resolve();source_files=[source/f'message_on_seed_{s}/episode_004000.pt' for s in (11,29,47)]
 assert all(f.exists() for f in source_files)
 protocol=dict(protocol='TR027-three-UAV-candidate-rollout-confirmation-v1',case_start=args.case_start,case_count=args.case_count,conditions=list(CONDITIONS),seeds=[11,29,47],n_agents=3,torch=torch.__version__,device='cpu',training_updates=0,final_test_accessed=False,source_manifest_sha256=validate_sources(),sources={str(f):sha(f) for f in source_files},objective_order=['completion','on_time','negative_total_lateness','negative_makespan','negative_energy'],candidates='deadline rule, score rule, plus frozen Actor in Actor arm',continuation='earliest deadline until workload completion',scope='New development confirmation only; predeclared complete DAG and deterministic duration estimates; extra decision compute is measured separately.')
 (out/'protocol.json').write_text(json.dumps(protocol,indent=2));rows=[];decisions=[];identities=[];start=time.perf_counter()
 def one(policy,case,cond,model=None,seed=None):
  env=make_env(case,3,cond);logs=[]
  if policy in ('actor_rollout','rule_rollout'):fn=chooser(model if policy=='actor_rollout' else None,case,cond,seed,logs)
  elif policy=='original_actor':
   def fn(e,o):
    _,_,a,_=model.select_actions(e,o,greedy=True);return dict(zip(e.agents,a.tolist()))
  else:
   def fn(e,o):return choose_rule_actions(e,o,policy=policy)
  t=time.perf_counter();row=run_episode(env,fn,policy=policy,scenario=cond,scenario_seed=case,train_seed=seed).to_dict();row.update(case_seed=case,condition=cond,case_wall_seconds=time.perf_counter()-t)
  verified=terminal_metrics(env,case,cond)
  for k in ['deadline_met_rate','makespan','total_energy','total_lateness']:assert math.isclose(row[k],verified[k],abs_tol=1e-9)
  assert row['completion_rate']==1 and row['conflicts']==0
  rows.append(row);decisions.extend(logs)
 with ideal_communication():
  for case in range(args.case_start,args.case_start+args.case_count):
   for cond in CONDITIONS:
    for policy in ['earliest_deadline','greedy_score','rule_rollout']:one(policy,case,cond)
   print('rules',case,'seconds',round(time.perf_counter()-start,1),flush=True)
  for seed,file in zip((11,29,47),source_files):
   cp=torch.load(file,map_location='cpu',weights_only=True);assert cp['model']=='message_on' and cp['training_episodes']==4000
   model=construct('message_on',seed,3);model.actor.load_state_dict(cp['actor'],strict=True);model.critic.load_state_dict(cp['critic'],strict=True);model.actor.eval();model.critic.eval();before=identity(model)
   for case in range(args.case_start,args.case_start+args.case_count):
    for cond in CONDITIONS:
     one('original_actor',case,cond,model,seed);one('actor_rollout',case,cond,model,seed)
    print('model',seed,case,'seconds',round(time.perf_counter()-start,1),flush=True)
   assert before==identity(model) and sha(file)==protocol['sources'][str(file)]
   identities.append(dict(seed=seed,unchanged=True,parameter_hashes=before))
 save_csv(out/'records.csv',rows)
 with (out/'decisions.jsonl').open('w') as f:
  for row in decisions:f.write(json.dumps(row)+'\n')
 verification=dict(finished=True,training_updates=0,records=len(rows),unique_case_condition_pairs=args.case_count*4,decision_records=len(decisions),all_assignments_audited=True,source_models_unchanged=identities,elapsed_seconds=time.perf_counter()-start,source_files_verified=all(sha(Path(f))==h for f,h in protocol['sources'].items()),final_test_accessed=False)
 (out/'verification.json').write_text(json.dumps(verification,indent=2));print('COMPLETE',len(rows),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--checkpoint-root',required=True);ap.add_argument('--output',required=True);ap.add_argument('--case-start',type=int,default=2741000);ap.add_argument('--case-count',type=int,default=30);run(ap.parse_args())
