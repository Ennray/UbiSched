"""Paired training from saved TR023 initial tensors. No held-out test or deployment."""
from pathlib import Path
import sys,argparse,json,random,time,platform,traceback,concurrent.futures,multiprocessing,statistics
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT),str(HERE)]
import torch
from tr026_models import ARMS,create,seed_training,sha,activations
from tr023_scenarios import CONDITIONS,ideal_communication,fingerprint
from tr023_support import atomic_json,atomic_csv,RecordingEnv,audit_env,evaluate_case,isolated_evaluation,read_csv,aggregate
from tr023_trace_audit import trace_rows
from tr024_views import make_env,sample_episode
from tr024_runtime import update_checked
from ubisched_device_bridge import unwrap,digest,move_tree
from tr025_probe import value_statistics
from tr025_audit import locate
from run_TR023_expanded_training import preflight

PROTOCOL='TR026-paired-critic-normalization-v1'

def settings(mode):
 if mode=='smoke':return dict(episodes=8,seeds=[11],checkpoints=[0,4,8],dev_cases=[2430000],expanded_cases=[2440000])
 if mode=='pilot':return dict(episodes=256,seeds=[11,29,47],checkpoints=[0,64,128,192,256],dev_cases=list(range(2430000,2430002)),expanded_cases=list(range(2440000,2440005)))
 return dict(episodes=2000,seeds=[11,29,47],checkpoints=[0,400,800,1200,1600,2000],dev_cases=list(range(2430000,2430005)),expanded_cases=list(range(2440000,2440010)))

def own_sources():
 names=['tr026_models.py','run_TR026_critic_normalization.py','tr026_verify.py','tr026_checks.py']
 return {name:sha(HERE/name) for name in names}

def save_checkpoint(path,algo,ctx,data,count,schedule):
 payload=dict(**ctx,trained_episodes=count,actor=move_tree(unwrap(algo.actor).state_dict(),'cpu'),
  critic=move_tree(unwrap(algo.critic).state_dict(),'cpu'),optimizer=move_tree(algo.optimizer.state_dict(),'cpu'),
  python_rng=random.getstate(),torch_rng=torch.random.get_rng_state(),
  cuda_rng=torch.cuda.get_rng_state_all() if ctx['device']!='cpu' else [],tables=data,scenario_manifest=schedule,
  parameter_hashes=digest(algo),final_test_executed=False,deployed=False)
 tmp=path.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(path)

def run_arm(job,arm):
 cfg=job['cfg'];n=job['n_agents'];seed=job['seed'];out=Path(job['out']);device=job['device']
 folder=out/f'uav{n}_{arm}_seed{seed}';folder.mkdir(exist_ok=True)
 algo,identity=create(job['source'],n,seed,arm,device)
 ctx=dict(protocol=PROTOCOL,signature=job['signature'],n_agents=n,train_seed=seed,arm=arm,device=device,
  policy='message_on',critic_layer_normalization=arm=='normalized_critic',initial=identity)
 schedule_rng=random.Random(23000+seed)
 schedule=[dict(episode=i+1,case_seed=schedule_rng.randint(2301000,2399999),condition=schedule_rng.choice(CONDITIONS)) for i in range(cfg['episodes'])]
 atomic_csv(folder/'scenario_manifest.csv',schedule)
 names=('training_records','updates','evaluation_records','value_diagnostics','diagnostic_steps','advantage_audit','evaluation_assignments')
 data={name:[] for name in names};count=0;checkpoint=folder/'latest_resume.pt'
 if checkpoint.exists():
  cp=torch.load(checkpoint,map_location='cpu',weights_only=True)
  assert cp['signature']==job['signature'] and cp['arm']==arm and cp['initial']==identity and cp['scenario_manifest']==schedule
  algo.actor.load_state_dict(cp['actor'],strict=True) if device=='cpu' else unwrap(algo.actor).load_state_dict(cp['actor'],strict=True)
  unwrap(algo.critic).load_state_dict(cp['critic'],strict=True);algo.optimizer.load_state_dict(cp['optimizer'])
  random.setstate(cp['python_rng']);torch.random.set_rng_state(cp['torch_rng'])
  if device!='cpu':torch.cuda.set_rng_state_all(cp['cuda_rng'])
  data=cp['tables'];count=cp['trained_episodes']
 else:
  assert not any((folder/(name+'.csv')).exists() for name in names),'Unrecoverable partial run; use a new output directory'
  seed_training(seed)
 started=time.perf_counter()
 def persist(finished=False):
  for name,rows in data.items():atomic_csv(folder/(name+'.csv'),rows)
  save_checkpoint(checkpoint,algo,ctx,data,count,schedule)
  atomic_json(folder/'progress.json',dict(**ctx,trained_episodes=count,total_episodes=cfg['episodes'],finished=finished,
   parameter_hashes=digest(algo),actual_cuda=all(p.is_cuda for m in (algo.actor,algo.critic) for p in m.parameters()),
   optimizer_batches=count//4,Adam_steps=count//2,elapsed_this_attempt_seconds=time.perf_counter()-started,
   final_test_executed=False,deployed=False))
 def evaluate(cases,split):
  class Writer:
   def write(self,line):data['evaluation_assignments'].append(json.loads(line))
  for case in cases:
   for c in CONDITIONS:
    row=evaluate_case('message_on',case,n,c,algo=algo,seed=seed,count=count,split=split,audit_file=Writer())
    row.update(arm=arm);data['evaluation_records'].append(row)
 def diagnose():
  with isolated_evaluation(algo):
   seed_training(600000+seed);episodes=[]
   for i,c in enumerate(CONDITIONS):
    env=RecordingEnv(make_env(2435000+i,n,c));episodes.append(sample_episode(algo,env))
    assert episodes[-1].status=='completed' and episodes[-1].conflicts==0
   for ei,episode in enumerate(episodes):
    for si,step in enumerate(episode.transitions):
     data['diagnostic_steps'].append(dict(trained_episodes=count,episode_index=ei,step_index=si,
      reward=step.reward,old_value=step.old_value,bootstrap_value=episode.bootstrap_value))
   stats=dict(trained_episodes=count,**value_statistics(episodes),**activations(algo,episodes))
   data['value_diagnostics'].append(stats)
 def endpoint():
  evaluate(cfg['dev_cases'],'development');diagnose()
  save_checkpoint(folder/f'episode_{count:06d}.pt',algo,ctx,data,count,schedule)
  persist()
  selected=[x for x in data['evaluation_records'] if x['split']=='development' and x['trained_episodes']==count]
  print(f'[TR026 {n}U {arm} R{seed}] {count}/{cfg["episodes"]} ontime={aggregate(selected)["deadline_met_rate_mean"]:.4f} EV={data["value_diagnostics"][-1]["GAE_explained_variance"]}',flush=True)
 if count==0 and not data['evaluation_records']:endpoint()
 if count==cfg['episodes']:
  prog=folder/'progress.json'
  if prog.exists() and json.loads(prog.read_text(encoding='utf-8-sig'))['finished']:return json.loads(prog.read_text(encoding='utf-8-sig'))
 for offset in range(count,cfg['episodes'],4):
  batch=[]
  for entry in schedule[offset:offset+4]:
   env=RecordingEnv(make_env(entry['case_seed'],n,entry['condition']));episode=sample_episode(algo,env)
   assert episode.status=='completed' and episode.completion_rate==1 and episode.conflicts==0
   checked=audit_env(env,entry['case_seed'],n,entry['condition'])
   assert abs(episode.team_reward-sum(env.reward_parts.values()))<1e-8
   batch.append(episode);data['training_records'].append(dict(**entry,reward=episode.team_reward,steps=len(episode.transitions),**checked))
  count=offset+4;metrics,records=update_checked(algo,batch)
  assert metrics['active_parameter_Adam_steps']==count//2
  data['updates'].append(dict(trained_episodes=count,**metrics))
  if offset==0 or count in cfg['checkpoints']:
   for x in records:data['advantage_audit'].append(dict(trained_episodes=count,**x))
  if count in cfg['checkpoints']:endpoint()
  elif count%64==0:persist()
 if not any(x['split']=='expanded_development' for x in data['evaluation_records']):evaluate(cfg['expanded_cases'],'expanded_development')
 persist(True);return json.loads((folder/'progress.json').read_text(encoding='utf-8-sig'))

def worker(job):
 torch.set_num_threads(1)
 with ideal_communication():return [run_arm(job,a) for a in ARMS]

def summarize(out,cfg):
 rows=[];paired=[]
 for n in (5,10):
  for split in ('development','expanded_development'):
   for arm in ARMS:
    selected=[]
    for seed in cfg['seeds']:
     selected.extend(x for x in read_csv(out/f'uav{n}_{arm}_seed{seed}'/'evaluation_records.csv') if x['split']==split and int(x['trained_episodes'])==cfg['episodes'])
    rows.append(dict(n_agents=n,arm=arm,split=split,**aggregate(selected)))
   for seed in cfg['seeds']:
    values={a:aggregate([x for x in read_csv(out/f'uav{n}_{a}_seed{seed}'/'evaluation_records.csv') if x['split']==split and int(x['trained_episodes'])==cfg['episodes']]) for a in ARMS}
    paired.append(dict(n_agents=n,split=split,train_seed=seed,deadline_gain=values[ARMS[1]]['deadline_met_rate_mean']-values[ARMS[0]]['deadline_met_rate_mean'],reward_gain=values[ARMS[1]]['reward_mean']-values[ARMS[0]]['reward_mean']))
 atomic_csv(out/'fixed_budget_summary.csv',rows);atomic_csv(out/'paired_differences.csv',paired)

def main(argv=None):
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output-dir',required=True);ap.add_argument('--source-output')
 ap.add_argument('--mode',choices=['smoke','pilot','full'],default='pilot');ap.add_argument('--device',choices=['cpu','cuda'],default='cuda');ap.add_argument('--workers',type=int,default=1);ap.add_argument('--resume',action='store_true')
 args=ap.parse_args(argv);out=Path(args.output_dir).resolve();out.mkdir(parents=True,exist_ok=True)
 if args.workers<1 or (args.device=='cuda' and args.workers!=1):raise ValueError('CUDA uses one process; CPU workers must be positive')
 if any(out.iterdir()) and not args.resume:raise ValueError('Existing output requires --resume')
 if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; select verified .venv-gpu. No automatic CPU fallback.')
 cfg=settings(args.mode);device='cuda:0' if args.device=='cuda' else 'cpu';started=time.perf_counter();state=dict(finished=False,error=None,completed_pairs=[],final_test_executed=False,deployed=False)
 if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(errors='replace')
 torch.set_num_threads(1)
 def progress():state['elapsed_this_attempt_seconds']=time.perf_counter()-started;atomic_json(out/'progress.json',state)
 try:
  source=locate(ROOT,args.source_output);old_sources=preflight(out);own=own_sources()
  import hashlib
  for manifest in ('tr024_package_sha256.json','tr025_package_sha256.json'):
   for name,expected in json.loads((HERE/manifest).read_text(encoding='utf-8-sig')).items():
    file=HERE/name
    actual=hashlib.sha256(file.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    assert actual==expected,(manifest,name)
    old_sources['scripts/'+name]=actual
  ledger=json.loads((source/'saved_file_sha256.json').read_text(encoding='utf-8-sig'));identities={}
  for n in (5,10):
   for seed in cfg['seeds']:
    name=f'uav{n}_message_on_seed{seed}/episode_000000.pt';h=sha(source/name);assert ledger[name]==h;identities[name]=h
  protocol=dict(protocol=PROTOCOL,cfg=cfg,mode=args.mode,device=device,source_signature=json.loads((source/'experiment_config.json').read_text(encoding='utf-8-sig'))['signature'],source_files=identities,
   sources=old_sources,new_sources=own,arms=ARMS,policy='message_on',sizes=[5,10],training_case_range=[2301000,2399999],diagnostic_cases=list(range(2435000,2435004)),
   reserved_final_cases_not_accessed=[2600000,2600029],layer_norm_eps=1e-5,layer_norm_affine=False,batch_episodes=4,PPO_epochs=2,raw_GAE=True,lr=.0003,joint_clip=.5,
   python=sys.version,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(0) if device!='cpu' else None,final_test_executed=False,deployed=False)
  protocol['signature']=fingerprint(protocol)
  target=out/'experiment_config.json'
  if target.exists():assert json.loads(target.read_text(encoding='utf-8-sig'))==json.loads(json.dumps(protocol)),'Resume protocol mismatch'
  else:atomic_json(target,protocol)
  atomic_json(out/'source_identity.json',dict(path=str(source),files=identities));progress()
  if not (out/'instrumentation_checks.json').exists():
   from tr026_checks import checks
   atomic_json(out/'instrumentation_checks.json',checks(source,device))
  jobs=[dict(out=str(out),source=str(source),cfg=cfg,n_agents=n,seed=s,device=device,signature=protocol['signature']) for n in (5,10) for s in cfg['seeds']]
  if args.workers==1:
   for job in jobs:state['completed_pairs'].append(worker(job));progress()
  else:
   with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
    for result in pool.map(worker,jobs):state['completed_pairs'].append(result);progress()
  summarize(out,cfg)
  rule_rows=[];rule_assignments=[]
  class RuleWriter:
   def write(self,line):rule_assignments.append(json.loads(line))
  with ideal_communication():
   for n in (5,10):
    for case in cfg['expanded_cases']:
     for c in CONDITIONS:
      for policy in ('random_feasible','greedy_score','earliest_deadline'):rule_rows.append(evaluate_case(policy,case,n,c,split='expanded_development',audit_file=RuleWriter()))
  atomic_csv(out/'rule_reference_records.csv',rule_rows)
  atomic_csv(out/'rule_assignment_records.csv',rule_assignments)
  for name,h in identities.items():assert sha(source/name)==h
  assert all(old_sources[k]==v for k,v in preflight(out).items()) and own_sources()==own
  for manifest in ('tr024_package_sha256.json','tr025_package_sha256.json'):
   for name,expected in json.loads((HERE/manifest).read_text(encoding='utf-8-sig')).items():
    assert hashlib.sha256((HERE/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==expected
  from tr026_verify import verify_output
  atomic_json(out/'independent_verification.json',verify_output(out,require_finished=False));state['finished']=True;progress()
  atomic_json(out/'saved_file_sha256.json',{p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file() and p.name!='saved_file_sha256.json'})
  print('TR026 complete. Paired development training only; final test not accessed; no deployment.',flush=True);return 0
 except Exception as exc:
  state['error']=repr(exc);progress();(out/'python_error.log').write_text(traceback.format_exc(),encoding='utf-8');print(str(exc),flush=True);return 1

if __name__=='__main__':raise SystemExit(main())
