"""Independently reconstruct assignments, GAE records, statistics and pairing."""
from pathlib import Path
from collections import defaultdict
import json,math,random,statistics
import torch
from tr023_support import read_csv
from tr023_scenarios import fingerprint,CONDITIONS
from tr023_trace_audit import audit_assignments
from tr023_models import state_digest
from tr026_models import ARMS,sha

def verify_output(root,require_finished=True):
 root=Path(root);cfg=json.loads((root/'experiment_config.json').read_text(encoding='utf-8-sig'));signature=cfg.pop('signature');assert fingerprint(cfg)==signature
 settings=cfg['cfg'];end=settings['episodes'];seeds=settings['seeds'];total=updates=assignments=advantages=0
 if require_finished:
  progress=json.loads((root/'progress.json').read_text(encoding='utf-8-sig'));assert progress['finished'] and progress['error'] is None
 assert not cfg['final_test_executed'] and not cfg['deployed'] and cfg['layer_norm_affine'] is False
 assert all(x['matches'] for x in json.loads((root/'source_preflight.json').read_text(encoding='utf-8-sig')))
 def check_eval(records,traces):
  nonlocal assignments
  groups=defaultdict(list)
  for x in traces:
   if isinstance(x['communication_hops'],str):x['communication_hops']=json.loads(x['communication_hops'] or '[]')
   groups[x['case_id']].append(x)
  assert len(records)==len(groups)
  for x in records:
   case=int(x['case_seed']);assert not 2600000<=case<=2600029
   rows=groups[x['case_id']];result=audit_assignments(rows,case,int(x['n_agents']),x['condition']);assignments+=len(rows)
   assert float(x['completion_rate'])==1 and int(x['conflicts'])==0
   for k in ('deadline_met_rate','makespan','total_energy','total_lateness'):assert math.isclose(float(x[k]),result[k],abs_tol=1e-8),(x['case_id'],k)
 all_eval={};all_progress={}
 for n in (5,10):
  for seed in seeds:
   paired={};manifests={}
   for arm in ARMS:
    folder=root/f'uav{n}_{arm}_seed{seed}';progress=json.loads((folder/'progress.json').read_text(encoding='utf-8-sig'));all_progress[n,seed,arm]=progress
    assert progress['finished'] and progress['trained_episodes']==end and progress['signature']==signature
    assert progress['actual_cuda']==(cfg['device']!='cpu')
    train=read_csv(folder/'training_records.csv');update=read_csv(folder/'updates.csv');manifest=read_csv(folder/'scenario_manifest.csv')
    assert len(train)==end and len(update)==end//4
    rng=random.Random(23000+seed)
    expected=[(rng.randint(2301000,2399999),rng.choice(CONDITIONS)) for _ in range(end)]
    assert [(int(x['case_seed']),x['condition']) for x in manifest]==expected
    assert [(int(x['case_seed']),x['condition']) for x in train]==expected
    for i,x in enumerate(update):
     assert int(x['trained_episodes'])==(i+1)*4 and int(x['active_parameter_Adam_steps'])==(i+1)*2
     assert x['raw_GAE_checked']=='True' and int(x['samples'])==sum(int(t['steps']) for t in train[i*4:i*4+4])
    cp=torch.load(folder/'latest_resume.pt',map_location='cpu',weights_only=True)
    assert cp['arm']==arm and cp['trained_episodes']==end and cp['signature']==signature
    assert cp['parameter_hashes']=={k:state_digest(cp[k]) for k in ('actor','critic')}
    names=[(part,name) for part in ('actor','critic') for name in cp[part]]
    opt=cp['optimizer'];order=opt['param_groups'][0]['params'];assert len(order)==len(names)
    for idx in order:assert float(opt['state'][idx]['step'])==end//2
    initial=torch.load(folder/'episode_000000.pt',map_location='cpu',weights_only=True);paired[arm]=initial
    for part in ('actor','critic'):
     assert state_digest(initial[part])==cp['initial']['initial_parameter_hashes'][part]
     assert state_digest(initial[part])!=state_digest(cp[part])
    gaes=read_csv(folder/'advantage_audit.csv');groups=defaultdict(list)
    for x in gaes:groups[int(x['trained_episodes']),int(x['episode_index'])].append(x)
    for rows in groups.values():
     rows.sort(key=lambda x:int(x['step_index']));gae=0.;next_value=0.
     for x in reversed(rows):
      value=float(x['old_value']);delta=float(x['reward'])+.99*next_value-value;gae=delta+.99*.95*gae
      assert math.isclose(gae,float(x['raw_advantage']),abs_tol=3e-5)
      assert x['raw_advantage']==x['applied_advantage']
      assert math.isclose(float(x['critic_return']),float(x['raw_advantage'])+value,abs_tol=3e-5);next_value=value;advantages+=1
    values=read_csv(folder/'value_diagnostics.csv');steps=read_csv(folder/'diagnostic_steps.csv')
    assert [int(x['trained_episodes']) for x in values]==settings['checkpoints']
    for record in values:
     tick=int(record['trained_episodes']);sub=[x for x in steps if int(x['trained_episodes'])==tick];targets=[];predicted=[]
     for ei in range(4):
      seq=sorted([x for x in sub if int(x['episode_index'])==ei],key=lambda x:int(x['step_index']))
      assert seq;g=0.;nv=float(seq[-1]['bootstrap_value']);out=[]
      for x in reversed(seq):
       v=float(x['old_value']);g=float(x['reward'])+.99*nv-v+.99*.95*g;out.append((g+v,v));nv=v
      for t,v in reversed(out):targets.append(t);predicted.append(v)
     t=torch.tensor(targets);v=torch.tensor(predicted);ev=1-float((t-v).var(unbiased=False))/float(t.var(unbiased=False))
     assert math.isclose(ev,float(record['GAE_explained_variance']),abs_tol=2e-5)
    records=read_csv(folder/'evaluation_records.csv');traces=read_csv(folder/'evaluation_assignments.csv')
    expected_eval={(count,split,c,case) for counts,split,cases in [(settings['checkpoints'],'development',settings['dev_cases']),([end],'expanded_development',settings['expanded_cases'])] for count in counts for c in CONDITIONS for case in cases}
    assert {(int(x['trained_episodes']),x['split'],x['condition'],int(x['case_seed'])) for x in records}==expected_eval
    assert len(records)==len(expected_eval);check_eval(records,traces);all_eval[n,seed,arm]=records
    total+=len(train);updates+=len(update);manifests[arm]=manifest
   assert manifests[ARMS[0]]==manifests[ARMS[1]]
   for part in ('actor','critic'):
    assert set(paired[ARMS[0]][part])==set(paired[ARMS[1]][part])
    assert all(torch.equal(v,paired[ARMS[1]][part][k]) for k,v in paired[ARMS[0]][part].items())
   assert paired[ARMS[0]]['initial']['actor_parameters']==paired[ARMS[1]]['initial']['actor_parameters']
   assert paired[ARMS[0]]['initial']['critic_parameters']==paired[ARMS[1]]['initial']['critic_parameters']
 check_eval(read_csv(root/'rule_reference_records.csv'),read_csv(root/'rule_assignment_records.csv'))
 for x in read_csv(root/'fixed_budget_summary.csv'):
  selected=[r for seed in seeds for r in all_eval[int(x['n_agents']),seed,x['arm']] if r['split']==x['split'] and int(r['trained_episodes'])==end]
  for k in ('completion_rate','deadline_met_rate','reward','makespan','total_energy','conflicts','total_lateness'):
   assert math.isclose(float(x[k+'_mean']),statistics.mean(float(r[k]) for r in selected),abs_tol=1e-10)
 identity=json.loads((root/'source_identity.json').read_text(encoding='utf-8-sig'))
 for name,h in identity['files'].items():assert sha(Path(identity['path'])/name)==h
 return dict(passed=True,training_runs=2*2*len(seeds),training_episodes=total,optimizer_batches=updates,
  reconstructed_evaluation_assignments=assignments,raw_GAE_records_recomputed=advantages,
  paired_initial_tensors_equal=True,paired_training_schedules_equal=True,extra_parameters=0,
  diagnostic_EV_recomputed=True,final_test_executed=False,deployed=False)
