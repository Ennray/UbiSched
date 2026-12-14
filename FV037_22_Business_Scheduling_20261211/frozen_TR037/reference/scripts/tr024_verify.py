"""Audit persisted TR024 results without running evaluation or training."""
from pathlib import Path
from collections import defaultdict
import json,hashlib,math,statistics
import torch
from tr023_scenarios import fingerprint
from tr023_trace_audit import audit_assignments
from tr023_models import construct,state_digest
from tr023_support import read_csv

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def verify_output(root,require_finished=True):
    root=Path(root);config=read(root/'experiment_config.json');signature=config.pop('signature');assert fingerprint(config)==signature
    state=read(root/'progress.json')
    if require_finished:assert state['finished'] and state['error'] is None
    assert not state['long_training_executed'] and not state['final_test_executed'] and not state['online_weights_modified']
    expected={(n,p) for n in config['profiles'] for p in config['policies']}
    assert state['completed_combinations']==len(expected)
    report=read(root/'environment_equivalence.json');assert report['passed'] and len(report['trajectories'])==12
    assert all(r['passed'] for r in report['trajectories'])
    checks=read(root/'CPU_update_equivalence.json');assert {(r['n_agents'],r['policy']) for r in checks}==expected
    assert all(r['passed'] and r['updated_weights_equal'] and r['Adam_state_equal'] for r in checks)
    variants=['reference_cpu','views_cpu']+(['views_cuda'] if config['device']!='cpu' else [])
    timing=read(root/'timing_records.json');assert len(timing)==len(expected)*config['repetitions']*len(variants)
    assert {(r['n_agents'],r['policy'],r['variant'],r['repetition']) for r in timing}=={
        (n,p,v,i) for n,p in expected for v in variants for i in range(config['repetitions'])}
    for n,p in expected:
        for repeat in range(config['repetitions']):
            group=[r for r in timing if (r['n_agents'],r['policy'],r['repetition'])==(n,p,repeat)]
            assert len({r['common_batch_sha256'] for r in group})==1
            assert len({json.dumps(r['initial_hashes'],sort_keys=True) for r in group})==1
            for r in group:
                assert r['raw_GAE_checked'] and r['active_parameter_Adam_steps']==2
                assert r['actual_parameters_on_cuda']==(r['device']!='cpu')
                assert r['max_initial_logit_error']<=1e-3 and r['max_initial_value_error']<=1e-3
                assert math.isclose(r['combined_seconds'],r['rollout_seconds']+r['update_seconds'],rel_tol=0,abs_tol=1e-10)
                assert r['rollout_seconds']>0 and r['update_seconds']>0
                assert r['inactive_actor_parameter_values']==(3136 if p=='message_off' else 0)
                assert all(r['initial_hashes'][part]!=r['final_hashes'][part] for part in ('actor','critic'))
    summaries=read_csv(root/'timing_summary.csv');assert len(summaries)==len(expected)*len(variants)
    for row in summaries:
        part=[r for r in timing if (r['n_agents'],r['policy'],r['variant'])==(int(row['n_agents']),row['policy'],row['variant'])]
        for field,key in [('rollout_median_seconds','rollout_seconds'),('update_median_seconds','update_seconds'),('combined_median_seconds','combined_seconds')]:
            assert math.isclose(float(row[field]),statistics.median(r[key] for r in part),rel_tol=0,abs_tol=1e-12)
    training=read(root/'training_summary.json');assert {(r['n_agents'],r['policy']) for r in training}==expected
    for record in training:
        n,p=record['n_agents'],record['policy'];folder=root/'training_smoke'/f'uav{n}_{p}'
        assert record['completed'] and record['trained_episodes']==8 and record['active_parameter_Adam_steps']==4
        assert record['actual_parameters_on_cuda']==(config['device']!='cpu')
        first=torch.load(folder/'initial.pt',map_location='cpu',weights_only=True)
        last=torch.load(folder/'final.pt',map_location='cpu',weights_only=True)
        assert first['trained_episodes']==0 and last['trained_episodes']==8 and not last['deployed'] and not last['final_test_executed']
        for which in ('actor','critic'):
            assert state_digest(first[which])==record['initial_hashes'][which]
            assert state_digest(last[which])==record['final_hashes'][which] and record['initial_hashes'][which]!=record['final_hashes'][which]
        model=construct(p,11,n);params=[('actor',name) for name,_ in model.actor.named_parameters()]+[('critic',name) for name,_ in model.critic.named_parameters()]
        ids=last['optimizer']['param_groups'][0]['params'];assert len(ids)==len(params)
        for identifier,(part,name) in zip(ids,params):
            opt=last['optimizer']['state'].get(identifier,{})
            if part=='actor' and p=='message_off' and name.startswith('message_mlp.'):assert not opt
            else:assert float(opt['step'])==4
        audit=read(folder/'advantage_audit.json')
        assert all(r['raw_advantage']==r['applied_advantage'] and math.isclose(r['critic_return'],r['old_value']+r['raw_advantage'],rel_tol=0,abs_tol=3e-5) for r in audit)
    assignments=0;groups=defaultdict(list)
    for name in ('assignment_audit.jsonl','training_smoke/assignment_audit.jsonl'):
        with (root/name).open(encoding='utf-8') as f:
            for line in f:
                r=json.loads(line);key=tuple(r.get(k) for k in ('stage','n_agents','policy','variant','repetition','batch','case_seed','condition'));groups[key].append(r)
    for key,part in groups.items():
        seed=int(part[0]['case_seed']);assert 2401000<=seed<=2403007
        result=audit_assignments(part,seed,int(part[0]['n_agents']),part[0]['condition']);assignments+=result['assignment_records']
    expected_groups=len(expected)*(4+4*config['repetitions']*len(variants)+8)
    assert len(groups)==expected_groups
    if (root/'saved_file_sha256.json').exists():
        for name,expected_hash in read(root/'saved_file_sha256.json').items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected_hash
    return dict(passed=True,environment_trajectories=12,CPU_equivalence_combinations=len(checks),timing_rows=len(timing),
        short_training_runs=len(training),short_training_episodes=8*len(training),assignment_groups=len(groups),assignments_reconstructed=assignments,
        checkpoint_Adam_checked=True,raw_GAE_checked=True,convergence_claim=False,final_test_executed=False)
