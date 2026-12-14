"""Reconstruct saved evaluation assignments and check training evidence."""
from pathlib import Path
from collections import defaultdict
import hashlib,json,math
import torch
from tr023_scenarios import fingerprint,CONDITIONS
from tr023_trace_audit import audit_assignments
from tr023_support import read_csv
from tr023_models import MODELS,state_digest
from ubisched.experiments.evaluation import POLICIES

def verify_output(root,check_ledger=True):
    root=Path(root)
    if check_ledger:
        ledger=json.loads((root/'saved_file_sha256.json').read_text())
        for name,expected in ledger.items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected,name
    cfg=json.loads((root/'experiment_config.json').read_text());sig=cfg.pop('signature');assert fingerprint(cfg)==sig
    config=cfg['cfg'];end=config['episodes'];seeds=config['seeds'];expected_runs={(n,p,s) for n in (5,10) for p in MODELS for s in seeds}
    progress=json.loads((root/'progress.json').read_text());assert progress['finished'] and progress['error'] is None and not progress['final_test_executed']
    assert {(r['n_agents'],r['policy'],r['train_seed']) for r in progress['completed_runs']}==expected_runs
    assert all(r['matches'] for r in json.loads((root/'source_preflight.json').read_text()))
    eq=json.loads((root/'equivalence_checks.json').read_text());assert eq['passed'] and len(eq['trajectory_checks'])==12 and all(r['passed'] for r in eq['trajectory_checks'])
    all_rows=[];training_count=update_count=assignment_count=0;schedules={};initials={}
    def verify_records(records,trace_path,expected):
        nonlocal assignment_count
        assert len(records)==len(expected) and len({r['case_id'] for r in records})==len(records)
        tuples={(int(r['n_agents']),r['policy'],str(r['train_seed']),int(r['trained_episodes']),r['split'],r['condition'],int(r['case_seed'])) for r in records}
        assert tuples==expected
        groups=defaultdict(list)
        with trace_path.open(encoding='utf-8') as f:
            for line in f:
                a=json.loads(line);groups[a['case_id']].append(a)
        assert set(groups)=={r['case_id'] for r in records}
        for r in records:
            part=groups[r['case_id']]
            for a in part:
                for k in ('policy','n_agents','trained_episodes','split','condition','case_seed'):assert str(a[k])==str(r[k]),(r['case_id'],k)
                assert ('' if a['train_seed'] is None else str(a['train_seed']))==r['train_seed']
            values=audit_assignments(part,int(r['case_seed']),int(r['n_agents']),r['condition']);assignment_count+=values['assignment_records']
            assert r['status']=='completed' and float(r['completion_rate'])==1 and int(r['conflicts'])==0
            for k in ('deadline_met_rate','makespan','total_energy','total_lateness'):assert math.isclose(float(r[k]),values[k],rel_tol=0,abs_tol=1e-8),(r['case_id'],k)
        all_rows.extend(records)
    for n,p,s in sorted(expected_runs):
        folder=root/f'uav{n}_{p}_seed{s}'
        state=json.loads((folder/'progress.json').read_text());assert state['finished'] and state['signature']==sig and state['trained_episodes']==end
        initials[(n,p,s)]=state['initial']
        episodes=read_csv(folder/'training_episodes.csv');updates=read_csv(folder/'updates.csv');manifest=read_csv(folder/'scenario_manifest.csv')
        assert len(episodes)==len(manifest)==end and len(updates)==end//4
        assert [int(r['episode']) for r in episodes]==list(range(1,end+1))
        assert [int(r['trained_episodes']) for r in updates]==list(range(4,end+1,4))
        for r,m in zip(episodes,manifest):
            assert r['episode']==m['episode'] and r['case_seed']==m['case_seed'] and r['condition']==m['condition']
            assert 2301000<=int(r['case_seed'])<=2399999 and r['assignment_constraints_passed']=='True'
            assert float(r['completion_rate'])==1 and int(r['conflicts'])==0 and int(r['steps'])>0
        for i,r in enumerate(updates):
            assert int(r['samples'])==sum(int(e['steps']) for e in episodes[4*i:4*i+4])
            assert int(r['optimizer_steps_this_batch'])==2 and int(r['extra_critic_steps'])==0 and r['all_applied_advantages_equal_raw']=='True'
            assert int(r['inactive_actor_parameter_values'])==(3136 if p=='message_off' else 0)
        with (folder/'advantage_audit.jsonl').open(encoding='utf-8') as f:
            for line in f:
                r=json.loads(line);assert r['raw_advantage']==r['applied_advantage']
                assert math.isclose(r['critic_return'],r['raw_advantage']+r['old_value'],rel_tol=0,abs_tol=3e-5)
        key=(n,s)
        if key in schedules:assert manifest==schedules[key]
        schedules[key]=manifest
        cp=torch.load(folder/'latest_resume.pt',map_location='cpu',weights_only=True)
        assert cp['signature']==sig and cp['trained_episodes']==end and cp['n_agents']==n and cp['policy']==p and cp['train_seed']==s
        assert state['final_hashes']=={k:state_digest(cp[k]) for k in ('actor','critic')}
        final=torch.load(folder/f'episode_{end:06d}.pt',map_location='cpu',weights_only=True)
        assert final['signature']==sig and final['trained_episodes']==end
        assert {k:state_digest(final[k]) for k in ('actor','critic')}==state['final_hashes']
        initial=torch.load(folder/'episode_000000.pt',map_location='cpu',weights_only=True)
        assert {k:state_digest(initial[k]) for k in ('actor','critic')}=={k:state['initial'][k] for k in ('actor','critic')}
        assert state['final_hashes']['actor']!=state['initial']['actor'] and state['final_hashes']['critic']!=state['initial']['critic']
        opt=cp['optimizer'];order=opt['param_groups'][0]['params'];names=[('actor',k) for k in cp['actor']]+[('critic',k) for k in cp['critic']]
        assert len(order)==len(names)
        for idx,(part,name) in zip(order,names):
            o=opt['state'].get(idx,{})
            if p=='message_off' and part=='actor' and name.startswith('message_mlp.'):
                assert not o and torch.equal(cp['actor'][name],initial['actor'][name])
            else:assert float(o['step'])==end//4*2
        records=read_csv(folder/'validation_records.csv')
        expected={(n,p,str(s),count,split,c,case) for split,cases,counts in [('development',config['dev_cases'],config['checkpoints']),('expanded_development',config['expanded_cases'],[end])] for count in counts for c in CONDITIONS for case in cases}
        verify_records(records,folder/'assignment_audit.jsonl',expected)
        training_count+=len(episodes);update_count+=len(updates)
    for n in (5,10):
        for s in seeds:
            assert len({initials[(n,p,s)]['critic'] for p in MODELS})==1
            assert initials[(n,'message_on',s)]==initials[(n,'message_off',s)]
    baseline=read_csv(root/'baseline_validation_records.csv')
    expected={(n,p,'',0,split,c,case) for n in (5,10) for p in POLICIES for split,cases in [('development',config['dev_cases']),('expanded_development',config['expanded_cases'])] for c in CONDITIONS for case in cases}
    verify_records(baseline,root/'baseline_assignment_audit.jsonl',expected)
    learned_rows=read_csv(root/'validation_records.csv');assert len(learned_rows)+len(baseline)==len(all_rows)
    assert {r['case_id'] for r in learned_rows}=={r['case_id'] for r in all_rows if r['policy'] in MODELS}
    for r in read_csv(root/'fixed_budget_summary.csv'):
        selected=[a for a in all_rows if int(a['n_agents'])==int(r['n_agents']) and a['policy']==r['policy'] and a['split']==r['split'] and (a['policy'] not in MODELS or int(a['trained_episodes'])==end)]
        assert len(selected)==int(r['samples'])
        for k in ('completion_rate','deadline_met_rate','reward','makespan','total_energy','conflicts','total_lateness'):
            assert math.isclose(sum(float(a[k]) for a in selected)/len(selected),float(r[k+'_mean']),rel_tol=0,abs_tol=1e-8)
    return dict(passed=True,runs=len(expected_runs),training_episodes=training_count,optimizer_updates=update_count,evaluation_records=len(all_rows),
        evaluation_assignments_reconstructed=assignment_count,initial_pairing_checked=True,final_checkpoint_and_Adam_steps_checked=True,
        raw_GAE_audit_checked=True,metrics_recomputed=True,final_test_executed=False,convergence_claim=False,performance_advantage_claim=False)
