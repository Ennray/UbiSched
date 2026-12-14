"""Reconstruct behavior statistics, rewards, targets and task constraints."""
from pathlib import Path
from collections import defaultdict
from types import SimpleNamespace
import json,math,statistics
from tr023_support import read_csv
from tr023_scenarios import fingerprint,build_case,CONDITIONS
from tr023_trace_audit import audit_assignments
from tr025_audit import read,sha
from tr025_probe import value_statistics

def lines(path):
    with Path(path).open(encoding='utf-8') as f:
        for line in f:yield json.loads(line)

def close(a,b,tolerance=1e-6):
    if b is None:assert a in (None,''),a
    else:assert math.isclose(float(a),float(b),rel_tol=0,abs_tol=tolerance),(a,b)

def reward_check(part,seed,n,condition,record=None):
    values=audit_assignments(part,seed,n,condition);tasks,_,_=build_case(seed,n,condition);tm={t.subtask_id:t for t in tasks.subtasks}
    completion=0.;lateness=0.
    for a in part:
        t=tm[a['subtask_id']];end=float(a['end_time']);overdue=max(0.,end-t.deadline)
        completion+=1.+.1*max(0.,min(1.,t.priority/10.))+.2*float(a['quality'])+(.25 if end<=t.deadline else 0.)
        if overdue>0:lateness-=.3+.05*overdue
    parts=dict(reward_completion=completion,reward_lateness=lateness,reward_energy=-.1*values['total_energy']/500.,reward_elapsed_time=-.02*values['makespan'])
    # The existing rule evaluator stores reward components in its CSV row,
    # while its assignment trace contains only task/experiment context.
    row=record if record is not None else part[0]
    for key,value in parts.items():close(row.get(key) or 0,value,1e-8)
    close(row['reward'],sum(parts.values()),1e-8)
    return values

def verify_output(root,require_finished=True,source_root=None):
    root=Path(root);cfg=read(root/'experiment_config.json');signature=cfg.pop('signature');assert fingerprint(cfg)==signature
    state=read(root/'progress.json')
    if require_finished:assert state['finished'] and state['error'] is None
    assert not any(state[k] for k in ('long_training_executed','final_test_executed','source_weights_modified','new_candidate_weights_saved'))
    snapshots={f'uav{n}_{p}_seed{s}_episode{e}':(n,p,s,e) for n in cfg['profiles'] for p in cfg['policies'] for s in cfg['train_seeds'] for e in cfg['endpoints']}
    assert state['completed_snapshots']==len(snapshots)
    checks=read(root/'instrumentation_equivalence.json');assert checks['passed'] and len(checks['CPU_update_checks'])==4 and all(r['passed'] for r in checks['CPU_update_checks'])
    frozen=read_csv(root/'frozen_episode_records.csv');assert len(frozen)==len(snapshots)*8
    assert {(r['snapshot_id'],r['behavior'],int(r['case_seed']),r['condition']) for r in frozen}=={
        (sid,b,seed,c) for sid in snapshots for b in ('greedy','stochastic') for seed,c in zip(cfg['case_seeds'],CONDITIONS)}
    groups=defaultdict(list)
    for row in lines(root/'assignment_audit.jsonl'):groups[row['snapshot_id'],row['behavior'],int(row['case_seed']),row['condition']].append(row)
    assert len(groups)==len(frozen);assignments=0
    for row in frozen:
        key=row['snapshot_id'],row['behavior'],int(row['case_seed']),row['condition'];part=groups[key]
        values=reward_check(part,key[2],int(row['n_agents']),key[3]);assignments+=len(part)
        for k,v in values.items():close(row[k],v,1e-8)
        close(row['reward'],part[0]['reward'],1e-8)
    actions=defaultdict(list)
    for row in lines(root/'action_records.jsonl'):
        count=row['feasible_actions'];assert count>=1 and row['feasible_tasks']>=0
        assert -.00001<=row['entropy']<=math.log(count)+.00001
        close(row['normalized_entropy'],row['entropy']/math.log(count) if count>1 else 0.,1e-5)
        assert 1./count-1e-5<=row['max_probability']<=1.+1e-5
        actions[row['snapshot_id'],row['behavior']].append(row)
    behavior=read_csv(root/'behavior_summary.csv');assert len(behavior)==2*len(snapshots)
    for record in behavior:
        key=record['snapshot_id'],record['behavior'];part=actions[key];choice=[r for r in part if r['feasible_actions']>1];n=snapshots[key[0]][0]
        assert len({(r['episode_index'],r['step_index'],r['agent_index']) for r in part})==len(part)
        assert all(0<=r['agent_index']<n for r in part)
        assert int(record['agent_decisions'])==len(part) and int(record['steps'])*n==len(part)
        assert int(record['choice_agent_decisions'])==len(choice)
        assert int(record['multiple_task_choice_decisions'])==sum(r['feasible_tasks']>1 for r in part)
        assert int(record['wait_with_feasible_decisions'])==sum(r['wait_with_feasible'] for r in part)
        assert int(record['forced_wait_decisions'])+int(record['forced_assignment_decisions'])+len(choice)==len(part)
        close(record['entropy_all_agent_mean'],statistics.mean(r['entropy'] for r in part),2e-6)
        for name,value in [('entropy_choice_mean',statistics.mean(r['entropy'] for r in choice) if choice else None),
            ('normalized_entropy_choice_mean',statistics.mean(r['normalized_entropy'] for r in choice) if choice else None),
            ('high_probability_choice_fraction',sum(r['max_probability']>.95 for r in choice)/len(choice) if choice else None)]:close(record[name],value,2e-6)
    raw_values=defaultdict(lambda:defaultdict(list))
    for row in lines(root/'value_step_records.jsonl'):raw_values[row['snapshot_id'],row['behavior']][row['episode_index']].append(row)
    values=read_csv(root/'value_summary.csv');assert len(values)==len(behavior)
    for row in values:
        eps=[]
        for index,part in sorted(raw_values[row['snapshot_id'],row['behavior']].items()):
            part=sorted(part,key=lambda x:x['step_index']);assert [r['step_index'] for r in part]==list(range(len(part)))
            eps.append(SimpleNamespace(bootstrap_value=part[-1]['bootstrap_value'],transitions=[SimpleNamespace(reward=r['reward'],old_value=r['old_value']) for r in part]))
        assert len(eps)==4
        for key,value in value_statistics(eps).items():close(row[key],value,2e-5)
    probes=list(lines(root/'update_probe.jsonl'));assert len(probes)==len(snapshots) and {r['snapshot_id'] for r in probes}==set(snapshots)
    for row in probes:
        endpoint=snapshots[row['snapshot_id']][3];assert row['initial_Adam_step']==(1000 if endpoint else 0)
        assert row['actual_parameters_on_cuda']==(cfg['device']!='cpu') and row['raw_GAE_checked']
        assert len(row['gradient_epochs'])==2
        for g in row['gradient_epochs']:
            close(g['joint_gradient_before'],math.hypot(g['actor_gradient_before'],g['critic_gradient_before']),1e-7)
            scale=min(1.,.5/(g['joint_gradient_before']+1e-6));close(g['expected_joint_clip_scale'],scale,1e-7)
            if g['actor_gradient_before']>1e-12:close(g['actor_gradient_scale'],scale,2e-5)
            assert g['actor_parameter_delta_RMS']>=0 and g['critic_parameter_delta_RMS']>=0
        inactive=0
        for step in row['Adam_step_audit']:
            if step['part']=='actor' and snapshots[row['snapshot_id']][1]=='message_off' and step['name'].startswith('message_mlp.'):
                assert not step['has_gradient'] and not step['optimizer_state_present'];inactive+=step['parameter_values']
            else:assert step['after_step']-step['before_step']==2
        assert inactive==row['inactive_actor_parameter_values']==(3136 if snapshots[row['snapshot_id']][1]=='message_off' else 0)
    advantages=0
    for row in lines(root/'advantage_probe.jsonl'):
        assert row['raw_advantage']==row['applied_advantage'];close(row['critic_return'],row['raw_advantage']+row['old_value'],3e-5);advantages+=1
    assert advantages==sum(int(r['steps']) for r in behavior if r['behavior']=='stochastic')
    rule_rows=read_csv(root/'rule_reference_records.csv');assert len(rule_rows)==24
    rule_groups=defaultdict(list)
    for row in lines(root/'rule_assignment_audit.jsonl'):rule_groups[row['case_id']].append(row)
    for row in rule_rows:
        part=rule_groups[row['case_id']];reward_check(part,int(row['case_seed']),int(row['n_agents']),row['condition'],record=row);assignments+=len(part)
    if source_root:
        for name,expected in read(root/'source_identity.json')['files'].items():assert sha(Path(source_root)/name)==expected,name
    if (root/'saved_file_sha256.json').exists():
        for name,expected in read(root/'saved_file_sha256.json').items():assert sha(root/name)==expected,name
    return dict(passed=True,snapshots=len(snapshots),frozen_episodes=len(frozen),behavior_records=len(behavior),
        probe_updates=len(probes),original_PPO_epochs=2,advantage_records=advantages,rule_episodes=len(rule_rows),
        assignments_reconstructed=assignments,behavior_statistics_recomputed=True,value_targets_recomputed=True,
        rewards_reconstructed=True,formal_test_executed=False,long_training_executed=False)
