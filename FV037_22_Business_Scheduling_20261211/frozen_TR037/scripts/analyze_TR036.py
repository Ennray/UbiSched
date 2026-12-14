"""Independent trace audit and one fixed complete-plan-retention comparison."""
from pathlib import Path
import argparse,json,statistics,math
from run_TR036 import read_part,MODES,MODELS,SEEDS,CONDITIONS,VARIANTS,sha,core
from analyze_TR035 import compare,METRICS
from tr027_rollout_reference import rank
from tr031_io import json_save,csv_save

def load(folder):
    folder=Path(folder);cfg=json.loads((folder/'config.json').read_text());rows=[];decisions=assignments=hits=misses=0
    for case in range(cfg['case_start'],cfg['case_start']+cfg['base_cases']):
        p=read_part(folder/'parts',case,cfg['signature']);assert p is not None
        lookup={(e['evaluation']['model'],e['evaluation']['train_seed'],e['evaluation']['variant'],e['evaluation']['condition']):e for e in p['episodes']}
        hits+=sum(s['hits'] for s in p['cache']);misses+=sum(s['misses'] for s in p['cache'])
        for e in p['episodes']:
            r=e['evaluation'];a=core.audit_assignments(e['assignments'],case,3,r['condition'])
            for k in ('deadline_met_rate','makespan','total_lateness','total_energy'):assert math.isclose(a[k],r[k],abs_tol=1e-8)
            for k,v in core.stage_metrics(e['assignments'],case,r['condition']).items():assert abs(r[k]-v)<1e-10
            assert r['status']=='completed' and r['completion_rate']==1 and r['conflicts']==0
            if r['variant'] in ('guard5','rule_guard5','guard5_edf','rule_guard5_edf'):
                b=lookup[(r['model'],r['train_seed'],'old3' if r['model']!='rule' else 'rule_wait3',r['condition'])]['evaluation']
                assert rank(r)>=rank(b) and r['total_energy']<=b['total_energy']*1.03+1e-8
                for d in e['decisions']:
                    allowed=[c for c in d['candidates'] if c['feasible_energy']]
                    best=max(allowed,key=rank)
                    assert best['name']==d['selected'] and best['joint']==d['joint']
                    assert rank(d['retained_metrics_after'])==rank(best)>=rank(d['retained_metrics_before'])
            decisions+=len(e['decisions']);assignments+=len(e['assignments']);rows.append(r)
    assert len(rows)==cfg['base_cases']*4*29
    tables=[]
    for model in (*MODELS,'rule'):
        variants=VARIANTS if model!='rule' else ('rule_wait3','rule_replan4','rule_guard5_edf','rule_guard5','heft')
        for v in variants:
            rs=[r for r in rows if r['model']==model and r['variant']==v]
            t=dict(model=model,variant=v,evaluations=len(rs),**{k:statistics.mean(r[k] for r in rs) for k in METRICS})
            for seed in SEEDS:
                vals=[r['deadline_met_rate'] for r in rs if r['train_seed']==seed]
                if vals:t[f'seed{seed}_on_time']=statistics.mean(vals)
            tables.append(t)
    csv_save(folder/'summary.csv',tables)
    json_save(folder/'analysis_audit.json',dict(evaluations=len(rows),decision_records=decisions,assignment_records=assignments,all_assignments_reaudited=True,retained_values_monotone=True,final_per_case_rank_not_worse=True,per_case_energy_cap_obeyed=True,cache_hits=hits,cache_misses=misses,formal_test_accessed=False))
    return rows,tables,cfg

def freeze(root):
    root=Path(root);rows,tables,cfg=load(root/'discovery');assert cfg['mode']=='discovery'
    primary=compare(rows,'graph_event_wait','guard5','graph_event_wait','old3')
    result=dict(method='guard5',discovery_signature=cfg['signature'],discovery_evaluation_sha256=sha(root/'discovery/evaluation.csv'),discovery_primary=primary,protocol='Single fixed new candidate, no choice between alternatives on confirmation')
    f=root/'frozen_selection.json'
    if f.exists():assert json.loads(f.read_text())==result
    else:
        assert not (root/'confirmation/config.json').exists()
        if primary['delta_percentage_points']<=0:raise RuntimeError('No discovery improvement; do not promote this version')
        with f.open('x',encoding='utf-8') as h:json.dump(result,h,indent=2)
    return result

def main(args):
    root=Path(args.root);selection=freeze(root)
    if args.freeze_only:print(json.dumps(selection,indent=2));return
    rows,tables,cfg=load(root/'confirmation');assert cfg['mode']=='confirmation'
    by={(r['model'],r['variant']):r for r in tables};g=by[('graph_event_wait','guard5')];old=by[('graph_event_wait','old3')]
    primary=compare(rows,'graph_event_wait','guard5','graph_event_wait','old3');primary['interval_scope']='One primary independent confirmation contrast, conditional on three fitted graph policies'
    contrasts=[primary,compare(rows,'graph_event_wait','guard5','mlp_event_wait','guard5'),compare(rows,'graph_event_wait','guard5','rule','rule_guard5'),compare(rows,'graph_event_wait','guard5','graph_event_wait','replan4'),compare(rows,'graph_event_wait','guard5','graph_event_wait','guard5_edf')]
    spread=(max(g[f'seed{s}_on_time'] for s in SEEDS)-min(g[f'seed{s}_on_time'] for s in SEEDS))*100
    energy=(g['total_energy']/old['total_energy']-1)*100
    checks=dict(discovery_primary_improves=selection['discovery_primary']['delta_percentage_points']>0,confirmation_primary_improves=primary['delta_percentage_points']>0,all_three_seed_deltas_nonnegative=all(v>=-1e-9 for v in primary['seed_deltas_pp'].values()),seed_range_at_most_one_pp=spread<=1.,paired_95_lower_positive=primary['case_cluster_95_interval_pp'][0]>0,all_complete_zero_conflicts=True,energy_increase_at_most_three_percent=energy<=3.+1e-9,all_per_case_lexicographic_nonregression=True)
    report=dict(selected_version='graph_event_wait_complete_plan_guard5_actor_only',selection=selection,stability_checks=checks,all_stability_checks_pass=all(checks.values()),seed_range_percentage_points=spread,energy_change_percent=energy,confirmation=contrasts,confirmation_summary=tables,training_updates=0,formal_test_accessed=False,latency_comparison_valid=False,limits=['New development confirmation only, not a new formal test','Static registered tasks and exact deterministic durations, no unexpected disturbances','Full initial baseline simulation and multiple complete continuation simulations require extra compute','Combination of learned proposals and centralized plan comparison, not a pure-network improvement','Conditional intervals do not cover arbitrary retraining','New GPU execution not performed in this local CPU run'])
    json_save(root/'stability_report.json',report);print(json.dumps(report,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',required=True);ap.add_argument('--freeze-only',action='store_true');main(ap.parse_args())
