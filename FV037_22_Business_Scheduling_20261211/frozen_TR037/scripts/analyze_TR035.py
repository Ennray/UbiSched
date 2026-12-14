"""Development-only paired summaries and predeclared stability assessment."""
from pathlib import Path
import sys,json,csv,argparse,statistics,hashlib
import numpy as np
from run_TR035 import MODES,VARIANTS,MODELS,SEEDS,CONDITIONS,read_part,sha,stage_metrics
from tr027_rollout_reference import rank
from tr031_io import json_save,csv_save
from tr033_adapter import audit_assignments

METRICS=('deadline_met_rate','makespan','total_lateness','total_energy','sensing_on_time_rate','processing_on_time_rate','strict_business_on_time_rate')
def load(folder,audit=False):
    folder=Path(folder);cfg=json.loads((folder/'config.json').read_text());rows=[];decisions=assignments=0;cache_hits=cache_misses=0
    for case in range(cfg['case_start'],cfg['case_start']+cfg['base_cases']):
        p=read_part(folder/'parts',case,cfg['signature']);assert p is not None
        cache_hits+=sum(s['hits'] for s in p['cache']);cache_misses+=sum(s['misses'] for s in p['cache'])
        for e in p['episodes']:
            r=e['evaluation'];assert r['case_seed']==case
            assert r['completion_rate']==1 and r['conflicts']==0 and r['status']=='completed'
            if audit:
                a=audit_assignments(e['assignments'],case,3,r['condition'])
                for k in ('deadline_met_rate','makespan','total_lateness','total_energy'):assert abs(a[k]-r[k])<1e-8
                stage=stage_metrics(e['assignments'],case,r['condition'])
                for k,v in stage.items():assert abs(r[k]-v)<1e-10
                for d in e['decisions']:
                    if d['candidates']:
                        best=max(d['candidates'],key=rank)
                        assert best['joint']==d['joint'] and best['name']==d['selected']
            decisions+=len(e['decisions']);assignments+=len(e['assignments']);rows.append(r)
    assert len(rows)==cfg['base_cases']*4*28
    tables=[]
    for model in (*MODELS,'rule'):
        variants=VARIANTS if model!='rule' else ('rule_wait3','rule_reserve3','rule_waitreserve4','heft')
        for v in variants:
            rs=[r for r in rows if r['model']==model and r['variant']==v]
            table=dict(model=model,variant=v,evaluations=len(rs),**{k:statistics.mean(r[k] for r in rs) for k in METRICS})
            for seed in SEEDS:
                values=[r['deadline_met_rate'] for r in rs if r['train_seed']==seed]
                if values:table[f'seed{seed}_on_time']=statistics.mean(values)
            tables.append(table)
    csv_save(folder/'summary.csv',tables)
    json_save(folder/'analysis_audit.json',dict(evaluations=len(rows),decision_records=decisions,assignment_records=assignments,all_assignments_reaudited=audit,chosen_candidate_rank_verified=audit,cache_hits=cache_hits,cache_misses=cache_misses,formal_test_accessed=False))
    return rows,tables,cfg

def select(discovery,selection):
    rows,tables,cfg=load(discovery,True);assert cfg['mode']=='discovery'
    graph=[t for t in tables if t['model']=='graph_event_wait'];by_v={t['variant']:t for t in graph}
    key=lambda t:(t['deadline_met_rate'],-t['total_lateness'],-t['makespan'],-t['total_energy'])
    candidate=max((by_v['reserve3'],by_v['reserve4']),key=key)
    selected=candidate['variant'] if candidate['deadline_met_rate']>by_v['old3']['deadline_met_rate'] else 'old3'
    result=dict(discovery_signature=cfg['signature'],discovery_evaluation_sha256=sha(Path(discovery)/'evaluation.csv'),selected=selected,selection_rule='Predeclared discovery mean on-time, lateness, makespan, energy; retain old3 unless primary improves',graph_discovery=graph)
    selection=Path(selection)
    if selection.exists():assert json.loads(selection.read_text())==result,'Frozen selection changed'
    else:
        with selection.open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    return result

def compare(rows,model,variant,other_model,other_variant):
    a=[r for r in rows if r['model']==model and r['variant']==variant];b=[r for r in rows if r['model']==other_model and r['variant']==other_variant]
    cases=sorted({r['case_seed'] for r in a});deltas=[]
    for case in cases:
        aa=[r['deadline_met_rate'] for r in a if r['case_seed']==case];bb=[r['deadline_met_rate'] for r in b if r['case_seed']==case]
        deltas.append(statistics.mean(aa)-statistics.mean(bb))
    delta=np.asarray(deltas);rng=np.random.default_rng(35035);boots=delta[rng.integers(0,len(delta),size=(20000,len(delta)))].mean(1)
    seed_deltas={}
    for seed in SEEDS:
        aa=[r['deadline_met_rate'] for r in a if r['train_seed']==seed];bb=[r['deadline_met_rate'] for r in b if r['train_seed']==seed or other_model=='rule']
        if aa and bb:seed_deltas[str(seed)]=(statistics.mean(aa)-statistics.mean(bb))*100
    return dict(model=model,variant=variant,comparator_model=other_model,comparator_variant=other_variant,delta_percentage_points=float(delta.mean()*100),case_cluster_95_interval_pp=(np.quantile(boots,[.025,.975])*100).tolist(),seed_deltas_pp=seed_deltas,interval_scope='Exploratory single contrast, conditional on six fitted models; not familywise or formal test')

def main(args):
    selection=select(args.discovery,args.selection)
    if not args.confirmation:
        print(json.dumps(selection,ensure_ascii=False,indent=2));return
    rows,tables,cfg=load(args.confirmation,True);assert cfg['mode']=='confirmation'
    selected=selection['selected'];by_key={(t['model'],t['variant']):t for t in tables}
    contrasts=[compare(rows,'graph_event_wait',selected,'graph_event_wait','old3'),compare(rows,'graph_event_wait',selected,'mlp_event_wait',selected),compare(rows,'graph_event_wait',selected,'rule','rule_wait3')]
    if selected=='reserve4':contrasts.append(compare(rows,'graph_event_wait',selected,'graph_event_wait','wait4'))
    if selected=='reserve3':contrasts.append(compare(rows,'graph_event_wait',selected,'rule','rule_reserve3'))
    chosen=by_key[('graph_event_wait',selected)];old=by_key[('graph_event_wait','old3')];comparison=contrasts[0]
    spread=(max(chosen[f'seed{s}_on_time'] for s in SEEDS)-min(chosen[f'seed{s}_on_time'] for s in SEEDS))*100
    energy=(chosen['total_energy']/old['total_energy']-1)*100
    checks=dict(discovery_primary_improves=selected!='old3',confirmation_primary_improves=comparison['delta_percentage_points']>0,all_three_seed_deltas_nonnegative=all(v>=-1e-9 for v in comparison['seed_deltas_pp'].values()),seed_range_at_most_one_pp=spread<=1.,paired_95_lower_positive=comparison['case_cluster_95_interval_pp'][0]>0,all_complete_zero_conflicts=True,energy_increase_at_most_three_percent=energy<=3.)
    report=dict(selected_on_discovery=selected,stability_checks=checks,all_stability_checks_pass=all(checks.values()),seed_range_percentage_points=spread,energy_change_percent=energy,confirmation=contrasts,training_updates=0,formal_test_accessed=False,interpretation='Development confirmation only; all variants reported, no selection on confirmation, no proof of universal stability')
    json_save(Path(args.confirmation)/'stability_report.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--discovery',required=True);ap.add_argument('--selection',required=True);ap.add_argument('--confirmation');main(ap.parse_args())
