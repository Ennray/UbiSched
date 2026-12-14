"""Reconstruct metrics from assignment logs; report positive and negative contrasts."""
from pathlib import Path
import argparse,json,math,statistics
from collections import defaultdict
import numpy as np
from run_TR037 import P,MODES,PRIMARY,SEEDS,CONDITIONS,ranges,arms,read_part,sha,fingerprint,verify_frozen_core,frozen
from tr027_rollout_reference import rank
from tr031_io import json_save,csv_save

METRICS=('deadline_met_rate','completion_rate','conflicts','makespan','total_lateness','total_energy','sensing_on_time_rate','processing_on_time_rate','strict_business_on_time_rate')

def audit_episode(e):
    r=e['evaluation'];logs=e['assignments'];ds=e['decisions']
    a=frozen.core.audit_assignments(logs,r['case_seed'],3,r['condition'])
    for k in ('deadline_met_rate','makespan','total_lateness','total_energy'):assert math.isclose(a[k],r[k],abs_tol=1e-8)
    for k,v in frozen.core.stage_metrics(logs,r['case_seed'],r['condition']).items():assert abs(v-r[k])<1e-10
    assert r['completion_rate']==1 and r['conflicts']==0 and r['status']=='completed'
    assert len(ds)==r['decisions'] and len(e['plan']['steps'])==len(ds)
    for d,s in zip(ds,e['plan']['steps']):
        assert all(d[k]==s[k] for k in ('state','time','joint'))
        slots=[v//3 for v in d['joint'].values() if v!=24]
        assert all(type(v) is int and 0<=v<=24 for v in d['joint'].values()) and len(set(slots))==len(slots)
        cs=d['candidates']
        if cs:
            allowed=[c for c in cs if c.get('feasible_energy',True)];best=max(allowed,key=rank)
            assert d['selected']==best['name'] and d['joint']==best['joint']
        if 'retained_metrics_after' in d:
            assert len(cs)<=5 and rank(d['retained_metrics_after'])==rank(best)>=rank(d['retained_metrics_before'])
    return len(logs),len(ds)

def load(folder):
    folder=Path(folder);cfg=json.loads((folder/'config.json').read_text());plain=dict(cfg);sig=plain.pop('signature');assert fingerprint(plain)==sig
    for name,h in cfg['source_hashes'].items():assert sha(P/name)==h,name
    assert sha(P/'PROTOCOL.md')==cfg['protocol_sha256'];verify_frozen_core()
    assert (cfg['case_start'],cfg['base_cases'],cfg['repeats'])==ranges(cfg['mode'],cfg['phase'])
    rows=[];total_a=total_d=initial_a=0;decision_times=defaultdict(list)
    for case in range(cfg['case_start'],cfg['case_start']+cfg['base_cases']):
        p=read_part(folder/'parts',case,cfg);assert p is not None
        lookup={(e['evaluation']['model'],e['evaluation']['train_seed'],e['evaluation']['variant'],e['evaluation']['condition'],e['evaluation']['repeat']):e for e in p['episodes']}
        for e in p['episodes']:
            r=e['evaluation'];na,nd=audit_episode(e);total_a+=na;total_d+=nd
            if r['variant'] in ('guard5','guard5_edf','rule_guard5','rule_guard5_edf'):
                base=(e['initial_reference'] if cfg['phase']=='timing' else lookup[(r['model'],r['train_seed'],'rule_wait3' if r['model']=='rule' else 'old3',r['condition'],r['repeat'])])
                b=base['evaluation']
                assert rank(r)>=rank(b) and r['total_energy']<=b['total_energy']*1.03+1e-8
                if cfg['phase']=='timing':initial_a+=audit_episode(base)[0]
                assert math.isclose(r['total_algorithm_seconds'],r['wall_seconds']+b['wall_seconds'],abs_tol=1e-10)
            if cfg['phase']=='timing':decision_times[r['method']].extend(d['measured_seconds'] for d in e['decisions'])
            rows.append(r)
    assert len(rows)==cfg['base_cases']*4*len(cfg['arms'])*cfg['repeats']
    summaries=[];seed_summary=[];condition_summary=[]
    for method in sorted({r['method'] for r in rows}):
        rs=[r for r in rows if r['method']==method]
        summaries.append(dict(method=method,evaluations=len(rs),**{k:statistics.mean(r[k] for r in rs) for k in METRICS}))
        for seed in ([None] if method.startswith('rule/') else SEEDS):
            ss=[r for r in rs if r['train_seed']==seed];seed_summary.append(dict(method=method,train_seed=seed,**{k:statistics.mean(r[k] for r in ss) for k in METRICS}))
        for condition in CONDITIONS:
            ss=[r for r in rs if r['condition']==condition];condition_summary.append(dict(method=method,condition=condition,**{k:statistics.mean(r[k] for r in ss) for k in METRICS}))
    csv_save(folder/'summary.csv',summaries);csv_save(folder/'seed_summary.csv',seed_summary);csv_save(folder/'condition_summary.csv',condition_summary)
    audit=dict(passed=True,phase=cfg['phase'],mode=cfg['mode'],evaluations=len(rows),assignment_records_audited=total_a,decision_records_audited=total_d,extra_initial_reference_assignments_audited=initial_a,all_guards_no_regression=True,all_energy_caps_obeyed=True,source_hashes_match=True,training_updates=0,formal_test_accessed=cfg['formal_test_accessed'])
    json_save(folder/'independent_verification.json',audit)
    if cfg['phase']=='timing':
        ts=[]
        for method,times in decision_times.items():
            rs=[r for r in rows if r['method']==method]
            ts.append(dict(method=method,evaluations=len(rs),mean_online_decision_ms=float(np.mean(times)*1000),p95_online_decision_ms=float(np.quantile(times,.95)*1000),mean_initial_reference_seconds=statistics.mean(r['initial_reference_seconds'] for r in rs),mean_total_algorithm_seconds=statistics.mean(r['total_algorithm_seconds'] for r in rs),p95_total_algorithm_seconds=float(np.quantile([r['total_algorithm_seconds'] for r in rs],.95)),mean_total_simulated_env_steps=statistics.mean(r['total_simulated_env_steps'] for r in rs),workers=1,cross_method_cache=False))
        csv_save(folder/'fair_timing_summary.csv',ts)
    return rows,cfg,audit

def contrasts(rows,cfg):
    cases=list(range(cfg['case_start'],cfg['case_start']+cfg['base_cases']));primary=cfg['primary_method'];other_methods=[*PRIMARY,'graph_event_wait/old3','graph_event_wait/guard5_edf','graph_event_wait/replan4','rule/heft']
    values={}
    for r in rows:
        values[r['method'],r['case_seed'],r['condition'],r['train_seed']]=r['deadline_met_rate']
    def matrix(method):
        is_rule=method.startswith('rule/')
        return np.array([[sum(values[method,c,cond,None if is_rule else seed] for cond in CONDITIONS)/4 for seed in SEEDS] for c in cases])
    a=matrix(primary);rng=np.random.default_rng(cfg['bootstrap_seed']);result=[]
    for other in other_methods:
        dm=a-matrix(other);delta=dm.mean(1);boot=[];sensitivity=[]
        for start in range(0,cfg['bootstrap_resamples'],256):
            n=min(256,cfg['bootstrap_resamples']-start);ci=rng.integers(0,len(cases),(n,len(cases)));si=rng.integers(0,3,(n,3))
            boot.extend(delta[ci].mean(1)*100);sensitivity.extend(dm[ci[:,:,None],si[:,None,:]].mean((1,2))*100)
        family=other in PRIMARY
        result.append(dict(primary=primary,comparator=other,primary_family=family,difference_percentage_points=float(delta.mean()*100),case_cluster_CI95_low=float(np.quantile(boot,.025)),case_cluster_CI95_high=float(np.quantile(boot,.975)),primary_Bonferroni_CI98_75_low=float(np.quantile(boot,.00625)) if family else None,primary_Bonferroni_CI98_75_high=float(np.quantile(boot,.99375)) if family else None,case_seed_sensitivity_CI95_low=float(np.quantile(sensitivity,.025)),case_seed_sensitivity_CI95_high=float(np.quantile(sensitivity,.975)),seed11_delta_pp=float(dm[:,0].mean()*100),seed29_delta_pp=float(dm[:,1].mean()*100),seed47_delta_pp=float(dm[:,2].mean()*100),base_cases=len(cases),training_repeats=3,interval_scope='Conditional on fitted models; three-seed resampling is sensitivity only'))
    return result

def main(args):
    root=Path(args.root);mr,mc,ma=load(root/'metrics');pairs=contrasts(mr,mc);csv_save(root/'metrics/paired_comparisons.csv',pairs)
    timing=None
    if (root/'timing/verification.json').exists():
        _,tc,ta=load(root/'timing');timing=ta
    report=dict(protocol=mc['protocol'],mode=mc['mode'],formal_comparison_complete=mc['mode']=='full' and ma['passed'],fair_timing_complete=timing is not None,metrics=ma,timing=timing,primary_comparisons=pairs[:4],training_updates=0,results_not_used_for_tuning=True,limits=['Static three-UAV ideal-communication workload','Conditional intervals do not cover arbitrary retraining','Same mechanism and measured work do not prove equal-wall-clock-budget superiority','Timing includes Python environment bookkeeping; no actual flight real-time claim'])
    json_save(root/'formal_report.json',report)
    title='正式统一比较报告' if mc['mode']=='full' else '验收报告，非正式测试结果'
    lines=[f'# TR037 {title}','',f"已审查 {ma['evaluations']} 次任务评价，{ma['assignment_records_audited']} 条任务分配。训练更新为零。",'', '主要对比均使用完整方案保留机制，完整表格见 metrics/summary.csv。按期差异单位为百分点。','', '| 比较对象 | 差异 | 四个主要对比校正后的区间 |','| --- | ---: | --- |']
    for x in pairs[:4]:lines.append(f"| {x['comparator']} | {x['difference_percentage_points']:+.4f} | [{x['primary_Bonferroni_CI98_75_low']:.4f}, {x['primary_Bonferroni_CI98_75_high']:.4f}] |")
    lines+=['','单对比95%区间、训练重复敏感性、各条件及各训练重复均另行提供。某区间包含零时，不写成已经明确优于该基线。','', '独立计时已完成。计时结果见 timing/fair_timing_summary.csv，完整初始安排成本已计入。' if timing else '独立计时尚未完成，不能据指标阶段的共享缓存用时声称速度优势。','', '无论结果好坏，本轮版本保持冻结。HEFT、MLP 或其他方法如果在某项指标更好，应如实报告，不把不同任务批次混为同一正式比较。']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps(report,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',required=True);main(ap.parse_args())
