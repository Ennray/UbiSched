"""Paired scenario summaries, candidate minus comparator."""
import numpy as np
METRICS={'business_objective':'higher','completion_rate':'higher','deadline_met_rate':'higher','mean_response_s':'lower','total_tardiness_s':'lower','all_reports_finish_s':'lower','modeled_uav_energy_J':'lower','modeled_host_energy_J':'lower','modeled_total_energy_J':'lower'}
def build_report(methods,candidate='trained_actor',bootstrap_samples=2000):
    anchor={r['case_seed']:r for r in methods[candidate]['rows']}
    if len(anchor)!=len(methods[candidate]['rows']):raise ValueError('Repeated case identifier')
    report=dict(candidate=candidate,difference='candidate minus comparator',actual_UE_results=False,energy_comparison_available=all(any(r.get('modeled_total_energy_J') is not None for r in v['rows']) for v in methods.values()),energy_measured=False,
        interval_unit='paired numerical scenarios, not independent training runs',
        confidence_intervals='95% percentile bootstrap, exploratory; no multiple-testing correction',pairs={})
    for method,content in methods.items():
        if method==candidate:continue
        rows={r['case_seed']:r for r in content['rows']}
        if len(rows)!=len(content['rows']) or rows.keys()!=anchor.keys():raise ValueError('Unpaired cases')
        for seed in rows:
            if rows[seed]['scenario_fingerprint']!=anchor[seed]['scenario_fingerprint']:raise ValueError('Scenario differs across methods')
        entry=dict(cases=len(rows),metrics={})
        for metric,direction in METRICS.items():
            available=[seed for seed in sorted(rows) if rows[seed].get(metric) is not None and anchor[seed].get(metric) is not None]
            cell=dict(paired_cases=len(available),unavailable_cases=len(rows)-len(available),preferred=direction)
            entry['metrics'][metric]=cell
            if not available:continue
            values=np.asarray([anchor[seed][metric]-rows[seed][metric] for seed in available],dtype=float)
            if not np.isfinite(values).all():raise ValueError('Non-finite comparison')
            samples=np.random.default_rng(29010).choice(values,size=(bootstrap_samples,len(values)),replace=True).mean(axis=1)
            signed=values if direction=='higher' else -values
            cell.update(mean_difference=float(values.mean()),interval95=[float(v) for v in np.quantile(samples,[.025,.975])],
                wins=int((signed>1e-8).sum()),ties=int((np.abs(signed)<=1e-8).sum()),losses=int((signed< -1e-8).sum()))
        for name,table in [('candidate',anchor),('comparator',rows)]:
            entry[name+'_status_counts']={s:sum(r['status']==s for r in table.values()) for s in sorted({r['status'] for r in table.values()})}
        report['pairs'][method]=entry
    return report
