"""Readable 22-business summaries, preserving all case/condition rows."""
import csv
from pathlib import Path
import numpy as np

def write(path,rows):
    if not rows:return
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def export_tables(output,methods):
    output=Path(output);summary=[];business=[]
    for method,table in methods.items():
        for condition in ['all']+sorted({r['condition'] for r in table['rows']}):
            rows=[r for r in table['rows'] if condition=='all' or r['condition']==condition]
            mean=lambda key:float(np.mean([r[key] for r in rows if r[key] is not None])) if any(r[key] is not None for r in rows) else None
            summary.append(dict(method=method,condition=condition,cases=len(rows),businesses_per_case=22,
                completed_businesses=sum(r['business_counts']['completed'] for r in rows),on_time_businesses=sum(r['business_counts']['on_time'] for r in rows),
                completion_rate=mean('completion_rate'),deadline_met_rate=mean('deadline_met_rate'),mean_response_s=mean('mean_response_s'),
                modeled_uav_energy_kJ=mean('modeled_uav_energy_J')/1000 if mean('modeled_uav_energy_J') is not None else None,
                actor_unique_choices=sum(r.get('planning',{}).get('actor_unique_selected',0) for r in rows)))
        for row in table['rows']:
            for b in row['business_rows']:business.append(dict(method=method,case_seed=row['case_seed'],condition=row['condition'],**b))
    write(output/'comparison_metrics.csv',summary);write(output/'per_business_results.csv',business)
