"""Post-hoc sensitivity only; these values never select checkpoints."""
import numpy as np

def summarize(methods):
    out={}
    for method,result in methods.items():
        rows=[r['energy_estimate'] for r in result['rows'] if r['energy_estimate']['available']]
        cases={name:[] for name in ('base','hover_80pct','hover_120pct','transfer_80pct','transfer_120pct')}
        for row in rows:
            e=row['parameters'];base=row['uav_total_J'];cases['base'].append(base)
            for name,factor,key,power in [('hover_80pct',.8,'hover_s','hover_base_W'),('hover_120pct',1.2,'hover_s','hover_base_W'),('transfer_80pct',.8,'transfer_s','transfer_W'),('transfer_120pct',1.2,'transfer_s','transfer_W')]:
                cases[name].append(base+(factor-1)*e[power]*sum(o['phases'][key] for o in row['owners'].values()))
        out[method]=dict(available_cases=len(rows),missing_cases=len(result['rows'])-len(rows),mean_uav_J={k:float(np.mean(v)) if v else None for k,v in cases.items()})
    return dict(measured=False,used_for_training_or_selection=False,methods=out)
