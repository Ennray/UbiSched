"""Aggregate independent training initializations without choosing a winning seed."""
import argparse,json
from pathlib import Path
import numpy as np

def summarize(root):
    runs=[]
    for path in sorted(root.glob('*/summary.json')):
        s=json.loads(path.read_text(encoding='utf-8-sig'))
        req=json.loads((path.parent/'request.json').read_text(encoding='utf-8-sig'))
        if not s['completed']:raise ValueError('Incomplete run '+str(path.parent))
        if not req['arguments']['from_scratch']:raise ValueError('Controlled suite must use FromScratch for every architecture')
        runs.append(dict(architecture=req['arguments']['architecture'],seed=req['arguments']['seed'],
            config_hash=req['workflow_sha256'],episodes=s['episodes'],metrics=s['heldout']['trained_actor'],
            selected_episode=s['best_adaptation_episodes'],path=str(path.parent)))
    if not runs:raise ValueError('No runs')
    if len({(r['config_hash'],r['episodes']) for r in runs})!=1:raise ValueError('Different configs or budgets')
    architectures=sorted({r['architecture'] for r in runs});seeds={a:{r['seed'] for r in runs if r['architecture']==a} for a in architectures}
    if len(runs)!=sum(len(v) for v in seeds.values()) or any(v!=next(iter(seeds.values())) for v in seeds.values()):raise ValueError('Unbalanced or duplicate seeds')
    stats={}
    for a in architectures:
        selected=[r for r in runs if r['architecture']==a];stats[a]={}
        for metric in ('completion_rate','deadline_met_rate','mean_response_s','total_tardiness_s','business_objective'):
            values=[r['metrics'][metric] for r in selected if r['metrics'][metric] is not None]
            stats[a][metric]=dict(mean=float(np.mean(values)) if values else None,
                sample_std=float(np.std(values,ddof=1)) if len(values)>1 else None,training_runs=len(values),unavailable_runs=len(selected)-len(values))
    result=dict(runs=runs,aggregate=stats,actual_UE_results=False,
        interpretation='Common-input Actor architecture control using original MAPPO trainer; not a published UAV benchmark or complete safeguarded UbiSched comparison.',
        energy=None,weather_model_enabled=False)
    (root/'suite_summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(stats,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);summarize(p.parse_args().root)
