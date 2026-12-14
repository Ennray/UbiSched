"""Describe existing TR023 development records without tuning or retraining."""
from pathlib import Path
import json,csv,statistics,hashlib,math
from tr023_support import read_csv
from tr023_scenarios import fingerprint

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def valid_source(path):
    path=Path(path)
    try:
        cfg=read(path/'experiment_config.json');progress=read(path/'progress.json')
        return cfg.get('protocol')=='TR023-expanded-development-v1' and cfg.get('mode')=='full' and progress.get('finished') and progress.get('error') is None
    except (OSError,ValueError):return False

def locate(root,explicit=None):
    if explicit:
        p=Path(explicit).resolve()
        if not valid_source(p):raise ValueError('TR023Output must be a completed TR023 full result directory')
        return p
    candidates=[p for p in (Path(root)/'outputs').glob('TR023*') if p.is_dir() and valid_source(p)]
    if not candidates:raise FileNotFoundError('Completed TR023 full output not found. Keep its original outputs directory or specify -TR023Output; do not retrain.')
    return max(candidates,key=lambda p:p.stat().st_mtime)

def audit_existing(source):
    source=Path(source);cfg=read(source/'experiment_config.json');signature=cfg.pop('signature');assert fingerprint(cfg)==signature
    summary=read_csv(source/'fixed_budget_summary.csv');tails=[]
    for n in (5,10):
        for policy in cfg['models']:
            for seed in cfg['cfg']['seeds']:
                folder=source/f'uav{n}_{policy}_seed{seed}'
                episodes=read_csv(folder/'training_episodes.csv');updates=read_csv(folder/'updates.csv')
                assert len(episodes)==2000 and len(updates)==500
                tail=episodes[-200:];ut=updates[-50:]
                fields=('reward','deadline_met_rate','reward_completion','reward_lateness','reward_energy','reward_elapsed_time')
                tails.append(dict(n_agents=n,policy=policy,train_seed=seed,tail_episodes=200,
                    **{key:statistics.mean(float(r[key] or 0) for r in tail) for key in fields},
                    **{key:statistics.mean(float(r[key]) for r in ut) for key in ('actor_loss','critic_loss','entropy','raw_advantage_mean')}))
    expanded=[r for r in summary if r['split']=='expanded_development']
    return dict(source_signature=signature,training_runs=len(tails),training_episodes=48000,
        tail_summaries=tails,expanded_development_summary=expanded,
        interpretation='Descriptive development evidence only. Completion reward includes on-time/quality/priority components; its magnitude alone does not prove reward misalignment. All-agent entropy mixes forced and optional actions.',
        formal_test_accessed=False)
