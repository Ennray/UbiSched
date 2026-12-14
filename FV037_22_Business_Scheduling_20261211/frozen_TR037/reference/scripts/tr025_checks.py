"""Require instrumentation to leave the original CPU PPO update unchanged."""
from pathlib import Path
import random
import torch
from tr023_models import construct,MODELS
from tr023_ppo_update import update_advantage_mode
from tr024_runtime import collect
from tr024_checks import equal
from tr025_probe import update_probe

def run_checks():
    rows=[];py=random.getstate();cpu=torch.random.get_rng_state()
    try:
        for policy in MODELS:
            reference=construct(policy,11,5);instrumented=construct(policy,11,5)
            episodes,_=collect(reference,5,optimized=True,case_base=2421000,rng_seed=242124)
            metrics,records=update_advantage_mode(reference,episodes,epochs=2,normalize=False,separate_clip=False)
            report,observed=update_probe(instrumented,episodes)
            equal(records,observed);equal(metrics,report['metrics'])
            equal(reference.actor.state_dict(),instrumented.actor.state_dict());equal(reference.critic.state_dict(),instrumented.critic.state_dict())
            equal(reference.optimizer.state_dict(),instrumented.optimizer.state_dict())
            assert len(report['gradient_epochs'])==2
            rows.append(dict(policy=policy,weights_equal=True,Adam_state_equal=True,raw_GAE_equal=True,passed=True))
            print('Unchanged instrumented PPO: '+policy,flush=True)
        return dict(passed=True,CPU_update_checks=rows,changes_to_algorithm=False)
    finally:random.setstate(py);torch.random.set_rng_state(cpu)
