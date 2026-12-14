"""Four independently trained architectures at each fixed capacity."""
import random,types
import torch
from ubisched.algorithms.mappo_baseline import MAPPOBaseline
from ubisched.algorithms.transformer_mappo import TransformerMAPPO,DependencyAwareTransformerMAPPO
from tr023_fast_env import make_env
from tr023_scenarios import fingerprint

MODELS=('mappo_mlp','mappo_transformer','message_on','message_off')

def message_off(actor,tasks,structured,task_valid):
    node=actor.task_embedding(actor.scaled_features(tasks))+actor.dependency_projection(structured['dependency_features'])
    for _ in range(2):node=actor.message_norm(node)
    return node

def construct(policy,seed,n_agents):
    cls={'mappo_mlp':MAPPOBaseline,'mappo_transformer':TransformerMAPPO,'message_on':DependencyAwareTransformerMAPPO,'message_off':DependencyAwareTransformerMAPPO}[policy]
    random.seed(seed);torch.manual_seed(seed)
    kwargs=dict(hidden=32,coordinate_actions=True,work_conserving=True,lr=.0003)
    if policy!='mappo_mlp':kwargs.update(heads=4,layers=1)
    algo=cls(make_env(2300000,n_agents),**kwargs)
    if policy=='message_off':algo.actor._embed_task_nodes=types.MethodType(message_off,algo.actor)
    algo.tr023_variant=policy
    return algo

def state_digest(state):return fingerprint({k:v.detach().cpu().tolist() for k,v in sorted(state.items())})
def cpu_state(module):return {k:v.detach().cpu().clone() for k,v in module.state_dict().items()}
def hashes(algo):return {k:state_digest(getattr(algo,k).state_dict()) for k in ('actor','critic')}

def train_batch(algo,episodes,audit=False):
    from tr023_ppo_update import update_advantage_mode
    inactive={n for n,_ in algo.actor.named_parameters() if n.startswith('message_mlp.')} if algo.tr023_variant=='message_off' else set()
    named={part:dict(getattr(algo,part).named_parameters()) for part in ('actor','critic')}
    before={(part,n):float(algo.optimizer.state.get(p,{}).get('step',0)) for part in named for n,p in named[part].items()} if audit else None
    metrics,records=update_advantage_mode(algo,episodes,epochs=2,normalize=False,separate_clip=False)
    for part in named:
        for n,p in named[part].items():
            if part=='actor' and n in inactive:assert p.grad is None and not algo.optimizer.state.get(p)
            if audit:
                after=float(algo.optimizer.state.get(p,{}).get('step',0))
                assert after-before[(part,n)]==(0 if part=='actor' and n in inactive else 2),(part,n)
    metrics.update(optimizer_steps_this_batch=2,extra_critic_steps=0,Adam_step_audit_passed=audit,
        inactive_actor_parameter_values=sum(named['actor'][n].numel() for n in inactive))
    assert all(torch.isfinite(p).all() for part in named for p in named[part].values())
    return metrics,records
