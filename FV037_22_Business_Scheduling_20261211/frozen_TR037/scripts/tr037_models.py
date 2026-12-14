"""Load the twelve reviewed checkpoints. No trainer or Actor is modified."""
from pathlib import Path
import json
import numpy as np
import torch
import run_TR036 as frozen
from tr033_adapter import configure,base
from tr032_adapter import select as common_select
from tr035_inference import ActorOnly

P=Path(__file__).resolve().parents[1]
FAMILIES=('graph_event_wait','mlp_event_wait','transformer_event_wait','official_mappo')
SEEDS=(11,29,47)

class OfficialActorOnly:
    def __init__(self,policy,args):self.policy=policy;self.args=args
    @torch.no_grad()
    def select_actions(self,env,obs,greedy=False):
        assert greedy
        local=np.asarray([env.local_vector(obs[a]) for a in env.agents],np.float32)
        n=len(env.agents);a=self.args;p=self.policy
        available=np.asarray([obs[k]['action_mask'] for k in env.agents],np.float32)
        hidden=np.zeros((n,a.recurrent_N,a.hidden_size),np.float32);masks=np.ones((n,1),np.float32)
        eligible=[i for i in range(n) if available[i,:-1].any()];last=eligible[-1] if eligible else None
        claimed=set();assigned=False;actions=[];logprobs=[]
        for i in range(n):
            for task in claimed:available[i,task*env.max_resources_per_uav:(task+1)*env.max_resources_per_uav]=0
            if not assigned and i==last and available[i,:-1].any():available[i,-1]=0
            act,lp,_=p.actor(local[i:i+1],hidden[i:i+1],masks[i:i+1],available[i:i+1],True)
            act=int(act.item());assert available[i,act];actions.append(act);logprobs.append(float(lp.item()))
            if act!=env.noop_index:assigned=True;claimed.add(act//env.max_resources_per_uav)
        return torch.from_numpy(local),torch.from_numpy(available).bool(),torch.tensor(actions),torch.tensor(logprobs)

def specs():
    known=json.loads((P/'frozen_checkpoint_hashes.json').read_text());out=[]
    for model in FAMILIES:
        group='TR029' if model=='official_mappo' else ('TR032' if model.startswith('graph') else 'TR033')
        for seed in SEEDS:
            key=str(seed) if group=='TR029' else (f'{model}_{seed}' if group=='TR032' else f'{model}_seed{seed}')
            rel=f'{group}/{model}_seed{seed}/'+('episode_004000.pt' if group=='TR029' else 'checkpoints/episode_004000.pt')
            out.append(dict(model=model,seed=seed,group=group,relative_path=rel,sha256=known[group][key]))
    return out

def load_models(args):
    models={};files={};root=Path(args.checkpoint_root).resolve()
    for s in specs():
        f=root/s['relative_path'];assert frozen.sha(f)==s['sha256'],f'Wrong checkpoint: {f}'
        cp=torch.load(f,map_location='cpu',weights_only=True)
        assert cp['seed']==s['seed'] and cp['trained_episodes']==4000
        if s['model']=='official_mappo':a,p,t,_=base.configure(args.device)
        else:
            assert cp['model']==s['model'];a,p,t,_=configure(args.device,s['model'],s['seed'])
        p.actor.load_state_dict(cp['actor'],strict=True);p.critic.load_state_dict(cp['critic'],strict=True)
        assert frozen.core.identities(p)==cp['parameter_hashes']
        for module in (p.actor,p.critic):
            module.eval()
            for param in module.parameters():param.requires_grad_(False)
        assert next(p.actor.parameters()).is_cuda==args.device.startswith('cuda')
        adapter=OfficialActorOnly(p,a) if s['model']=='official_mappo' else ActorOnly(p,a)
        models[s['model'],s['seed']]=(adapter,frozen.core.identities(p));files[str(f)]=s['sha256']
    return models,files

def parity(models):
    rows=[]
    with frozen.core.ideal_communication():
        for (model,seed),(adapter,_) in models.items():
            for cond in frozen.CONDITIONS:
                env=frozen.core.make_env(3241000,3,cond);obs,_=env.reset();steps=0
                while True:
                    old=(base.select(adapter.policy,adapter.args,env,obs,deterministic=True) if model=='official_mappo' else common_select(adapter.policy,adapter.args,env,obs,deterministic=True))
                    values=adapter.policy.get_values;global_view=env.global_view
                    def forbidden(*a,**k):raise AssertionError('Critic used during Actor-only inference')
                    adapter.policy.get_values=forbidden;env.global_view=forbidden
                    try:
                        fast=adapter.select_actions(env,obs,greedy=True)
                        again=adapter.select_actions(env,obs,greedy=True)
                    finally:adapter.policy.get_values=values;env.global_view=global_view
                    assert np.array_equal(fast[0].numpy(),old['local'])
                    assert np.array_equal(fast[1].numpy(),old['available'].astype(bool))
                    assert np.array_equal(fast[2].numpy(),old['actions'][:,0]) and torch.equal(fast[2],again[2])
                    obs,_,term,trunc,info=env.step(dict(zip(env.agents,fast[2].tolist())));steps+=1
                    if term or trunc:break
                assert info['status']=='completed' and info['conflicts_total']==0
                rows.append(dict(model=model,seed=seed,condition=cond,steps=steps,inputs_masks_actions_exact=True,critic_unused=True,repeated_actions_equal=True))
    return rows
