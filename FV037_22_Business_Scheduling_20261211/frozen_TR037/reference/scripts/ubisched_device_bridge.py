"""Device adapter for a short benchmark; original simulator and PPO stay intact."""
import torch
from torch import nn

def move_tree(value,device):
    if isinstance(value,torch.Tensor):return value.to(device)
    if isinstance(value,dict):return {k:move_tree(v,device) for k,v in value.items()}
    if isinstance(value,tuple):return tuple(move_tree(v,device) for v in value)
    if isinstance(value,list):return [move_tree(v,device) for v in value]
    return value

class DeviceBridge(nn.Module):
    def __init__(self,module,device):
        super().__init__();self.module=module.to(device);self.device=torch.device(device)
    def forward(self,*args,**kwargs):
        return self.module(*move_tree(args,self.device),**move_tree(kwargs,self.device)).to('cpu')

def unwrap(module):return module.module if isinstance(module,DeviceBridge) else module

def attach(algo,device):
    assert not algo.optimizer.state,'Attach before the first optimizer step'
    algo.actor=DeviceBridge(algo.actor,device);algo.critic=DeviceBridge(algo.critic,device)
    algo.optimizer=torch.optim.Adam(list(algo.actor.parameters())+list(algo.critic.parameters()),lr=.0003)
    return algo

def digest(algo):
    from tr023_models import state_digest
    return {part:state_digest(unwrap(getattr(algo,part)).state_dict()) for part in ('actor','critic')}

def sync(device):
    if str(device).startswith('cuda'):torch.cuda.synchronize()

def update(algo,episodes):
    from tr023_ppo_update import update_advantage_mode
    metrics,records=update_advantage_mode(algo,episodes,epochs=2,normalize=False,separate_clip=False)
    assert all(r['raw_advantage']==r['applied_advantage'] for r in records)
    inactive=0
    for part in ('actor','critic'):
        for name,p in unwrap(getattr(algo,part)).named_parameters():
            # Adam holds these same parameters, despite the wrapper namespace.
            state=algo.optimizer.state.get(p,{})
            if part=='actor' and algo.tr023_variant=='message_off' and name.startswith('message_mlp.'):
                assert p.grad is None and not state;inactive+=p.numel()
            else:assert float(state['step'])==2
            assert bool(torch.isfinite(p).all())
    assert inactive==(3136 if algo.tr023_variant=='message_off' else 0)
    return dict(**metrics,inactive_actor_parameter_values=inactive,active_parameter_Adam_steps=2,raw_GAE_checked=True)
