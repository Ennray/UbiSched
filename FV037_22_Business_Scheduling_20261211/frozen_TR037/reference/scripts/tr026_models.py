"""One controlled change: non-affine LayerNorm before each Critic Tanh."""
from pathlib import Path
import random,hashlib
import torch
from torch import nn
from tr023_models import construct,state_digest
from tr023_scenarios import contract,PROFILES
from ubisched_device_bridge import attach,unwrap,digest

ARMS=('original_critic','normalized_critic')

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def normalize_critic(critic):
 assert len(critic.net)==5 and isinstance(critic.net[1],nn.Tanh) and isinstance(critic.net[3],nn.Tanh)
 before={k:v.detach().clone() for k,v in critic.state_dict().items()}
 count=sum(p.numel() for p in critic.parameters())
 for i in (1,3):
  hidden=critic.net[i-1].out_features
  critic.net[i]=nn.Sequential(nn.LayerNorm(hidden,eps=1e-5,elementwise_affine=False),nn.Tanh())
 assert count==sum(p.numel() for p in critic.parameters())
 assert set(before)==set(critic.state_dict())
 assert all(torch.equal(v,critic.state_dict()[k]) for k,v in before.items())
 return critic

def create(source,n,seed,arm,device):
 assert arm in ARMS
 path=Path(source)/f'uav{n}_message_on_seed{seed}'/'episode_000000.pt'
 cp=torch.load(path,map_location='cpu',weights_only=True)
 assert cp['protocol']=='TR023-expanded-development-v1'
 assert (cp['n_agents'],cp['policy'],cp['train_seed'],cp['trained_episodes'])==(n,'message_on',seed,0)
 assert cp['observation_contract']==contract(PROFILES[n])
 algo=construct('message_on',seed,n)
 algo.actor.load_state_dict(cp['actor'],strict=True);algo.critic.load_state_dict(cp['critic'],strict=True)
 expected={k:state_digest(cp[k]) for k in ('actor','critic')}
 assert digest(algo)==expected
 if arm=='normalized_critic':normalize_critic(algo.critic)
 if device!='cpu':attach(algo,device)
 assert digest(algo)==expected
 assert not algo.optimizer.state
 return algo,dict(path=str(path.resolve()),sha256=sha(path),initial_parameter_hashes=expected,
  actor_parameters=sum(p.numel() for p in algo.actor.parameters()),critic_parameters=sum(p.numel() for p in algo.critic.parameters()),
  critic_variant=arm,extra_trainable_parameters=0)

def seed_training(seed):
 random.seed(230000+seed);torch.manual_seed(230000+seed)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(230000+seed)

def activations(algo,episodes):
 states=torch.stack([s.global_state for e in episodes for s in e.transitions])
 critic=unwrap(algo.critic);device=next(critic.parameters()).device;values=[];x=states.to(device)
 with torch.no_grad():
  x=critic.net[0](x);x=critic.net[1](x);values.append(float((x.abs()>.999).float().mean()))
  x=critic.net[2](x);x=critic.net[3](x);values.append(float((x.abs()>.999).float().mean()))
  pred=critic.net[4](x).squeeze(-1)
 return dict(first_hidden_abs_gt_999_fraction=values[0],second_hidden_abs_gt_999_fraction=values[1],
             prediction_std=float(pred.std(unbiased=False)),prediction_mean=float(pred.mean()))
