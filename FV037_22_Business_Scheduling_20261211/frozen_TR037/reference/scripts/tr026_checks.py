"""Control equivalence, paired initialization, parameter-free normalization checks."""
from pathlib import Path
from copy import deepcopy
import random,json
import torch
from tr026_models import create,normalize_critic,seed_training
from tr023_scenarios import ideal_communication
from tr023_models import construct,train_batch
from tr024_views import make_env,sample_episode
from tr024_runtime import update_checked
from ubisched_device_bridge import digest,unwrap

def checks(source,device='cpu'):
 torch.set_num_threads(1);rows=[]
 with ideal_communication():
  for n in (5,10):
   control,cid=create(source,n,11,'original_critic',device);normalized,nid=create(source,n,11,'normalized_critic',device)
   assert digest(control)==digest(normalized)
   assert cid['actor_parameters']==nid['actor_parameters'] and cid['critic_parameters']==nid['critic_parameters']
   assert len(list(unwrap(normalized.critic).modules()))>len(list(unwrap(control.critic).modules()))
   # Critic change must leave frozen Actor behavior identical.
   batches=[]
   for algo in (control,normalized):
    seed_training(11);env=make_env(2439000,n);batches.append(sample_episode(algo,env))
   assert len(batches[0].transitions)==len(batches[1].transitions)
   for a,b in zip(batches[0].transitions,batches[1].transitions):
    assert torch.equal(a.actions,b.actions) and torch.equal(a.masks,b.masks)
    assert torch.equal(a.old_logprobs,b.old_logprobs) and a.reward==b.reward
   # Saved input tensors exactly equal; forward differs only in the Critic.
   assert all(torch.equal(a.global_state,b.global_state) for a,b in zip(batches[0].transitions,batches[1].transitions))
   before=digest(control);metrics,audits=update_checked(control,[deepcopy(batches[0]) for _ in range(4)])
   assert before['actor']!=digest(control)['actor'] and before['critic']!=digest(control)['critic']
   assert metrics['active_parameter_Adam_steps']==2
   rows.append(dict(n_agents=n,paired_initial_parameters=True,equal_parameter_counts=True,
    frozen_actor_actions_equal=True,unchanged_state_and_reward=True,raw_GAE=True,actual_optimizer_update=True))
  # CPU control is tensor-for-tensor equal to the previously verified PPO update.
  a,_=create(source,10,11,'original_critic','cpu');b,_=create(source,10,11,'original_critic','cpu')
  seed_training(11);episodes=[sample_episode(a,make_env(2439100+i,10,c)) for i,c in enumerate(('normal','task_load','tight_deadline','sensor_unavailable'))]
  train_batch(a,deepcopy(episodes),audit=True);update_checked(b,deepcopy(episodes))
  assert digest(a)==digest(b)
 return dict(passed=True,device=device,checks=rows,control_PPO_equal_to_TR023=True)

if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--source-output',required=True);ap.add_argument('--output',required=True);ap.add_argument('--device',default='cpu');args=ap.parse_args()
 from tr023_support import atomic_json
 result=checks(args.source_output,args.device);atomic_json(args.output,result);print(json.dumps(result))
