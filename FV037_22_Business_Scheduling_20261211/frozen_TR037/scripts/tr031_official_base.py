"""Environment adapter only; upstream MAPPO network/trainer/buffer are unmodified."""
from pathlib import Path
import sys,json,hashlib,copy
import numpy as np
import torch
PACK=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PACK/'official_mappo'),str(PACK/'reference/scripts'),str(PACK/'reference')]
from onpolicy.config import get_config
from onpolicy.algorithms.r_mappo.algorithm.rMAPPOPolicy import R_MAPPOPolicy
from onpolicy.algorithms.r_mappo.r_mappo import R_MAPPO
from onpolicy.utils.shared_buffer import SharedReplayBuffer
from tr024_views import make_env
from tr023_trace_audit import audit_assignments,trace_rows

class Box:
 def __init__(self,shape):self.shape=shape
class Discrete:
 def __init__(self,n):self.n=n

def upstream_integrity():
 p=PACK/'official_mappo';provenance=json.loads((p/'PROVENANCE.json').read_text());records=[]
 for meta in provenance['files']:
  b=(p/meta['path']).read_bytes();blob=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest();assert blob==meta['blob_sha'],meta['path'];records.append(dict(path=meta['path'],sha256=hashlib.sha256(b).hexdigest(),blob_sha=blob))
 assert Path(sys.modules['onpolicy.algorithms.r_mappo.r_mappo'].__file__).resolve().is_relative_to(p.resolve())
 return dict(commit=provenance['commit'],files=records,unmodified=True)

def configure(device):
 args=get_config().parse_args([]);args.algorithm_name='mappo';args.env_name='UbiSched3';args.n_rollout_threads=1;args.n_eval_rollout_threads=1;args.n_training_threads=1;args.episode_length=1;args.use_recurrent_policy=False;args.use_naive_recurrent_policy=False;args.use_wandb=False
 # All optimizer/network defaults are retained from the author's config.
 # Explicitly document 64 hidden units, ReLU, input/hidden LayerNorm, ValueNorm,
 # 15 PPO epochs, one minibatch, lr=5e-4, max_grad_norm=10, value_loss_coef=1.
 env=make_env(2949000,3);obs,_=env.reset();local=np.asarray([env.local_vector(obs[a]) for a in env.agents],np.float32);global_state=np.asarray(env.global_view(obs),np.float32)
 policy=R_MAPPOPolicy(args,Box((local.shape[1],)),Box((len(global_state),)),Discrete(env.action_dim),device=torch.device(device));trainer=R_MAPPO(args,policy,device=torch.device(device))
 return args,policy,trainer,(local.shape[1],len(global_state),env.action_dim)

def features(env,obs):
 local=np.asarray([env.local_vector(obs[a]) for a in env.agents],np.float32)
 share=np.repeat(np.asarray(env.global_view(obs),np.float32)[None,:],len(env.agents),axis=0)
 return local,share

def select(policy,args,env,obs,*,deterministic=False,first=False):
 local,share=features(env,obs);n=len(env.agents);available=np.asarray([obs[a]['action_mask'] for a in env.agents],np.float32)
 hidden=np.zeros((n,args.recurrent_N,args.hidden_size),np.float32);masks=np.full((n,1),0. if first else 1.,np.float32);eligible=[i for i in range(n) if available[i,:-1].any()];last=eligible[-1] if eligible else None;claimed=set();assigned=False;actions=[];logprobs=[]
 with torch.no_grad():
  for idx in range(n):
   for task in claimed:available[idx,task*env.max_resources_per_uav:(task+1)*env.max_resources_per_uav]=0
   if not assigned and idx==last and available[idx,:-1].any():available[idx,-1]=0
   assert available[idx].any()
   a,lp,_=policy.actor(local[idx:idx+1],hidden[idx:idx+1],masks[idx:idx+1],available[idx:idx+1],deterministic)
   act=int(a.item());assert available[idx,act];actions.append(act);logprobs.append(float(lp.item()))
   if act!=env.noop_index:assigned=True;claimed.add(act//env.max_resources_per_uav)
  values=policy.get_values(share,hidden,masks).detach().cpu().numpy()
 return dict(local=local,share=share,available=available,actions=np.asarray(actions,np.float32)[:,None],logprobs=np.asarray(logprobs,np.float32)[:,None],values=values,masks=masks)

def episode(policy,args,case,condition,*,deterministic=False):
 env=make_env(case,3,condition);obs,_=env.reset();records=[];reward_sum=0.;info=None
 while True:
  step=select(policy,args,env,obs,deterministic=deterministic,first=not records);joint=dict(zip(env.agents,step['actions'][:,0].astype(int).tolist()));obs,reward,terminated,truncated,info=env.step(joint)
  step.update(reward=float(reward),done=bool(terminated or truncated));records.append(step);reward_sum+=reward
  if terminated or truncated:break
 assert info['status']=='completed' and info['completion_rate']==1 and info['conflicts_total']==0
 audit=audit_assignments(trace_rows(env,{}),case,3,condition)
 return records,dict(case_seed=case,condition=condition,reward=reward_sum,completion_rate=1.,conflicts=0,steps=len(records),**audit)

def make_buffer(args,trainer,episodes,dims):
 records=[s for e in episodes for s in e];a=copy.copy(args);a.episode_length=len(records);local_dim,share_dim,actions=dims
 buffer=SharedReplayBuffer(a,3,Box((local_dim,)),Box((share_dim,)),Discrete(actions))
 for t,s in enumerate(records):
  buffer.obs[t,0]=s['local'];buffer.share_obs[t,0]=s['share'];buffer.actions[t,0]=s['actions'];buffer.action_log_probs[t,0]=s['logprobs'];buffer.value_preds[t,0]=s['values'];buffer.rewards[t,0,:,0]=s['reward'];buffer.available_actions[t,0]=s['available'];buffer.masks[t,0]=s['masks'];buffer.masks[t+1,0]=0. if s['done'] else 1.
 assert records[-1]['done']
 buffer.compute_returns(np.zeros((1,3,1),np.float32),trainer.value_normalizer)
 # Reconstruct GAE on each episode without crossing terminal boundaries.
 values=trainer.value_normalizer.denormalize(buffer.value_preds[:-1]);expected=np.zeros_like(buffer.returns[:-1]);gae=np.zeros((1,3,1),np.float32);next_value=np.zeros((1,3,1),np.float32)
 for t in range(len(records)-1,-1,-1):
  end=buffer.masks[t+1];delta=buffer.rewards[t]+args.gamma*next_value*end-values[t];gae=delta+args.gamma*args.gae_lambda*end*gae;expected[t]=gae+values[t];next_value=values[t]
 assert np.allclose(expected,buffer.returns[:-1],atol=3e-5,rtol=1e-6)
 flat=lambda x:x[:-1].reshape(-1,*x.shape[3:])
 with torch.no_grad():
  _,lp,_=trainer.policy.evaluate_actions(flat(buffer.share_obs),flat(buffer.obs),flat(buffer.rnn_states),flat(buffer.rnn_states_critic),buffer.actions.reshape(-1,1),flat(buffer.masks),flat(buffer.available_actions),flat(buffer.active_masks))
 err=float(np.max(np.abs(lp.cpu().numpy()-buffer.action_log_probs.reshape(-1,1))));assert err<=(1e-3 if trainer.device.type=='cuda' else 2e-5),err
 return buffer,dict(raw_step_records=len(records),agent_samples=len(records)*3,terminal_boundaries=sum(s['done'] for s in records),GAE_recomputed=True,logprob_replay_max_error=err)

def state_hash(module):
 h=hashlib.sha256()
 for k,v in sorted(module.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
