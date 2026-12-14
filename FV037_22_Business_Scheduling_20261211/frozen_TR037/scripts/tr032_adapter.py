"""Controlled Actor-input ablations with unchanged common PPO and Critic.

The upstream PPO, Critic, ValueNorm and replay buffer remain unmodified.
All Actors consume the exact same packed observation. The two Transformers
both read the adjacency rows and dependency features; G additionally performs
two learned successor-message updates. T keeps the same normalization steps.
"""
import copy,random
import numpy as np
import torch
from torch import nn
import tr031_official_base as base
from onpolicy.algorithms.r_mappo.algorithm.r_actor_critic import R_Actor,R_Critic
from onpolicy.algorithms.utils.distributions import FixedCategorical
from ubisched.algorithms.transformer_mappo import TaskResourceTransformerActor

BASE_MODELS=('mlp','transformer','graph_transformer')
PARENTS={'graph_event_wait':'graph_transformer','graph_no_peer':'graph_transformer','transformer_no_explicit_graph':'transformer'}
MODELS=tuple(PARENTS)
make_env=base.make_env
make_buffer=base.make_buffer
state_hash=base.state_hash
upstream_integrity=base.upstream_integrity
trace_rows=base.trace_rows
audit_assignments=base.audit_assignments

def signed_log(a):
 a=np.asarray(a,dtype=np.float32);return np.sign(a)*np.log1p(np.abs(a))

class Layout:
 def __init__(self,env,obs):
  a=obs[env.agents[0]];T=env.max_tasks;R=env.max_resources_per_uav
  self.shapes=dict(tasks=(T,len(a['task_features'][0])),resources=(R,len(a['resource_features'][0])),pairs=(T,R,len(a['match_features'][0][0])),task_valid=(T,),resource_valid=(R,),urgency=(T,R),context=(2,),dependency_features=(T,4),dependency_matrix=(T,T))
  self.slices={};cursor=0
  for k,shape in self.shapes.items():
   n=int(np.prod(shape));self.slices[k]=(cursor,cursor+n);cursor+=n
  self.size=cursor;self.T=T;self.R=R;self.ablation=None;self.allow_event_wait=False
 def unpack(self,x):return {k:x[:,a:b].reshape(-1,*self.shapes[k]) for k,(a,b) in self.slices.items()}
 def describe(self):return dict(input_ablation=self.ablation,event_guarded_wait=self.allow_event_wait,shapes=self.shapes,slices=self.slices,size=self.size,continuous_preprocessing='signed log1p for tasks, resources and pair features; normalized context, urgency, validity and graph features unchanged')

def observation_packet(env,obs,layout):
 packets=[]
 for agent in env.agents:
  o=obs[agent]
  data=dict(tasks=signed_log(o['task_features']),resources=signed_log(o['resource_features']),pairs=signed_log(o['match_features']),task_valid=np.asarray(o['task_valid'],np.float32),resource_valid=np.asarray(o['resource_valid'],np.float32),urgency=np.asarray(o['urgency_features'],np.float32).reshape(layout.T,layout.R),context=np.asarray([o['agent_index']/max(1,env.max_agents-1),o['time']/1000.],np.float32),dependency_features=np.asarray(o['dependency_features'],np.float32),dependency_matrix=np.asarray(o['dependency_matrix'],np.float32))
  if layout.ablation=='no_peer':data['pairs'][...,7:]=0.
  elif layout.ablation=='no_explicit_graph':
   data['dependency_features'][...]=0.;data['dependency_matrix'][...]=0.
  packets.append(np.concatenate([data[k].reshape(-1) for k in layout.shapes]))
 first=obs[env.agents[0]]
 global_data=np.concatenate([signed_log(env.global_view(obs)),np.asarray(first['dependency_features'],np.float32).reshape(-1),np.asarray(first['dependency_matrix'],np.float32).reshape(-1),np.asarray(first['task_valid'],np.float32)])
 return np.asarray(packets,np.float32),np.repeat(global_data[None,:],len(env.agents),axis=0)

class CommonGraphTransformer(TaskResourceTransformerActor):
 def __init__(self,layout,graph):
  super().__init__(layout.shapes['tasks'][1],layout.shapes['resources'][1],layout.shapes['pairs'][2],layout.T,layout.R,hidden=64,heads=4,layers=1)
  self.graph=graph
  self.dependency_projection=nn.Linear(4,64)
  # Every adjacency entry is an actual input in BOTH T and G. Slot embeddings
  # identify the columns referenced by an adjacency row. This is a new common
  # representation, not an unchanged reproduction of the older TR020 network.
  self.adjacency_projection=nn.Linear(layout.T,64,bias=False)
  self.task_slots=nn.Parameter(torch.empty(layout.T,64));nn.init.normal_(self.task_slots,std=.02)
  self.message_norm=nn.LayerNorm(64)
  nn.init.orthogonal_(self.pair_score[-1].weight,gain=.01);nn.init.zeros_(self.pair_score[-1].bias)
  nn.init.orthogonal_(self.wait_score[-1].weight,gain=.01);nn.init.zeros_(self.wait_score[-1].bias)
  if graph:
   self.message_mlp=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,64))
   # Start G from exactly the same function as T. The additional residual is
   # learned gradually rather than perturbing the initial policy at random.
   nn.init.zeros_(self.message_mlp[-1].weight);nn.init.zeros_(self.message_mlp[-1].bias)
 @staticmethod
 def scaled_features(x):return x  # The identical signed-log preprocessing is already in the packet.
 def _embed_task_nodes(self,tasks,structured,valid):
  adjacency=structured['dependency_matrix']*valid.float().unsqueeze(-1)*valid.float().unsqueeze(-2)
  node=self.task_embedding(tasks)+self.dependency_projection(structured['dependency_features'])+self.adjacency_projection(adjacency)+self.task_slots
  for _ in range(2):
   if self.graph:
    degree=adjacency.sum(-1,keepdim=True);message=torch.bmm(adjacency,node)/degree.clamp_min(1.)
    node=node+self.message_mlp(torch.cat([node,message],-1))*(degree>0).float()
   node=self.message_norm(node)
  return node

class UnifiedActor(nn.Module):
 def __init__(self,args,layout,actions,model,device):
  super().__init__();self.layout=layout;self.model=model;self.device=torch.device(device);self.active_masks=args.use_policy_active_masks
  if model=='mlp':self.network=R_Actor(args,base.Box((layout.size,)),base.Discrete(actions),device=self.device)
  else:self.network=CommonGraphTransformer(layout,model=='graph_transformer')
  self.to(self.device)
 def logits(self,obs):
  x=torch.as_tensor(obs,dtype=torch.float32,device=self.device)
  if self.model=='mlp':return self.network.act.action_out.linear(self.network.base(x))
  return self.network(self.layout.unpack(x))
 def distribution(self,logits,available):
  if available is not None:
   available=torch.as_tensor(available,dtype=torch.bool,device=self.device)
   if not available.any(-1).all():raise ValueError('An Actor row has no available action')
   logits=logits.masked_fill(~available,-1e10)
  return FixedCategorical(logits=logits)
 def forward(self,obs,rnn_states,masks,available_actions=None,deterministic=False):
  d=self.distribution(self.logits(obs),available_actions);a=d.mode() if deterministic else d.sample()
  return a,d.log_probs(a),torch.as_tensor(rnn_states,dtype=torch.float32,device=self.device)
 def evaluate_actions(self,obs,rnn_states,action,masks,available_actions=None,active_masks=None):
  d=self.distribution(self.logits(obs),available_actions);a=torch.as_tensor(action,device=self.device).long();entropy=d.entropy()
  if active_masks is not None and self.active_masks:
   m=torch.as_tensor(active_masks,dtype=torch.float32,device=self.device);entropy=(entropy*m.squeeze(-1)).sum()/m.sum()
  else:entropy=entropy.mean()
  return d.log_probs(a),entropy

def configure(device,model,seed):
 if model not in (*BASE_MODELS,*MODELS):raise ValueError(model)
 architecture=PARENTS.get(model,model)
 args=base.get_config().parse_args([]);args.algorithm_name='mappo';args.env_name='UbiSched3_TR032';args.n_rollout_threads=1;args.n_eval_rollout_threads=1;args.n_training_threads=1;args.episode_length=1;args.use_recurrent_policy=False;args.use_naive_recurrent_policy=False;args.use_wandb=False
 env=make_env(3149000,3);obs,_=env.reset();layout=Layout(env,obs);layout.ablation={'graph_no_peer':'no_peer','transformer_no_explicit_graph':'no_explicit_graph'}.get(model);layout.allow_event_wait=model=='graph_event_wait';local,share=observation_packet(env,obs,layout)
 cuda_devices=[torch.device(device).index or 0] if torch.device(device).type=='cuda' else []
 with torch.random.fork_rng(devices=cuda_devices):
  torch.manual_seed(seed+310310);policy=base.R_MAPPOPolicy(args,base.Box((layout.size,)),base.Box((share.shape[1],)),base.Discrete(env.action_dim),device=torch.device(device))
  # Identical initial Critic for every architecture at a given seed.
  torch.manual_seed(seed+310311);policy.critic=R_Critic(args,base.Box((share.shape[1],)),device=torch.device(device))
  # Identical shared T/G weights; only G appends its message MLP.
  torch.manual_seed(seed+310312);policy.actor=UnifiedActor(args,layout,env.action_dim,architecture,device)
 policy.actor_optimizer=torch.optim.Adam(policy.actor.parameters(),lr=args.lr,eps=args.opti_eps,weight_decay=args.weight_decay)
 policy.critic_optimizer=torch.optim.Adam(policy.critic.parameters(),lr=args.critic_lr,eps=args.opti_eps,weight_decay=args.weight_decay)
 trainer=base.R_MAPPO(args,policy,device=torch.device(device));policy.layout=layout
 return args,policy,trainer,(layout.size,share.shape[1],env.action_dim)

def select(policy,args,env,obs,deterministic=False,first=False):
 local,share=observation_packet(env,obs,policy.layout);n=len(env.agents);available=np.asarray([obs[a]['action_mask'] for a in env.agents],np.float32)
 hidden=np.zeros((n,args.recurrent_N,args.hidden_size),np.float32);masks=np.full((n,1),0. if first else 1.,np.float32)
 eligible=[i for i in range(n) if available[i,:-1].any()];last=eligible[-1] if eligible else None;claimed=set();assigned=False;actions=[];logprobs=[]
 can_wait_for_event=policy.layout.allow_event_wait and env.env._base.executor.next_event_time(env.state) is not None
 with torch.no_grad():
  # One batched network forward for all UAVs. Conditional masks and sampling
  # still follow the same fixed UAV order and task-claim semantics as TR029.
  logits=policy.actor.logits(local)
  for i in range(n):
   for task in claimed:available[i,task*env.max_resources_per_uav:(task+1)*env.max_resources_per_uav]=0
   if not can_wait_for_event and not assigned and i==last and available[i,:-1].any():available[i,-1]=0
   d=policy.actor.distribution(logits[i:i+1],available[i:i+1]);a=d.mode() if deterministic else d.sample();act=int(a.item());assert available[i,act]
   actions.append(act);logprobs.append(float(d.log_probs(a).item()))
   if act!=env.noop_index:assigned=True;claimed.add(act//env.max_resources_per_uav)
  values=policy.get_values(share,hidden,masks).cpu().numpy()
 return dict(local=local,share=share,available=available,actions=np.asarray(actions,np.float32)[:,None],logprobs=np.asarray(logprobs,np.float32)[:,None],values=values,masks=masks)

def episode(policy,args,case,condition,deterministic=False):
 env=make_env(case,3,condition);obs,_=env.reset();records=[];total=0.
 while True:
  s=select(policy,args,env,obs,deterministic,not records);obs,reward,term,trunc,info=env.step(dict(zip(env.agents,s['actions'][:,0].astype(int).tolist())))
  s.update(reward=float(reward),done=bool(term or trunc));records.append(s);total+=reward
  if term or trunc:break
 assert info['status']=='completed' and info['completion_rate']==1 and info['conflicts_total']==0
 audit=audit_assignments(trace_rows(env,{}),case,3,condition)
 return records,dict(case_seed=case,condition=condition,reward=total,completion_rate=1.,conflicts=0,steps=len(records),**audit)

class FrozenAdapter:
 def __init__(self,policy,args):self.policy=policy;self.args=args
 def select_actions(self,env,obs,greedy=False):
  s=select(self.policy,self.args,env,obs,deterministic=greedy)
  return torch.from_numpy(s['local']),torch.from_numpy(s['available']).bool(),torch.from_numpy(s['actions'][:,0]).long(),torch.from_numpy(s['logprobs'][:,0])
