"""Actor-only deterministic inference; retain the frozen TR032/33 input semantics."""
import numpy as np
import torch
from tr032_adapter import signed_log

def local_packet(env, obs, layout):
    packets=[]
    for agent in env.agents:
        o=obs[agent]
        data=dict(tasks=signed_log(o['task_features']),resources=signed_log(o['resource_features']),pairs=signed_log(o['match_features']),task_valid=np.asarray(o['task_valid'],np.float32),resource_valid=np.asarray(o['resource_valid'],np.float32),urgency=np.asarray(o['urgency_features'],np.float32).reshape(layout.T,layout.R),context=np.asarray([o['agent_index']/max(1,env.max_agents-1),o['time']/1000.],np.float32),dependency_features=np.asarray(o['dependency_features'],np.float32),dependency_matrix=np.asarray(o['dependency_matrix'],np.float32))
        if layout.ablation=='no_peer':data['pairs'][...,7:]=0.
        elif layout.ablation=='no_explicit_graph':
            data['dependency_features'][...]=0.;data['dependency_matrix'][...]=0.
        packets.append(np.concatenate([data[k].reshape(-1) for k in layout.shapes]))
    return np.asarray(packets,np.float32)

class ActorOnly:
    def __init__(self,policy,args):self.policy=policy;self.args=args
    @torch.no_grad()
    def select_actions(self,env,obs,greedy=False):
        if not greedy:raise ValueError('TR035 is deterministic inference only')
        p=self.policy;local=local_packet(env,obs,p.layout)
        available=np.asarray([obs[a]['action_mask'] for a in env.agents],np.float32)
        eligible=[i for i in range(len(env.agents)) if available[i,:-1].any()]
        last=eligible[-1] if eligible else None;claimed=set();assigned=False;actions=[];logprobs=[]
        can_wait=p.layout.allow_event_wait and env.env._base.executor.next_event_time(env.state) is not None
        logits=p.actor.logits(local)
        for i in range(len(env.agents)):
            for task in claimed:available[i,task*env.max_resources_per_uav:(task+1)*env.max_resources_per_uav]=0
            if not can_wait and not assigned and i==last and available[i,:-1].any():available[i,-1]=0
            d=p.actor.distribution(logits[i:i+1],available[i:i+1]);a=d.mode();act=int(a.item());assert available[i,act]
            actions.append(act);logprobs.append(float(d.log_probs(a).item()))
            if act!=env.noop_index:assigned=True;claimed.add(act//env.max_resources_per_uav)
        return torch.from_numpy(local),torch.from_numpy(available).bool(),torch.tensor(actions),torch.tensor(logprobs)
