"""Explicit 32-to-48-slot Actor transfer; Critic and optimizers start anew."""
import hashlib,torch
from frozen_paths import ROOT

def extend_state(source,current):
    if source.keys()!=current.keys():raise ValueError('Actor parameter names differ')
    changes=[];result={}
    for key,value in current.items():
        old=source[key]
        if old.shape==value.shape:result[key]=old.clone();continue
        target=torch.zeros_like(value)
        if key=='network.task_slots' and old.ndim==2 and old.shape[1]==value.shape[1] and old.shape[0]<value.shape[0]:
            target[:old.shape[0]]=old
        elif key=='network.adjacency_projection.weight' and old.ndim==2 and old.shape[0]==value.shape[0] and old.shape[1]<value.shape[1]:
            target[:,:old.shape[1]]=old
        else:raise ValueError('Unsupported Actor shape change: '+key)
        result[key]=target;changes.append(dict(name=key,old_shape=list(old.shape),new_shape=list(value.shape),new_entries_zero=True))
    return result,changes

def load_actor(actor,config):
    meta=config['warmstart'];path=ROOT/meta['file']
    if hashlib.sha256(path.read_bytes()).hexdigest()!=meta['sha256']:raise ValueError('Source checkpoint digest differs')
    cp=torch.load(path,map_location='cpu',weights_only=True)
    if cp.get('schema')!=meta['source_schema'] or cp.get('workflow_sha256')!=meta['source_workflow_sha256'] or cp.get('adaptation_episodes')!=meta['source_episode']:raise ValueError('Source checkpoint contract differs')
    state,changes=extend_state(cp['actor'],actor.state_dict());actor.load_state_dict(state,strict=True)
    return dict(enabled=True,source_sha256=meta['sha256'],source_adaptation_episodes=meta['source_episode'],source_checkpoint_schema=cp['schema'],extended_parameters=changes,
        critic_optimizer_valuenorm_reinitialized=True,scope='Initialization only; no claim the FV031 model is already trained for the 22-business workload')
