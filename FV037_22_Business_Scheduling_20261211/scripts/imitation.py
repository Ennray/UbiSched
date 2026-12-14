"""Supervised warmup from search of published work; labels are not an official dataset."""
import copy,hashlib,time
import numpy as np
import torch
from civil_env import CONFIG,make_env,audit
from tr023_scenarios import ideal_communication
from tr032_adapter import observation_packet

def dataset(policy,case_seeds,rule):
    xs=[];masks=[];labels=[];cases=[]
    for seed in case_seeds:
        with ideal_communication():
            env=make_env(seed);obs,_=env.reset()
            while True:
                joint=rule(env,obs,CONFIG['imitation']['teacher'])
                local,_=observation_packet(env,obs,policy.layout)
                available=np.asarray([obs[o]['action_mask'] for o in env.agents],np.float32)
                claimed=set()
                for i,owner in enumerate(env.agents):
                    for tid in claimed:available[i,tid*env.max_resources_per_uav:(tid+1)*env.max_resources_per_uav]=0
                    action=int(joint[owner])
                    if not available[i,action]:raise ValueError('Expert label is illegal under conditional mask')
                    if available[i].sum()>1:xs.append(local[i].copy());masks.append(available[i].copy());labels.append(action)
                    if action!=env.noop_index:claimed.add(action//env.max_resources_per_uav)
                obs,_,term,trunc,info=env.step(joint)
                if term or trunc:break
            if info['status']!='completed':raise ValueError('Teacher failed full workflow')
            audit(env);cases.append(seed)
            if len(cases)%8==0 or len(cases)==len(case_seeds):print('TEACHER',len(cases),'/',len(case_seeds),'choice_rows',len(labels),flush=True)
    if not labels:raise ValueError('No genuine expert choices')
    return dict(x=np.asarray(xs,np.float32),mask=np.asarray(masks,np.float32),y=np.asarray(labels,np.int64),cases=cases)

def supervised_metrics(actor,data,batch_size=256):
    total_loss=0.;correct=0;actor.eval()
    with torch.no_grad():
        for begin in range(0,len(data['y']),batch_size):
            sl=slice(begin,begin+batch_size);y=torch.as_tensor(data['y'][sl],device=actor.device).long()
            dist=actor.distribution(actor.logits(data['x'][sl]),data['mask'][sl])
            total_loss+=float((-dist.log_probs(y[:,None])).sum().item());correct+=int((dist.mode().reshape(-1)==y).sum().item())
    return dict(cross_entropy=total_loss/len(data['y']),expert_action_agreement=correct/len(data['y']),choice_rows=len(data['y']))

def initialize(policy,train_cases,validation_cases,rule,epochs,batch_size,lr,callback=None):
    start=time.monotonic();train=dataset(policy,train_cases,rule);val=dataset(policy,validation_cases,rule)
    actor=policy.actor;initial=supervised_metrics(actor,val,batch_size);best=initial['cross_entropy'];selected=0
    best_state=copy.deepcopy(actor.state_dict());optimizer=torch.optim.Adam(actor.parameters(),lr=lr);rng=np.random.default_rng(73131);progress=[]
    for ep in range(1,epochs+1):
        actor.train();order=rng.permutation(len(train['y']));loss_total=0.
        for begin in range(0,len(order),batch_size):
            indices=order[begin:begin+batch_size];y=torch.as_tensor(train['y'][indices],device=actor.device).long()
            dist=actor.distribution(actor.logits(train['x'][indices]),train['mask'][indices]);loss=-dist.log_probs(y[:,None]).mean()
            if not bool(torch.isfinite(loss)):raise ValueError('Non-finite imitation loss')
            optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(actor.parameters(),10.);optimizer.step();loss_total+=float(loss.item())*len(indices)
        scores=supervised_metrics(actor,val,batch_size)
        if scores['cross_entropy']<best:best=scores['cross_entropy'];selected=ep;best_state=copy.deepcopy(actor.state_dict())
        progress.append(dict(epoch=ep,train_loss=loss_total/len(order),validation=scores))
        if ep%4==0 or ep==epochs:print('IMITATION',ep,'/',epochs,'validation_CE',round(scores['cross_entropy'],5),'action_agreement',round(scores['expert_action_agreement'],4),flush=True)
    actor.load_state_dict(best_state,strict=True);actor.eval()
    report=dict(selected_epoch=selected,initial_validation=initial,final_validation=supervised_metrics(actor,val,batch_size),progress=progress,
        train_case_ids=train['cases'],validation_case_ids=val['cases'],train_choice_rows=len(train['y']),
        train_label_sha256=hashlib.sha256(train['y'].tobytes()).hexdigest(),validation_label_sha256=hashlib.sha256(val['y'].tobytes()).hexdigest(),
        teacher=CONFIG['imitation']['teacher'],official_dataset=False,hidden_future_jobs_used=False,wall_s=time.monotonic()-start)
    if callback:callback(report)
    return report
