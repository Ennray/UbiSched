"""Development-only fixed-case comparison, never used to select a checkpoint."""
import argparse,json,hashlib
from pathlib import Path
import torch
from civil_train import CONFIG,CONFIG_HASH,SCHEMA,setup,evaluate,save
from comparison_report import build_report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--device',default='cpu',choices=['cpu','cuda'])
    p.add_argument('--output',type=Path,required=True);p.add_argument('--cases',type=int,default=16)
    args=p.parse_args()
    if not 1<=args.cases<=1000:raise ValueError('Invalid cases')
    args.output.mkdir(parents=True,exist_ok=False)
    cp=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if cp['schema']!=SCHEMA or cp['workflow_sha256']!=CONFIG_HASH:raise ValueError('Different checkpoint contract')
    settings,policy,_,_,_=setup(args.device,cp['seed'],cp['architecture'],False)
    policy.actor.load_state_dict(cp['actor'],strict=True);policy.critic.load_state_dict(cp['critic'],strict=True)
    start=CONFIG['case_split']['development_start']+100;seeds=range(start,start+args.cases)
    comparison={'trained_actor':evaluate(policy,settings,seeds)}
    _,initial,_,_,_=setup(args.device,cp['seed'],cp['architecture'],True)
    comparison['initial_network']=evaluate(initial,settings,seeds)
    for method in ['edf','eft']:comparison[method]=evaluate(policy,settings,seeds,method)
    result=dict(methods=comparison,checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        selected_episode=cp['adaptation_episodes'],case_start=start,used_for_checkpoint_selection=False,
        development_only=True,actual_UE_results=False,workflow_sha256=CONFIG_HASH)
    save(args.output/'development_comparison.json',result);save(args.output/'paired_comparison.json',build_report(comparison))
    for name,row in comparison.items():print(name,{k:v for k,v in row.items() if k!='rows'},flush=True)
if __name__=='__main__':main()
