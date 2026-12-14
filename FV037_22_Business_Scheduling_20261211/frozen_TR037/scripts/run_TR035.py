"""TR035 frozen-weight development evaluation, immutable case commits and resume."""
from pathlib import Path
import sys,argparse,json,hashlib,gzip,uuid,os,time,math
P=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(P/'scripts'),str(P/'reference/scripts'),str(P/'reference')]
import numpy as np
import torch
from tr033_adapter import configure,state_hash,make_env,trace_rows,audit_assignments,upstream_integrity
from tr032_adapter import observation_packet,select as legacy_select
from tr035_inference import ActorOnly,local_packet
from tr035_candidates import controller,ForecastCache
from tr023_scenarios import CONDITIONS,ideal_communication,build_case
from ubisched.experiments.evaluation import run_episode
from tr031_io import json_save,csv_save

MODES={'smoke':(3241000,1),'discovery':(3340000,12),'confirmation':(3341000,40)}
VARIANTS=('old3','reserve3','wait4','reserve4')
MODELS=('graph_event_wait','mlp_event_wait')
SEEDS=(11,29,47)
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def fingerprint(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def identities(p):return {k:state_hash(getattr(p,k)) for k in ('actor','critic')}

def load_models(args):
    frozen=json.loads((P/'frozen_checkpoint_hashes.json').read_text());models={};files={}
    for model in MODELS:
        group='TR032' if model.startswith('graph') else 'TR033'
        root=Path(getattr(args,group.lower()+'_output'))
        for seed in SEEDS:
            f=root/f'{model}_seed{seed}/checkpoints/episode_004000.pt'
            key=f'{model}_{seed}' if group=='TR032' else f'{model}_seed{seed}'
            assert sha(f)==frozen[group][key],f'Wrong frozen file: {f}'
            cp=torch.load(f,map_location='cpu',weights_only=True)
            assert cp['trained_episodes']==4000 and cp['seed']==seed and cp['model']==model
            a,p,trainer,_=configure(args.device,model,seed)
            p.actor.load_state_dict(cp['actor'],strict=True);p.critic.load_state_dict(cp['critic'],strict=True)
            assert identities(p)==cp['parameter_hashes']
            for module in (p.actor,p.critic):
                module.eval()
                for param in module.parameters():param.requires_grad_(False)
            models[(model,seed)]=(ActorOnly(p,a),identities(p));files[str(f.resolve())]=sha(f)
    return models,files

def parity(models):
    result=[]
    with ideal_communication():
        for (model,seed),(adapter,_) in models.items():
            for cond in CONDITIONS:
                env=make_env(3241000,3,cond);obs,_=env.reset();steps=0
                while True:
                    old=legacy_select(adapter.policy,adapter.args,env,obs,deterministic=True)
                    assert np.array_equal(old['local'],local_packet(env,obs,adapter.policy.layout))
                    global_view=env.global_view;values=adapter.policy.get_values
                    def forbidden(*a,**k):raise AssertionError('Critic/global input used by Actor-only')
                    env.global_view=forbidden;adapter.policy.get_values=forbidden
                    try:
                        fast=adapter.select_actions(env,obs,greedy=True)
                        again=adapter.select_actions(env,obs,greedy=True)
                    finally:env.global_view=global_view;adapter.policy.get_values=values
                    assert np.array_equal(old['actions'][:,0],fast[2].numpy())
                    assert np.array_equal(old['available'].astype(bool),fast[1].numpy())
                    assert torch.equal(fast[2],again[2])
                    assert np.allclose(old['logprobs'][:,0],fast[3].numpy(),rtol=0,atol=1e-7)
                    obs,_,term,trunc,info=env.step(dict(zip(env.agents,fast[2].tolist())));steps+=1
                    if term or trunc:break
                assert info['status']=='completed' and info['conflicts_total']==0
                result.append(dict(model=model,seed=seed,condition=cond,steps=steps,exact_inputs_masks_actions=True,critic_unused=True,repeated_actions_equal=True))
    return result

def stage_metrics(logs,case,cond):
    tg,_,_=build_case(case,3,cond);tasks={t.subtask_id:t for t in tg.subtasks};parents={t:[] for t in tasks};outgoing=set()
    for e in tg.edges:parents[e.dst_subtask_id].append(e.src_subtask_id);outgoing.add(e.src_subtask_id)
    def required(k):return {k}.union(*(required(v) for v in parents[k]))
    by_id={x['subtask_id']:x for x in logs};on={k:by_id[k]['end_time']<=t.deadline+1e-9 for k,t in tasks.items()}
    sense=[k for k,t in tasks.items() if t.task_type=='sense'];compute=[k for k in tasks if k not in sense];business=[required(k) for k in tasks if k not in outgoing]
    return dict(sensing_on_time_rate=sum(on[k] for k in sense)/len(sense),processing_on_time_rate=sum(on[k] for k in compute)/len(compute),strict_business_on_time_rate=sum(all(on[k] for k in b) for b in business)/len(business))

def arms():
    for model in MODELS:
        for seed in SEEDS:
            for v in VARIANTS:yield model,seed,v
    for v in ('rule_wait3','rule_reserve3','rule_waitreserve4','heft'):yield 'rule',None,v

def evaluate(model,seed,variant,adapter,case,cond,cache):
    env=make_env(case,3,cond);choose=controller(variant,adapter,case,cond,cache);decisions=[]
    def fn(e,o):
        joint,extra=choose(e,o)
        decisions.append(dict(step=e.env._base.steps,time=e.state.now,joint=joint,**extra));return joint
    started=time.perf_counter()
    row=run_episode(env,fn,policy=variant,scenario=cond,scenario_seed=case,train_seed=seed).to_dict()
    row.update(model=model,variant=variant,train_seed=seed,case_seed=case,condition=cond,wall_seconds=time.perf_counter()-started)
    logs=trace_rows(env,{});audited=audit_assignments(logs,case,3,cond)
    for k in ('deadline_met_rate','makespan','total_lateness','total_energy'):assert math.isclose(row[k],audited[k],abs_tol=1e-8)
    assert row['status']=='completed' and row['completion_rate']==1 and row['conflicts']==0
    row.update(stage_metrics(logs,case,cond));row['decisions']=len(decisions)
    return dict(evaluation=row,decisions=decisions,assignments=logs)

def cache_parity(models):
    adapter=models[('graph_event_wait',11)][0];result=[]
    with ideal_communication():
        for cond in CONDITIONS:
            cache=ForecastCache(True)
            a=evaluate('graph_event_wait',11,'reserve4',adapter,3241000,cond,cache)
            b=evaluate('graph_event_wait',11,'reserve4',adapter,3241000,cond,cache)
            c=evaluate('graph_event_wait',11,'reserve4',adapter,3241000,cond,ForecastCache(False))
            assert a['assignments']==b['assignments']==c['assignments']
            def joints(x):return [d['joint'] for d in x['decisions']]
            assert joints(a)==joints(b)==joints(c)
            assert cache.hits>0
            result.append(dict(condition=cond,identical_assignments=True,identical_actions=True,hits=cache.hits,misses=cache.misses))
    return result

def read_part(folder,case,signature):
    marker=folder/f'{case}.commit.json'
    if not marker.exists():return None
    m=json.loads(marker.read_text());assert m['signature']==signature
    assert Path(m['payload']).name==m['payload']
    f=folder/m['payload'];assert sha(f)==m['sha256']
    with gzip.open(f,'rt',encoding='utf-8') as handle:p=json.load(handle)
    assert p['case']==case and p['signature']==signature
    expected={(model,seed,v,c) for model,seed,v in arms() for c in CONDITIONS}
    actual={(e['evaluation']['model'],e['evaluation']['train_seed'],e['evaluation']['variant'],e['evaluation']['condition']) for e in p['episodes']}
    assert actual==expected and len(p['episodes'])==len(expected)
    return p

def save_part(folder,case,signature,episodes,stats):
    f=folder/f'{case}_{uuid.uuid4().hex}.json.gz'
    p=dict(signature=signature,case=case,episodes=episodes,cache=stats)
    with f.open('xb') as raw:
        with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as z:z.write(json.dumps(p,allow_nan=False,separators=(',',':')).encode())
        raw.flush();os.fsync(raw.fileno())
    marker=folder/f'{case}.commit.json'
    with marker.open('x',encoding='utf-8') as h:json.dump(dict(signature=signature,payload=f.name,sha256=sha(f)),h)

def run(args):
    torch.set_num_threads(1)
    if args.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable; no silent CPU fallback')
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True);parts=out/'parts';parts.mkdir(exist_ok=True)
    start,count=MODES[args.mode];models,files=load_models(args)
    sources={f.relative_to(P).as_posix():sha(f) for root in ('scripts','reference','official_mappo') for f in (P/root).rglob('*') if f.suffix in ('.py','.json')}
    cfg=dict(protocol='TR035-fixed-weight-development-v1',mode=args.mode,case_start=start,base_cases=count,conditions=list(CONDITIONS),arms=list(arms()),device=args.device,torch=str(torch.__version__),GPU=torch.cuda.get_device_name(0) if args.device.startswith('cuda') else None,forecast_cache=args.cache,source_hashes=sources,checkpoint_hashes=files,protocol_sha256=sha(P/'PROTOCOL.md'),training_updates=0,formal_test_accessed=False,latency_comparison_valid=not args.cache)
    signature=fingerprint(cfg);cfg['signature']=signature
    if (out/'config.json').exists():assert json.loads((out/'config.json').read_text())==json.loads(json.dumps(cfg)),'Resume configuration differs'
    else:json_save(out/'config.json',cfg)
    if not (out/'implementation_checks.json').exists():
        checks=dict(actor_only=parity(models),cache=cache_parity(models),upstream=upstream_integrity())
        json_save(out/'implementation_checks.json',checks)
    began=time.perf_counter();resumed=0
    with ideal_communication():
        for case in range(start,start+count):
            if read_part(parts,case,signature) is not None:resumed+=1;continue
            episodes=[];stats=[]
            for cond in CONDITIONS:
                cache=ForecastCache(args.cache)
                for model,seed,v in arms():
                    adapter=models[(model,seed)][0] if model!='rule' else None
                    episodes.append(evaluate(model,seed,v,adapter,case,cond,cache))
                stats.append(dict(condition=cond,hits=cache.hits,misses=cache.misses))
            save_part(parts,case,signature,episodes,stats)
            print(args.mode,case,f'{case-start+1}/{count}','elapsed',round(time.perf_counter()-began,1),flush=True)
    rows=[]
    for case in range(start,start+count):rows.extend(e['evaluation'] for e in read_part(parts,case,signature)['episodes'])
    csv_save(out/'evaluation.csv',rows)
    for (model,seed),(adapter,original) in models.items():assert identities(adapter.policy)==original
    assert all(sha(f)==digest for f,digest in files.items())
    json_save(out/'verification.json',dict(finished=True,evaluations=len(rows),expected=count*4*28,base_cases=count,training_updates=0,frozen_models=6,all_weights_unchanged=True,all_assignments_audited=True,final_completion_all_one=True,conflicts_all_zero=True,formal_test_accessed=False,resumed_cases=resumed,invocation_seconds=time.perf_counter()-began,signature=signature))
    print('COMPLETE',len(rows),out,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--mode',choices=MODES,default='smoke');ap.add_argument('--device',default='cuda');ap.add_argument('--tr032-output',required=True);ap.add_argument('--tr033-output',required=True);ap.add_argument('--output',required=True);ap.add_argument('--cache',action='store_true',help='Exact forecast cache; cached timings are not comparable');run(ap.parse_args())
