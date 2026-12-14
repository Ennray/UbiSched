"""TR036 complete-plan retention, frozen weights, new development samples only."""
from pathlib import Path
import sys,argparse,json,hashlib,gzip,time,copy,math,multiprocessing
from concurrent.futures import ProcessPoolExecutor,as_completed
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'scripts'))
import torch
import run_TR035 as core
from tr035_candidates import controller as legacy_controller
from tr036_guard import PlanCache,CompletePlanController,replan_controller,state_key
from tr028_heft import StaticHEFT
from tr027_rollout_reference import rank
from tr031_io import json_save,csv_save

MODES={'smoke':(3241000,1),'discovery':(3540000,12),'confirmation':(3541000,40)}
VARIANTS=('old3','replan4','guard5_edf','guard5')
MODELS=core.MODELS;SEEDS=core.SEEDS;CONDITIONS=core.CONDITIONS
sha=core.sha;fingerprint=core.fingerprint

def arms():
    for model in MODELS:
        for seed in SEEDS:
            for v in VARIANTS:yield model,seed,v
    for v in ('rule_wait3','rule_replan4','rule_guard5_edf','rule_guard5','heft'):yield 'rule',None,v

def evaluate(model,seed,variant,adapter,case,cond,cache,baseline=None):
    env=core.make_env(case,3,cond);guard=None;started=time.perf_counter()
    if variant in ('old3','rule_wait3'):
        choose=legacy_controller(variant,adapter,case,cond,cache)
    elif variant in ('replan4','rule_replan4'):choose=replan_controller(adapter,case,cond,cache)
    elif variant in ('guard5','rule_guard5','guard5_edf','rule_guard5_edf'):
        assert baseline is not None
        guard=CompletePlanController(adapter,case,cond,cache,baseline['plan'],use_base=not variant.endswith('_edf'));choose=guard
    elif variant=='heft':
        heft=StaticHEFT()
        def choose(e,o):return heft(e,o),dict(selected='heft',candidates=[])
    else:raise ValueError(variant)
    decisions=[]
    def fn(e,o):
        before=state_key(e);t=time.perf_counter();joint,extra=choose(e,o)
        used=[]
        for a,act in joint.items():
            assert o[a]['action_mask'][act]
            if act!=e.noop_index:used.append(o[a]['action_labels'][act][0])
        assert len(set(used))==len(used)
        decisions.append(dict(step=e.env._base.steps,state=before,time=e.state.now,joint=joint,**extra,measured_seconds=time.perf_counter()-t));return joint
    row=core.run_episode(env,fn,policy=variant,scenario=cond,scenario_seed=case,train_seed=seed).to_dict()
    row.update(model=model,variant=variant,train_seed=seed,case_seed=case,condition=cond,wall_seconds=time.perf_counter()-started)
    logs=core.trace_rows(env,{});a=core.audit_assignments(logs,case,3,cond)
    for k in ('deadline_met_rate','makespan','total_lateness','total_energy'):assert math.isclose(row[k],a[k],abs_tol=1e-8)
    assert row['status']=='completed' and row['completion_rate']==1 and row['conflicts']==0
    row.update(core.stage_metrics(logs,case,cond));row['decisions']=len(decisions)
    metrics={k:row[k] for k in ('completion_rate','deadline_met_rate','total_lateness','makespan','total_energy')}
    if guard:
        assert not guard.incumbent['steps'] and rank(metrics)>=rank(guard.baseline)
        for k,v in metrics.items():assert math.isclose(v,guard.incumbent['metrics'][k],abs_tol=1e-8),(k,v,guard.incumbent['metrics'][k])
        assert row['total_energy']<=guard.energy_cap+1e-8
        row.update(accepted_complete_plans=guard.accepted,baseline_initial_seconds=baseline['evaluation']['wall_seconds'],inclusive_compute_seconds=row['wall_seconds']+baseline['evaluation']['wall_seconds'],per_case_rank_not_worse=True)
    plan=dict(metrics=metrics,steps=[dict(state=d['state'],time=d['time'],joint=d['joint']) for d in decisions])
    return dict(evaluation=row,decisions=decisions,assignments=logs,plan=plan)

def read_part(folder,case,signature):
    marker=folder/f'{case}.commit.json'
    if not marker.exists():return None
    m=json.loads(marker.read_text());assert m['signature']==signature and Path(m['payload']).name==m['payload']
    f=folder/m['payload'];assert sha(f)==m['sha256']
    with gzip.open(f,'rt',encoding='utf-8') as h:p=json.load(h)
    assert p['case']==case and p['signature']==signature
    actual={(r['evaluation']['model'],r['evaluation']['train_seed'],r['evaluation']['variant'],r['evaluation']['condition']) for r in p['episodes']}
    expected={(m,s,v,c) for m,s,v in arms() for c in CONDITIONS}
    assert actual==expected and len(p['episodes'])==len(expected)
    return p

def cache_parity(models):
    adapter=models[('graph_event_wait',11)][0];results=[]
    with core.ideal_communication():
        for cond in CONDITIONS:
            cache=PlanCache(True);base=evaluate('graph_event_wait',11,'old3',adapter,3241000,cond,cache)
            a=evaluate('graph_event_wait',11,'guard5',adapter,3241000,cond,cache,base)
            b=evaluate('graph_event_wait',11,'guard5',adapter,3241000,cond,cache,base)
            c=evaluate('graph_event_wait',11,'guard5',adapter,3241000,cond,PlanCache(False),base)
            assert a['assignments']==b['assignments']==c['assignments']
            assert a['plan']['steps']==b['plan']['steps']==c['plan']['steps'] and cache.hits>0
            results.append(dict(condition=cond,identical_plans_and_assignments=True,hits=cache.hits,misses=cache.misses))
    return results

def evaluate_case(case,models,enabled):
    episodes=[];stats=[]
    with core.ideal_communication():
        for cond in CONDITIONS:
            cache=PlanCache(enabled);baselines={}
            for model,seed,v in arms():
                adapter=models[(model,seed)][0] if model!='rule' else None
                e=evaluate(model,seed,v,adapter,case,cond,cache,baselines.get((model,seed)))
                if v in ('old3','rule_wait3'):baselines[(model,seed)]=e
                episodes.append(e)
            stats.append(dict(condition=cond,hits=cache.hits,misses=cache.misses))
    for _,(adapter,original) in models.items():assert core.identities(adapter.policy)==original
    return episodes,stats

_WORKER_MODELS=None
def worker_init(args):
    global _WORKER_MODELS
    torch.set_num_threads(1);_WORKER_MODELS,_=core.load_models(args)
def worker_case(case,enabled):return case,evaluate_case(case,_WORKER_MODELS,enabled)

def run(args):
    torch.set_num_threads(1)
    if args.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable; no CPU fallback')
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True);parts=out/'parts';parts.mkdir(exist_ok=True)
    start,count=MODES[args.mode];models,files=core.load_models(args)
    sources={f.relative_to(P).as_posix():sha(f) for root in ('scripts','reference','official_mappo') for f in (P/root).rglob('*') if f.suffix in ('.py','.json')}
    cfg=dict(protocol='TR036-complete-plan-retention-v2',mode=args.mode,case_start=start,base_cases=count,conditions=list(CONDITIONS),arms=list(arms()),device=args.device,torch=str(torch.__version__),GPU=torch.cuda.get_device_name(0) if args.device.startswith('cuda') else None,workers=args.workers,forecast_cache=args.cache,source_hashes=sources,checkpoint_hashes=files,protocol_sha256=sha(P/'PROTOCOL.md'),energy_fraction=.03,training_updates=0,formal_test_accessed=False,latency_comparison_valid=not args.cache and args.workers==1)
    signature=fingerprint(cfg);cfg['signature']=signature
    if (out/'config.json').exists():assert json.loads((out/'config.json').read_text())==json.loads(json.dumps(cfg)),'Resume configuration differs'
    else:json_save(out/'config.json',cfg)
    if not (out/'implementation_checks.json').exists():json_save(out/'implementation_checks.json',dict(actor_only=core.parity(models),cache=cache_parity(models),upstream=core.upstream_integrity()))
    began=time.perf_counter();resumed=0
    pending=[]
    for case in range(start,start+count):
        if read_part(parts,case,signature) is not None:resumed+=1
        else:pending.append(case)
    completed=resumed
    def commit(case,payload):
        nonlocal completed
        episodes,stats=payload;core.save_part(parts,case,signature,episodes,stats);completed+=1
        print(args.mode,case,f'{completed}/{count}','elapsed',round(time.perf_counter()-began,1),flush=True)
    if args.workers==1:
        for case in pending:commit(case,evaluate_case(case,models,args.cache))
    elif pending:
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn'),initializer=worker_init,initargs=(args,)) as pool:
            futures=[pool.submit(worker_case,case,args.cache) for case in pending]
            for future in as_completed(futures):
                case,payload=future.result();commit(case,payload)
    rows=[e['evaluation'] for case in range(start,start+count) for e in read_part(parts,case,signature)['episodes']]
    csv_save(out/'evaluation.csv',rows)
    for (model,seed),(adapter,original) in models.items():assert core.identities(adapter.policy)==original
    assert all(sha(f)==digest for f,digest in files.items())
    json_save(out/'verification.json',dict(finished=True,evaluations=len(rows),expected=count*4*29,base_cases=count,training_updates=0,frozen_models=6,all_weights_unchanged=True,all_assignments_audited=True,per_case_guard_not_worse=True,per_case_energy_cap_obeyed=True,formal_test_accessed=False,resumed_cases=resumed,invocation_seconds=time.perf_counter()-began,signature=signature))
    print('COMPLETE',len(rows),out,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--mode',choices=MODES,default='smoke');ap.add_argument('--device',default='cuda');ap.add_argument('--tr032-output',required=True);ap.add_argument('--tr033-output',required=True);ap.add_argument('--output',required=True);ap.add_argument('--cache',action='store_true');ap.add_argument('--workers',type=int,choices=range(1,9),default=1);run(ap.parse_args())
