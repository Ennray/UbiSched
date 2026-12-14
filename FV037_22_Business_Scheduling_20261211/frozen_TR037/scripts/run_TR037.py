"""Frozen formal comparison plus separate serial cold-cache timing. No training."""
from pathlib import Path
import sys,argparse,json,gzip,time,math,copy,multiprocessing
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor,as_completed
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'scripts'))
import numpy as np
import torch
import run_TR036 as frozen
from tr037_models import FAMILIES,SEEDS,load_models,specs,parity
from tr036_guard import PlanCache,state_key
from tr028_heft import verify_paper_example
from tr023_scenarios import CONDITIONS
from tr024_views import ObservationViewsEnv
from ubisched.experiments.evaluation import choose_rule_actions
from tr031_io import json_save,csv_save

sha=frozen.sha;fingerprint=frozen.fingerprint
MODES={'smoke':(3241000,1),'pilot':(3241000,3),'full':(3360000,500)}
RULES=('earliest_deadline','greedy_score','heft','rule_wait3','rule_replan4','rule_guard5_edf','rule_guard5')
VARIANTS=('original','old3','guard5_edf','guard5')
PRIMARY=('mlp_event_wait/guard5','transformer_event_wait/guard5','official_mappo/guard5','rule/rule_guard5')

def arms(phase):
    for model in FAMILIES:
        for seed in SEEDS:
            for v in VARIANTS:
                if phase=='timing' and v=='guard5_edf':continue
                yield model,seed,v
            if model=='graph_event_wait' and phase=='metrics':yield model,seed,'replan4'
    for v in RULES:
        if phase=='timing' and v in ('rule_replan4','rule_guard5_edf'):continue
        yield 'rule',None,v

def ranges(mode,phase):
    if phase=='metrics':return (*MODES[mode],1)
    return (3760000,10,2) if mode=='full' else (3241000,1,1 if mode=='smoke' else 2)

def verify_frozen_core():
    manifest=json.loads((P/'TR036_SOURCE_MANIFEST.json').read_text())
    for name,digest in manifest.items():assert sha(P/name)==digest,'Frozen TR036 source changed: '+name
    return dict(files=len(manifest),unchanged=True,manifest_sha256=sha(P/'TR036_SOURCE_MANIFEST.json'))

@contextmanager
def observe_work():
    """Observe calls only; frozen scheduling and inner environment stay unchanged."""
    make=frozen.core.make_env;step=ObservationViewsEnv.step
    count=dict(execution_env_steps=0,clone_env_steps=0)
    def marked(*a,**k):
        e=make(*a,**k);e.__dict__['_tr037_real_env']=True;return e
    def counted(self,actions):
        count['execution_env_steps' if self.__dict__.get('_tr037_real_env',False) else 'clone_env_steps']+=1
        return step(self,actions)
    frozen.core.make_env=marked;ObservationViewsEnv.step=counted
    try:yield count
    finally:frozen.core.make_env=make;ObservationViewsEnv.step=step

def eval_raw(model,seed,variant,adapter,case,cond):
    env=frozen.core.make_env(case,3,cond);decisions=[];started=time.perf_counter()
    def choose(e,o):
        before=state_key(e);began=time.perf_counter()
        if variant=='original':joint=dict(zip(e.agents,adapter.select_actions(e,o,greedy=True)[2].tolist()))
        else:joint=choose_rule_actions(e,o,policy=variant)
        used=[]
        for a,act in joint.items():
            assert o[a]['action_mask'][act]
            if act!=e.noop_index:used.append(o[a]['action_labels'][act][0])
        assert len(used)==len(set(used))
        decisions.append(dict(step=e.env._base.steps,state=before,time=e.state.now,joint=joint,selected=variant,candidates=[],measured_seconds=time.perf_counter()-began));return joint
    row=frozen.core.run_episode(env,choose,policy=variant,scenario=cond,scenario_seed=case,train_seed=seed).to_dict()
    row.update(model=model,variant=variant,train_seed=seed,case_seed=case,condition=cond,wall_seconds=time.perf_counter()-started)
    logs=frozen.core.trace_rows(env,{});audit=frozen.core.audit_assignments(logs,case,3,cond)
    for k in ('deadline_met_rate','makespan','total_lateness','total_energy'):assert math.isclose(row[k],audit[k],abs_tol=1e-8)
    assert row['status']=='completed' and row['completion_rate']==1 and row['conflicts']==0
    row.update(frozen.core.stage_metrics(logs,case,cond))
    metrics={k:row[k] for k in ('completion_rate','deadline_met_rate','total_lateness','makespan','total_energy')}
    return dict(evaluation=row,assignments=logs,decisions=decisions,plan=dict(metrics=metrics,steps=[dict(state=d['state'],time=d['time'],joint=d['joint']) for d in decisions]))

def evaluate(model,seed,v,adapter,case,cond,cache,baseline=None):
    if adapter is not None and next(adapter.policy.actor.parameters()).is_cuda:torch.cuda.synchronize()
    with observe_work() as counts:
        e=(eval_raw(model,seed,v,adapter,case,cond) if v in ('original','earliest_deadline','greedy_score') else frozen.evaluate(model,seed,v,adapter,case,cond,cache,baseline))
    if adapter is not None and next(adapter.policy.actor.parameters()).is_cuda:torch.cuda.synchronize()
    r=e['evaluation'];times=[d['measured_seconds'] for d in e['decisions']]
    r.update(method=model+'/'+v,mean_decision_seconds=float(np.mean(times)),p95_decision_seconds=float(np.quantile(times,.95)),max_decision_seconds=max(times),online_decision_seconds=sum(times),**counts)
    r['initial_reference_seconds']=baseline['evaluation']['wall_seconds'] if baseline is not None else 0.
    r['total_algorithm_seconds']=r['wall_seconds']+r['initial_reference_seconds']
    r['initial_reference_simulated_steps']=(baseline['evaluation']['clone_env_steps']+baseline['evaluation']['execution_env_steps']) if baseline is not None else 0
    r['total_simulated_env_steps']=r['clone_env_steps']+r['initial_reference_simulated_steps']
    return e

def evaluate_case(case,models,cfg):
    episodes=[];stats=[];timing=cfg['phase']=='timing'
    with frozen.core.ideal_communication():
        for cond in CONDITIONS:
            for repeat in range(cfg['repeats']):
                shared=PlanCache(not timing);baselines={}
                for model,seed,v in arms(cfg['phase']):
                    adapter=models[model,seed][0] if model!='rule' else None
                    is_guard=v in ('guard5','guard5_edf','rule_guard5','rule_guard5_edf')
                    cache=PlanCache(False) if timing else shared
                    baseline=baselines.get((model,seed)) if is_guard else None
                    if timing and is_guard:
                        base_v='rule_wait3' if model=='rule' else 'old3'
                        baseline=evaluate(model,seed,base_v,adapter,case,cond,cache)
                    e=evaluate(model,seed,v,adapter,case,cond,cache,baseline)
                    if v in ('old3','rule_wait3'):baselines[model,seed]=e
                    e['evaluation'].update(repeat=repeat,fair_timing=timing)
                    if timing and is_guard:e['initial_reference']=baseline
                    episodes.append(e)
                stats.append(dict(condition=cond,repeat=repeat,hits=shared.hits,misses=shared.misses))
    for adapter,original in models.values():assert frozen.core.identities(adapter.policy)==original
    return episodes,stats

def read_part(folder,case,cfg):
    marker=folder/f'{case}.commit.json'
    if not marker.exists():return None
    m=json.loads(marker.read_text());assert m['signature']==cfg['signature'] and Path(m['payload']).name==m['payload']
    f=folder/m['payload'];assert sha(f)==m['sha256']
    with gzip.open(f,'rt',encoding='utf-8') as h:p=json.load(h)
    assert p['case']==case and p['signature']==cfg['signature']
    expected={(a,s,v,c,r) for a,s,v in arms(cfg['phase']) for c in CONDITIONS for r in range(cfg['repeats'])}
    actual={(e['evaluation']['model'],e['evaluation']['train_seed'],e['evaluation']['variant'],e['evaluation']['condition'],e['evaluation']['repeat']) for e in p['episodes']}
    assert actual==expected and len(actual)==len(p['episodes'])
    return p

def warmup(models):
    with frozen.core.ideal_communication():
        for (model,seed),(a,_) in models.items():
            evaluate(model,seed,'old3',a,3241000,'normal',PlanCache(False))
        evaluate('rule',None,'rule_wait3',None,3241000,'normal',PlanCache(False))

def checks(models):
    p=parity(models);cache_checks=[];replicas=[]
    with frozen.core.ideal_communication():
        for model in FAMILIES:
            adapter=models[model,11][0];cache=PlanCache(True)
            b=evaluate(model,11,'old3',adapter,3241000,'tight_deadline',cache)
            a=evaluate(model,11,'guard5',adapter,3241000,'tight_deadline',cache,b)
            c=evaluate(model,11,'guard5',adapter,3241000,'tight_deadline',PlanCache(False),b)
            assert a['plan']['steps']==c['plan']['steps'] and a['assignments']==c['assignments']
            cache_checks.append(dict(model=model,cache_on_off_identical=True))
        # Compare the new work observer with the unchanged TR036 evaluator.
        for model in ('graph_event_wait','mlp_event_wait'):
            for seed in SEEDS:
                a=models[model,seed][0]
                for cond in CONDITIONS:
                    cache=PlanCache(True);old=frozen.evaluate(model,seed,'old3',a,3241000,cond,cache)
                    new=evaluate(model,seed,'old3',a,3241000,cond,PlanCache(True))
                    assert old['assignments']==new['assignments'] and old['plan']==new['plan']
                    og=frozen.evaluate(model,seed,'guard5',a,3241000,cond,cache,old)
                    ng=evaluate(model,seed,'guard5',a,3241000,cond,PlanCache(True),new)
                    assert og['assignments']==ng['assignments'] and og['plan']==ng['plan']
                    replicas.append(dict(model=model,seed=seed,condition=cond,old3_guard5_exact=True))
    return dict(actor_only=p,cache=cache_checks,tr036=replicas,core=verify_frozen_core(),upstream=frozen.core.upstream_integrity(),heft_paper_example=verify_paper_example())

_MODELS=None
def worker_init(args):
    global _MODELS
    torch.set_num_threads(1);_MODELS,_=load_models(args)
def worker_case(case,cfg):return case,evaluate_case(case,_MODELS,cfg)

def run(args):
    torch.set_num_threads(1);verify_frozen_core()
    if args.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable; no silent CPU fallback')
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True);parts=out/'parts';parts.mkdir(exist_ok=True)
    start,count,repeats=ranges(args.mode,args.phase);models,files=load_models(args)
    workers=1 if args.phase=='timing' else args.workers
    source={f.relative_to(P).as_posix():sha(f) for root in ('scripts','reference','official_mappo') for f in (P/root).rglob('*') if f.is_file() and f.suffix in ('.py','.json')}
    cfg=dict(protocol='TR037-frozen-final-formal-v1',mode=args.mode,phase=args.phase,case_start=start,base_cases=count,repeats=repeats,conditions=list(CONDITIONS),arms=list(arms(args.phase)),device=args.device,torch=str(torch.__version__),GPU=torch.cuda.get_device_name(0) if args.device.startswith('cuda') else None,workers=workers,source_hashes=source,checkpoint_files=specs(),checkpoint_locations=files,protocol_sha256=sha(P/'PROTOCOL.md'),frozen_core_manifest_sha256=sha(P/'TR036_SOURCE_MANIFEST.json'),primary_method='graph_event_wait/guard5',primary_comparators=PRIMARY,bootstrap_resamples=20000,bootstrap_seed=37037,training_updates=0,formal_test_accessed=args.mode=='full' and args.phase=='metrics',fair_timing=args.phase=='timing',cross_method_cache=args.phase=='metrics',scope='3 UAV static registered two-stage workload, deterministic execution, ideal communication')
    cfg=json.loads(json.dumps(cfg));cfg['signature']=fingerprint(cfg)
    if (out/'config.json').exists():assert json.loads((out/'config.json').read_text())==cfg,'Resume config differs'
    else:json_save(out/'config.json',cfg)
    # One preflight report shared by both phases within this run root.
    proof=out.parent/'implementation_checks.json'
    if proof.exists():
        prior=json.loads(proof.read_text());assert prior['source_hashes']==source and prior['device']==args.device
    else:json_save(proof,dict(source_hashes=source,device=args.device,checks=checks(models)))
    if args.phase=='timing':warmup(models)
    began=time.perf_counter();pending=[];resumed=0
    for case in range(start,start+count):
        if read_part(parts,case,cfg) is None:pending.append(case)
        else:resumed+=1
    completed=resumed;expected=count*4*len(cfg['arms'])*repeats
    def commit(case,payload):
        nonlocal completed
        episodes,stats=payload;frozen.core.save_part(parts,case,cfg['signature'],episodes,stats);completed+=1
        json_save(out/'progress.json',dict(completed_cases=completed,total_cases=count,evaluations_completed=completed*4*len(cfg['arms'])*repeats,expected_evaluations=expected,finished=completed==count))
        print(args.phase,args.mode,case,f'{completed}/{count}','elapsed',round(time.perf_counter()-began,1),'seconds',flush=True)
    if workers==1:
        for case in pending:commit(case,evaluate_case(case,models,cfg))
    elif pending:
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),initializer=worker_init,initargs=(args,)) as pool:
            futures=[pool.submit(worker_case,case,cfg) for case in pending]
            for future in as_completed(futures):
                case,payload=future.result();commit(case,payload)
    rows=[e['evaluation'] for case in range(start,start+count) for e in read_part(parts,case,cfg)['episodes']]
    assert len(rows)==expected
    csv_save(out/'evaluation.csv',rows)
    for adapter,original in models.values():assert frozen.core.identities(adapter.policy)==original
    assert all(sha(f)==h for f,h in files.items());verify_frozen_core()
    json_save(out/'verification.json',dict(finished=True,evaluations=len(rows),base_cases=count,arms=len(cfg['arms']),configurations=len({(m,v) for m,s,v in arms(args.phase)}),models=12,all_model_and_file_hashes_unchanged=True,training_updates=0,resumed_cases=resumed,invocation_seconds=time.perf_counter()-began,formal_test_accessed=cfg['formal_test_accessed'],fair_timing=cfg['fair_timing'],signature=cfg['signature']))
    print('COMPLETE',args.phase,len(rows),out,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--mode',choices=MODES,default='smoke');ap.add_argument('--phase',choices=('metrics','timing'),default='metrics');ap.add_argument('--device',choices=('cuda','cpu'),default='cuda');ap.add_argument('--workers',type=int,choices=range(1,9),default=1);ap.add_argument('--checkpoint-root',default=str(P/'frozen'));ap.add_argument('--output',required=True);run(ap.parse_args())
