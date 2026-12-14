"""TR023 fixed-budget expanded-capacity development training, with safe resume."""
from pathlib import Path
import argparse,concurrent.futures,hashlib,json,math,multiprocessing,os,platform,random,statistics,sys,time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT),str(HERE)]
import torch
from tr023_scenarios import CONDITIONS,PROFILES,ideal_communication,contract,fingerprint
from tr023_fast_env import make_env
from tr023_models import MODELS,construct,hashes,cpu_state,train_batch
from tr023_support import atomic_json,atomic_csv,read_csv,evaluate_case,aggregate,RecordingEnv,audit_env,POLICIES

PROTOCOL='TR023-expanded-development-v1'

def settings(mode):
    if mode=='smoke':return dict(episodes=8,seeds=[11],checkpoints=[0,4,8],dev_cases=[2500000],expanded_cases=[2510000])
    if mode=='pilot':return dict(episodes=200,seeds=[11],checkpoints=[0,100,200],dev_cases=list(range(2500000,2500002)),expanded_cases=list(range(2510000,2510002)))
    return dict(episodes=2000,seeds=[11,29,47],checkpoints=[0,400,800,1200,1600,2000],dev_cases=list(range(2500000,2500005)),expanded_cases=list(range(2510000,2510010)))

def preflight(out):
    rows=[]
    for file,base in [('tr023_reference_source_sha256.json',ROOT),('tr023_package_sha256.json',HERE)]:
        manifest=json.loads((HERE/file).read_text(encoding='utf-8'))
        for name,expected in manifest.items():
            p=base/name;actual=hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() if p.is_file() else None
            rows.append(dict(file=name,matches=actual==expected,expected=expected,actual=actual))
    atomic_json(out/'source_preflight.json',rows)
    if not all(r['matches'] for r in rows):raise ValueError('Missing/changed research or core files: '+', '.join(r['file'] for r in rows if not r['matches']))
    return {r['file']:r['actual'] for r in rows}

def save_model(path,algo,context):
    value=dict(**context,actor=cpu_state(algo.actor),critic=cpu_state(algo.critic))
    tmp=path.with_suffix('.tmp');torch.save(value,tmp);tmp.replace(path)

def run_worker(job):
    torch.set_num_threads(1)
    with ideal_communication():return _run_worker(job)

def _run_worker(job):
    out=Path(job['out']);cfg=job['cfg'];policy=job['policy'];seed=job['seed'];n=job['n_agents'];sig=job['signature']
    folder=out/f'uav{n}_{policy}_seed{seed}';folder.mkdir(exist_ok=True);started=time.perf_counter()
    if (folder/'progress.json').exists():
        old=json.loads((folder/'progress.json').read_text())
        if old.get('finished'):
            assert old['signature']==sig
            return old
    algo=construct(policy,seed,n)
    initial=dict(**hashes(algo),actor_parameters=sum(p.numel() for p in algo.actor.parameters()),critic_parameters=sum(p.numel() for p in algo.critic.parameters()))
    schedule_rng=random.Random(23000+seed)
    schedule=[(schedule_rng.randint(2301000,2399999),schedule_rng.choice(CONDITIONS)) for _ in range(cfg['episodes'])]
    manifest=[dict(episode=i+1,case_seed=s,condition=c) for i,(s,c) in enumerate(schedule)]
    atomic_csv(folder/'scenario_manifest.csv',manifest)
    random.seed(230000+seed);torch.manual_seed(230000+seed)
    names=('training_episodes','updates','validation_records','validation_curve','checkpoint_hashes')
    data={name:read_csv(folder/(name+'.csv')) for name in names}
    latest=folder/'latest_resume.pt';count=0;offsets={'assignment_audit':0,'advantage_audit':0}
    if latest.exists():
        cp=torch.load(latest,map_location='cpu',weights_only=True)
        assert cp['protocol']==PROTOCOL and cp['signature']==sig and cp['initial']==initial and cp['n_agents']==n and cp['policy']==policy and cp['train_seed']==seed
        algo.actor.load_state_dict(cp['actor'],strict=True);algo.critic.load_state_dict(cp['critic'],strict=True);algo.optimizer.load_state_dict(cp['optimizer'])
        random.setstate(cp['python_rng']);torch.random.set_rng_state(cp['torch_rng'])
        count=cp['trained_episodes'];offsets=cp['offsets']
        data=cp['tables']
        assert len(data['training_episodes'])==count and len(data['updates'])==count//4
    elif any(data.values()):raise RuntimeError('Partial run has no valid resume checkpoint; start a new output directory')
    handles={}
    for name,offset in offsets.items():
        p=folder/(name+'.jsonl')
        if offset and (not p.exists() or p.stat().st_size<offset):raise RuntimeError('Truncated resume evidence: '+name)
        f=p.open('r+b' if p.exists() else 'w+b');f.truncate(offset);f.seek(offset);handles[name]=f
    class TraceWriter:
        def write(self,text):handles['assignment_audit'].write(text.encode('utf-8'))
    def context():return dict(protocol=PROTOCOL,signature=sig,n_agents=n,policy=policy,train_seed=seed,trained_episodes=count,observation_contract=contract(PROFILES[n]),initial=initial,final_test_executed=False)
    def persist(finished=False):
        for name,rows in data.items():atomic_csv(folder/(name+'.csv'),rows)
        for f in handles.values():f.flush()
        cp=dict(**context(),actor=cpu_state(algo.actor),critic=cpu_state(algo.critic),optimizer=algo.optimizer.state_dict(),
            python_rng=random.getstate(),torch_rng=torch.random.get_rng_state(),offsets={k:f.tell() for k,f in handles.items()},tables=data)
        tmp=latest.with_suffix('.tmp');torch.save(cp,tmp);tmp.replace(latest)
        state=dict(finished=finished,n_agents=n,policy=policy,train_seed=seed,trained_episodes=count,total_episodes=cfg['episodes'],signature=sig,initial=initial,
            final_hashes=hashes(algo),optimizer_updates=count//4,active_parameter_Adam_steps=count//4*2,final_test_executed=False,device='cpu',elapsed_this_attempt_s=time.perf_counter()-started)
        atomic_json(folder/'progress.json',state)
        return state
    def grid(cases,split):
        return [evaluate_case(policy,case,n,c,algo=algo,seed=seed,count=count,split=split,audit_file=TraceWriter()) for c in CONDITIONS for case in cases]
    def validate():
        data['validation_records'].extend(grid(cfg['dev_cases'],'development'))
        rows=[r for r in data['validation_records'] if r['trained_episodes']==count and r['split']=='development']
        metrics=aggregate(rows)
        data['validation_curve'].append(dict(n_agents=n,policy=policy,train_seed=seed,trained_episodes=count,**metrics))
        data['checkpoint_hashes'].append(dict(trained_episodes=count,**hashes(algo)))
        if count in (0,cfg['episodes']):save_model(folder/f'episode_{count:06d}.pt',algo,context())
        print(f'[UAV{n} {policy} seed={seed}] {count}/{cfg["episodes"]} development_on_time={metrics["deadline_met_rate_mean"]:.4f}',flush=True)
    try:
        if not data['validation_records']:validate();persist()
        for offset in range(count,cfg['episodes'],4):
            batch=[];contexts=[]
            for i,(case,c) in enumerate(schedule[offset:offset+4]):
                env=RecordingEnv(make_env(case,n,c));episode=algo.sample_episode(env)
                assert episode.status=='completed' and episode.completion_rate==1 and episode.conflicts==0
                check=audit_env(env,case,n,c)
                assert math.isclose(episode.team_reward,sum(env.reward_parts.values()),abs_tol=1e-8)
                ctx=dict(n_agents=n,policy=policy,train_seed=seed,episode=offset+i+1,case_seed=case,condition=c)
                contexts.append(ctx);batch.append(episode)
                data['training_episodes'].append(dict(**ctx,reward=episode.team_reward,completion_rate=episode.completion_rate,conflicts=episode.conflicts,
                    deadline_met_rate=check['deadline_met_rate'],makespan=check['makespan'],total_energy=check['total_energy'],assignment_records=check['assignment_records'],
                    steps=len(episode.transitions),assignment_constraints_passed=True,**{'reward_'+k:v for k,v in env.reward_parts.items()}))
            count=offset+4
            metrics,records=train_batch(algo,batch,audit=offset==0 or count%64==0 or count in cfg['checkpoints'])
            assert all(math.isfinite(v) for v in metrics.values() if isinstance(v,(int,float)))
            raw=[r['raw_advantage'] for r in records]
            assert all(r['raw_advantage']==r['applied_advantage'] for r in records)
            data['updates'].append(dict(trained_episodes=count,update=count//4,**metrics,raw_advantage_mean=statistics.mean(raw),raw_advantage_min=min(raw),raw_advantage_max=max(raw),all_applied_advantages_equal_raw=True))
            # Full audit examples at first batch and validation checkpoints.
            # Other updates retain summary/counts, rather than duplicating every step.
            if offset==0 or count in cfg['checkpoints']:
                for row in records:handles['advantage_audit'].write((json.dumps({**contexts[row['episode_index']],**row},allow_nan=False)+'\n').encode('utf-8'))
            if count in cfg['checkpoints']:validate()
            if count%64==0 or count in cfg['checkpoints']:
                persist();print(f'[UAV{n} {policy} seed={seed}] saved {count}/{cfg["episodes"]}',flush=True)
        # If interrupted during this final evaluation, resume truncates its
        # uncommitted rows/traces and repeats it from the saved final checkpoint.
        data['validation_records']=[r for r in data['validation_records'] if r['split']!='expanded_development']
        data['validation_records'].extend(grid(cfg['expanded_cases'],'expanded_development'))
        result=persist(finished=True)
        if (folder/'error.json').exists():(folder/'error.json').unlink()
        return result
    except Exception as exc:
        atomic_json(folder/'error.json',dict(error=repr(exc),uncommitted_episode_count=count));raise
    finally:
        for f in handles.values():f.close()

def summarize(out,cfg,sig):
    records=[];curves=[];runs=[];summaries=[]
    for n in (5,10):
        for seed in cfg['seeds']:
            group=[]
            for policy in MODELS:
                folder=out/f'uav{n}_{policy}_seed{seed}'
                state=json.loads((folder/'progress.json').read_text());assert state['finished'] and state['signature']==sig and state['trained_episodes']==cfg['episodes']
                runs.append(state);group.append(state)
                records.extend(read_csv(folder/'validation_records.csv'));curves.extend(read_csv(folder/'validation_curve.csv'))
            assert len({r['initial']['critic'] for r in group})==1
            assert next(r['initial'] for r in group if r['policy']=='message_on')==next(r['initial'] for r in group if r['policy']=='message_off')
    atomic_csv(out/'run_summary.csv',runs);atomic_csv(out/'validation_records.csv',records);atomic_csv(out/'validation_curve.csv',curves)
    baseline=read_csv(out/'baseline_validation_records.csv')
    for n in (5,10):
        for split in ('development','expanded_development'):
            for p in (*MODELS,*POLICIES):
                selected=[r for r in (records if p in MODELS else baseline) if int(r['n_agents'])==n and r['policy']==p and r['split']==split and (p not in MODELS or int(r['trained_episodes'])==cfg['episodes'])]
                summaries.append(dict(n_agents=n,policy=p,split=split,**aggregate(selected)))
    atomic_csv(out/'fixed_budget_summary.csv',summaries)
    comparisons=[]
    for n in (5,10):
        for split in ('development','expanded_development'):
            for seed in cfg['seeds']:
                for p in ('mappo_mlp','mappo_transformer','message_off'):
                    values={q:aggregate([r for r in records if int(r['n_agents'])==n and r['policy']==q and r['split']==split and int(r['train_seed'])==seed and int(r['trained_episodes'])==cfg['episodes']]) for q in (p,'message_on')}
                    comparisons.append(dict(n_agents=n,split=split,train_seed=seed,baseline=p,deadline_gain=values['message_on']['deadline_met_rate_mean']-values[p]['deadline_met_rate_mean'],reward_gain=values['message_on']['reward_mean']-values[p]['reward_mean']))
    atomic_csv(out/'paired_comparisons.csv',comparisons)
    atomic_json(out/'scope.json',dict(training_completed=True,final_test_executed=False,convergence_claim=False,graph_message_advantage_claim=False,
        fixed_budget=cfg['episodes'],independent_runs=2*4*len(cfg['seeds']),scope='Two capacities trained separately; new development cases; not cross-scale policy transfer, statistical significance or real flight evidence'))

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output-dir',required=True);ap.add_argument('--mode',choices=['smoke','pilot','full'],default='full');ap.add_argument('--workers',type=int,default=3);ap.add_argument('--resume',action='store_true')
    args=ap.parse_args(argv)
    if args.workers not in (1,2,3):raise ValueError('Use one to three CPU worker processes')
    torch.set_num_threads(1);out=Path(args.output_dir).resolve();out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()) and not args.resume:raise ValueError('Use a fresh output directory or --resume')
    source=preflight(out);cfg=settings(args.mode)
    config=dict(protocol=PROTOCOL,mode=args.mode,cfg=cfg,profiles=[5,10],models=list(MODELS),conditions=list(CONDITIONS),source=source,
        torch=str(torch.__version__),python=sys.version,device='cpu',torch_threads=1,capacities={str(n):PROFILES[n] for n in (5,10)},
        batch_episodes=4,PPO_epochs=2,lr=.0003,gamma=.99,gae_lambda=.95,raw_GAE=True,joint_gradient_clip=.5,extra_critic_steps=0,
        training_case_range=[2301000,2399999],construction_cases=[2300000,2300001],reserved_final_cases=[2600000,2600029],
        observation_contracts={str(n):contract(PROFILES[n]) for n in (5,10)},final_test_executed=False,
        endpoint='Fixed final episode count, all curves retained; do not select best checkpoint or tune on TR021 test cases',
        interpretation='Expanded development study; no convergence, significance or message benefit claim by construction')
    sig=fingerprint(config);config['signature']=sig
    if (out/'experiment_config.json').exists():assert json.loads((out/'experiment_config.json').read_text())['signature']==sig,'Resume source/runtime/protocol mismatch'
    atomic_json(out/'experiment_config.json',config)
    atomic_json(out/'environment.json',dict(python=sys.version,torch=str(torch.__version__),platform=platform.platform(),device='cpu',workers=args.workers,torch_threads=1,cuda_used=False))
    started=time.perf_counter();done=[]
    def progress(finished=False,error=None):
        atomic_json(out/'progress.json',dict(finished=finished,error=error,completed_runs=done,total_runs=2*len(MODELS)*len(cfg['seeds']),training_budget_total=2*len(MODELS)*len(cfg['seeds'])*cfg['episodes'],elapsed_this_attempt_s=time.perf_counter()-started,final_test_executed=False))
    progress()
    print(f'TR023 {args.mode}: {2*len(MODELS)*len(cfg["seeds"])*cfg["episodes"]} training episodes, CPU workers={args.workers}. No UE/AirSim.',flush=True)
    try:
        from tr023_checks import run_checks
        atomic_json(out/'equivalence_checks.json',run_checks())
        jobs=[dict(out=str(out),cfg=cfg,policy=p,seed=s,n_agents=n,signature=sig) for s in cfg['seeds'] for n in (5,10) for p in MODELS]
        if args.workers==1:
            for job in jobs:done.append(run_worker(job));progress()
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
                futures=[pool.submit(run_worker,j) for j in jobs]
                for future in concurrent.futures.as_completed(futures):done.append(future.result());progress()
        with ideal_communication():
            traces=out/'baseline_assignment_audit.jsonl';rows=[]
            with traces.open('w',encoding='utf-8') as f:
                for n in (5,10):
                    for split,cases in [('development',cfg['dev_cases']),('expanded_development',cfg['expanded_cases'])]:
                        for p in POLICIES:
                            for c in CONDITIONS:
                                for case in cases:rows.append(evaluate_case(p,case,n,c,split=split,audit_file=f))
            atomic_csv(out/'baseline_validation_records.csv',rows)
        summarize(out,cfg,sig)
        assert preflight(out)==source
        progress(finished=True)
        from tr023_verify import verify_output
        atomic_json(out/'independent_verification.json',verify_output(out,check_ledger=False))
        ledger={p.relative_to(out).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob('*') if p.is_file() and p.name!='saved_file_sha256.json'}
        atomic_json(out/'saved_file_sha256.json',ledger)
        print('TR023 complete. Return Result ZIP. New capacity models are research files and are not deployed.',flush=True);return 0
    except Exception as exc:progress(error=repr(exc));raise

if __name__=='__main__':multiprocessing.freeze_support();raise SystemExit(main())
