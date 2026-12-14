"""TR024: unchanged-algorithm runtime validation and an eight-episode GPU entry."""
from pathlib import Path
import argparse,hashlib,json,sys,time,random,statistics,platform,traceback
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT),str(HERE)]
import torch
from tr023_models import MODELS
from tr023_scenarios import ideal_communication,CONDITIONS,fingerprint
from tr023_support import atomic_json,atomic_csv
from run_TR023_expanded_training import preflight
from tr024_checks import environment_checks,update_equivalence,equal
from tr024_runtime import create,collect,update_checked,audit_collection,timed,training_smoke
from ubisched_device_bridge import digest,sync

PROTOCOL='TR024-runtime-readiness-v1'

def batch_digest(episodes):
    h=hashlib.sha256()
    for episode in episodes:
        h.update(str(episode.bootstrap_value).encode())
        for step in episode.transitions:
            h.update(repr((step.old_value,step.reward)).encode())
            values=[step.observations,step.global_state,step.masks,step.actions,step.old_logprobs]
            values.extend(v for _,v in sorted((step.actor_inputs or {}).items()))
            for tensor in values:
                t=tensor.detach().cpu().contiguous();h.update(str((t.dtype,tuple(t.shape))).encode());h.update(t.numpy().tobytes())
    return h.hexdigest()

def numerical_check(reference,target,episodes):
    samples=[t for e in episodes for t in e.transitions]
    flat=torch.stack([s.observations for s in samples]);inputs=reference._batch_actor_inputs(samples)
    states=torch.stack([s.global_state for s in samples])
    with torch.no_grad():
        error=float((reference._actor_logits(flat,inputs)-target._actor_logits(flat,inputs)).abs().max())
        value_error=float((reference.critic(states)-target.critic(states)).abs().max())
    assert error<=1e-3 and value_error<=1e-3
    return error,value_error

def benchmark(out,n,policy,device,repetitions,rows):
    variants=['reference_cpu','views_cpu']+(['views_cuda'] if device!='cpu' else [])
    # Prime library context/backward kernels outside timing. Actual measured
    # updates still start with fresh model/Adam states, and share the same batch.
    reference=create(policy,n,'cpu');warm_batch,_=collect(reference,n,optimized=True)
    for name in variants:
        d=device if name=='views_cuda' else 'cpu';warm=create(policy,n,d);update_checked(warm,warm_batch);sync(d);del warm
    del reference,warm_batch
    for repeat in range(repetitions):
        models={name:create(policy,n,device if name=='views_cuda' else 'cpu') for name in variants}
        initials={name:digest(a) for name,a in models.items()}
        assert len({json.dumps(h,sort_keys=True) for h in initials.values()})==1
        order=variants[repeat%len(variants):]+variants[:repeat%len(variants)]
        collected={};elapsed={}
        for name in order:
            d=device if name=='views_cuda' else 'cpu'
            collected[name],elapsed[name]=timed(lambda:collect(models[name],n,optimized=name!='reference_cpu'),d)
        common=collected['reference_cpu'][0];equal(common,collected['views_cpu'][0]);signature=batch_digest(common)
        errors={name:numerical_check(models['reference_cpu'],models[name],common) for name in variants}
        for name in order:
            algo=models[name];d=device if name=='views_cuda' else 'cpu'
            if d!='cpu':torch.cuda.reset_peak_memory_stats()
            (metrics,records),seconds=timed(lambda:update_checked(algo,common),d)
            eps,envs=collected[name]
            checks=audit_collection(envs,n,dict(stage='timing',policy=policy,variant=name,repetition=repeat),Path(out)/'assignment_audit.jsonl')
            row=dict(n_agents=n,policy=policy,variant=name,repetition=repeat,device=d,
                rollout_seconds=elapsed[name],rollout_decisions=sum(len(e.transitions) for e in eps),
                update_seconds=seconds,combined_seconds=elapsed[name]+seconds,update_samples=metrics['samples'],
                common_batch_sha256=signature,max_initial_logit_error=errors[name][0],max_initial_value_error=errors[name][1],
                initial_hashes=initials[name],final_hashes=digest(algo),
                actual_parameters_on_cuda=all(p.is_cuda for m in (algo.actor,algo.critic) for p in m.parameters()),
                peak_allocated_bytes=torch.cuda.max_memory_allocated() if d!='cpu' else None,
                assignment_count=sum(c['assignment_records'] for c in checks),**metrics)
            rows.append(row);atomic_json(Path(out)/'timing_records.json',rows)
        print(f'Timed UAV{n} {policy}, repetition {repeat+1}/{repetitions}',flush=True)
        del models,collected,common

def timing_summary(rows):
    output=[]
    for key in sorted({(r['n_agents'],r['policy'],r['variant']) for r in rows}):
        part=[r for r in rows if (r['n_agents'],r['policy'],r['variant'])==key]
        output.append(dict(n_agents=key[0],policy=key[1],variant=key[2],repetitions=len(part),
            rollout_median_seconds=statistics.median(r['rollout_seconds'] for r in part),
            update_median_seconds=statistics.median(r['update_seconds'] for r in part),
            combined_median_seconds=statistics.median(r['combined_seconds'] for r in part),
            rollout_seconds_per_decision_median=statistics.median(r['rollout_seconds']/r['rollout_decisions'] for r in part)))
    return output

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',required=True);parser.add_argument('--mode',choices=['smoke','full'],default='full')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args=parser.parse_args(argv);out=Path(args.output_dir).resolve();out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Use a fresh output directory')
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(errors='replace')
    torch.set_num_threads(1);started=time.perf_counter();rows=[];updates=[];training=[]
    profiles=[5] if args.mode=='smoke' else [5,10]
    policies=['message_on','message_off'] if args.mode=='smoke' else list(MODELS)
    repetitions=1 if args.mode=='smoke' else 3
    device='cuda:0' if args.device=='cuda' else 'cpu'
    state=dict(finished=False,error=None,phase='preflight',completed_combinations=0,total_combinations=len(profiles)*len(policies),
        long_training_executed=False,final_test_executed=False,online_weights_modified=False)
    def save(phase=None):
        if phase:state['phase']=phase
        state['elapsed_seconds']=time.perf_counter()-started;atomic_json(out/'progress.json',state)
    save()
    try:
        if device!='cpu' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable. Use the verified GPU Python; no silent CPU fallback')
        old_sources=preflight(out)
        own=json.loads((HERE/'tr024_package_sha256.json').read_text(encoding='utf-8'))
        for name,expected in own.items():assert hashlib.sha256((HERE/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==expected,name
        config=dict(protocol=PROTOCOL,mode=args.mode,device=device,profiles=profiles,policies=policies,repetitions=repetitions,
            source=old_sources,new_sources=own,python=sys.version,torch=str(torch.__version__),torch_threads=1,workers=1,
            environment_case_seeds=list(range(2401000,2401004)),timing_case_seeds=list(range(2402000,2402004)),
            smoke_training_case_seeds=list(range(2403000,2403008)),episodes_per_run=8,batch_episodes=4,PPO_epochs=2,
            raw_GAE=True,lr=.0003,joint_gradient_clip=.5,final_test_executed=False,
            interpretation='Runtime equivalence and readiness only. No algorithm performance, convergence or long-training speed claim.')
        config['signature']=fingerprint(config);atomic_json(out/'experiment_config.json',config)
        atomic_json(out/'environment.json',dict(python=sys.version,torch=str(torch.__version__),platform=platform.platform(),
            device=device,cuda_available=torch.cuda.is_available(),gpu_name=torch.cuda.get_device_name(0) if device!='cpu' else None,
            workers=1,torch_threads=1))
        with ideal_communication():
            save('environment_equivalence');environment_checks(out)
            for n in profiles:
                for policy in policies:
                    save(f'CPU_update_equivalence_UAV{n}_{policy}');updates.append(update_equivalence(out,n,policy))
                    atomic_json(out/'CPU_update_equivalence.json',updates)
                    save(f'benchmark_UAV{n}_{policy}');benchmark(out,n,policy,device,repetitions,rows)
                    save(f'GPU_training_smoke_UAV{n}_{policy}');training.append(training_smoke(out/'training_smoke',n,policy,device))
                    atomic_json(out/'training_summary.json',training)
                    state['completed_combinations']+=1;save()
        atomic_csv(out/'timing_summary.csv',timing_summary(rows));assert preflight(out)==old_sources
        save('independent_verification')
        from tr024_verify import verify_output
        atomic_json(out/'independent_verification.json',verify_output(out,require_finished=False))
        state['finished']=True;save('complete')
        ledger={p.relative_to(out).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob('*') if p.is_file() and p.name!='saved_file_sha256.json'}
        atomic_json(out/'saved_file_sha256.json',ledger)
        print('TR024 complete. Return Result ZIP. Eight-episode checks only; no old run resumed or model deployed.',flush=True);return 0
    except Exception as exc:
        state['error']=repr(exc);save();(out/'python_error.log').write_text(traceback.format_exc(),encoding='utf-8');print(str(exc),flush=True);return 1

if __name__=='__main__':raise SystemExit(main())
