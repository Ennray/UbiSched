"""Same-interpreter CPU/GPU throughput check; fresh initialization, no old weights."""
from pathlib import Path
import argparse,json,random,sys,time,statistics,platform,hashlib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT),str(HERE)]
import torch
from tr023_models import construct,MODELS
from tr023_fast_env import make_env
from tr023_scenarios import CONDITIONS,ideal_communication
from tr023_support import atomic_json,atomic_csv,audit_env
from run_TR023_expanded_training import preflight
from ubisched_device_bridge import attach,digest,sync,update

def elapsed(fn,device):
    sync(device);start=time.perf_counter();value=fn();sync(device)
    return value,time.perf_counter()-start

def collect(algo,n):
    random.seed(240024);torch.manual_seed(240024)
    episodes=[];checks=[]
    for i,condition in enumerate(CONDITIONS):
        env=make_env(2400000+i,n,condition);e=algo.sample_episode(env)
        assert e.status=='completed' and e.completion_rate==1 and e.conflicts==0
        checks.append(audit_env(env,2400000+i,n,condition));episodes.append(e)
    return episodes,checks

def warm_and_policy_time(algo,n,device):
    env=make_env(2400000,n,'task_load');obs,_=env.reset();before=digest(algo)
    with torch.no_grad():
        for _ in range(3):
            algo.select_actions(env,obs,greedy=True)
            algo.critic(torch.tensor(env.state_vector(),dtype=torch.float32))
        times=[]
        for _ in range(12):
            _,seconds=elapsed(lambda:algo.select_actions(env,obs,greedy=True),device);times.append(seconds)
    assert digest(algo)==before
    return dict(policy_median_ms=1000*statistics.median(times),policy_repetitions=12,
        policy_timing_scope='Input preparation plus Actor and CPU conditional decoder; excludes environment observations and Critic')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',required=True);parser.add_argument('--device',choices=['compare','cpu'],default='compare')
    args=parser.parse_args();out=Path(args.output_dir).resolve();out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Use a fresh output directory')
    start=time.perf_counter();rows=[];progress=dict(finished=False,error=None,completed_combinations=0,long_training_executed=False,final_test_executed=False)
    atomic_json(out/'progress.json',progress)
    try:
        torch.set_num_threads(1)
        available=torch.cuda.is_available()
        atomic_json(out/'environment.json',dict(python=sys.version,torch=str(torch.__version__),torch_cuda_build=torch.version.cuda,
            platform=platform.platform(),cuda_available=available,gpu_name=torch.cuda.get_device_name(0) if available else None,
            torch_threads=1,workers=1,benchmark_mode=args.device))
        if args.device=='compare' and not available:raise RuntimeError('CUDA unavailable in this interpreter. Use the verified .venv-gpu; compare never silently falls back to CPU.')
        source=preflight(out)
        bench_sources={name:hashlib.sha256((HERE/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for name in ('run_device_benchmark.py','ubisched_device_bridge.py','run_device_benchmark.ps1')}
        atomic_json(out/'benchmark_protocol.json',dict(scope='Throughput and functional checks, not algorithm performance or convergence',
            profiles=[5,10],policies=list(MODELS),initialization_seed=11,construction_seeds=list(range(2400000,2400004)),
            conditions=list(CONDITIONS),common_update_batch_episodes=4,PPO_epochs=2,device_mode=args.device,
            existing_sources=source,benchmark_sources=bench_sources,final_test_executed=False,
            comparison='CPU and CUDA in the same Torch build; fresh equal initial tensors; same saved CPU rollout batch for the measured updates. Separate rollout timings may have different sampled actions.') )
        with ideal_communication():
            for n in (5,10):
                for policy in MODELS:
                    cpu=construct(policy,11,n);initial=digest(cpu)
                    cpu_policy=warm_and_policy_time(cpu,n,'cpu')
                    (episodes,checks),cpu_rollout=elapsed(lambda:collect(cpu,n),'cpu')
                    decisions=sum(len(e.transitions) for e in episodes)
                    cuda=None;gpu_row=None
                    if args.device=='compare':
                        cuda=attach(construct(policy,11,n),'cuda:0');assert digest(cuda)==initial
                        assert all(p.is_cuda for m in (cuda.actor,cuda.critic) for p in m.parameters())
                        gpu_policy=warm_and_policy_time(cuda,n,'cuda:0')
                        (gpu_episodes,gpu_checks),gpu_rollout=elapsed(lambda:collect(cuda,n),'cuda:0')
                        gpu_decisions=sum(len(e.transitions) for e in gpu_episodes)
                        # Compare initial outputs on the same actual PPO inputs.
                        samples=[t for e in episodes for t in e.transitions]
                        flat=torch.stack([t.observations for t in samples]);inputs=cpu._batch_actor_inputs(samples)
                        states=torch.stack([t.global_state for t in samples])
                        with torch.no_grad():
                            max_logit_error=float((cpu._actor_logits(flat,inputs)-cuda._actor_logits(flat,inputs)).abs().max())
                            max_value_error=float((cpu.critic(states)-cuda.critic(states)).abs().max())
                        assert max_logit_error<=1e-3 and max_value_error<=1e-3,'Initial cross-device numerical difference needs review'
                        torch.cuda.reset_peak_memory_stats()
                        gpu_metrics,gpu_update=elapsed(lambda:update(cuda,episodes),'cuda:0')
                        gpu_row=dict(n_agents=n,policy=policy,device='cuda:0',rollout_seconds=gpu_rollout,rollout_decisions=gpu_decisions,
                            rollout_seconds_per_decision=gpu_rollout/gpu_decisions,update_seconds=gpu_update,update_samples=decisions,
                            peak_allocated_bytes=torch.cuda.max_memory_allocated(),initial_hashes=initial,final_hashes=digest(cuda),
                            max_initial_logit_error=max_logit_error,max_initial_value_error=max_value_error,
                            actual_parameters_on_cuda=True,assignment_constraints_passed=True,**gpu_policy,**gpu_metrics)
                    cpu_metrics,cpu_update=elapsed(lambda:update(cpu,episodes),'cpu')
                    row=dict(n_agents=n,policy=policy,device='cpu',rollout_seconds=cpu_rollout,rollout_decisions=decisions,
                        rollout_seconds_per_decision=cpu_rollout/decisions,update_seconds=cpu_update,update_samples=decisions,
                        peak_allocated_bytes=None,initial_hashes=initial,final_hashes=digest(cpu),actual_parameters_on_cuda=False,
                        assignment_constraints_passed=True,**cpu_policy,**cpu_metrics)
                    rows.append(row)
                    if gpu_row:rows.append(gpu_row)
                    assert row['initial_hashes']!=row['final_hashes']
                    if gpu_row:assert gpu_row['initial_hashes']!=gpu_row['final_hashes']
                    atomic_json(out/'measurements.json',rows)
                    progress['completed_combinations']+=1;atomic_json(out/'progress.json',progress)
                    print(f'UAV{n} {policy}: CPU rollout {cpu_rollout:.3f}s, update {cpu_update:.3f}s'+(f'; GPU rollout {gpu_row["rollout_seconds"]:.3f}s, update {gpu_row["update_seconds"]:.3f}s' if gpu_row else ''),flush=True)
                    del cpu,cuda
        assert preflight(out)==source
        atomic_csv(out/'timing_summary.csv',[{k:r[k] for k in ('n_agents','policy','device','rollout_seconds','rollout_decisions','rollout_seconds_per_decision','update_seconds','update_samples','policy_median_ms','peak_allocated_bytes')} for r in rows])
        progress.update(finished=True,elapsed_seconds=time.perf_counter()-start,measured_devices=['cpu','cuda:0'] if args.device=='compare' else ['cpu'])
        atomic_json(out/'progress.json',progress)
        print('Complete. Return Result ZIP. No existing weights or training results were changed.',flush=True);return 0
    except Exception as exc:
        progress.update(error=repr(exc),elapsed_seconds=time.perf_counter()-start);atomic_json(out/'progress.json',progress);raise

if __name__=='__main__':raise SystemExit(main())
