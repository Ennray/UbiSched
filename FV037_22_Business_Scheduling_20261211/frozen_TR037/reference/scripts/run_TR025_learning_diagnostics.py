"""TR025 diagnoses existing learned checkpoints; no new long training or test."""
from pathlib import Path
import argparse,sys,json,hashlib,time,traceback,platform
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT),str(HERE)]
import torch
from tr023_models import MODELS
from tr023_scenarios import ideal_communication,CONDITIONS,fingerprint
from tr023_support import atomic_json,atomic_csv,evaluate_case,POLICIES
from run_TR023_expanded_training import preflight
from ubisched_device_bridge import digest
from tr025_audit import read,sha,locate,audit_existing
from tr025_probe import load_snapshot,collect_snapshot,behavior_statistics,value_statistics,update_probe
from tr025_checks import run_checks

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output-dir',required=True);ap.add_argument('--source-output')
    ap.add_argument('--mode',choices=['smoke','pilot','full'],default='full');ap.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args=ap.parse_args(argv);out=Path(args.output_dir).resolve();out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Use a fresh output directory')
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(errors='replace')
    torch.set_num_threads(1);started=time.perf_counter()
    device='cuda:0' if args.device=='cuda' else 'cpu';policies=['message_on'] if args.mode=='smoke' else list(MODELS)
    seeds=[11,29,47] if args.mode=='full' else [11]
    jobs=[(n,p,s,e) for n in (5,10) for p in policies for s in seeds for e in (0,2000)]
    state=dict(finished=False,error=None,phase='preflight',completed_snapshots=0,total_snapshots=len(jobs),
        long_training_executed=False,final_test_executed=False,source_weights_modified=False,new_candidate_weights_saved=False)
    def save(phase=None):
        if phase:state['phase']=phase
        state['elapsed_seconds']=time.perf_counter()-started;atomic_json(out/'progress.json',state)
    save()
    try:
        if device!='cpu' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable in this Python; use .venv-gpu. No automatic CPU fallback.')
        old_sources=preflight(out);own=read(HERE/'tr025_package_sha256.json')
        for name,h in own.items():assert hashlib.sha256((HERE/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==h,name
        source=locate(ROOT,args.source_output);old_config=read(source/'experiment_config.json')
        assert old_config['source']==old_sources
        ledger=read(source/'saved_file_sha256.json');input_files={}
        names=['experiment_config.json','progress.json','fixed_budget_summary.csv']
        for n in (5,10):
            for p in MODELS:
                for s in (11,29,47):
                    names.extend([f'uav{n}_{p}_seed{s}/training_episodes.csv',f'uav{n}_{p}_seed{s}/updates.csv'])
        for name in names:
            h=sha(source/name);assert ledger[name]==h,(name,'TR023 source ledger mismatch');input_files[name]=h
        config=dict(protocol='TR025-learning-diagnostics-v1',mode=args.mode,device=device,profiles=[5,10],policies=policies,
            train_seeds=seeds,endpoints=[0,2000],source_output=str(source),source_signature=old_config['signature'],
            old_sources=old_sources,new_sources=own,python=sys.version,torch=str(torch.__version__),
            case_seeds=list(range(2420000,2420004)),instrumentation_check_seeds=list(range(2421000,2421004)),conditions=list(CONDITIONS),
            frozen_episodes_per_snapshot=8,probe_updates_per_snapshot=1,PPO_epochs=2,lr=.0003,raw_GAE=True,joint_gradient_clip=.5,
            source_final_optimizer_restored=True,source_runtime_torch=old_config['torch'],
            final_test_executed=False,interpretation='Diagnosis on exposed construction cases. Temporary in-memory PPO probe only, no new trained model or performance claim.')
        config['signature']=fingerprint(config);atomic_json(out/'experiment_config.json',config)
        atomic_json(out/'source_identity.json',dict(source_output=str(source),signature=old_config['signature'],files=input_files))
        atomic_json(out/'environment.json',dict(python=sys.version,torch=str(torch.__version__),platform=platform.platform(),device=device,
            gpu_name=torch.cuda.get_device_name(0) if device!='cpu' else None,workers=1,torch_threads=1))
        save('existing_training_audit');atomic_json(out/'existing_training_audit.json',audit_existing(source))
        episode_rows=[];behaviors=[];values=[];probes=[]
        with ideal_communication():
            save('instrumentation_equivalence');atomic_json(out/'instrumentation_equivalence.json',run_checks())
            save('rule_references');rule_rows=[]
            with (out/'rule_assignment_audit.jsonl').open('w',encoding='utf-8') as f:
                for n in (5,10):
                    for p in POLICIES:
                        for i,c in enumerate(CONDITIONS):rule_rows.append(evaluate_case(p,2420000+i,n,c,split='TR025_construction',audit_file=f))
            atomic_csv(out/'rule_reference_records.csv',rule_rows)
            for n,policy,seed,endpoint in jobs:
                key=f'uav{n}_{policy}_seed{seed}_episode{endpoint}'
                save(key)
                algo,identity,initial=load_snapshot(source,n,policy,seed,endpoint,device)
                for name,h in identity.items():assert ledger[name]==h,(name,'checkpoint ledger mismatch');input_files[name]=h
                atomic_json(out/'source_identity.json',dict(source_output=str(source),signature=old_config['signature'],files=input_files))
                stochastic=None
                for greedy in (False,True):
                    context=dict(snapshot_id=key,n_agents=n,policy=policy,train_seed=seed,source_episode=endpoint,behavior='greedy' if greedy else 'stochastic')
                    episodes,records=collect_snapshot(algo,n,greedy,context,out/'assignment_audit.jsonl')
                    assert digest(algo)==initial,'Frozen weights changed before update probe'
                    episode_rows.extend(records)
                    behaviors.append(behavior_statistics(algo,episodes,context,out/'action_records.jsonl'))
                    values.append(dict(**context,**value_statistics(episodes)))
                    if not greedy:stochastic=episodes
                assert stochastic is not None
                report,audits=update_probe(algo,stochastic)
                assert report['before_hashes']==initial
                assert report['initial_Adam_step']==(1000 if endpoint else 0)
                row=dict(snapshot_id=key,n_agents=n,policy=policy,train_seed=seed,source_episode=endpoint,
                    actual_parameters_on_cuda=all(p.is_cuda for m in (algo.actor,algo.critic) for p in m.parameters()),**report)
                probes.append(row)
                with (out/'update_probe.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
                with (out/'advantage_probe.jsonl').open('a',encoding='utf-8') as f:
                    for a in audits:f.write(json.dumps(dict(snapshot_id=key,**a),allow_nan=False)+'\n')
                del algo,stochastic,episodes
                atomic_csv(out/'frozen_episode_records.csv',episode_rows);atomic_csv(out/'behavior_summary.csv',behaviors);atomic_csv(out/'value_summary.csv',values)
                state['completed_snapshots']+=1;save()
                print(f'Diagnosed {key}: {state["completed_snapshots"]}/{len(jobs)}, source files unchanged',flush=True)
        save('source_preservation_check')
        for name,h in input_files.items():assert sha(source/name)==h,name
        assert preflight(out)==old_sources
        for name,h in own.items():assert hashlib.sha256((HERE/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==h,name
        from tr025_verify import verify_output
        atomic_json(out/'independent_verification.json',verify_output(out,require_finished=False))
        state['finished']=True;save('complete')
        atomic_json(out/'saved_file_sha256.json',{p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file() and p.name!='saved_file_sha256.json'})
        print('TR025 complete. Return Result ZIP. No long training, held-out test or source checkpoint update.',flush=True);return 0
    except Exception as exc:
        state['error']=repr(exc);save();(out/'python_error.log').write_text(traceback.format_exc(),encoding='utf-8');print(str(exc),flush=True);return 1

if __name__=='__main__':raise SystemExit(main())
