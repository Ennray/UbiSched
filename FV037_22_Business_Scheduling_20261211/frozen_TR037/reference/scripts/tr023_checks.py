"""Same-state and same-trajectory checks against the unchanged core implementation."""
from dataclasses import asdict
import statistics,time,random
import torch
from tr023_scenarios import make_env as reference_env,CONDITIONS,PROFILES,fingerprint,ideal_communication
from tr023_fast_env import make_env
from tr023_models import construct,hashes,MODELS
from ubisched.experiments.evaluation import choose_rule_actions


def run_checks():
    py=random.getstate();rng=torch.random.get_rng_state();checks=[];timings=[]
    try:
        with ideal_communication():
            for n in (3,5,10):
                for condition in CONDITIONS:
                    ref=reference_env(2300000,n,condition);fast=make_env(2300000,n,condition)
                    a,_=ref.reset();b,_=fast.reset();assert a==b
                    step=0;comparisons=0
                    while True:
                        if step in (0,1,2,5,10,20):
                            before=fingerprint(asdict(fast.state));expected=ref.state_vector();actual=fast.state_vector()
                            assert actual==expected,(n,condition,step)
                            assert fingerprint(asdict(fast.state))==before
                            assert fast.observe()==ref.observe()
                            comparisons+=1
                        actions=choose_rule_actions(ref,a,policy='earliest_deadline')
                        a,ra,ta,xa,ia=ref.step(actions);b,rb,tb,xb,ib=fast.step(actions)
                        assert (a,ra,ta,xa,ia)==(b,rb,tb,xb,ib),(n,condition,step)
                        step+=1
                        if ta or xa:
                            assert fast.state_vector()==ref.state_vector();comparisons+=1
                            assert ia['status']=='completed';break
                    checks.append(dict(n_agents=n,condition=condition,decisions=step,state_vectors_compared=comparisons,passed=True))
                ref=reference_env(2300001,n,'task_load');fast=make_env(2300001,n,'task_load');ref.reset();fast.reset()
                samples={'reference':[],'fast':[]}
                for _ in range(7):
                    for key,env in [('reference',ref),('fast',fast)]:
                        start=time.perf_counter_ns();env.state_vector();samples[key].append((time.perf_counter_ns()-start)/1e6)
                assert ref.state_vector()==fast.state_vector()
                timings.append(dict(n_agents=n,task_count=PROFILES[n]['max_tasks'],reference_median_ms=statistics.median(samples['reference']),fast_median_ms=statistics.median(samples['fast']),repetitions=7,initial_state_only=True))
            ref=reference_env(2300000,3,capacity=PROFILES[10]);fast=make_env(2300000,3,capacity=PROFILES[10])
            ref.reset();fast.reset();assert ref.state_vector()==fast.state_vector()
            # No retained snapshot: external changes must be seen immediately.
            fast.state.get_resource('UAV1_cpu').online=False;ref.state.get_resource('UAV1_cpu').online=False
            assert fast.state_vector()==ref.state_vector()
            fast.reset();ref.reset();assert fast.state_vector()==ref.state_vector()
            model_checks=[]
            for n in (5,10):
                models={p:construct(p,11,n) for p in MODELS}
                assert len({hashes(m)['critic'] for m in models.values()})==1
                assert hashes(models['message_on'])==hashes(models['message_off'])
                ref=reference_env(2300000,n,'task_load');fast=make_env(2300000,n,'task_load');a,_=ref.reset();b,_=fast.reset()
                for p,model in models.items():
                    x=model.select_actions(ref,a,greedy=True);y=model.select_actions(fast,b,greedy=True)
                    assert all(torch.equal(xx,yy) for xx,yy in zip(x,y))
                    with torch.no_grad():assert torch.equal(model.critic(torch.tensor(ref.state_vector())),model.critic(torch.tensor(fast.state_vector())))
                    model_checks.append(dict(n_agents=n,policy=p,greedy_outputs_equal=True,critic_outputs_equal=True))
        from ubisched.config import CAPACITIES
        assert CAPACITIES==dict(max_agents=3,max_tasks=8,max_resources_per_uav=3)
        return dict(passed=True,trajectory_checks=checks,model_checks=model_checks,
            padded_and_external_change_and_reset_checks_passed=True,global_capacities_unchanged=True,
            exact_numeric_equality_same_runtime=True,timings=timings,old_formal_cases_accessed=False)
    finally:random.setstate(py);torch.random.set_rng_state(rng)
