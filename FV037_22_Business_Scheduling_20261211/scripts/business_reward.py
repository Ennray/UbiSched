"""Regional business rewards and exact integral of released unfinished work.

Time arguments are mission seconds. No intermediate-node completion bonuses.
"""
def terminal_table(scenario):
    return {tid:scenario.byid[tid] for tid in scenario.business_terminals}

def compute_reward(scenario,t0,t1,finished_before,finished_after,config,base_parts=None,budget_ended=False):
    if t1<t0:raise ValueError('Time moved backwards')
    terminal=terminal_table(scenario)
    response_seconds=0.;completion=0.;on_time=0.;new=[]
    for tid,job in terminal.items():
        if tid in finished_before:continue
        stop=min(t1,finished_after[tid]) if tid in finished_after else t1
        response_seconds+=max(0.,stop-max(t0,job['arrival_s']))
        if tid in finished_after:
            new.append(tid)
            completion+=config['regional_completion']+config['priority_completion_bonus']*job['priority']/3.
            if finished_after[tid]<=job['deadline_s']+1e-7:on_time+=config['on_time_completion']
    parts={k:float(v) for k,v in (base_parts or {}).items() if k in ('invalid_actions','idle','stalled')}
    parts.update(regional_completion=completion,on_time_completion=on_time,
        response_holding_cost=-config['response_cost_per_30s']*response_seconds/30.,
        unfinished_at_budget_end=-config['unfinished_at_budget_end']*sum(tid not in finished_after for tid in terminal) if budget_ended else 0.)
    return sum(parts.values()),parts,dict(integrated_response_seconds=response_seconds,new_regional_businesses=new)

def completed_objective(scenario,finished,config):
    """Closed form when all regional terminals finished, matching episodic sum."""
    terminals=terminal_table(scenario)
    if not all(tid in finished for tid in terminals):return None
    return sum(config['regional_completion']+config['priority_completion_bonus']*j['priority']/3.
        +(config['on_time_completion'] if finished[tid]<=j['deadline_s']+1e-7 else 0.)
        -config['response_cost_per_30s']*(finished[tid]-j['arrival_s'])/30. for tid,j in terminals.items())
