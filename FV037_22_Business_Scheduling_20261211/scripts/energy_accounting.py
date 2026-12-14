"""Uncalibrated phase-power accounting; no battery or reward change."""
import copy,math
from civil_env import CONFIG,SCALE

def account(env):
    if env.state.active_assignments():return dict(available=False,measured=False,reason='unfinished active assignment')
    sc=env.env.scenario;s=env.state;m=sc.config['model'];e=CONFIG['energy_model'];horizon=s.now*SCALE
    output={};launch={r['vehicle']:r for r in env.env.model.launch_records}
    for owner in sc.payloads:
        rows=sorted((a for a in s.assignments if a.status=='finished' and s.get_resource(a.resource_id).owner_uav_id==owner),key=lambda a:a.start_time)
        phase=dict(ground_s=0.,takeoff_s=0.,transfer_s=0.,hover_s=0.,sensor_increment_J=0.)
        if not rows:phase['ground_s']=horizon
        else:
            departure=launch[owner]['start_s'];phase['ground_s']=departure;pos=list(sc.homes[owner]);previous=departure
            for i,a in enumerate(rows):
                start=a.start_time*SCALE;end=a.actual_end_time*SCALE;takeoff=0.;wait=0.;travel=0.;stabilize=0.;capture=0.
                if i==0:
                    wait=departure-start;takeoff=m['launch_s']*sc.timing;pos[2]=-30+sc.homes[owner][2];phase['takeoff_s']+=takeoff
                else:phase['hover_s']+=start-previous
                for target in sc.world_points(a.subtask_id):
                    d=math.dist(pos,target);near=m['approach_distance_m']
                    if d>near+2:travel+=((d-near)/m['transit_m_s']+near/m['approach_m_s'])*sc.timing;stabilize+=m['segment_overhead_s']*sc.timing
                    else:travel+=d/m['approach_m_s']*sc.timing;stabilize+=m['short_segment_overhead_s']*sc.timing
                    capture+=m['frames_per_point']*m['capture_seconds_per_frame']*sc.timing;pos=list(target)
                if abs((end-start)-(wait+takeoff+travel+stabilize+capture))>1e-5:raise ValueError('Energy phase duration disagrees with execution')
                phase['transfer_s']+=travel;phase['hover_s']+=stabilize+capture
                phase['sensor_increment_J']+=capture*sum(e['sensor_increment_W'][k] for k in sc.capabilities[a.resource_id]);previous=end
            phase['hover_s']+=horizon-previous
        if any(v< -1e-6 for v in phase.values()):raise ValueError('Negative energy phase')
        total_time=sum(phase[k] for k in ('ground_s','takeoff_s','transfer_s','hover_s'))
        if abs(total_time-horizon)>1e-5:raise ValueError('Energy phases do not partition episode')
        total=phase['ground_s']*e['ground_standby_W']+phase['takeoff_s']*e['takeoff_W']+phase['transfer_s']*e['transfer_W']+phase['hover_s']*e['hover_base_W']+phase['sensor_increment_J']
        output[owner]=dict(phases=phase,total_J=total)
    host_active=sum((a.actual_end_time-a.start_time)*SCALE for a in s.assignments if a.status=='finished' and s.get_resource(a.resource_id).owner_uav_id=='HOST')
    host_idle=horizon-host_active
    if host_idle< -1e-5:raise ValueError('HOST execution overlaps')
    host=host_active*e['host_active_W']+host_idle*e['host_idle_W'];uav=sum(v['total_J'] for v in output.values())
    return dict(available=True,measured=False,parameters=copy.deepcopy(e),horizon_s=horizon,owners=output,
        host_phases=dict(active_s=host_active,idle_s=host_idle),uav_total_J=uav,host_total_J=host,total_J=uav+host)
