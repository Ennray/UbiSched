"""Build the same centralized Critic vector without repeated local observations.

No cross-call cache, no mutation of the core environment or global configuration.
Critic keeps the original seven pair fields, not the Actor's eleven fields.
"""
from tr023_scenarios import PeerEnv,build_case,PROFILES
from ubisched.config import make_scorer
from ubisched.scheduling.multi_agent_env import MultiAgentSchedulerEnv
from ubisched.scheduling.scheduler_env import RewardConfig


class FastPeerEnv(PeerEnv):
    def state_vector(self):
        env=self.env
        raw=env._base.observe()
        env._validate_capacities(raw)
        tasks=env._pad(raw['task_features'],env.max_tasks,env._task_feature_dim)
        index={rid:i for i,rid in enumerate(raw['resource_ids'])}
        resources=[];matches=[];urgency=[]
        n_resources=len(raw['resource_ids'])
        for agent in env.agents:
            ids=env.resource_ids_by_agent[agent];indices=[index[rid] for rid in ids]
            resources.extend(env._pad([raw['resource_features'][i] for i in indices],env.max_resources_per_uav,env._resource_feature_dim))
            for ti in range(env.max_tasks):
                cells=[raw['match_features'][ti][i] for i in indices] if ti<len(raw['task_ids']) else []
                matches.append(env._pad(cells,env.max_resources_per_uav,env._match_feature_dim))
            if env.include_deadline_features:
                local=[0.0]*env.noop_index
                for ti,task_id in enumerate(raw['task_ids']):
                    for ri,resource_id in enumerate(ids):
                        if not raw['action_mask'][ti*n_resources+indices[ri]]:continue
                        task=env.state.get_subtask(task_id)
                        if task.deadline<=0:continue
                        resource=env.state.get_resource(resource_id)
                        # Import at call time, as the original observe() does, so
                        # the scoped ideal-communication estimator is respected.
                        from ubisched.graph.data_transfer import estimate_data_transfer
                        transfer=estimate_data_transfer(env.state,task_id,resource_id)
                        estimate=env._base.scorer.estimate_execution(task,resource,env.state.now,transfer)
                        slack=task.deadline-env.state.now-estimate.latency
                        local[ti*env.max_resources_per_uav+ri]=max(0.0,min(1.0,1.0-slack/20.0))
                urgency.extend(local)
        missing=env.max_agents-len(env.agents)
        resources += [[0.0]*env._resource_feature_dim for _ in range(missing*env.max_resources_per_uav)]
        matches += [[[0.0]*env._match_feature_dim for _ in range(env.max_resources_per_uav)] for _ in range(missing*env.max_tasks)]
        if env.include_deadline_features:urgency += [0.0]*(missing*env.noop_index)
        return ([float(raw['time'])/1000.0]
                +[float(v) for row in tasks for v in row]
                +[float(v) for row in resources for v in row]
                +[float(v) for group in matches for row in group for v in row]
                +urgency)


def make_env(seed,n_agents,condition='normal',capacity=None):
    tasks,resources,_=build_case(seed,n_agents,condition)
    cap=capacity or PROFILES[n_agents]
    return FastPeerEnv(MultiAgentSchedulerEnv(tasks,resources,make_scorer(),**cap,
        max_steps=max(120,8*cap['max_tasks']+20),
        reward_config=RewardConfig(late_fixed_penalty=.3,late_time_penalty=.05),
        include_deadline_features=True,include_dependency_features=True))
