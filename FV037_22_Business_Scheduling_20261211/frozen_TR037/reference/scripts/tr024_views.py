"""Construct peer features and Critic inputs from a fresh, explicit observation.

No retained state cache or global patch. All task/resource execution stays in
the unchanged core. The collector only reuses its own current observation.
"""
import torch
from tr023_fast_env import FastPeerEnv
from tr023_scenarios import build_case,PROFILES
from ubisched.config import make_scorer
from ubisched.scheduling.multi_agent_env import MultiAgentSchedulerEnv
from ubisched.scheduling.scheduler_env import RewardConfig
from ubisched.algorithms.mappo_baseline import Transition,Episode


class ObservationViewsEnv(FastPeerEnv):
    def _augment_owned(self,observations):
        # Called only on a newly returned core observation, never on caller data.
        # Original PeerEnv.augment remains available with its original semantics.
        agent_ids=list(self.agents)
        task_count=len(observations[agent_ids[0]]['task_ids'])
        by_task=[[] for _ in range(task_count)]
        for owner in agent_ids:
            local=observations[owner]
            for ti in range(task_count):
                for ri,rid in enumerate(local['resource_ids']):
                    cell=local['match_features'][ti][ri]
                    if cell[0]:by_task[ti].append((owner,cell[2],cell[3],rid))
        den=max(1,(self.max_agents-1)*self.max_resources_per_uav)
        for owner,local in observations.items():
            extras=[]
            for ti in range(self.max_tasks):
                candidates=[(latency,energy,rid) for peer,latency,energy,rid in by_task[ti] if peer!=owner] if ti<task_count else []
                if candidates:
                    latency,energy,_=min(candidates)
                    extras.append([1.,latency,energy,min(1.,len(candidates)/den)])
                else:extras.append([0.]*4)
            local['match_features']=[[list(cell)+extras[ti] for cell in row] for ti,row in enumerate(local['match_features'])]
        return observations

    def reset(self,**kwargs):
        obs,info=self.env.reset(**kwargs)
        return self._augment_owned(obs),info

    def observe(self):return self._augment_owned(self.env.observe())

    def step(self,actions):
        obs,reward,terminated,truncated,info=self.env.step(actions)
        return self._augment_owned(obs),reward,terminated,truncated,info

    def global_view(self,observations):
        """Same Critic vector as FastPeerEnv.state_vector, for this observation.

        Callers pass the very observation used to choose the current action.
        Calling state_vector() without this explicit view retains original fresh
        state semantics, including external mutations and reset.
        """
        env=self.env;first=observations[self.agents[0]]
        resources=[];matches=[];urgency=[]
        for agent in self.agents:
            local=observations[agent]
            resources.extend(local['resource_features'])
            matches.extend([[cell[:7] for cell in row] for row in local['match_features']])
            if env.include_deadline_features:urgency.extend(local['urgency_features'])
        missing=self.max_agents-len(self.agents)
        resources.extend([[0.]*env._resource_feature_dim for _ in range(missing*self.max_resources_per_uav)])
        matches.extend([[[0.]*7 for _ in range(self.max_resources_per_uav)] for _ in range(missing*self.max_tasks)])
        if env.include_deadline_features:urgency.extend([0.]*(missing*env.noop_index))
        return ([float(first['time'])/1000.]
            +[float(v) for row in first['task_features'] for v in row]
            +[float(v) for row in resources for v in row]
            +[float(v) for group in matches for row in group for v in row]+urgency)


def make_env(seed,n_agents,condition='normal',capacity=None):
    tasks,resources,_=build_case(seed,n_agents,condition);cap=capacity or PROFILES[n_agents]
    return ObservationViewsEnv(MultiAgentSchedulerEnv(tasks,resources,make_scorer(),**cap,
        max_steps=max(120,8*cap['max_tasks']+20),
        reward_config=RewardConfig(late_fixed_penalty=.3,late_time_penalty=.05),
        include_deadline_features=True,include_dependency_features=True))


def sample_episode(algo,env,*,greedy=False):
    # Same collector order, action selection, rewards and bootstrap as the core;
    # only global state construction uses the explicit observation above.
    obs,_=env.reset();trajectory=[];episode_return=0.
    while True:
        agent_inputs,masks,actions,old_logprobs=algo.select_actions(env,obs,greedy=greedy)
        global_input=torch.tensor(env.global_view(obs),dtype=torch.float32)
        with torch.no_grad():value=algo.critic(global_input).item()
        joint_actions={agent:int(actions[i]) for i,agent in enumerate(env.agents)}
        obs,reward,terminated,truncated,info=env.step(joint_actions)
        trajectory.append(Transition(observations=agent_inputs,global_state=global_input,
            masks=masks,actions=actions,old_logprobs=old_logprobs,old_value=value,reward=reward,
            actor_inputs=algo._last_actor_inputs))
        episode_return+=reward
        if terminated or truncated:break
    with torch.no_grad():
        bootstrap_value=algo.critic(torch.tensor(env.global_view(obs),dtype=torch.float32)).item() if truncated else 0.
    return Episode(transitions=trajectory,bootstrap_value=bootstrap_value,team_reward=episode_return,
        completion_rate=info['completion_rate'],conflicts=info['conflicts_total'],status=info['status'])
