"""Include the development-diagnosed wait rule in all subsequent comparisons."""
from tr028_rules import controller as original_controller
from tr027_rollout_reference import forecast,rank
from ubisched.experiments.evaluation import choose_rule_actions

def controller(policy,algo=None):
 if policy!='rule_screen_wait':return original_controller(policy,algo)
 def choose(env,obs):
  proposals=[('earliest_deadline',choose_rule_actions(env,obs,policy='earliest_deadline')),('greedy_score',choose_rule_actions(env,obs,policy='greedy_score'))]
  if env.env._base.executor.next_event_time(env.state) is not None:
   proposals.append(('event_wait',{a:env.noop_index for a in env.agents}))
  candidates=[];seen=set()
  for label,joint in proposals:
   key=tuple(joint[a] for a in env.agents)
   if key in seen:continue
   seen.add(key)
   assert all(obs[a]['action_mask'][act] for a,act in joint.items())
   candidates.append(dict(name=label,joint=joint,**forecast(env,joint,int(env.tr028_case),env.tr028_condition)))
  assert 1<=len(candidates)<=3
  best=max(candidates,key=rank)
  return best['joint'],dict(selected=best['name'],candidates=candidates)
 return choose,None
