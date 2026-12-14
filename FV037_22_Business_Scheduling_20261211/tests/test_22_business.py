import copy,sys,unittest
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from civil_env import CONFIG,Scenario,make_env,metrics,SCALE
from civil_train import setup,episode
from business_reward import terminal_table,completed_objective
from warmstart import extend_state
from tr032_adapter import CommonGraphTransformer

class BusinessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.args,cls.policy,cls.trainer,cls.dims,cls.transfer=setup('cpu',71)
    def test_counts_and_capacity(self):
        scenario=Scenario(103730010)
        self.assertEqual(len(scenario.jobs),42);self.assertEqual(len(scenario.business_terminals),22)
        self.assertEqual(sum(len(v) for v in scenario.region_terminals.values()),20)
        self.assertEqual(CONFIG['training']['max_tasks'],48);self.assertEqual(self.dims[2],145)
        self.assertEqual(len(terminal_table(scenario)),22)
    def test_fixed_arrivals_and_deadlines_across_cases(self):
        cases=[Scenario(seed) for seed in [103730010,103730013]]
        tables=[{j['id']:(j['arrival_s'],j['deadline_s'],j['priority']) for j in s.jobs} for s in cases]
        self.assertEqual(tables[0],tables[1])
        other=Scenario(103730011)
        self.assertEqual({j['id']:j['arrival_s'] for j in cases[0].jobs},{j['id']:j['arrival_s'] for j in other.jobs})
        self.assertEqual([CONFIG['regions'][i]['priority'] for i in range(5)],[3,2,3,1,2])
    def test_visible_observation_excludes_future_jobs(self):
        env=make_env(103730010);obs,_=env.reset()
        for local in obs.values():
            for tid in local['task_ids']:self.assertLessEqual(env.env.scenario.byid[tid]['arrival_s'],env.state.now*SCALE+1e-7)
        self.assertNotIn('GLOBAL_report',obs[env.agents[0]]['task_ids'])
    def test_metric_denominator_is_22_when_nothing_completed(self):
        env=make_env(103730010);env.reset();result=metrics(env)
        self.assertEqual(result['business_counts']['total'],22);self.assertEqual(result['regional_counts']['total'],20)
        self.assertEqual(result['completion_rate'],0.);self.assertEqual(result['deadline_met_rate'],0.)
    def test_declared_deadline_boundary_and_late_completion(self):
        s=Scenario(103730010);finish={t:s.byid[t]['deadline_s'] for t in s.business_terminals}
        good=completed_objective(s,finish,CONFIG['reward']);late=dict(finish);late[s.business_terminals[0]]+=1.
        self.assertGreater(good,completed_objective(s,late,CONFIG['reward']))
    def test_source_actor_padding_preserves_valid_logits(self):
        # Same first 32 slots, with the added 16 slots masked. No geometry rewrite.
        layout=copy.deepcopy(self.policy.layout);layout.T=32
        layout.shapes=copy.deepcopy(layout.shapes)
        for key in ['tasks','pairs','task_valid','urgency','dependency_features']:
            layout.shapes[key]=(32,)+layout.shapes[key][1:]
        layout.shapes['dependency_matrix']=(32,32)
        old=CommonGraphTransformer(layout,True).eval()
        cp=torch.load(Path(__file__).resolve().parents[1]/CONFIG['warmstart']['file'],map_location='cpu',weights_only=True)
        old.load_state_dict({k.removeprefix('network.'):v for k,v in cp['actor'].items()},strict=True)
        env=make_env(103730010);obs,_=env.reset()
        from tr032_adapter import observation_packet
        packet,_=observation_packet(env,obs,self.policy.layout);new_input=self.policy.layout.unpack(torch.from_numpy(packet))
        old_input={k:(v[:,:32,:32].clone() if k=='dependency_matrix' else v[:,:32].clone() if k in ['tasks','pairs','task_valid','urgency','dependency_features'] else v.clone()) for k,v in new_input.items()}
        self.policy.actor.eval()
        with torch.no_grad():a=old(old_input);b=self.policy.actor.network(new_input)
        self.assertTrue(torch.allclose(a[:,:96],b[:,:96],atol=3e-5,rtol=1e-5))
        self.assertTrue(torch.allclose(a[:,-1],b[:,-1],atol=3e-5,rtol=1e-5))
    def test_real_edf_episode_audits_all_businesses(self):
        _,r=episode(None,None,103730010,True,'edf')
        self.assertEqual(r['business_counts']['completed'],22);self.assertEqual(r['audit']['assignments'],42)
        self.assertTrue(r['audit']['dependencies_valid']);self.assertEqual(r['completion_rate'],1.)
        self.assertAlmostEqual(r['deadline_met_rate'],r['business_counts']['on_time']/22.)
    def test_paired_methods_share_scenario_inputs(self):
        _,a=episode(None,None,103730011,True,'edf');_,b=episode(None,None,103730011,True,'eft')
        self.assertEqual(a['scenario_fingerprint'],b['scenario_fingerprint'])
        self.assertTrue(a['audit']['owner_exclusion_valid']);self.assertTrue(b['audit']['owner_exclusion_valid'])

if __name__=='__main__':unittest.main()
