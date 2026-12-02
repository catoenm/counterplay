import unittest
import hashlib
from copy import deepcopy
from selfplay.orderbook_selfplay_v3.admission import timing_gate


class CompleteWorkAdmissionTests(unittest.TestCase):
    def inputs(self):
        common = dict(games=16, rounds=8, batch_size=8, token_width=1170, completed=True, native_cuda=True)
        cycles = [dict(common, kind='cycle', repetition=i, intent_sha256=hashlib.sha256(f'cycle{i}'.encode()).hexdigest(), wall_seconds=30.,
                       learner_rows=256, temporary_optimizer_steps=1, state_restored=True) for i in (1,2,3)]
        evaluations = [dict(common, kind='evaluation', repetition=i, intent_sha256=hashlib.sha256(f'eval{i}'.encode()).hexdigest(), wall_seconds=10.) for i in (1,2,3)]
        budget = dict(elapsed_seconds=600, remaining_seconds=49800, combined_hourly_rate=5.455297619047619,
                      reservation_usd=80, main_cap_usd=65, admission_cap_usd=10, protected_seconds=1800, maximum_checkpoint_load_seconds=1.)
        return cycles, evaluations, budget

    def test_full_fixed_workload_includes_final_panel_and_overhead(self):
        cycles, evaluations, budget = self.inputs()
        r = timing_gate(cycles, evaluations, budget)
        self.assertTrue(r['passed'])
        self.assertEqual(r['evaluation_games'], 1152)
        self.assertEqual(r['learner_decisions'], 65536)
        self.assertEqual(r['projected_main_seconds'], 1.5*(256*30 + 1152*10/16 + 3 + 600))

    def test_worst_complete_wall_time_controls_no_endpoint_fallback(self):
        cycles, evaluations, budget = self.inputs(); cycles[2]['wall_seconds'] = 200
        budget['elapsed_seconds'] = 1000; budget['remaining_seconds'] = 49400
        r = timing_gate(cycles, evaluations, budget)
        self.assertFalse(r['passed']); self.assertEqual(r['retained_updates'], 256)
        self.assertFalse(r['schedule_shortening_allowed'])

    def test_incomplete_duplicate_ungated_or_short_shape_rejected(self):
        for key, value in [('completed',False),('native_cuda',False),('state_restored',False),
                           ('learner_rows',32),('token_width',500),('batch_size',1),('temporary_optimizer_steps',0)]:
            with self.subTest(key=key):
                c,e,b=self.inputs(); c[0][key]=value
                with self.assertRaises(ValueError): timing_gate(c,e,b)
        c,e,b=self.inputs(); c[2]['intent_sha256']=c[0]['intent_sha256']
        with self.assertRaises(ValueError): timing_gate(c,e,b)

    def test_benchmark_time_and_cost_cannot_be_erased(self):
        c,e,b=self.inputs(); b['elapsed_seconds']=0
        with self.assertRaises(ValueError): timing_gate(c,e,b)
        c,e,b=self.inputs(); b['combined_hourly_rate']=6
        with self.assertRaises(ValueError): timing_gate(c,e,b)

    def test_elapsed_budget_and_remaining_deadline_each_bind(self):
        c,e,b=self.inputs(); b['remaining_seconds']=1000
        self.assertFalse(timing_gate(c,e,b)['passed'])
        c,e,b=self.inputs(); b['elapsed_seconds']=8000; b['remaining_seconds']=42400
        self.assertFalse(timing_gate(c,e,b)['passed'])

    def test_extended_lease_malformed_digest_and_overflow_rejected(self):
        c,e,b=self.inputs(); b['remaining_seconds']=50400
        with self.assertRaises(ValueError): timing_gate(c,e,b)
        c,e,b=self.inputs(); c[0]['intent_sha256']='not-a-digest'
        with self.assertRaises(ValueError): timing_gate(c,e,b)
        c,e,b=self.inputs(); b['maximum_checkpoint_load_seconds']=1e308
        with self.assertRaises(ValueError): timing_gate(c,e,b)


if __name__ == '__main__': unittest.main()
