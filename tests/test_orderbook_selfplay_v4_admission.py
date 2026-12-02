"""CPU checks of the new resource stopping rule; no CUDA or provider calls."""
import unittest
from copy import deepcopy
from selfplay.orderbook_selfplay_v4.admission import timing_gate, stopping_receipt


class ResourcePlanTests(unittest.TestCase):
    def inputs(self):
        common=dict(games=16,rounds=8,batch_size=8,token_width=1170,completed=True,native_cuda=True,repetition=1)
        cycles=[dict(common,kind='cycle',intent_sha256='a'*64,wall_seconds=150.,
                     learner_rows=256,temporary_optimizer_steps=1,state_restored=True)]
        evaluations=[dict(common,kind='evaluation',intent_sha256='b'*64,wall_seconds=20.)]
        budget=dict(elapsed_seconds=1000,remaining_seconds=35000,combined_hourly_rate=5.455297619047619,
                    reservation_usd=60,main_cap_usd=49,admission_cap_usd=6,protected_seconds=1800,
                    maximum_checkpoint_load_seconds=2.)
        return cycles,evaluations,budget

    def test_forecast_full_schedule_failure_does_not_abort_real_learning(self):
        c,e,b=self.inputs(); report=timing_gate(c,e,b)
        self.assertTrue(report['passed'])
        self.assertFalse(report['full_schedule_forecast_fits'])
        self.assertTrue(report['full_schedule_forecast_is_advisory'])
        self.assertEqual(report['target_updates'],256)
        self.assertEqual(report['smoke_repetitions'],1)
        self.assertEqual(report['evaluation_reserve_seconds'],1.25*(256*20/16+4))
        self.assertEqual(report['initial_cycle_reserve_seconds'],187.5)

    def test_time_for_a_retained_update_and_entire_final_pair_is_required(self):
        c,e,b=self.inputs(); b['remaining_seconds']=2800
        self.assertFalse(timing_gate(c,e,b)['passed'])
        c,e,b=self.inputs(); e[0]['wall_seconds']=2000; b['elapsed_seconds']=2200; b['remaining_seconds']=33800
        self.assertFalse(timing_gate(c,e,b)['passed'])

    def test_duplicate_repetitions_missing_correctness_or_bad_geometry_rejected(self):
        for key,value in [('completed',False),('state_restored',False),('token_width',500),
                          ('temporary_optimizer_steps',0),('learner_rows',16),('native_cuda',False)]:
            c,e,b=self.inputs();c[0][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError): timing_gate(c,e,b)
        c,e,b=self.inputs()
        with self.assertRaises(ValueError): timing_gate(c+c,e,b)
        c[0]['intent_sha256']=e[0]['intent_sha256']
        with self.assertRaises(ValueError): timing_gate(c,e,b)

    def test_startup_cost_deadline_and_original_caps_cannot_reset(self):
        c,e,b=self.inputs();b['elapsed_seconds']=0
        with self.assertRaises(ValueError): timing_gate(c,e,b)
        c,e,b=self.inputs();b['remaining_seconds']=36000
        with self.assertRaises(ValueError): timing_gate(c,e,b)
        c,e,b=self.inputs();b['combined_hourly_rate']=6
        with self.assertRaises(ValueError): timing_gate(c,e,b)
        c,e,b=self.inputs();b['elapsed_seconds']=4000;b['remaining_seconds']=32000
        self.assertFalse(timing_gate(c,e,b)['passed'])
        c,e,b=self.inputs();b['maximum_checkpoint_load_seconds']=1e308
        with self.assertRaises(ValueError): timing_gate(c,e,b)

    def test_target_and_resource_stop_are_distinct_without_performance_input(self):
        kwargs=dict(checked_unix=1000,training_cutoff_unix=1010,hard_deadline_unix=5000,
                    next_cycle_reserve_seconds=20,evaluation_reserve_seconds=1000)
        partial=stopping_receipt(completed=37,**kwargs)
        full=stopping_receipt(completed=256,**kwargs)
        self.assertEqual(partial['reason'],'resource_cutoff')
        self.assertEqual(full['reason'],'target_reached')
        self.assertFalse(partial['training_may_resume'])
        kwargs['checked_unix']=800
        with self.assertRaises(ValueError): stopping_receipt(completed=37,**kwargs)


if __name__=='__main__': unittest.main()
