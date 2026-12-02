"""Injected CPU timing/byte fixtures for measured post-collection work.

No full panel is regenerated and no pretrained model or provider is used.
"""
from copy import deepcopy
import unittest
from unittest.mock import patch

from selfplay.orderbook_selfplay_v5 import admission as a, experiment as e, run as r


class ExclusiveJournal:
    def __init__(self): self.saved={}; self.admissions=0
    def admit(self): self.admissions+=1
    def write(self,path,value):
        if path in self.saved: raise FileExistsError(path)
        self.saved[path]=deepcopy(value)
        return r.digest(value)
    def intent(self,path,kind,value):return self.write(path,{'kind':kind,**value})


def profile_fixture(wall=20., test_double=False):
    return {'kind':'orderbook_selfplay_v5_saved_analysis_profile','repetition':1,
        'intent_sha256':'c'*64,'evaluation_intent_sha256':'b'*64,
        'collection_seal_sha256':'d'*64,'collection_sha256':'e'*64,
        'wall_seconds':wall,'games':16,'rounds':128,'strategic_seats':4,
        'replay_validations':1,'full_panel_digests':3,'model_calls':0,'optimizer_steps':0,
        'completed':True,'test_double_only':test_double}


def gate_inputs():
    common={'rounds':128,'strategic_seats':4,'batch_size':8,'token_width':4096,
            'completed':True,'native_cuda':True,'repetition':1}
    cycles=[dict(common,kind='cycle',games=2,intent_sha256='a'*64,wall_seconds=150.,
                 learner_rows=1024,temporary_optimizer_steps=1,state_restored=True)]
    evaluations=[dict(common,kind='evaluation',games=16,intent_sha256='b'*64,wall_seconds=20.,
                     collection_seal_sha256='d'*64)]
    budget={'elapsed_seconds':1000.,'remaining_seconds':35000.,'combined_hourly_rate':5.455297619047619,
            'reservation_usd':60.,'main_cap_usd':49.,'admission_cap_usd':6.,'protected_seconds':1800.,
            'maximum_checkpoint_load_seconds':2.,'maximum_hours':10.,'protected_cap_usd':5.,
            'batch_size':8,'token_width':4096}
    return cycles,evaluations,budget


class AnalysisProfileTests(unittest.TestCase):
    def panel(self):
        return {'panel':'calibration','completed_training_updates':0,'behavior_binding':{'version':0},
                'episodes':[{'fixture':i} for i in range(16)],'evidence':'scripted_test_double',
                'seal':{'kind':'synthetic_seal','payload_sha256':'f'*64}}

    def test_profiles_one_replay_two_replay_hashes_and_one_comparison_hash(self):
        panel=self.panel();journal=ExclusiveJournal();expected=e.digest(panel)
        with patch.object(e,'verify_evaluation_panel',return_value={'collection_sha256':expected}) as verify, \
             patch.object(r,'digest',wraps=r.digest) as replay_hash, \
             patch.object(e,'digest',wraps=e.digest) as comparison_hash, \
             patch.object(r.time,'monotonic',side_effect=[100.,120.]):
            result=r.profile_saved_analysis(panel,journal,'b'*64,allow_test_doubles=True)
        verify.assert_called_once_with(panel)
        self.assertEqual(sum(call.args==(panel,) for call in replay_hash.call_args_list),2)
        comparison_hash.assert_called_once_with(panel)
        self.assertEqual(result['wall_seconds'],20.)
        self.assertEqual(result['collection_sha256'],expected)
        self.assertEqual(result['model_calls'],0);self.assertEqual(result['optimizer_steps'],0)
        self.assertEqual(result['games'],16);self.assertEqual(result['rounds'],128)
        self.assertEqual(result['full_panel_digests'],3)
        self.assertEqual(set(journal.saved),{'admission/smoke/analysis-intent.json',
                                           'admission/smoke/analysis-profile.json'})

    def test_profile_attempt_is_once_only_and_does_not_repeat_replay(self):
        panel=self.panel();journal=ExclusiveJournal()
        with patch.object(e,'verify_evaluation_panel',return_value={'collection_sha256':e.digest(panel)}) as verify, \
             patch.object(r.time,'monotonic',side_effect=[0.,1.]):
            r.profile_saved_analysis(panel,journal,'b'*64,allow_test_doubles=True)
            with self.assertRaises(FileExistsError):
                r.profile_saved_analysis(panel,journal,'b'*64,allow_test_doubles=True)
        self.assertEqual(verify.call_count,1)

    def test_replay_or_hash_failure_preserves_intent_without_completed_profile(self):
        panel=self.panel();journal=ExclusiveJournal()
        with patch.object(e,'verify_evaluation_panel',return_value={'collection_sha256':'0'*64}) as verify:
            with self.assertRaisesRegex(ValueError,'changed'):
                r.profile_saved_analysis(panel,journal,'b'*64,allow_test_doubles=True)
        self.assertEqual(verify.call_count,1)
        self.assertEqual(set(journal.saved),{'admission/smoke/analysis-intent.json'})

    def test_profile_rejects_final_panel_or_fixture_as_native_before_replay(self):
        with patch.object(e,'verify_evaluation_panel') as verify:
            for panel,flag in [({**self.panel(),'panel':'final'},True),(self.panel(),False)]:
                journal=ExclusiveJournal()
                with self.assertRaisesRegex(ValueError,'existing saved calibration'):
                    r.profile_saved_analysis(panel,journal,'b'*64,allow_test_doubles=flag)
                self.assertEqual(journal.saved,{})
            verify.assert_not_called()


class AnalysisReserveTests(unittest.TestCase):
    def test_scale_covers_final_and_repeated_development_base_validation(self):
        c,evaluation,b=gate_inputs();profile=profile_fixture()
        report=a.timing_gate(c,evaluation,b,analysis_profile=profile)
        self.assertEqual(report['analysis_workload'],{'final_game_verifications':256,
            'development_game_verifications':256,'maximum_game_verifications':512,
            'full_panel_digests_per_verification':3})
        self.assertEqual(report['analysis_reserve_seconds'],600+1.25*512*20/16)
        self.assertEqual(report['analysis_seconds_per_game_verification'],1.25)
        self.assertAlmostEqual(report['training_available_seconds'],report['main_available_seconds']-
                               report['evaluation_reserve_seconds']-1400.)
        self.assertEqual(report['analysis_profile_intent_sha256'],profile['intent_sha256'])
        self.assertEqual(report['analysis_profile_collection_sha256'],profile['collection_sha256'])

    def test_missing_unbound_old_or_invalid_analysis_measurement_cannot_admit(self):
        c,evaluation,b=gate_inputs()
        with self.assertRaisesRegex(ValueError,'analysis profile'):a.timing_gate(c,evaluation,b)
        for key,value in [('games',32),('rounds',64),('replay_validations',0),('full_panel_digests',1),
                          ('model_calls',1),('optimizer_steps',1),('completed',False),
                          ('test_double_only',True),('evaluation_intent_sha256','f'*64),
                          ('collection_seal_sha256','f'*64),('intent_sha256','a'*64),
                          ('collection_sha256','unknown'),('wall_seconds',0),('wall_seconds',float('inf'))]:
            with self.subTest(key=key,value=value),self.assertRaises(ValueError):
                a.timing_gate(c,evaluation,b,analysis_profile={**profile_fixture(),key:value})

    def test_profile_elapsed_cost_and_analysis_space_are_included_without_extending_deadline(self):
        c,evaluation,b=gate_inputs();b['remaining_seconds']=4000.
        self.assertTrue(a.timing_gate(c,evaluation,b,analysis_profile=profile_fixture())['passed'])
        self.assertFalse(a.timing_gate(c,evaluation,b,analysis_profile=profile_fixture(80.))['passed'])
        c,evaluation,b=gate_inputs();b['elapsed_seconds']=185.
        with self.assertRaisesRegex(ValueError,'Startup and smoke'):
            a.timing_gate(c,evaluation,b,analysis_profile=profile_fixture())

    def test_exact_measured_reserve_survives_stop_and_original_deadline_validation(self):
        c,evaluation,b=gate_inputs();reserve=a.timing_gate(c,evaluation,b,analysis_profile=profile_fixture())['analysis_reserve_seconds']
        kwargs={'completed':7,'checked_unix':1000.,'training_cutoff_unix':1010.,'hard_deadline_unix':6000.,
                'next_cycle_reserve_seconds':20.,'evaluation_reserve_seconds':1000.,
                'analysis_reserve_seconds':reserve}
        receipt=a.stopping_receipt(**kwargs)
        self.assertEqual(receipt['analysis_reserve_seconds'],1400.)
        self.assertEqual(receipt['cleanup_reserve_seconds'],1800.)
        self.assertEqual(receipt['hard_deadline_unix'],6000.)
        with self.assertRaisesRegex(ValueError,'reserves must precede'):
            a.stopping_receipt(**{**kwargs,'hard_deadline_unix':5000.})
        kwargs.pop('analysis_reserve_seconds')
        with self.assertRaises(TypeError):a.stopping_receipt(**kwargs)


if __name__=='__main__':unittest.main()
