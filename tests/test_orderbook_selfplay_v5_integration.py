"""New tiny-CPU end-to-end wiring tests. They establish no Qwen/CUDA learning."""
import tempfile
from pathlib import Path
import unittest
from copy import deepcopy

from tests.test_orderbook_selfplay_v5_policy import TinyV5
from selfplay.orderbook_selfplay_v5.policy import rl_requests
from selfplay.orderbook_selfplay_v5.schedule import calibration_specs, training_specs, evaluation_specs, ROUNDS, GAMES_PER_COHORT
from selfplay.orderbook_selfplay_v5.experiment import collect_training_cohort, collect_evaluation_panel
from selfplay.orderbook_selfplay_v5.run import Journal, optimizer_progress


class SelfplayIntegrationTests(unittest.TestCase):
    def test_real_cohort_native_sampling_and_batched_reward_step(self):
        actor,learner=TinyV5('actor',batch_size=8),TinyV5('learner',batch_size=8)
        with tempfile.TemporaryDirectory() as folder:
            journal=Journal(Path(folder),'0'*64,10**12)
            cohort=collect_training_cohort(training_specs(1),actor,actor.binding,journal=journal,prefix='cohort',max_batch_size=8)
            requests=rl_requests(cohort)
            self.assertEqual(len(requests),GAMES_PER_COHORT*4*ROUNDS)
            self.assertEqual(len(cohort['episodes']),GAMES_PER_COHORT)
            self.assertTrue(all(e['learner_seats']==[0,1,2,3] for e in cohort['episodes']))
            scores=actor.score_requests(requests,actor.binding)
            intent=learner.rl_intent(cohort,scores,'integration-step')
            journal.write('training/1/optimizer-intent.json',intent)
            report=learner.rl_step(cohort,learner.binding,scores,intent)
            journal.write('training/1/optimizer-result.json',report)
            self.assertEqual(report['optimizer_steps'],1)
            self.assertEqual(len(report['sampling_rescore_checks']),GAMES_PER_COHORT*4*ROUNDS)
            self.assertEqual(len(report['gate_records']),GAMES_PER_COHORT*8*ROUNDS)
            progress=optimizer_progress(folder)
            self.assertEqual(progress['known_completed_optimizer_steps'],1)
            self.assertEqual(progress['published_checkpoint_updates'],0)
            self.assertFalse(progress['optimizer_outcome_unknown'])

    def test_final_panel_cannot_be_accessed_early(self):
        actor=TinyV5('actor',batch_size=8)
        with tempfile.TemporaryDirectory() as folder:
            journal=Journal(Path(folder),'0'*64,10**12)
            with self.assertRaises(ValueError):
                collect_evaluation_panel(evaluation_specs('final'),actor,actor.binding,panel='final',
                    completed_training_updates=255,journal=journal,prefix='forbidden',max_batch_size=8)
            self.assertEqual(len(actor.model.model.calls),0)

    def test_native_evaluation_only_samples_one_seat(self):
        actor=TinyV5('actor',batch_size=8)
        with tempfile.TemporaryDirectory() as folder:
            journal=Journal(Path(folder),'0'*64,10**12)
            panel=collect_evaluation_panel(evaluation_specs('calibration',1),actor,actor.binding,panel='calibration',
                completed_training_updates=0,journal=journal,prefix='eval',max_batch_size=8)
            self.assertEqual(len(panel['episodes']),16)
            self.assertEqual(len(actor.model.model.calls),2*ROUNDS)
            self.assertEqual(panel['evidence'],'saved_native_policy')

    def test_unfinished_optimizer_intent_is_unknown_not_zero(self):
        with tempfile.TemporaryDirectory() as folder:
            journal=Journal(Path(folder),'0'*64,10**12)
            journal.write('training/1/optimizer-intent.json',{'operation':'once'})
            progress=optimizer_progress(folder)
            self.assertTrue(progress['optimizer_outcome_unknown'])
            self.assertIsNone(progress['retained_updates'])
            self.assertIsNone(progress['weight_changing_updates'])
            with self.assertRaises(FileExistsError):
                journal.write('training/1/optimizer-intent.json',{'operation':'again'})

    def test_optimizer_steps_and_actual_weight_changes_are_separate(self):
        with tempfile.TemporaryDirectory() as folder:
            journal=Journal(Path(folder),'0'*64,10**12)
            for index,changed in ((1,0),(2,1)):
                journal.write(f'training/{index}/optimizer-intent.json',{'operation':'once'})
                journal.write(f'training/{index}/optimizer-result.json',{'optimizer_steps':1,
                    'weight_changing_updates':changed,'zero_gradient':not changed,'no_parameter_movement':not changed})
            progress=optimizer_progress(folder)
            self.assertEqual(progress['retained_updates'],2)
            self.assertEqual(progress['weight_changing_updates'],1)
            self.assertEqual(progress['zero_gradient_updates'],1)
            journal.write('training/3/optimizer-intent.json',{'operation':'once'})
            journal.write('training/3/optimizer-result.json',{'optimizer_steps':1})
            progress=optimizer_progress(folder)
            self.assertEqual(progress['retained_updates'],3)
            self.assertIsNone(progress['weight_changing_updates'])


if __name__ == '__main__': unittest.main()
