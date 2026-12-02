"""CPU-only endpoint protocol fixtures; synthetic draws are not neural results."""
from copy import deepcopy
import json
import unittest
from unittest.mock import MagicMock

from selfplay.orderbook_learning_v1.diagnostics import OBSERVATION_KEYS, digest
from selfplay.orderbook_learning_v1.experiment import (
    collect_economic_games, economic_specs, verify_economic_games,
)
from selfplay.orderbook_learning_v1.protocol import schedule


def binding(version):
    return {'checkpoint_id':'base' if version == 0 else f'cycle{version}',
            'version':version, 'adapter_sha256':f'{version:064x}',
            'base_identity':{'model':'CPU test double only'}}


class MemoryJournal:
    def __init__(self):
        self.records={}

    def admit(self):
        pass

    def write(self,path,value):
        if path in self.records:
            raise FileExistsError(path)
        self.records[path]=deepcopy(value)
        return digest(value)

    def intent(self,path,kind,payload):
        return self.write(path,{'kind':kind,**payload})


class HoldTestActor:
    def __init__(self):
        self.requests=[]

    def __call__(self,requests,checkpoint):
        self.requests.extend(deepcopy(requests));rows=[]
        for request in requests:
            index=request['actions'].index({'type':'hold'})
            vector=[-1000.]*len(request['actions']);vector[index]=0.
            rows.append({**deepcopy(request), 'action_index':index, 'action':{'type':'hold'},
                'old_log_probs':vector, 'old_log_prob':0., 'checkpoint':deepcopy(checkpoint),
                'policy_version':checkpoint['version'], 'actor_snapshot_sha256':checkpoint['adapter_sha256'],
                'thinking':False, 'test_double':True})
        return rows


class EconomicCollectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seeds=schedule()['seeds']['economics'];cls.actor=HoldTestActor();cls.journal=MemoryJournal()
        cls.records=collect_economic_games(cls.actor,binding(0),cls.seeds,cls.journal,'economics/base')

    def test_fixed_new_panel_both_seats_eight_rounds_and_visible_requests(self):
        specs=economic_specs(self.seeds)
        self.assertEqual(len(specs),32);self.assertEqual(len(self.records),32)
        self.assertEqual(len(self.actor.requests),256)
        families={}
        for spec in specs:
            families.setdefault(spec['scenario_family_id'],set()).add(spec['learner_seats'][0])
            self.assertEqual(spec['opponent'],'random');self.assertEqual(spec['split'],'economics')
            self.assertTrue(spec['episode_id'].startswith('orderbook-learning-v1-economics-'))
            self.assertEqual(spec['configuration']['max_rounds'],8)
        self.assertEqual(len(families),16);self.assertTrue(all(seats=={0,1} for seats in families.values()))
        for request in self.actor.requests:
            self.assertEqual(set(request['observation']),OBSERVATION_KEYS)
            self.assertNotIn('initial_state',request);self.assertNotIn('terminal_value',request['observation'])
        for record in self.records:
            self.assertEqual(len(record['events']),8);self.assertEqual(len(record['native_rows']),8)
            self.assertEqual(record['pnl'],record['final_state']['metrics']['absolute_pnl'][record['learner_seat']])
            self.assertEqual(record['reward'],record['returns'][record['learner_seat']])

    def test_fixed_seeds_and_ids_pair_base_final_without_checkpoint_leak(self):
        final_actor=HoldTestActor();final_journal=MemoryJournal()
        final=collect_economic_games(final_actor,binding(16),self.seeds,final_journal,'economics/final')
        self.assertEqual(final_actor.requests,self.actor.requests)
        self.assertEqual([r['pnl'] for r in final],[r['pnl'] for r in self.records])
        self.assertEqual([r['spec'] for r in final],[r['spec'] for r in self.records])
        self.assertEqual(final_journal.records['economics/final/seal.json']['checkpoint_binding'],binding(16))

    def test_replay_after_json_serialization_has_explicit_cpu_scope(self):
        stored=json.loads(json.dumps(self.records))
        result=verify_economic_games(stored,binding(0),self.seeds,digest(self.records))
        self.assertEqual((result['episodes'],result['candidate_decisions'],result['scenario_count']),(32,256,16))
        self.assertFalse(result['cuda_likelihood_validation_performed'])
        seal=self.journal.records['economics/base/seal.json']
        self.assertEqual(seal['kind'],'orderbook_learning_v1_economic_seal')
        self.assertEqual(seal['records_sha256'],digest(self.records))

    def test_raw_response_and_initial_state_survive_malformed_draw_no_retry(self):
        journal=MemoryJournal();actor=MagicMock(return_value=[{'malformed_native_evidence':'preserve'}])
        with self.assertRaises(ValueError):
            collect_economic_games(actor,binding(0),self.seeds,journal,'bad/base')
        self.assertEqual(actor.call_count,1)
        self.assertIn('bad/base/games/000/initial.json',journal.records)
        self.assertEqual(journal.records['bad/base/games/000/turn-00-raw.json']['rows'],
                         [{'malformed_native_evidence':'preserve'}])
        self.assertNotIn('bad/base/seal.json',journal.records)
        with self.assertRaises(FileExistsError):
            collect_economic_games(actor,binding(0),self.seeds,journal,'bad/base')
        self.assertEqual(actor.call_count,1)

    def test_wrong_endpoint_old_seeds_and_changed_panel_fail_before_actor(self):
        for checkpoint,seeds in ((binding(1),self.seeds),(binding(4),self.seeds),
                                 (binding(0),list(range(122_000_000,122_000_016))),
                                 (binding(0),self.seeds[::-1]),(binding(0),self.seeds[:-1])):
            actor=MagicMock();journal=MemoryJournal()
            with self.assertRaises(ValueError):collect_economic_games(actor,checkpoint,seeds,journal,'new/base')
            actor.assert_not_called();self.assertFalse(journal.records)

    def test_replay_detects_draw_state_summary_and_panel_tampering(self):
        for mutate in (
            lambda r:r.update(pnl=1000),
            lambda r:r['events'][0]['bot_action'].update(type='invalid'),
            lambda r:r['events'][0]['requests'][0]['observation'].update(private_signal=999),
            lambda r:r['native_rows'][0].update(terminal_return=1),
            lambda r:r['events'][0]['candidate_draw']['checkpoint'].update(version=16),
            lambda r:r['final_state'].update(seed=0),
        ):
            records=deepcopy(self.records);mutate(records[0])
            with self.assertRaises(ValueError):verify_economic_games(records,binding(0),self.seeds)
        with self.assertRaises(ValueError):verify_economic_games(self.records[:-1],binding(0),self.seeds)
        with self.assertRaises(ValueError):verify_economic_games(self.records,binding(0),self.seeds,'0'*64)


if __name__=='__main__':unittest.main()
