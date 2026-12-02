"""New CPU integration only: real simulator, tiny synthetic language-model stub.

These tests establish wiring and execution counts, not Qwen throughput or
learning. No pretrained models, provider calls, or historical tests are run.
"""
from copy import deepcopy
import math
import unittest

from selfplay.orderbook_throughput_v1 import rollouts
from tests.test_orderbook_throughput_policy import make_policy


def economic_path(cohort):
    return [{"episode_id": episode["episode_id"], "returns": episode["returns"],
             "actions": [[row["action"] for row in event["draws"]]
                         for event in episode["events"]],
             "states": [event["after"] for event in episode["events"]]}
            for episode in cohort["episodes"]]


class ThroughputIntegrationTests(unittest.TestCase):
    def test_collector_reaches_real_tensor_batches_and_replays(self):
        actor = make_policy(batch_size=4)
        specs = rollouts.cohort_specs(1, episodes=4, max_rounds=8)
        cohort = rollouts.collect_cohort(specs, actor, actor.binding, max_batch_size=4)
        calls = actor.model.model.calls
        self.assertEqual(cohort["collection_counters"]["decisions"], 64)
        self.assertEqual(cohort["collection_counters"]["learner_decisions"], 32)
        self.assertEqual(len(calls), 16)
        self.assertTrue(all(tuple(call["tokens"].shape) == (4, 8) for call in calls))
        self.assertTrue(all(not call["grad_enabled"] for call in calls))
        rollouts.verify_cohort(cohort)

    def test_chunking_and_game_order_preserve_seeded_economic_paths(self):
        specs = rollouts.cohort_specs(2, episodes=4, max_rounds=3)
        first = make_policy(batch_size=4)
        second = make_policy(batch_size=4)
        a = rollouts.collect_cohort(specs, first, first.binding, max_batch_size=1)
        b = rollouts.collect_cohort(specs, second, second.binding, max_batch_size=6,
                                   game_order=[s["episode_id"] for s in reversed(specs)])
        self.assertEqual(economic_path(a), economic_path(b))
        self.assertLess(len(second.model.model.calls), len(first.model.model.calls))
        self.assertTrue(any(row["execution_batch"]["active_count"] < 4
                            for episode in b["episodes"] for event in episode["events"]
                            for row in event["draws"]))

    def test_real_public_views_pass_through_supervised_primitive(self):
        actor, learner = make_policy(batch_size=4), make_policy("learner", batch_size=4)
        cohort = rollouts.collect_cohort(rollouts.cohort_specs(3, episodes=4, max_rounds=2),
                                        actor, actor.binding, max_batch_size=4)
        requests = [deepcopy(event["requests"][episode["learner_seats"][0]])
                    for episode in cohort["episodes"] for event in episode["events"]][:5]
        examples = [{"example_id": f"synthetic-integration-{i}", "split": "sft_train",
                     "request": request, "target_action": {"type": "hold"}}
                    for i, request in enumerate(requests)]
        actor_scores = actor.score_requests(requests, actor.binding)
        intent = learner.optimizer_intent(examples, actor_scores, "synthetic-integration")
        report = learner.supervised_step(examples, learner.binding, actor_scores, intent)
        self.assertEqual(report["examples"], 5)
        self.assertEqual(report["optimizer_steps"], 1)
        self.assertEqual(report["physical_forward_calls"], 4)
        self.assertEqual(report["backward_calls"], 2)
        self.assertEqual(len(report["gate_records"]), 10)
        self.assertTrue(math.isfinite(report["loss"]))
        self.assertIsNone(learner.binding)
        self.assertEqual(learner.pending_version, 1)
        self.assertEqual(actor.binding["version"], 0)


if __name__ == "__main__":
    unittest.main()
