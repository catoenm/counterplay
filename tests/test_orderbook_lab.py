"""CPU tests for the order-book lab. They use scripted bots and a tiny random model."""
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest import mock

from selfplay.orderbook_lab import config, game, prompt

try:
    import torch
    from selfplay.orderbook_lab import policy as policy_module, train
except ModuleNotFoundError:   # the game and config tests still run without torch
    torch = None

TOY = ["model.name=toy", "model.device=cpu", "model.trainable=all", "env.max_rounds=4",
       "eval.dev_families=2", "eval.final_families=2", "eval.bootstrap=50"]


def uniform_actor(items, rngs):
    return [(rng.randrange(len(item["actions"])), None) for item, rng in zip(items, rngs)]


class ConfigTests(unittest.TestCase):
    def test_overrides_and_validation(self):
        cfg = config.load(None, ["train.updates=3", "train.lineup=[\"learner\",\"signal\",\"hold\",\"random\"]",
                                 "train.reward_scale=8"])
        self.assertEqual((cfg.train.updates, cfg.train.lineup[1], cfg.train.reward_scale), (3, "signal", 8.0))
        for bad in ("train.nonsense=1", "train.mode=\"ppo\"", "train.updates=\"many\"",
                    "train.lineup=[\"past\",\"learner\",\"hold\",\"hold\"]", "eval.opponents=[\"learner\"]"):
            with self.assertRaises(ValueError, msg=bad):
                config.load(None, [bad])

    def test_shipped_configs_load(self):
        files = sorted(Path("configs/lab").glob("*.toml"))
        self.assertTrue(files)
        for path in files:
            config.load(path)


class GameTests(unittest.TestCase):
    def setUp(self):
        self.cfg = config.load(None, ["env.max_rounds=8"])

    def test_round_profit_sums_to_settlement_and_hold_earns_nothing(self):
        games = game.play_games(self.cfg, [11, 12], [["signal", "random", "hold", "random"]] * 2, {}, record="all")
        for played in games:
            self.assertEqual([sum(r) for r in played.round_profit], played.profit)
            self.assertEqual(played.profit[2], 0)
            self.assertEqual([sum(c.values()) for c in played.by_counterparty], played.profit)
            self.assertEqual(len(played.decisions), 4 * 8)

    def test_same_seeds_reproduce_and_other_seats_do_not_disturb_a_seat_stream(self):
        lineup = [["model", "random", "signal", "model"]]
        first = game.play_games(self.cfg, [21], lineup, {"model": uniform_actor}, sample_seed=5)
        again = game.play_games(self.cfg, [21], lineup, {"model": uniform_actor}, sample_seed=5)
        other = game.play_games(self.cfg, [21], lineup, {"model": uniform_actor}, sample_seed=6)
        self.assertEqual(first[0].profit, again[0].profit)
        self.assertEqual([d.choice for d in first[0].decisions], [d.choice for d in again[0].decisions])
        self.assertNotEqual([d.choice for d in first[0].decisions], [d.choice for d in other[0].decisions])

    def test_signal_bot_beats_hold_beats_random_on_the_panel(self):
        scores = {bot: game.evaluate(self.cfg, bot, {}, "dev") for bot in ("hold", "random", "signal")}
        self.assertEqual(scores["hold"]["mean_profit"], 0)
        self.assertGreater(scores["signal"]["mean_profit"], 5)
        self.assertLess(scores["random"]["mean_profit"], 0)
        self.assertEqual(scores["signal"]["teacher_agreement"], 1.0)
        self.assertEqual(scores["signal"]["games"], 8 * 2 * 4)

    def test_paired_difference(self):
        base = {"family_mean_profit": {"1": 0.0, "2": 2.0, "3": 4.0}}
        final = {"family_mean_profit": {"1": 1.0, "2": 3.0, "3": 5.0}}
        result = game.paired_difference(base, final, 200)
        self.assertEqual((result["mean_difference"], result["interval_95"]), (1.0, [1.0, 1.0]))

    def test_shuffled_menu_changes_order_not_content(self):
        shuffled = config.load(None, ["env.max_rounds=3", "prompt.menu=shuffled"])
        plain = config.load(None, ["env.max_rounds=3"])
        a = game.play_games(shuffled, [31], [["hold"] * 4], {}, record="all")[0].decisions
        b = game.play_games(plain, [31], [["hold"] * 4], {}, record="all")[0].decisions
        key = lambda action: json.dumps(action, sort_keys=True)
        self.assertTrue(all(sorted(map(key, x.actions)) == sorted(map(key, y.actions)) for x, y in zip(a, b)))
        self.assertTrue(any(x.actions != y.actions for x, y in zip(a, b)))


class PromptTests(unittest.TestCase):
    def test_prompt_shows_only_the_seat_view(self):
        cfg = config.load(None, ["env.max_rounds=6"])
        decisions = game.play_games(cfg, [41], [["signal"] * 4], {}, record="all")[0].decisions
        d = decisions[-1]
        compact = prompt.render(d.observation, d.actions, "compact")
        full = prompt.render(d.observation, d.actions, "full")
        self.assertIn(f"Your private signal: {d.observation['private_signal']}", compact)
        self.assertIn("A: hold", compact)
        self.assertIn("Whole-game totals", full)
        self.assertNotIn("Whole-game totals", compact)
        self.assertGreater(len(full), len(compact))
        # The observation never carries the settlement value or strategy labels.
        self.assertNotIn("terminal_value", json.dumps(d.observation))
        self.assertNotIn("dca_buyer", json.dumps(d.observation))


@unittest.skipIf(torch is None, "torch is not installed in this environment")
class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = config.load(None, TOY)
        cls.games = game.play_games(cls.cfg, [51, 52], [["signal", "random", "signal", "random"]] * 2, {},
                                    record="all", teacher="signal")
        cls.decisions = [d for played in cls.games for d in played.decisions]

    def policy(self, *overrides):
        cfg = config.load(None, TOY + list(overrides))
        return policy_module.LabelPolicy(cfg.model, cfg.prompt, seed=3)

    def test_batched_scores_match_single_scores_and_are_distributions(self):
        policy = self.policy()
        ids = [policy.encode(d.observation, d.actions) for d in self.decisions[:6]]
        counts = [len(d.actions) for d in self.decisions[:6]]
        with torch.no_grad():
            together = policy.log_probs(ids, counts)
            alone = torch.cat([policy.log_probs([i], [c]) for i, c in zip(ids, counts)])
        for row, count in enumerate(counts):
            self.assertTrue(torch.allclose(together[row, :count], alone[row, :count], atol=1e-4))
            self.assertAlmostEqual(float(together[row, :count].exp().sum()), 1.0, places=4)
            self.assertTrue(torch.isinf(together[row, count:]).all())

    def test_lora_starts_as_identity_and_only_adapters_train(self):
        plain, lora = self.policy(), self.policy("model.trainable=lora", "model.lora_layers=1", "model.lora_rank=4")
        d = self.decisions[0]
        ids, count = [plain.encode(d.observation, d.actions)], [len(d.actions)]
        with torch.no_grad():
            self.assertTrue(torch.allclose(plain.log_probs(ids, count), lora.log_probs(ids, count), atol=1e-5))
        names = list(lora.trainable())
        self.assertEqual(len(names), 4 * 2)   # q, k, v, o in one block, two matrices each
        self.assertTrue(all("lora_" in name and ".layers.1." in name for name in names))

    def test_supervised_steps_raise_teacher_probability(self):
        policy = self.policy()
        optimizer = torch.optim.AdamW(list(policy.trainable().values()), lr=3e-3)
        examples = [{"observation": d.observation, "actions": d.actions, "choice": d.teacher, "weight": 1.0}
                    for d in self.decisions]
        first = policy.gradient_step(examples, optimizer)
        for _ in range(8):
            last = policy.gradient_step(examples, optimizer)
        self.assertLess(last["loss"], first["loss"] - 0.2)
        self.assertAlmostEqual(first["loss"], -first["chosen_logp"], places=5)

    def test_positive_advantage_raises_and_negative_lowers_action_probability(self):
        d = self.decisions[0]
        for weight in (1.0, -1.0):
            policy = self.policy()
            optimizer = torch.optim.SGD(list(policy.trainable().values()), lr=0.05)
            ids, count = [policy.encode(d.observation, d.actions)], [len(d.actions)]
            with torch.no_grad():
                before = float(policy.log_probs(ids, count)[0, 1])
            policy.gradient_step([{"observation": d.observation, "actions": d.actions, "choice": 1, "weight": weight}],
                                 optimizer, grad_clip=100.0)
            with torch.no_grad():
                after = float(policy.log_probs(ids, count)[0, 1])
            self.assertGreater((after - before) * weight, 0)

    def test_gradient_accumulates_identically_across_batch_sizes(self):
        examples = [{"observation": d.observation, "actions": d.actions, "choice": d.teacher, "weight": 0.5}
                    for d in self.decisions[:8]]
        results = []
        for budget in (10 ** 7, 1):   # one big batch versus one example per batch
            policy = self.policy(f"model.train_batch_tokens={budget}")
            policy.gradient_step(examples, torch.optim.SGD(list(policy.trainable().values()), lr=0.1), grad_clip=1e9)
            results.append(policy.state())
        for name in results[0]:
            self.assertTrue(torch.allclose(results[0][name], results[1][name], atol=1e-5), name)

    def test_snapshot_swap_restores_current_weights(self):
        policy = self.policy()
        current, other = policy.state(), {k: v + 1 for k, v in policy.state().items()}
        with policy.using(other):
            self.assertTrue(all(torch.equal(policy.state()[k], other[k]) for k in other))
        self.assertTrue(all(torch.equal(policy.state()[k], current[k]) for k in current))


@unittest.skipIf(torch is None, "torch is not installed in this environment")
class TrainTests(unittest.TestCase):
    def test_reward_to_go_and_terminal_returns(self):
        cfg = config.load(None, ["train.reward_scale=2", "train.discount=0.5"])
        self.assertEqual(train.returns([4, 0, 8], cfg), [3.0, 2.0, 4.0])
        cfg = config.load(None, ["train.credit=terminal", "train.reward=bounded"])
        self.assertEqual(train.returns([100, 0, 28], cfg), [0.5, 0.5, 0.5])

    def test_time_baseline_leaves_out_the_credited_game(self):
        cfg = config.load(None, ["env.max_rounds=2", "train.normalize_advantage=false", "train.reward_scale=1"])
        def played(profit):
            decisions = [game.Decision(0, 0, r, "learner", {}, [{"type": "hold"}], 0, 0.0) for r in range(2)]
            return game.Game(0, ["learner", "hold", "hold", "hold"], [sum(profit), 0, 0, 0],
                             [profit, [0, 0], [0, 0], [0, 0]], [{}] * 4, [0] * 4, decisions)
        examples = train.rl_examples([played([1, 2]), played([5, 6]), played([0, 0])], cfg)
        # returns-to-go: [3, 2], [11, 6], [0, 0]; baseline = mean of the other two games at that round
        self.assertEqual([e["weight"] for e in examples], [3 - 5.5, 2 - 3.0, 11 - 1.5, 6 - 1.0, 0 - 7.0, 0 - 4.0])

    def test_only_learner_seats_produce_rl_examples(self):
        cfg = config.load(None, TOY)
        games = game.play_games(cfg, [61], [["learner", "current", "signal", "learner"]],
                                {"learner": uniform_actor, "current": uniform_actor})
        self.assertEqual(len(train.rl_examples(games, cfg)), 2 * cfg.env.max_rounds)

    def run_experiment(self, folder, *overrides, **kwargs):
        lines = []
        cfg = config.load(None, TOY + ["train.games_per_update=2", "eval.every=1"] + list(overrides))
        return train.run(cfg, 7, folder, echo=lines.append, **kwargs), lines

    def test_rl_run_with_past_opponents_writes_a_complete_folder(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "run"
            summary, _ = self.run_experiment(out, "train.updates=2", "train.snapshot_every=1",
                                             "train.lineup=[\"learner\",\"past\",\"signal\",\"learner\"]")
            self.assertEqual(summary["updates"], 2)
            self.assertEqual(summary["bots"]["hold"], 0)
            self.assertEqual(len((out / "metrics.jsonl").read_text().splitlines()), 2)
            self.assertEqual(len((out / "eval.jsonl").read_text().splitlines()), 5)   # base final, 3 dev, final
            self.assertTrue((Path(summary["final_checkpoint"]) / "state.pt").exists())
            with self.assertRaises(FileExistsError):
                (out / "summary.json").unlink()
                self.run_experiment(out, "train.updates=2")

    def test_interrupted_run_resumes_to_the_same_weights(self):
        with tempfile.TemporaryDirectory() as temporary:
            straight, resumed = Path(temporary) / "a", Path(temporary) / "b"
            self.run_experiment(straight, "train.updates=3", "train.checkpoint_every=1")
            self.run_experiment(resumed, "train.updates=3", "train.checkpoint_every=1")   # same seed: same result
            a = torch.load(straight / "checkpoints/update-00003/state.pt", weights_only=False)["trainable"]
            b = torch.load(resumed / "checkpoints/update-00003/state.pt", weights_only=False)["trainable"]
            self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
            # Pretend the second run stopped after update 1, then continue it.
            (resumed / "summary.json").unlink()
            (resumed / "latest.json").write_text(json.dumps({"update": 1}))
            self.run_experiment(resumed, "train.updates=3", "train.checkpoint_every=1", resume=True)
            c = torch.load(resumed / "checkpoints/update-00003/state.pt", weights_only=False)["trainable"]
            self.assertTrue(all(torch.allclose(a[k], c[k], atol=1e-6) for k in a))

    def test_sft_run_learns_from_scripted_games(self):
        with tempfile.TemporaryDirectory() as temporary:
            summary, lines = self.run_experiment(Path(temporary) / "run", "train.mode=sft", "train.updates=2",
                                                 "train.lineup=[\"signal\",\"random\",\"signal\",\"random\"]",
                                                 "train.examples_per_update=16")
            self.assertEqual(summary["mode"], "sft")
            self.assertTrue(any("update 2" in line for line in lines))

    def test_rl_can_start_from_a_supervised_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            first, second = Path(temporary) / "sft", Path(temporary) / "rl"
            taught, _ = self.run_experiment(first, "train.mode=sft", "train.updates=2", "eval.greedy=true",
                                            "train.examples_per_update=16",
                                            "train.lineup=[\"signal\",\"random\",\"signal\",\"random\"]")
            start = f"train.init_from={json.dumps(taught['final_checkpoint'])}"
            warm, _ = self.run_experiment(second, "train.updates=0", "eval.greedy=true", start)
            cold, _ = self.run_experiment(Path(temporary) / "cold", "train.updates=0", "eval.greedy=true")

            def weights(summary):
                saved = torch.load(Path(summary["final_checkpoint"]) / "state.pt", weights_only=False)
                return saved["trainable"]
            # With no updates, the warm run's weights are the supervised run's, and not the untrained ones.
            self.assertTrue(all(torch.equal(tensor, weights(taught)[name]) for name, tensor in weights(warm).items()))
            self.assertFalse(all(torch.equal(tensor, weights(cold)[name]) for name, tensor in weights(warm).items()))
            self.assertEqual(warm["base"]["mean_profit"], taught["final"]["mean_profit"])
            # And it trains from there.
            trained, _ = self.run_experiment(Path(temporary) / "rl2", "train.updates=1", "eval.greedy=true",
                                             "train.steps_per_update=2", start)
            self.assertEqual(trained["updates"], 1)

    def test_an_update_can_take_several_optimizer_steps(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "run"
            with mock.patch("torch.optim.AdamW.step", autospec=True, side_effect=torch.optim.AdamW.step) as stepped:
                self.run_experiment(out, "train.mode=sft", "train.updates=2", "train.examples_per_update=16",
                                    "train.lineup=[\"signal\",\"random\",\"signal\",\"random\"]",
                                    "train.steps_per_update=4")
            rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual(stepped.call_count, 8)
            self.assertEqual([(row["steps"], row["examples"]) for row in rows], [(4.0, 16), (4.0, 16)])
            self.assertTrue(all(0.0 <= row["argmax_match"] <= 1.0 for row in rows))


if __name__ == "__main__":
    unittest.main()
