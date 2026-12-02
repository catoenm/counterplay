"""Launcher tests with an in-memory provider and a fake SSH connection. Nothing is rented."""
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import time
import unittest
from unittest import mock

from selfplay.orderbook_lab import cloud

ARMED = "tool=yes id=yes key=yes running=yes"
CONFIG_TEXT = (cloud.ROOT / "configs/lab/sft-signal.toml").read_text()


class FakeApi:
    def __init__(self, price=0.89, pod_cost=None, foreign=True):
        self.price, self.pod_cost, self.calls = price, pod_cost, []
        self.store = {"other1": {"id": "other1", "name": "someone-elses-pod", "cost": 1.0}} if foreign else {}

    def gpus(self):
        return [{"id": "GPU-A", "secure": True, "memory": 24, "price": {"secure": self.price}},
                {"id": "GPU-COMMUNITY", "secure": False, "memory": 8, "price": {"secure": 0}}]

    def pods(self):
        return list(self.store.values())

    def call(self, method, path, body=None):
        self.calls.append((method, path, body))
        pod_id = path.rsplit("/", 1)[-1]
        if method == "POST":
            pod = {"id": f"lab{len([c for c in self.calls if c[0] == 'POST'])}", "name": body["name"], "status": "RUNNING",
                   "cost": self.price if self.pod_cost is None else self.pod_cost,
                   "ssh": {"direct": {"host": "203.0.113.5", "port": 2222, "username": "root"}}}
            self.store[pod["id"]] = pod
            return pod
        if pod_id not in self.store:
            raise cloud.ApiError(404)
        return self.store.pop(pod_id) if method == "DELETE" else self.store[pod_id]


def fake_remote(check=ARMED, fail_on=None, results=None):
    class FakeRemote:
        commands = []

        def __init__(self, host, port, key, known_hosts):
            self.endpoint = (host, port)

        def run(self, command, *, data=None, timeout=600, check=True, stdout=subprocess.PIPE, again=0):
            FakeRemote.commands.append(command)
            if fail_on and fail_on in command:
                raise subprocess.CalledProcessError(1, command)
            if results is not None and "tar czf" in command:
                stdout.write(results)
            return subprocess.CompletedProcess(command, 0, self.reply(command), b"")

        def reply(self, command):
            if "lab-deadline-check.sh" in command and command.startswith("bash"):
                return check_output.encode()
            if "job.exit" in command and command.startswith("cat"):
                return b"0\n"
            return b"update 3: done\n"

        def text(self, command, **kwargs):
            return self.run(command, **kwargs).stdout.decode().strip()

    check_output = check
    return FakeRemote


def results_archive():
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, text in (("runs/lab/demo-s1/summary.json", '{"seed": 1}'),
                           ("runs/exchange/demo-s1/summary.json", '{"seed": 7}'), ("job.log", "done\n")):
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


class CloudTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        root = Path(self.folder.name)
        self.key = root / "key"
        self.key.write_text("private")
        (root / "key.pub").write_text("ssh-ed25519 AAAA test\n")
        (root / "configs/lab").mkdir(parents=True)
        (root / "configs/lab/sft-signal.toml").write_text(CONFIG_TEXT)
        for name, value in (("CLOUD", root / "runs/lab/cloud"), ("ROOT", root), ("SELF_DELETE_WAIT", 0),
                            ("lid_is_closed", lambda: False), ("SLOT", "")):
            patcher = mock.patch.object(cloud, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.lines = []

    def up(self, api, **overrides):
        arguments = dict(gpu="GPU-A", hours=2, max_usd=5.0, key=self.key, confirm=True,
                         connect=fake_remote(), echo=self.lines.append)
        arguments.update(overrides)
        return cloud.up(api, **arguments)

    def test_nothing_is_rented_while_the_lid_is_closed(self):
        api = FakeApi()
        with mock.patch.object(cloud, "lid_is_closed", lambda: True), self.assertRaises(RuntimeError):
            self.up(api)
        self.assertFalse([c for c in api.calls if c[0] == "POST"])
        self.assertIsNone(cloud.load_state())
        with mock.patch.object(cloud, "lid_is_closed", lambda: True):
            self.assertEqual(self.up(api, closed_lid_ok=True)["id"], "lab1")   # an explicit override rents

    def test_a_remote_command_is_ended_on_real_elapsed_time(self):
        remote = cloud.Remote("203.0.113.5", 2222, Path("key"), Path("known"))
        remote.base = ["bash", "-c"]   # run locally in place of SSH
        self.assertEqual(remote.run("cat", data=b"hello").stdout, b"hello")
        with self.assertRaises(subprocess.CalledProcessError):
            remote.run("exit 3")
        self.assertEqual(remote.run("exit 3", check=False).returncode, 3)
        with mock.patch.object(cloud, "TICK", 0.05):   # an upload that outlasts many clock checks still arrives whole
            self.assertEqual(remote.run("sleep 0.5; wc -c", data=b"x" * 3_000_000).stdout.split()[0], b"3000000")
            with (Path(self.folder.name) / "download").open("wb") as stream:   # and so does a download to a file
                remote.run("sleep 0.3; head -c 2000000 /dev/zero", stdout=stream)
            self.assertEqual((Path(self.folder.name) / "download").stat().st_size, 2_000_000)
        # The computer "sleeps" for an hour just after the command starts: the clock jumps, little real time passes.
        clock = iter([1000.0] + [4600.0] * 1000)
        began = time.monotonic()
        with mock.patch.object(cloud, "TICK", 0.05), mock.patch.object(cloud.time, "time", lambda: next(clock)), \
                self.assertRaises(subprocess.TimeoutExpired):
            remote.run("sleep 30", timeout=600)
        self.assertLess(time.monotonic() - began, 10)

    def test_two_launches_at_once_leave_each_others_pods_alone(self):
        api = FakeApi()
        first = self.up(api)
        with mock.patch.object(cloud, "SLOT", "b"):
            self.assertIsNone(cloud.load_state())
            second = self.up(api)
            self.assertEqual((first["id"], second["id"]), ("lab1", "lab2"))
            cloud.down(api, echo=self.lines.append)   # the second launch ends
        self.assertEqual(set(api.store), {"other1", "lab1"})
        self.assertEqual(cloud.load_state()["id"], "lab1")
        api.store["stray"] = {"id": "stray", "name": cloud.PREFIX + "left-over"}
        with mock.patch.object(cloud, "SLOT", "b"), self.assertRaises(RuntimeError):
            self.up(api)   # a pod that no launch here owns blocks renting
        self.assertEqual(len([c for c in api.calls if c[0] == "POST"]), 2)
        # A pod another launch is still renting has only its name recorded, and is left alone too.
        (cloud.CLOUD / "pod-c.json").write_text(json.dumps({"name": cloud.PREFIX + "pending"}))
        api.store["new"] = {"id": "new", "name": cloud.PREFIX + "pending"}
        cloud.down(api, echo=self.lines.append)   # the first launch ends and sweeps up the stray
        self.assertEqual(set(api.store), {"other1", "new"})
        self.assertIsNone(cloud.load_state())

    def test_quote_adds_disk_and_rejects_unavailable_gpus(self):
        quote = cloud.quote(FakeApi(), "GPU-A", 2, 72)
        self.assertAlmostEqual(quote["usd_per_hour"], 0.89 + 72 * 0.10 / 720)
        self.assertAlmostEqual(quote["estimate_usd"], 2 * (0.89 + 0.01))
        for gpu in ("GPU-COMMUNITY", "GPU-MISSING"):
            with self.assertRaises(ValueError):
                cloud.quote(FakeApi(), gpu, 1, 40)

    def test_dry_run_and_over_budget_rent_nothing(self):
        api = FakeApi()
        self.assertIsNone(self.up(api, confirm=False))
        with self.assertRaises(ValueError):
            self.up(api, max_usd=1.0)
        self.assertFalse([c for c in api.calls if c[0] == "POST"])
        self.assertIsNone(cloud.load_state())

    def test_up_rents_one_pod_arms_its_deadline_and_records_it(self):
        api, remote = FakeApi(), fake_remote()
        state = self.up(api, connect=remote)
        body = [c[2] for c in api.calls if c[0] == "POST"][0]
        self.assertTrue(body["name"].startswith(cloud.PREFIX))
        self.assertEqual((body["cloud"], body["gpu"]["id"], body["ports"], body["env"]),
                         ("SECURE", "GPU-A", ["22/tcp"], {"PUBLIC_KEY": "ssh-ed25519 AAAA test"}))
        armed = [c for c in remote.commands if "nohup setsid bash /workspace/lab-deadline.sh" in c][0]
        seconds = int(armed.split("lab-deadline.sh ")[1].split()[0])
        self.assertTrue(7100 < seconds <= 7200)
        self.assertTrue(state["deadline_armed"])
        self.assertEqual(cloud.load_state()["id"], "lab1")
        with self.assertRaises(RuntimeError):   # one pod at a time
            self.up(api)
        self.assertEqual(len([c for c in api.calls if c[0] == "POST"]), 1)

    def test_pod_is_deleted_when_its_deadline_cannot_be_armed(self):
        api = FakeApi()
        with self.assertRaises(RuntimeError):
            self.up(api, connect=fake_remote(check="tool=no id=yes key=yes running=yes"))
        self.assertEqual(list(api.store), ["other1"])
        self.assertIsNone(cloud.load_state())

    def test_pod_is_deleted_when_it_costs_more_than_quoted(self):
        api = FakeApi(pod_cost=5.29)
        with self.assertRaises(RuntimeError):
            self.up(api)
        self.assertEqual(list(api.store), ["other1"])

    def test_failed_create_request_leaves_no_recorded_pod(self):
        api = FakeApi()
        with mock.patch.object(api, "call", side_effect=cloud.ApiError(500)):
            with self.assertRaises(cloud.ApiError):
                self.up(api)
        self.assertIsNone(cloud.load_state())

    def test_down_deletes_only_lab_pods_and_keeps_a_record(self):
        api = FakeApi()
        state = self.up(api)
        self.assertEqual(cloud.down(api, echo=self.lines.append), ["lab1"])
        self.assertEqual(list(api.store), ["other1"])
        self.assertFalse([c for c in api.calls if c[0] == "DELETE" and "other1" in c[1]])
        record = json.loads((cloud.CLOUD / "history" / f"{state['name']}.json").read_text())
        self.assertEqual(record["phase"], "deleted")
        self.assertEqual(cloud.down(api, echo=self.lines.append), [])

    def test_job_script_runs_each_seed_and_rejects_outside_paths(self):
        script = cloud.job_script("configs/lab/sft-signal.toml", [1, 2], ['train.lineup=["learner","hold","hold","hold"]'])
        self.assertEqual(script.count("--resume"), 2)
        self.assertIn("--seed 2", script)
        self.assertIn("""--set 'train.lineup=["learner","hold","hold","hold"]'""", script)
        for bad in ("/etc/passwd", "../x.toml", "runs/lab/x.toml", "configs/../.env"):
            with self.assertRaises(ValueError):
                cloud.job_script(bad, [1], [])

    def test_a_config_under_configs_exchange_runs_in_the_exchange_lab(self):
        (cloud.ROOT / "configs/exchange").mkdir(parents=True)
        (cloud.ROOT / "configs/exchange/sft-both.toml").write_text('[train]\nupdates = 2\n')
        script = cloud.job_script("configs/exchange/sft-both.toml", [3], ["train.updates=1"])
        self.assertIn("-m selfplay.exchange_lab run configs/exchange/sft-both.toml --seed 3 --resume", script)
        self.assertNotIn("orderbook_lab", script)
        self.assertIn("-m selfplay.orderbook_lab run", cloud.job_script("configs/lab/sft-signal.toml", [1], []))
        self.assertIsNone(cloud.starting_checkpoint("configs/exchange/sft-both.toml", []))
        for overrides in (["train.mode=\"rl\""], ["market.nonsense=1"], ["train.init_from=\"runs/lab/elsewhere\""]):
            with self.assertRaises(ValueError):                    # each lab checks its own settings before renting
                cloud.starting_checkpoint("configs/exchange/sft-both.toml", overrides)
        start = cloud.ROOT / "runs/exchange/earlier-s1/checkpoints/update-00002"
        start.mkdir(parents=True)
        (start / "state.pt").write_bytes(b"weights")
        self.assertEqual(cloud.starting_checkpoint(
            "configs/exchange/sft-both.toml", ['train.init_from="runs/exchange/earlier-s1/checkpoints/update-00002"']),
            "runs/exchange/earlier-s1/checkpoints/update-00002")
        (cloud.ROOT / "runs/exchange/sft-both-s3").mkdir(parents=True)
        with self.assertRaises(ValueError):
            cloud.check_outputs_are_new("configs/exchange/sft-both.toml", [3])
        cloud.check_outputs_are_new("configs/exchange/sft-both.toml", [4])
        cloud.check_outputs_are_new("configs/lab/sft-both.toml", [3])   # the other lab's folder is a different place

    def test_a_dropped_connection_is_retried_only_where_asked_and_only_when_ssh_itself_failed(self):
        remote = cloud.Remote("203.0.113.5", 2222, self.key, cloud.CLOUD / "known_hosts")
        codes = iter([255, 255, 0, 255, 3, 255])
        calls = []
        def once(command, **kwargs):
            calls.append(command)
            return subprocess.CompletedProcess([command], next(codes), b"out", b"err")
        with mock.patch.object(remote, "_once", once), mock.patch.object(cloud, "RETRY_PAUSE", 0.0):
            self.assertEqual(remote.run("upload", again=3).returncode, 0)          # two dropped connections, then it works
            self.assertEqual(len(calls), 3)
            with self.assertRaises(subprocess.CalledProcessError):                 # not asked to repeat: one try
                remote.run("start the job")
            self.assertEqual(len(calls), 4)
            with self.assertRaises(subprocess.CalledProcessError) as failure:      # the command itself failed: no repeat
                remote.run("install", again=3)
            self.assertEqual((failure.exception.returncode, len(calls)), (3, 5))
            self.assertEqual(remote.run("look", again=0, check=False).returncode, 255)

    def test_an_install_cut_off_halfway_is_redone_not_taken_for_finished(self):
        remote = fake_remote()
        cloud.setup(remote("203.0.113.5", 2222, self.key, None), echo=self.lines.append, lab=cloud.LABS["grpo"])
        install = next(c for c in remote.commands if "pip install" in c)
        self.assertTrue(install.startswith("test -f /workspace/grpo-venv/.ready || (rm -rf /workspace/grpo-venv && python3 -m venv"))
        self.assertTrue(install.endswith("&& touch /workspace/grpo-venv/.ready)"))

    def test_what_is_shipped_to_a_pod_is_enough_to_import_every_lab(self):
        """A package left out of the shipped list only shows on the pod, after it is rented. Unpack exactly what
        would be sent into an empty folder and import each lab's entry points from there."""
        import sys
        real = Path(__file__).resolve().parents[1]
        with mock.patch.object(cloud, "ROOT", real), tempfile.TemporaryDirectory() as folder:
            with tarfile.open(fileobj=io.BytesIO(cloud.code_archive())) as archive:
                archive.extractall(folder, filter="data")
            modules = ["selfplay.orderbook_lab.config", "selfplay.exchange_lab.game", "selfplay.exchange_grpo.run",
                       "selfplay.exchange_grpo.selfplay", "selfplay.exchange_grpo.rewards", "selfplay.poker.__main__",
                       "selfplay.poker.train", "selfplay.poker.reason"]
            result = subprocess.run([sys.executable, "-c", "import " + ", ".join(modules)], cwd=folder, capture_output=True, text=True,
                                    env={"PYTHONPATH": folder, "PATH": "/usr/bin:/bin"})
            self.assertEqual(result.returncode, 0, result.stderr[-600:])

    def test_a_config_under_configs_poker_runs_the_betting_game(self):
        (cloud.ROOT / "configs/poker").mkdir(parents=True)
        (cloud.ROOT / "configs/poker/leduc.toml").write_text('[train]\nsteps = 2\n')
        script = cloud.job_script("configs/poker/leduc.toml", [2], [])
        self.assertIn("/workspace/grpo-venv/bin/python -m selfplay.poker run configs/poker/leduc.toml --seed 2 --resume", script)
        self.assertEqual(cloud.lab_for("configs/poker/leduc.toml")["runs"], "runs/poker")
        self.assertIsNone(cloud.starting_checkpoint("configs/poker/leduc.toml", []))
        with self.assertRaises(ValueError):
            cloud.starting_checkpoint("configs/poker/leduc.toml", ['train.game="chess"'])
        self.assertIn("selfplay/poker", cloud.SHIPPED)

    def test_a_config_under_configs_duel_runs_the_challenger_and_solver(self):
        (cloud.ROOT / "configs/duel").mkdir(parents=True)
        (cloud.ROOT / "configs/duel/probe.toml").write_text('[train]\nsteps = 2\n')
        script = cloud.job_script("configs/duel/probe.toml", [3], ["train.steps=1"])
        self.assertIn("/workspace/grpo-venv/bin/python -m selfplay.duel run configs/duel/probe.toml --seed 3 --resume --set train.steps=1", script)
        self.assertEqual(cloud.lab_for("configs/duel/probe.toml")["runs"], "runs/duel")
        self.assertIsNone(cloud.starting_checkpoint("configs/duel/probe.toml", []))
        with self.assertRaises(ValueError):
            cloud.starting_checkpoint("configs/duel/probe.toml", ['train.challenger="nobody"'])
        self.assertIn("selfplay/duel", cloud.SHIPPED)

    def test_a_config_under_configs_gamekit_runs_self_play_on_the_kits_games(self):
        (cloud.ROOT / "configs/gamekit").mkdir(parents=True)
        (cloud.ROOT / "configs/gamekit/probe.toml").write_text('[train]\nsteps = 2\n')
        script = cloud.job_script("configs/gamekit/probe.toml", [3], ["train.steps=1"])
        self.assertIn("/workspace/grpo-venv/bin/python -m selfplay.gamekit run configs/gamekit/probe.toml --seed 3 --resume --set train.steps=1", script)
        self.assertEqual(cloud.lab_for("configs/gamekit/probe.toml")["runs"], "runs/gamekit")
        self.assertIsNone(cloud.starting_checkpoint("configs/gamekit/probe.toml", []))
        with self.assertRaises(ValueError):
            cloud.starting_checkpoint("configs/gamekit/probe.toml", ['train.rival="nobody"'])
        self.assertIn("selfplay/gamekit", cloud.SHIPPED)

    def test_a_config_under_configs_grpo_gets_its_own_software_and_a_newer_driver(self):
        (cloud.ROOT / "configs/grpo").mkdir(parents=True)
        (cloud.ROOT / "configs/grpo/smoke.toml").write_text('[train]\nsteps = 2\n')
        script = cloud.job_script("configs/grpo/smoke.toml", [1], [])
        self.assertIn("/workspace/grpo-venv/bin/python -m selfplay.exchange_grpo run configs/grpo/smoke.toml --seed 1 --resume", script)
        self.assertIsNone(cloud.starting_checkpoint("configs/grpo/smoke.toml", []))
        with self.assertRaises(ValueError):
            cloud.starting_checkpoint("configs/grpo/smoke.toml", ["train.generations=1"])
        (cloud.ROOT / "runs/grpo/smoke-s1").mkdir(parents=True)
        with self.assertRaises(ValueError):
            cloud.check_outputs_are_new("configs/grpo/smoke.toml", [1])
        # A run can start from an adapter an earlier run trained: both of its files must be here, and both are sent up.
        start = "runs/grpo/earlier-s1/imitation"
        chosen = [f'train.init_from="{start}"']
        (cloud.ROOT / start).mkdir(parents=True)
        (cloud.ROOT / start / "adapter_config.json").write_text("{}")
        with self.assertRaises(ValueError):
            cloud.starting_checkpoint("configs/grpo/smoke.toml", chosen)
        (cloud.ROOT / start / "adapter_model.safetensors").write_bytes(b"adapter")
        (cloud.ROOT / start / "README.md").write_text("not needed on the pod")
        self.assertEqual(cloud.starting_checkpoint("configs/grpo/smoke.toml", chosen), start)
        with mock.patch.object(cloud, "SHIPPED", ()), tarfile.open(fileobj=io.BytesIO(cloud.code_archive(start))) as archive:
            self.assertEqual(archive.getnames(), [f"{start}/adapter_config.json", f"{start}/adapter_model.safetensors"])
        api, remote = FakeApi(), fake_remote(results=results_archive())
        with mock.patch.object(cloud, "code_archive", return_value=b""), \
                mock.patch.object(cloud, "remote_for", lambda state: remote("203.0.113.5", 2222, self.key, None)):
            cloud.go(api, "configs/grpo/smoke.toml", [2], [], poll_seconds=0, echo=self.lines.append,
                     gpu="GPU-A", hours=1, max_usd=5.0, key=self.key, confirm=True, connect=remote)
        created = next(body for method, path, body in api.calls if method == "POST" and path == "/pods")
        self.assertEqual(created["gpu"]["minCudaVersion"], "13.0")
        install = next(c for c in remote.commands if "pip install" in c)
        self.assertIn("python3 -m venv /workspace/grpo-venv", install)
        self.assertIn("trl[vllm]==1.18.2", install)
        self.assertNotIn("--system-site-packages", install)
        self.assertTrue(any("import torch, transformers, trl, vllm, peft" in c for c in remote.commands))
        self.assertEqual(list(api.store), ["other1"])                       # the pod is gone afterwards

    def test_other_labs_keep_their_software_and_driver_floor(self):
        api, remote = FakeApi(), fake_remote(results=results_archive())
        with mock.patch.object(cloud, "code_archive", return_value=b""), \
                mock.patch.object(cloud, "remote_for", lambda state: remote("203.0.113.5", 2222, self.key, None)):
            cloud.go(api, "configs/lab/sft-signal.toml", [1], [], poll_seconds=0, echo=self.lines.append,
                     gpu="GPU-A", hours=1, max_usd=5.0, key=self.key, confirm=True, connect=remote)
        created = next(body for method, path, body in api.calls if method == "POST" and path == "/pods")
        self.assertEqual(created["gpu"]["minCudaVersion"], "12.8")
        install = next(c for c in remote.commands if "pip install" in c)
        self.assertIn("python3 -m venv --system-site-packages /workspace/lab-venv", install)
        self.assertIn("transformers==5.20.2", install)

    def test_results_archive_cannot_write_outside_its_folder(self):
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            info = tarfile.TarInfo("../escaped.txt")
            info.size = 1
            archive.addfile(info, io.BytesIO(b"x"))
        path = Path(self.folder.name) / "bad.tar.gz"
        path.write_bytes(buffer.getvalue())
        with self.assertRaises(tarfile.FilterError):
            cloud.extract_results(path, Path(self.folder.name) / "out")

    def test_go_runs_copies_results_and_deletes(self):
        api, remote = FakeApi(), fake_remote(results=results_archive())
        with mock.patch.object(cloud, "code_archive", return_value=b""), \
                mock.patch.object(cloud, "remote_for", lambda state: remote("203.0.113.5", 2222, self.key, None)):
            cloud.go(api, "configs/lab/sft-signal.toml", [1], [], poll_seconds=0, echo=self.lines.append,
                     gpu="GPU-A", hours=2, max_usd=5.0, key=self.key, confirm=True, connect=remote)
        self.assertEqual(json.loads((cloud.ROOT / "runs/lab/demo-s1/summary.json").read_text()), {"seed": 1})
        self.assertEqual(json.loads((cloud.ROOT / "runs/exchange/demo-s1/summary.json").read_text()), {"seed": 7})
        self.assertEqual(list(api.store), ["other1"])
        self.assertTrue(any("job.sh" in c for c in remote.commands))
        # The fake pod cannot delete itself, so the run must say so and still delete it through the account.
        self.assertTrue(any("could not delete itself" in line for line in self.lines))
        record = json.loads(next((cloud.CLOUD / "history").glob("*.json")).read_text())
        self.assertFalse(record["self_delete_worked"])

    def test_go_can_copy_results_back_while_the_job_is_still_running(self):
        api, remote = FakeApi(), fake_remote(results=results_archive())
        polls = []
        class Slow(remote):
            def reply(self, command):
                if "job.exit" in command and command.startswith("cat /"):    # the look at the job, not the line that starts it
                    polls.append(command)
                    return b"" if len(polls) < 3 else b"0\n"          # still running for the first two looks
                return super().reply(command)
        with mock.patch.object(cloud, "code_archive", return_value=b""), \
                mock.patch.object(cloud, "remote_for", lambda state: Slow("203.0.113.5", 2222, self.key, None)):
            cloud.go(api, "configs/lab/sft-signal.toml", [1], [], poll_seconds=0, pull_minutes=1e-9, echo=self.lines.append,
                     gpu="GPU-A", hours=2, max_usd=5.0, key=self.key, confirm=True, connect=remote)
        copies = [c for c in remote.commands if "tar czf" in c]
        self.assertEqual(len(copies), 3)                                  # one after each look that found it running, and the last
        self.assertTrue(all(c.endswith("|| [ $? -eq 1 ]") for c in copies[:2]))   # a file changing under tar is tolerated then
        self.assertFalse(copies[-1].endswith("|| [ $? -eq 1 ]"))
        self.assertEqual(json.loads((cloud.ROOT / "runs/lab/demo-s1/summary.json").read_text()), {"seed": 1})
        self.assertEqual(sum("Results copied" in line for line in self.lines), 1)   # only the last copy is announced
        self.assertEqual(list(api.store), ["other1"])

    def test_self_delete_is_recorded_when_the_pod_removes_itself(self):
        api, remote = FakeApi(), fake_remote()
        self.up(api, connect=remote)
        connection = remote("203.0.113.5", 2222, self.key, None)
        original = connection.run
        def run(command, **kwargs):
            if "lab-deadline.sh 0" in command:
                api.store.pop("lab1")   # the pod deletes itself
            return original(command, **kwargs)
        connection.run = run
        cloud.down(api, echo=self.lines.append, remote=connection)
        record = json.loads(next((cloud.CLOUD / "history").glob("*.json")).read_text())
        self.assertTrue(record["self_delete_worked"])
        self.assertEqual(list(api.store), ["other1"])

    def test_a_pod_that_only_stops_itself_is_recorded_as_stopped(self):
        api, remote = FakeApi(), fake_remote()
        self.up(api, connect=remote)
        connection = remote("203.0.113.5", 2222, self.key, None)
        original = connection.run
        def run(command, **kwargs):
            if "lab-deadline.sh 0" in command:
                api.store["lab1"]["status"] = "EXITED"
            return original(command, **kwargs)
        connection.run = run
        cloud.down(api, echo=self.lines.append, remote=connection)
        record = json.loads(next((cloud.CLOUD / "history").glob("*.json")).read_text())
        self.assertEqual((record["self_delete_worked"], record["self_stop_worked"]), (False, True))
        self.assertTrue(any("did stop itself" in line for line in self.lines))
        self.assertEqual(list(api.store), ["other1"])

    def test_go_still_copies_results_when_starting_the_job_fails(self):
        api, remote = FakeApi(), fake_remote(fail_on="nohup setsid bash /workspace/lab/job.sh", results=results_archive())
        with mock.patch.object(cloud, "code_archive", return_value=b""), \
                mock.patch.object(cloud, "remote_for", lambda state: remote("203.0.113.5", 2222, self.key, None)):
            with self.assertRaises(subprocess.CalledProcessError):
                cloud.go(api, "configs/lab/sft-signal.toml", [1], [], poll_seconds=0, echo=self.lines.append,
                         gpu="GPU-A", hours=2, max_usd=5.0, key=self.key, confirm=True, connect=remote)
        self.assertTrue((cloud.ROOT / "runs/lab/demo-s1/summary.json").exists())
        self.assertEqual(list(api.store), ["other1"])

    def test_pod_is_deleted_when_copying_results_fails(self):
        api, remote = FakeApi(), fake_remote(fail_on="tar czf")
        with mock.patch.object(cloud, "code_archive", return_value=b""), \
                mock.patch.object(cloud, "remote_for", lambda state: remote("203.0.113.5", 2222, self.key, None)):
            cloud.go(api, "configs/lab/sft-signal.toml", [1], [], poll_seconds=0, echo=self.lines.append,
                     gpu="GPU-A", hours=2, max_usd=5.0, key=self.key, confirm=True, connect=remote)
        self.assertTrue(any("Could not copy results back" in line for line in self.lines))
        self.assertEqual(list(api.store), ["other1"])

    def test_background_commands_do_not_hold_the_connection_open(self):
        # A backgrounded `a && b &` list keeps the SSH output open until b ends; the first real launch hung on it.
        remote = fake_remote()
        self.up(FakeApi(), connect=remote)
        cloud.start(remote("203.0.113.5", 2222, self.key, None), "configs/lab/sft-signal.toml", [1], [], self.lines.append)
        detached = [c for c in remote.commands if c.rstrip().endswith("& sleep 1")]
        self.assertEqual(len(detached), 2)   # the deadline and the job
        for command in detached:
            self.assertTrue(command.startswith("nohup setsid bash /workspace/"))
            self.assertNotIn("&&", command)
            self.assertIn("< /dev/null", command)

    def test_go_deletes_the_pod_when_a_step_fails(self):
        api, remote = FakeApi(), fake_remote(fail_on="lab-venv")
        with mock.patch.object(cloud, "code_archive", return_value=b""), \
                mock.patch.object(cloud, "remote_for", lambda state: remote("203.0.113.5", 2222, self.key, None)):
            with self.assertRaises(subprocess.CalledProcessError):
                cloud.go(api, "configs/lab/sft-signal.toml", [1], [], poll_seconds=0, echo=self.lines.append,
                         gpu="GPU-A", hours=2, max_usd=5.0, key=self.key, confirm=True, connect=remote)
        self.assertEqual(list(api.store), ["other1"])
        self.assertIsNone(cloud.load_state())

    def test_bad_config_path_is_rejected_before_renting(self):
        api = FakeApi()
        with self.assertRaises(ValueError):
            cloud.go(api, "../secrets.toml", [1], [], gpu="GPU-A", hours=1, max_usd=5.0, key=self.key, confirm=True)
        self.assertFalse(api.calls)

    def test_bad_settings_are_rejected_before_renting(self):
        api = FakeApi()
        for overrides in (["train.updatez=3"], ["train.mode=\"guess\""], ["train.init_from=\"runs/lab/missing\""],
                          ["train.init_from=\"configs/lab\""]):
            with self.assertRaises(ValueError):
                cloud.go(api, "configs/lab/sft-signal.toml", [1], overrides, gpu="GPU-A", hours=1, max_usd=5.0,
                         key=self.key, confirm=True)
        self.assertFalse(api.calls)

    def test_a_starting_checkpoint_is_sent_up_and_not_brought_back(self):
        start = "runs/lab/earlier-s1/checkpoints/update-00002"
        (cloud.ROOT / start).mkdir(parents=True)
        (cloud.ROOT / start / "state.pt").write_bytes(b"weights")
        api, remote = FakeApi(), fake_remote(results=results_archive())
        sent = {}
        class Recording(remote):
            def run(self, command, *, data=None, **kwargs):
                if "tar xzf" in command:
                    sent["archive"] = data
                return super().run(command, data=data, **kwargs)
        with mock.patch.object(cloud, "SHIPPED", ()), \
                mock.patch.object(cloud, "remote_for", lambda state: Recording("203.0.113.5", 2222, self.key, None)):
            cloud.go(api, "configs/lab/sft-signal.toml", [1], [f'train.init_from="{start}"'], poll_seconds=0,
                     echo=self.lines.append, gpu="GPU-A", hours=2, max_usd=5.0, key=self.key, confirm=True,
                     connect=remote)
        with tarfile.open(fileobj=io.BytesIO(sent["archive"])) as archive:
            self.assertEqual(archive.getnames(), [start + "/state.pt"])
            self.assertEqual(archive.extractfile(start + "/state.pt").read(), b"weights")
        fetch = [c for c in remote.commands if "tar czf" in c][0]
        self.assertIn("--exclude=" + start, fetch)
        self.assertEqual(list(api.store), ["other1"])

    def test_a_run_that_would_overwrite_local_results_is_rejected_before_renting(self):
        api = FakeApi()
        (cloud.ROOT / "runs/lab/sft-signal-s2").mkdir(parents=True)
        with self.assertRaises(ValueError):
            cloud.go(api, "configs/lab/sft-signal.toml", [1, 2], [], gpu="GPU-A", hours=1, max_usd=5.0,
                     key=self.key, confirm=True)
        self.assertFalse(api.calls)


class ArchiveTests(unittest.TestCase):
    def test_code_archive_ships_the_lab_and_no_secrets_or_results(self):
        with tarfile.open(fileobj=io.BytesIO(cloud.code_archive())) as archive:
            names = archive.getnames()
        for needed in ("selfplay/orderbook_lab/train.py", "selfplay/arena/orderbook_v3.py",
                       "selfplay/orderbook_screen.py", "configs/lab/rl-selfplay.toml",
                       "selfplay/exchange/market.py", "selfplay/exchange/text.py", "selfplay/exchange_lab/train.py",
                       "configs/exchange/sft-both.toml", "selfplay/exchange_grpo/run.py",
                       "selfplay/exchange_grpo/trainer.py", "configs/grpo/smoke-qwen35-2b.toml"):
            self.assertIn(needed, names)
        self.assertFalse([n for n in names if n.startswith(("runs", ".env", ".secrets", "budget"))
                          or "__pycache__" in n or n.endswith((".pt", ".safetensors"))])

    def test_deadline_script_tries_every_way_out_and_never_logs_the_key(self):
        # Stand-in runpodctl and curl that fail and echo the key, as a real error message might.
        with tempfile.TemporaryDirectory() as folder:
            for tool in ("runpodctl", "curl"):
                path = Path(folder) / tool
                path.write_text('#!/bin/bash\necho "' + tool + ' $* refused for $RUNPOD_API_KEY"\nexit 3\n')
                path.chmod(0o755)
            script = Path(folder) / "deadline.sh"
            script.write_text(cloud.DEADLINE_SCRIPT)
            done = subprocess.run(["bash", str(script), "0", "0"], capture_output=True, text=True, timeout=60, env={
                "PATH": folder + ":/usr/bin:/bin", "RUNPOD_POD_ID": "pod123", "RUNPOD_API_KEY": "secret-pod-key"})
        lines = done.stdout.splitlines()
        labels = [line.split(":")[0] for line in lines]
        self.assertEqual(labels, ["version", "runpodctl pod delete", "api delete", "runpodctl remove pod",
                                  "runpodctl pod stop", "api stop", "runpodctl stop pod", "nothing ended the pod"])
        self.assertNotIn("secret-pod-key", done.stdout + done.stderr)
        self.assertIn("[key]", done.stdout)
        self.assertIn("-X DELETE " + cloud.API + "/pods/pod123", done.stdout)
        self.assertIn(cloud.API + "/pods/pod123/action", done.stdout)
        self.assertIn("exit 3", lines[1])

    def test_remote_rejects_unexpected_endpoints(self):
        for host, port in (("-oProxyCommand=evil", 22), ("host name", 22), ("203.0.113.5", 0)):
            with self.assertRaises(ValueError):
                cloud.Remote(host, port, Path("key"), Path("known"))


if __name__ == "__main__":
    unittest.main()
