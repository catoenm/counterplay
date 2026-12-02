# Self-play V4 lifecycle integration

V4 is a fresh, single-attempt Qwen language-model experiment. Its controller is
`scripts/runpod_orderbook_selfplay_v4.py`; it does not invoke an older controller.
The new lease reserves $60 inside the existing cumulative $350 ceiling. The
unchanged pre-lease commitment is $289.576147678, giving $349.576147678 after the
single reservation. Every earlier reservation and all eight API ledgers remain
unchanged. This reservation is an upper allocation, not a report of spending.

The physical resource deadline is fixed at preparation time plus ten hours.
One H200 GPU, one CPU guard and 170 GB total storage are priced conservatively at
$5.29/hour, $0.14/hour and $0.025297619/hour respectively. The ten-hour estimate is
$54.552976190. The $60 envelope consists of $6 admission, $49 comparison and $5
protected allowance; these are parts of the same reservation. The final 1,800
seconds are protected for artifact retrieval and cleanup. No restart extends
the deadline. Provider outages can delay deletion; the controller retains the
associated liability until separately reviewed billing reconciliation.

## Fresh paths and modules

- Run: `runs/orderbook-selfplay-v4-gpu`.
- Deployment: `runs/cardinal-orderbook-selfplay-v4-deployment`.
- Human instruction receipt: `runs/orderbook-selfplay-v4-authorization.json`.
- Progress: `runs/orderbook-selfplay-v4-progress.json`.
- Remote virtual environment: `/workspace/orderbook-selfplay-v4-venv`.
- Remote package: `/workspace/orderbook-selfplay-v4-package.tar.gz`.
- Remote model files: `/workspace/models/qwen3-8b` on the fresh GPU.

`scripts/orderbook_selfplay_v4_dispatch.py` packages the frozen source and
prepared run, verifies the exact provider pair and CPU guard, stages via direct
SSH, starts the local artifact supervisor, then dispatches the remote wrapper
once. Package creation happens before provider allocation. The package includes
actual transitive runtime imports and their bytes, plus the corresponding frozen
copies beneath the run's `source` directory. It excludes secrets and the mutable
budget. Extraction verifies every archive member before publishing files.

`scripts/cloud/run_orderbook_selfplay_v4_job.py` validates the prepared manifest,
starts `scripts/cloud/bootstrap_orderbook_selfplay_v4.py` once, then runs
`python -m selfplay.orderbook_selfplay_v4.run run`. Bootstrap installs the pinned
requirements and downloads only approved files at the pinned model revision.
Model computation starts in the experiment. The wrapper bounds both child
process groups by the unchanged deployment and admission clocks and records
the exact attempt and terminal outcome.

The experiment module exports `verify_run`, `public_deployment`, `VERSIONS`,
`MODEL_REPO`, `MODEL_REVISION`, and `index_model`. Successful terminal scientific
states are `complete` or `partial_complete`; `smoke_budget_exhausted` and `failed`
are also terminal and permit verified cleanup. Artifact verification and a
terminal process receipt do not themselves establish a scientific improvement.

## Allocation and cleanup boundaries

Prepare the deployment immediately before allocation because preparation starts
the immutable clock. Preparation requires the actual new human instruction
receipt with kind `orderbook_selfplay_v4_human_authorization_v1`, phase
`orderbook_selfplay_v4`, scope `batched_llm_selfplay_v4_only`, authorized `true`,
maximum $60 and ten hours, cumulative cap $350, new 32-hex authorization identity,
exact absolute deployment path, instruction reference/text, timezone-aware
approval timestamp, `prior_authorizations_reused: false`, and
`limit_origin: agent_imposed_within_existing_cumulative_cap`.

The only funding path appends the exact new $60 reservation to the reviewed
current budget. Before applying, it requires a separately written scoped proposal
and independent proposal review; before creating any pod, it requires a bound
application receipt and independent application review. The application intent
is durable before the one budget write. A partial application cannot be retried.
An already completed application is checked idempotently without another write.

Create the CPU guard first, start the independent local controller watcher, and
verify fresh readiness and tariffs before the GPU create. The unchanged
`scripts/cloud/cardinal_guard.py` runs on that CPU and receives the exact ten-hour
absolute deadline. Both guard and local watcher perform exact project, intent,
role, name and provider-ID checks. They delete the GPU before the guard and
require GET 404 confirmation. Provider POST attempts, bootstrap, staging, and
remote job attempts are durable and never automatically repeated. An unknown
create with no observed provider ID remains unresolved even if inventory is
empty; its protection and liability are retained.

`scripts/orderbook_selfplay_v4_supervisor.py` binds the original manifest and SSH
endpoint before dispatch, retrieves artifacts every minute, validates a terminal
wrapper receipt and committed scientific artifacts, and persists cleanup proof
before requesting deletion. It can resume cleanup from that proof after a local
restart. It neither provisions nor retries training nor releases funds. The
local watcher also cleans up a bound stage/launch failure, an unlaunched pair at
the $6 admission cutoff, unsafe prices/identities, or the ten-hour deadline.

## CPU validation

Run `PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest
tests.test_orderbook_selfplay_v4_lifecycle -v` on one line. The tests use temporary
files, in-memory providers, mocked subprocesses and a controlled clock. They
cover scoped accounting, once-only operations, ambiguity handling, guard
readiness, physical ten-hour deletion, foreign resource isolation, 404 cleanup,
artifact identity, phase checks and safe remote paths. They perform no provider,
model download, CUDA or paid operation.
