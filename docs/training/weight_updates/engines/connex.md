# Connex Engine

The `connex` weight transfer engine pulls each published weight version with
one-sided RDMA reads (GPUDirect when available) from the trainer or from
inference engines that already hold that version. It is maintained in
[Connex](https://github.com/HeterInfra/connex) and re-exported by vLLM, like
the [ModelExpress](modelexpress.md) backend.

## When to Use Connex

- The rollout pool is elastic: inference engines join, leave or fail between
  or during weight updates, and a membership change should not require
  re-forming a communicator group.
- One trainer feeds many inference engines across nodes, and the trainer's
  NIC should not serve every engine: engines that finished pulling serve the
  next ones (tree fan-out).
- An engine that dies while others are pulling from it must not stall the
  update: readers switch to another source and finish.

For a fixed set of engines on a healthy network, [NCCL](nccl.md) broadcast
remains the simplest choice.

## How It Works

1. The trainer packs its weights into one registered buffer, publishes it as
   the next version and records the version in the Connex weight registry
   (a small HTTP service that tracks members, versions and who holds each
   version).
2. `update_weights` on each worker asks the registry for a source of that
   version and reads the buffer in chunks with one-sided reads. A read that
   fails (source died or left) is retried from another source; reads are
   idempotent byte ranges.
3. The worker loads the received tensors with `model.load_weights` inside the
   layerwise reload lifecycle (`start_weight_update` / `finish_weight_update`),
   then registers itself as a holder of the version so later pullers can read
   from it.

vLLM's `connex_engine.py` re-exports the engine and its init/update
dataclasses from `connex.rl.vllm_backend`.

## Inference Side

Install Connex and its RDMA data plane, connex-rs, on every worker (see the
Connex README for building connex-rs against the host's UCX):

```bash
uv pip install "connex-ai[rs]"
```

```bash
VLLM_SERVER_DEV_MODE=1 vllm serve my-model \
    --weight-transfer-config '{"backend": "connex"}'
```

### `ConnexWeightTransferInitInfo`

| Field | Default | Description |
| ----- | ------- | ----------- |
| `registry_url` | required | URL of the Connex weight registry. |
| `member` | host and pid | Logical id prefix of this engine in the registry. |
| `transport` | `"connex-rs"` | Data plane; `"local"` is an in-process transport for tests. |
| `chunk_bytes` | 64 MiB | Size of one read; see [Tuning `chunk_bytes`](#tuning-chunk_bytes). |

### `ConnexWeightTransferUpdateInfo`

| Field | Default | Description |
| ----- | ------- | ----------- |
| `version` | latest | Version to install; see the warning below. |

!!! warning "Asking for an older version installs the latest instead"
    Holders keep only the last two published versions, and a pull is
    always served the registry's latest version: an engine asked for an
    older `version` silently installs the latest, with no error. Do not
    use `version` to roll an engine back or to pin it to a specific
    older checkpoint. If the exact installed version matters, verify it
    after the update as described in
    [Verifying an Update](#verifying-an-update) rather than trusting
    the version you requested. Asking for a version that has not been
    published yet waits for it (up to 60 seconds) and then fails.

## Trainer Side

```python
from vllm.distributed.weight_transfer import (
    HTTPVLLMWeightSyncClient,
    ModuleSource,
    WeightTransferTrainerFactory,
)
from vllm.distributed.weight_transfer.connex_engine import ConnexTrainerInitInfo

engine = WeightTransferTrainerFactory.trainer_init(
    init_info=ConnexTrainerInitInfo(rank=0, registry_url="http://registry:29700"),
    client=HTTPVLLMWeightSyncClient("http://inference:8000"),
    source=ModuleSource(model),
)
for step in range(num_steps):
    train_step(model)
    engine.send_weights()
```

The Connex package also provides the registry service, a client that drives
many engines and drops the ones that fail instead of failing the round, and a
rollout router that never mixes weight versions within a request; see its
documentation.

## Verifying an Update

`send_weights()` returning is not, by itself, proof that every engine
installed the new version: the multi-engine client drops engines that
fail instead of failing the round, and (per the warning above) an engine
asked for an older version installs the latest. Check both the registry
and the engine after a round.

The registry tracks the latest published version, each member's
installed version, and which members hold a copy they can serve. Query
it over HTTP (substitute your registry address):

```bash
curl -s -X POST http://registry:29700/status \
    -H 'Content-Type: application/json' -d '{}'
```

The `result` object reports `latest`, `members` (member id to installed
version) and `holders` (version to the members serving it). After a
successful round:

- `latest` is the version the trainer just published.
- Every expected engine appears in `members` at that version. Member
  ids are the `member` prefix (hostname and pid by default) plus a
  `/r<rank>` suffix per worker, so a multi-worker engine contributes
  one entry per rank. A member still showing an older version (or
  `null`, meaning it joined but has not applied an update) did not
  install this round — for example because the multi-engine client
  dropped it after a failure.
- Each of those members also appears under `holders` for that version,
  which is the registration that lets later pullers read from it
  (tree fan-out). A member at the right version but missing from
  `holders` has the weights but is not serving them to peers.

On the inference side, `GET /weight_info` (available with
`VLLM_SERVER_DEV_MODE=1`, like the other
[weight-transfer endpoints](../README.md#api-endpoints)) reports the
latest committed weight version and the weight-update `state`. Confirm
the reported version matches the round and the state is not
`"poisoned"` (see Troubleshooting). For a stronger check that the
weights themselves landed, use the
[Weight Checker](../weight_checker.md) checksum comparison, keeping
inference paused as that page describes.

## Tuning `chunk_bytes`

`chunk_bytes` (default 64 MiB) is the size of one one-sided read; a pull
issues the model's packed buffer as a sequence of these chunks, with a
window of chunks in flight per source. Set it on the trainer's
`ConnexTrainerInitInfo` — the trainer propagates it to the workers at
init — or in `init_info` if you drive the HTTP endpoints yourself.
Changing it takes effect on the next engine initialization, not
mid-round.

- Larger chunks mean fewer reads and less per-read overhead, which can
  help when a single source serves a large model over a fast fabric.
  The trade-off is coarser recovery: when a source dies mid-pull, the
  unfinished chunk is re-read from the next source, and progress
  relayed to chained pullers advances in chunk-sized steps.
- Smaller chunks give finer failover and relay granularity and spread
  reads across sources sooner, at the cost of more reads and more
  registry/transport bookkeeping per byte.

Start from the default and change it only with measurements: time a
full round (publish to every member verified at the new version) at
the default, then try a step up or down (for example doubling or
halving) under the same pool size and model, and keep the change only
if the round actually gets faster. The best value depends on the
fabric, model size and pool churn, so a value tuned on one deployment
does not transfer automatically to another.

## Troubleshooting

### Backend fails to load: Connex not installed

Selecting `"backend": "connex"` on a worker without the package raises
an `ImportError` telling you to install it with
`uv pip install 'connex-ai[rs]'`. Install it on every worker (and on
the trainer), not just the trainer: each worker joins the registry and
pulls for itself. The `"local"` transport is an in-process transport
for tests; a multi-process deployment needs the default
`"connex-rs"` data plane.

### Registry unreachable

Workers join the registry when the transfer engine is initialized, and
every pull asks it for the latest version and a source, so an
unreachable registry fails init or the update rather than degrading
silently. Check, in order:

1. The registry process is running and listening at the address in
   `registry_url`, and the `/status` query above answers from the
   trainer host.
2. The same query answers from each inference host. `registry_url`
   must be reachable from every worker, not only from the trainer —
   a hostname that resolves only on the trainer side, or a firewall
   rule that admits the trainer but not the rollout pool, shows up
   here.
3. Trainer and workers were all given the same `registry_url`. Two
   registries means two disjoint views of members, versions and
   holders, and pulls that find no source for the version.

The registry keeps its state in memory. If it restarts, members
re-join on their heartbeat, but `latest` is empty until the trainer
publishes again, so expect the next `send_weights()` round — not a
retry of an old `version` — to repopulate it. A pull that runs before
any publish fails with "no weight version published yet".

### Sources churn or die mid-pull

This is the case Connex is built for, and a single source failure
needs no action: the reader logs that the read failed and it is
switching source, reports the failure to the registry, and continues
with the remaining chunks from another holder (the trainer holds the
version it published for as long as it stays up). Intervene only
when a pull ultimately fails:

- Repeated "switching source" warnings followed by failure mean
  sources kept dying faster than the pull could finish, or every
  holder of the version left. Check that at least the trainer (or a
  stable holder) stays up for the whole round, and that the pool is
  not being recycled wholesale mid-update.
- "no source holds version N" means the registry has no holder for
  that version — for example the trainer published and then exited,
  or trainer and workers are pointed at different registries (above).
- "sources kept changing during the read" means a source overwrote
  its copy while it was being read, repeatedly. This happens when new
  versions are published faster than engines finish pulling the
  previous one; slow the publish cadence or let the round finish
  (verify every member, as above) before publishing again.

### Update failed and the engine is left mid-reload

If `/update_weights` fails, the model is left mid-reload while
`/health` still returns 200, `/finish_weight_update` is rejected, and
`/weight_info` reports `state: "poisoned"` (see the
[weight-update guide](../README.md#api-endpoints)). Do not resume
generation on that engine. Fix the cause, then resend a full
`/start_weight_update` → `/update_weights` → `/finish_weight_update`
round and re-verify the member's version and holder registration
before returning it to the pool.
