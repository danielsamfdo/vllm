# Modal

vLLM can be run on cloud GPUs with [Modal](https://modal.com), a serverless computing platform designed for fast auto-scaling.

## When to choose serverless on Modal vs. a dedicated GPU

Modal is a good fit when demand is bursty, intermittent, or hard to predict: containers are provisioned on demand, autoscale with load, and (for Functions) scale to zero when there are no inputs to process, so you do not pay to keep a GPU idle between requests. It is also convenient for trying a new model or GPU type without provisioning a machine first. GPU types are requested as strings, for example `gpu="L40S"`, `gpu="A100-80GB"`, or `gpu="H100"`, with `:n` appended for multiple GPUs per container (for example `gpu="H100:2"`); see Modal's [GPU guide](https://modal.com/docs/guide/gpu) for the current list. Modal recommends starting with the L40S (48 GB of GPU RAM) for inference when the model and its KV cache fit.

Prefer a dedicated, always-on GPU (or keep Modal containers warm, below) when traffic is steady enough to keep the GPU busy most of the time, or when tail latency matters more than idle cost: a request that arrives when no container is warm pays a cold start (next section) on top of normal inference latency. The more often you scale from zero, the more that cold-start cost dominates; the steadier the load, the less serverless elasticity buys you.

## Cold starts and caching model weights

A cold start has two parts: waiting for a container to become ready, and first-invocation initialization inside it — for vLLM that means loading model weights into GPU memory and any just-in-time compilation (for example Torch compilation and CUDA graph capture). Modal's containers boot in about one second, but initialization can take much longer; Modal's vLLM example notes compilation latency of typically tens of seconds to a few minutes, reduced to about ten seconds when loaded from cache. See Modal's [cold start guide](https://modal.com/docs/guide/cold-start).

Do not download weights from Hugging Face on every start. Cache them once in a [Modal Volume](https://modal.com/docs/guide/volumes) — a distributed file system optimized for write-once, read-many workloads like model weights — and mount the Volume in every replica. Modal recommends Volumes over baking weights into the container Image, because Image changes would otherwise trigger re-downloads. Point the Hugging Face cache at the mount (for example by setting `HF_HOME` to the mount path before vLLM starts) so the first download populates the Volume and later containers read from it; for models in the tens of gigabytes this can reduce boot times from minutes to seconds. The Modal vLLM tutorial also caches vLLM's JIT compilation artifacts in a Volume. See Modal's [model weights guide](https://modal.com/docs/guide/model-weights) for download and upload patterns, including authenticated weights via Modal Secrets.

The remaining cold-start levers trade cost for latency:

- `min_containers` keeps that many containers warm at all times, so the service never scales to zero — at the cost of paying for idle containers.
- `buffer_containers` keeps extra idle containers ready while the service is active, which helps with bursty arrivals.
- `scaledown_window` (seconds of recent demand considered before scaling down; default 60) keeps containers around longer after load drops, at idle cost. Containers may still scale down sooner if the pool is substantially over-provisioned.
- `max_containers` caps the pool size, bounding cost under a traffic spike.

These parameters are described in Modal's [scaling guide](https://modal.com/docs/guide/scale). If you scale from zero frequently, also consider Modal's memory snapshots, which reuse warmed container state across boots; the cold start guide above covers them.

One behavior to plan clients around: the current Modal vLLM tutorial uses a Modal Server (`@app.server`), and Servers do not queue requests while waiting for a container. When a Server has no active containers, requests are rejected with `503 Service Unavailable` while the first container cold-starts, so clients must retry; keeping `min_containers` at 1 or more avoids the zero-container case. Servers also require authentication by default (a Modal Proxy Token), unless configured as unauthenticated. See Modal's [Servers guide](https://modal.com/docs/guide/servers).

## Concurrency: Modal inputs vs. vLLM continuous batching

There are two distinct concurrency knobs, and they multiply rather than substitute for each other:

1. **How many requests one container accepts at once (Modal).** By default, each Modal Function container handles one input at a time, and Modal autoscales more containers for parallelism. That default wastes a vLLM replica, because vLLM is built to serve many sequences concurrently through continuous batching: new requests join the running batch at each forward pass instead of waiting for a fixed batch to finish. Modal's [input concurrency guide](https://modal.com/docs/guide/concurrent-inputs) calls out exactly this use case.
2. **How many sequences vLLM batches inside that container (vLLM).** This is bounded by KV-cache capacity on the GPU (next section), not by Modal.

For a Function or class-based deployment, enable input concurrency with the `@modal.concurrent` decorator, applied at the class level for classes:

```python
import os

import modal

app = modal.App("vllm-on-modal")
weights = modal.Volume.from_name("vllm-weights", create_if_missing=True)


@app.cls(
    gpu="L40S",
    volumes={"/cache": weights},
    min_containers=0,  # raise to 1+ to avoid scale-from-zero cold starts
    scaledown_window=300,
)
@modal.concurrent(max_inputs=32, target_inputs=16)
class VLLMService:
    @modal.enter()
    def start(self):
        # Point the Hugging Face cache at the Volume mount before
        # importing vLLM, so weights are downloaded only once.
        os.environ["HF_HOME"] = "/cache"
        # Start the vLLM engine/server here, once per container,
        # following the Modal vLLM tutorial linked below.
        ...
```

`max_inputs` is the hard limit on concurrent inputs per container; `target_inputs` is the level the autoscaler aims for when provisioning containers, letting active containers burst above the target (up to `max_inputs`) while new containers cold-start. Modal suggests setting `target_inputs` from your desired latency and `max_inputs` from resource constraints such as avoiding GPU out-of-memory errors. The older `allow_concurrent_inputs` parameter is replaced by `@modal.concurrent` (for example, `allow_concurrent_inputs=N` becomes `@modal.concurrent(max_inputs=N)`); see Modal's [1.0 migration guide](https://modal.com/docs/guide/modal-1-0-migration).

For the Server pattern used by the current tutorial, the equivalent knobs are `target_concurrency` (the per-container concurrent-request load the autoscaler targets; without it, Servers do not autoscale on request load) and `max_concurrency` (a hard per-container limit; requests routed to a container at its limit get `429 Too Many Requests`). Either way, tune the Modal-side limit against what one vLLM replica can actually batch: setting it far above the replica's KV-cache capacity only queues requests inside vLLM, while leaving it at 1 forces Modal to start a whole new GPU container per request.

## Prefix caching and KV cache are per replica

Each Modal container runs its own vLLM engine with its own KV cache in that container's GPU memory. Nothing about the KV cache is shared across replicas:

- [Automatic prefix caching](../../features/automatic_prefix_caching.md) (`--enable-prefix-caching` for `vllm serve`, or `enable_prefix_caching=True` in the engine) reuses KV blocks for a shared prompt prefix only on the replica that computed them. A request routed to a different replica — or to a freshly cold-started one — recomputes the prefix. Workloads with a long shared system prompt therefore benefit most when replicas stay warm (`min_containers`, `scaledown_window`) and traffic per replica is high enough for prefixes to still be resident. Modal Servers also support best-effort affinity routing via the `Modal-Routing-Affinity-Key` header, which can keep related requests on the same container, but affinity may change on scale-down or rollover.
- When a container scales down, its KV cache is gone. The next cold start pays weight loading and compilation again (mitigated by the Volume caches above) and starts with an empty prefix cache, so the first requests on a new replica are the slowest in two ways, not one.
- Per-replica KV capacity is whatever GPU memory remains after the model weights and activations. A larger GPU (or a smaller/quantized model) leaves more room for KV cache, which raises how many sequences continuous batching can hold at once — and therefore how high `max_inputs`/`target_concurrency` can usefully go. Size the GPU for weights plus the KV cache your concurrency target needs, not for weights alone.

To check whether replicas are actually saturated or just queueing, watch vLLM's [production metrics](../../usage/metrics.md) (for example running/waiting request counts and KV-cache usage) per replica alongside Modal's container counts: many containers with low per-replica batching suggests the Modal concurrency target is too low, while high waiting counts with a full KV cache suggest raising the target, the GPU size, or the container cap.

For details on how to deploy vLLM on Modal, see [this tutorial in the Modal documentation](https://modal.com/docs/examples/vllm_inference).
