# dstack

<p align="center">
    <img src="https://i.ibb.co/71kx6hW/vllm-dstack.png" alt="vLLM_plus_dstack"/>
</p>

vLLM can be run on a cloud based GPU machine with [dstack](https://dstack.ai/), an open-source framework for running LLMs on any cloud. This tutorial assumes that you have already configured credentials, gateway, and GPU quotas on your cloud environment.

To install dstack client, run:

```bash
pip install dstack[all]
dstack server
```

Next, to configure your dstack project, run:

```bash
mkdir -p vllm-dstack
cd vllm-dstack
dstack init
```

Next, to provision a VM instance with LLM of your choice (`Qwen/Qwen3-4B-Instruct-2507` for this example), create the following `serve.dstack.yml` file for the dstack `Service`:

??? code "Config"

    ```yaml
    type: service

    python: "3.11"
    env:
        - MODEL=Qwen/Qwen3-4B-Instruct-2507
    port: 8000
    resources:
        gpu: 24GB
    commands:
        - pip install vllm
        - vllm serve $MODEL --port 8000 --max-model-len 32768 --gpu-memory-utilization 0.90 --max-num-seqs 32 --enable-prefix-caching
    model:
        format: openai
        type: chat
        name: Qwen/Qwen3-4B-Instruct-2507
    ```

Then, run the following CLI for provisioning:

??? console "Command"

    ```console
    $ dstack run . -f serve.dstack.yml

    ⠸ Getting run plan...
    Configuration  serve.dstack.yml
    Project        deep-diver-main
    User           deep-diver
    Min resources  2..xCPU, 8GB.., 1xGPU (24GB)
    Max price      -
    Max duration   -
    Spot policy    auto
    Retry policy   no

    #  BACKEND  REGION       INSTANCE       RESOURCES                               SPOT  PRICE
    1  gcp   us-central1  g2-standard-4  4xCPU, 16GB, 1xL4 (24GB), 100GB (disk)  yes   $0.223804
    2  gcp   us-east1     g2-standard-4  4xCPU, 16GB, 1xL4 (24GB), 100GB (disk)  yes   $0.223804
    3  gcp   us-west1     g2-standard-4  4xCPU, 16GB, 1xL4 (24GB), 100GB (disk)  yes   $0.223804
        ...
    Shown 3 of 193 offers, $5.876 max

    Continue? [y/n]: y
    ⠙ Submitting run...
    ⠏ Launching spicy-treefrog-1 (pulling)
    spicy-treefrog-1 provisioning completed (running)
    Service is published at ...
    ```

After the provisioning, you can interact with the model by using the OpenAI SDK:

??? code

    ```python
    from openai import OpenAI

    client = OpenAI(
        base_url="https://gateway.<gateway domain>",
        api_key="<YOUR-DSTACK-SERVER-ACCESS-TOKEN>",
    )

    completion = client.chat.completions.create(
        model="Qwen/Qwen3-4B-Instruct-2507",
        messages=[
            {
                "role": "user",
                "content": "Compose a poem that explains the concept of recursion in programming.",
            }
        ],
    )

    print(completion.choices[0].message.content)
    ```

!!! note
    dstack automatically handles authentication on the gateway using dstack's tokens. Meanwhile, if you don't want to configure a gateway, you can provision dstack `Task` instead of `Service`. The `Task` is for development purpose only. If you want to know more about hands-on materials how to serve vLLM using dstack, check out [this repository](https://github.com/dstackai/dstack-examples/tree/main/deployment/vllm)

## Pin the vLLM version and verify the endpoint

The `commands` above run on every provision, replica start, and retry, so an unpinned `pip install vllm` can silently change the vLLM version — and with it supported flags, defaults, and model support — between restarts, and replicas provisioned at different times can end up running different versions. Pin the version you tested instead, for example `pip install "vllm==X.Y.Z"` with `X.Y.Z` replaced by that version (or use a pinned container `image`), and upgrade deliberately after testing the new version against your model and flags.

Before sending chat traffic, verify the published endpoint reports the model you expect. If the service URL does not already end in `/v1`, request its `/v1/models` path (see the [OpenAI-compatible server](../../serving/online_serving/openai_compatible_server.md) docs):

```bash
curl https://gateway.<gateway domain>/v1/models \
    -H "Authorization: Bearer <dstack user token>"
```

The returned model `id` must match the `model` name clients send (and the `model.name` in the service configuration); a mismatch is a common cause of "model not found" errors after changing `MODEL`. dstack service authorization is enabled by default, so clients send a dstack user token as above. That is separate from vLLM's own `--api-key`: add `--api-key "$VLLM_API_KEY"` to the `vllm serve` command (with `VLLM_API_KEY` passed via `env`, not hard-coded in the YAML) if the endpoint can be reached without going through dstack's gateway/auth, or if you set `auth: false`. Clients then need to send that key as well, and health probes must be configured to send it too, otherwise a healthy replica can be marked unready.

The example model is a current instruct model with a chat template, matching the `type: chat` / `format: openai` service registration. If you substitute a gated model, pass its Hugging Face token through `env` (for example `- HF_TOKEN`) rather than writing it into the YAML, and keep `MODEL`, `model.name`, and the client-side `model` value in sync.

## Spot instances, interruption, and the model cache

Check the run plan before confirming: the sample plan above shows `SPOT yes` with `Retry policy no`. Spot capacity is cheaper, but the instance can be interrupted, which drops in-flight requests and makes that replica unavailable until a replacement is provisioned, vLLM is installed, the model is downloaded, and the server has loaded it. Set the policy explicitly in the service configuration rather than relying on a profile or default — `spot_policy` accepts `on-demand` (the default), `spot`, or `auto` — and, if you accept spot capacity, configure `retry` so an interrupted run is resubmitted instead of failing:

```yaml
spot_policy: auto
retry:
    on_events: [interruption, no-capacity]
    duration: 1h
# Optional instance volume for the model/runtime cache
volumes:
    - instance_path: /root/.cache
      path: /root/.cache
      optional: true
replicas: 1
```

Retry resubmits the run; it does not preserve in-flight requests or the KV cache, so clients still need their own timeouts/retries, and a single-replica spot service will have a gap in availability after an interruption. For an endpoint that must stay up, use `spot_policy: on-demand`, or run more than one replica so one interruption does not take the service down.

The `volumes` entry above is an instance volume: it bind-mounts a directory on the host instance as the container's cache, so a restart on the same instance reuses the downloaded model weights instead of fetching them again. Persistence is not guaranteed — if the run lands on a different instance (for example after a spot interruption), the cache is empty and the model is downloaded again; `optional: true` lets the configuration still run on backends that do not support instance volumes. A network volume (`volumes: [{name: <volume name>, path: /root/.cache}]`) instead persists across runs and instances, but it is bound to one backend and region, which constrains where replicas can be provisioned, and not every backend lets several replicas attach the same volume at once — check the [dstack volumes](https://dstack.ai/docs/concepts/volumes/) docs before sharing one cache volume across replicas. For a spot service, the instance-volume cache plus an accepted re-download on interruption is often the simpler trade-off.

## Sizing a replica

The sizing flags in the example `vllm serve` command are illustrative starting points for a 24GB GPU, not measured recommendations; tune them against your model, context length, and traffic:

- `--max-model-len 32768` caps the context length (prompt plus output) a sequence may use. Capping it below the model's native maximum reduces the worst-case KV-cache footprint per sequence, which is what allows more concurrent sequences on a fixed GPU; requests that need longer context than the cap are rejected, so set it from your real prompt/output lengths.
- `--gpu-memory-utilization 0.90` is the fraction of GPU memory vLLM may claim for weights, activations, and KV cache together. Raising it leaves more room for KV cache; lowering it is the first lever if startup runs out of memory or another process shares the GPU. If the weights alone do not fit, no value of this flag fixes that — request a larger GPU in `resources` or use a smaller/quantized model.
- `--max-num-seqs 32` caps how many sequences the scheduler runs concurrently on this replica; further requests queue. Higher values can raise throughput when the KV cache can hold that many sequences, at the cost of per-request latency and KV-cache pressure, and long-context workloads generally want a lower cap than short-chat workloads on the same GPU. Tune it together with `--max-model-len`.
- `--enable-prefix-caching` turns on [automatic prefix caching](../../features/automatic_prefix_caching.md), reusing KV blocks for prompt prefixes shared across requests, such as a long shared system prompt. The cached blocks live in this replica's KV cache, so the benefit depends on prefixes repeating on the same replica before eviction; it does not help if every prompt is unique.

To see which limit you are hitting, watch vLLM's [production metrics](../../usage/metrics.md) per replica — running/waiting requests, KV-cache usage, and time to first token. Waiting requests with a full KV cache point at GPU memory, `--max-model-len`, or `--max-num-seqs`; low KV usage with slow responses points elsewhere.

| Symptom | First lever to check |
| --- | --- |
| Startup out-of-memory before serving | Lower `--gpu-memory-utilization`, then `--max-model-len`; if weights alone do not fit, request a larger GPU |
| Waiting requests grow, KV cache near full | Lower `--max-model-len` or `--max-num-seqs`, or add replicas |
| Time to first token rises while KV cache is not full | Prefill load: lower `--max-num-seqs`, check prefix-cache hit rate, or add replicas |
| Throughput low, few running requests | Raise `--max-num-seqs` if KV-cache headroom allows |

## Replicas vs. continuous batching

One replica already serves many requests concurrently through vLLM's continuous batching, so adding replicas is not the first step for concurrency. Tune the single-replica sizing above first, and scale `replicas` when waiting requests and time to first token stay high despite that tuning, when you need aggregate throughput beyond one GPU, or when you need availability through a spot interruption or replica restart. Replicas do not share state: each replica loads its own copy of the model and keeps its own KV and prefix cache, so a shared prefix may be computed once per replica, and each new replica pays the full cold start (provisioning, install, model download unless cached, and load) before it can serve.

In short:

- **Stay on one replica** while waiting requests are near zero and time to first token meets your target — continuous batching is already using the GPU, and extra replicas only add cost and cold starts.
- **Add replicas** when queueing persists after sizing, when aggregate token throughput exceeds one GPU, or when a single spot interruption must not take the endpoint down.
- **Do not expect replicas to speed up one request**: a single sequence still runs on one replica, so per-request latency is set by that replica's GPU, context length, and batch composition.

`replicas` can be a fixed count, or — with a gateway — a range plus `scaling` rules for auto-scaling, for example `replicas: 1..4` with `scaling: {metric: rps, target: 3}`, where `target` is the requests per second one replica should handle. Because LLM request cost depends on prompt and output length, set that target from your own load test at representative token lengths rather than copying a generic value, and keep the minimum replica count high enough to absorb load while a new replica cold-starts. See the [dstack services](https://dstack.ai/docs/concepts/services/) and [service configuration reference](https://dstack.ai/docs/reference/dstack.yml/service/) docs for `replicas`, `scaling`, `spot_policy`, `retry`, and `volumes`.
