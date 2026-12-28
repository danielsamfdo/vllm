# Production stack

Deploying vLLM on Kubernetes is a scalable and efficient way to serve machine learning models. This guide walks you through deploying vLLM using the [vLLM production stack](https://github.com/vllm-project/production-stack). Born out of a Berkeley-UChicago collaboration, [vLLM production stack](https://github.com/vllm-project/production-stack) is an officially released, production-optimized codebase under the [vLLM project](https://github.com/vllm-project), designed for LLM deployment with:

* **Upstream vLLM compatibility** – It wraps around upstream vLLM without modifying its code.
* **Ease of use** – Simplified deployment via Helm charts and observability through Grafana dashboards.
* **High performance** – Optimized for LLM workloads with features like multimodel support, model-aware and prefix-aware routing, fast vLLM bootstrapping, and KV cache offloading with [LMCache](https://github.com/LMCache/LMCache) (wired up in vLLM via `--kv-offloading-backend lmcache`; see the [LMCache examples](https://github.com/vllm-project/vllm/tree/main/examples/disaggregated/lmcache) and [docs.lmcache.ai](https://docs.lmcache.ai)), among others.

If you are new to Kubernetes, don't worry: in the vLLM production stack [repo](https://github.com/vllm-project/production-stack), we provide a step-by-step [guide](https://github.com/vllm-project/production-stack/blob/main/tutorials/00-install-kubernetes-env.md) and a [short video](https://www.youtube.com/watch?v=EsTJbQtzj0g) to set up everything and get started in **4 minutes**!

## Pre-requisite

Ensure that you have a running Kubernetes environment with GPU (you can follow [this tutorial](https://github.com/vllm-project/production-stack/blob/main/tutorials/00-install-kubernetes-env.md) to install a Kubernetes environment on a bare-metal GPU machine).

## Deployment using vLLM production stack

The standard vLLM production stack is installed using a Helm chart. You can run this [bash script](https://github.com/vllm-project/production-stack/blob/main/utils/install-helm.sh) to install Helm on your GPU server.

To install the vLLM production stack, run the following commands on your desktop:

```bash
helm repo add vllm https://vllm-project.github.io/production-stack
helm install vllm vllm/vllm-stack -f tutorials/assets/values-01-minimal-example.yaml
```

This will instantiate a vLLM-production-stack-based deployment named `vllm` that runs a small LLM (Facebook opt-125M model).

### Validate Installation

Monitor the deployment status using:

```bash
kubectl get pods
```

And you will see that pods for the `vllm` deployment will transit to `Running` state.

```text
NAME                                           READY   STATUS    RESTARTS   AGE
vllm-deployment-router-859d8fb668-2x2b7        1/1     Running   0          2m38s
vllm-opt125m-deployment-vllm-84dfc9bd7-vb9bs   1/1     Running   0          2m38s
```

!!! note
    It may take some time for the containers to download the Docker images and LLM weights.

### Send a Query to the Stack

Forward the `vllm-router-service` port to the host machine:

```bash
kubectl port-forward svc/vllm-router-service 30080:80
```

And then you can send out a query to the OpenAI-compatible API to check the available models:

```bash
curl -o- http://localhost:30080/v1/models
```

??? console "Output"

    ```json
    {
      "object": "list",
      "data": [
        {
          "id": "facebook/opt-125m",
          "object": "model",
          "created": 1737428424,
          "owned_by": "vllm",
          "root": null
        }
      ]
    }
    ```

To send an actual chatting request, you can issue a curl request to the OpenAI `/completion` endpoint:

```bash
curl -X POST http://localhost:30080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "facebook/opt-125m",
    "prompt": "Once upon a time,",
    "max_tokens": 10
  }'
```

??? console "Output"

    ```json
    {
      "id": "completion-id",
      "object": "text_completion",
      "created": 1737428424,
      "model": "facebook/opt-125m",
      "choices": [
        {
          "text": " there was a brave knight who...",
          "index": 0,
          "finish_reason": "length"
        }
      ]
    }
    ```

### Uninstall

To remove the deployment, run:

```bash
helm uninstall vllm
```

---

### (Advanced) Configuring vLLM production stack

The core vLLM production stack configuration is managed with YAML. Here is the example configuration used in the installation above:

??? code "Yaml"

    ```yaml
    servingEngineSpec:
      runtimeClassName: ""
      modelSpec:
      - name: "opt125m"
        repository: "vllm/vllm-openai"
        tag: "latest"
        modelURL: "facebook/opt-125m"

        replicaCount: 1

        requestCPU: 6
        requestMemory: "16Gi"
        requestGPU: 1

        pvcStorage: "10Gi"
    ```

In this YAML configuration:

* **`modelSpec`** includes:
    * `name`: A nickname that you prefer to call the model.
    * `repository`: Docker repository of vLLM.
    * `tag`: Docker image tag.
    * `modelURL`: The LLM model that you want to use.
* **`replicaCount`**: Number of replicas.
* **`requestCPU` and `requestMemory`**: Specifies the CPU and memory resource requests for the pod.
* **`requestGPU`**: Specifies the number of GPUs required.
* **`pvcStorage`**: Allocates persistent storage for the model.

!!! note
    If you intend to set up two pods, please refer to this [YAML file](https://github.com/vllm-project/production-stack/blob/main/tutorials/assets/values-01-2pods-minimal-example.yaml).

!!! tip
    vLLM production stack offers many more features (*e.g.* CPU offloading and a wide range of routing algorithms). Please check out these [examples and tutorials](https://github.com/vllm-project/production-stack/tree/main/tutorials) and our [repo](https://github.com/vllm-project/production-stack) for more details!

### Passing vLLM serving arguments

The minimal example above sets no vLLM serving flags, so every engine
default applies. Per-model flags go under `vllmConfig` in that model's
`modelSpec` entry; the chart renders each key into the corresponding
`vllm serve` argument:

| `vllmConfig` key | Rendered flag |
|---|---|
| `enablePrefixCaching` | `--enable-prefix-caching` / `--no-enable-prefix-caching` |
| `enableChunkedPrefill` | `--enable-chunked-prefill` / `--no-enable-chunked-prefill` |
| `maxModelLen` | `--max-model-len` |
| `maxNumSeqs` | `--max-num-seqs` |
| `gpuMemoryUtilization` | `--gpu-memory-utilization` |
| `tensorParallelSize` | `--tensor-parallel-size` |
| `dtype` | `--dtype` |

Anything without a dedicated key goes in `vllmConfig.extraArgs`, a list
appended to the engine command line after the templated flags. For
example, to cap context length and concurrency on a real model instead
of the opt-125m smoke test:

```yaml
servingEngineSpec:
  modelSpec:
  - name: "llama3"
    repository: "vllm/vllm-openai"
    tag: "latest"
    modelURL: "meta-llama/Llama-3.1-8B-Instruct"
    replicaCount: 2
    requestCPU: 10
    requestMemory: "16Gi"
    requestGPU: 1
    pvcStorage: "50Gi"
    vllmConfig:
      enablePrefixCaching: true
      maxModelLen: 16384
      maxNumSeqs: 64
      gpuMemoryUtilization: 0.9
      extraArgs: ["--max-num-batched-tokens", "8192"]
```

The numbers above are illustrative starting points, not a sizing
recommendation for any particular GPU. Two details are easy to miss:

* Once a `vllmConfig` block exists, an omitted or `false`
  `enablePrefixCaching` renders `--no-enable-prefix-caching`
  explicitly. If you want prefix caching, set it to `true`; adding an
  unrelated key such as `maxModelLen` alone turns it off.
* Do not set the same flag through both a dedicated key and
  `extraArgs` (for example `gpuMemoryUtilization` and
  `--gpu-memory-utilization` in `extraArgs`). The command line then
  carries it twice and which value takes effect is not obvious from
  the values file.

### Sizing replicas and the KV cache

`replicaCount` and the `vllmConfig` limits control different layers.
Continuous batching inside one replica already multiplexes concurrent
requests up to `maxNumSeqs`; adding replicas adds whole engines, each
with its own model weights and its own KV cache. Prefix/KV cache state
is not shared across replicas (unless you additionally configure KV
offloading/sharing such as LMCache), so a new replica starts cold and
only helps once the router sends it traffic it can warm up on.

Size one replica first, then scale out:

* `maxModelLen` is a per-request ceiling, not a reservation, but the
  KV cache must hold the tokens of every concurrently running
  sequence. Long prompts therefore saturate a replica at far fewer
  than `maxNumSeqs` sequences. Lower `maxModelLen` to the longest
  context you actually serve rather than the model's maximum.
* `gpuMemoryUtilization` bounds how much GPU memory the engine may
  use; what remains after weights and activations is the KV cache
  pool. Raising it grows the pool but leaves less headroom, so
  validate under load instead of copying a value from an example.
* Watch `vllm:kv_cache_usage_perc` and `vllm:num_requests_waiting`
  per replica. KV usage pinned near 1.0 with a growing waiting queue
  means the replica is cache-bound: reduce `maxModelLen` or
  `maxNumSeqs`, raise `gpuMemoryUtilization` if headroom allows, or
  add replicas. A waiting queue with low KV usage points elsewhere
  (compute-bound prefill/decode, or the router).

### Verifying prefix-aware routing actually hits

Prefix-aware routing only pays off when three things line up: at
least two replicas, prefix caching enabled on the engines, and the
router configured to use it. The router side is
`routerSpec.routingLogic: "prefixaware"` (the chart default is
`"roundrobin"`, which ignores cache state):

```yaml
routerSpec:
  routingLogic: "prefixaware"
```

To check it is working rather than assume it:

1. Send a request with a long, distinctive prompt through the router
   (`svc/vllm-router-service`), then send a second request that
   shares that prompt as a prefix and extends it.
2. Scrape each engine's `/metrics` before and after. On the replica
   that served the first request, `vllm:prefix_cache_hits` should
   increase on the second request; `vllm:prefix_cache_queries` is the
   denominator for a hit rate. If hits stay flat, the second request
   landed on a different (cold) replica or prefix caching is off.
3. Keep prompts byte-identical up to the shared prefix. Timestamps,
   request IDs, or reordered system-prompt text near the start break
   the common prefix, and no routing policy can reuse cache that does
   not match.

If routing still looks random, confirm the values actually applied
with `helm get values vllm` (in particular that `routingLogic` sits
under `routerSpec`, not `servingEngineSpec`) and check the router
pod logs.

### A note on `sudo`

The `helm` and `kubectl` commands on this page do not need `sudo`:
both are ordinary user-level clients that talk to the Kubernetes API
using your kubeconfig. The upstream production-stack tutorials run
them without `sudo`. Reserve `sudo` for host-level setup steps (for
example installing Kubernetes itself on a bare-metal GPU machine),
and if `kubectl` only works under `sudo`, fix the kubeconfig file
ownership/permissions instead of prefixing every command.
