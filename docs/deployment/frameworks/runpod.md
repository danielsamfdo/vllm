# RunPod

vLLM can be deployed on [RunPod](https://www.runpod.io/), a cloud GPU platform that provides on-demand and serverless GPU instances for AI inference workloads.

## Choosing a Pod or a Serverless endpoint

This page covers the Pod path: a long-lived container on a GPU you rent, where you start `vllm serve` yourself over SSH and expose its port through RunPod's HTTP proxy (below). A Pod does not autoscale, and it bills while it is running whether or not requests arrive, so it fits steady traffic, full control over `vllm serve` flags, and debugging with shell access.

RunPod Serverless is the alternative when demand is bursty or sporadic: workers are started and stopped for you, flex workers scale down to zero when there are no requests (and bill only while running), and active workers stay warm at continuous cost to avoid cold starts. The trade-off is that a request arriving after scale-down pays a cold start — including loading model weights into GPU memory — and the deployment shape is an endpoint with workers (queue-based, or load-balancing in front of your own HTTP server) rather than a shell on a machine. If you need an always-on OpenAI-compatible endpoint with no cold starts, or you are still iterating on flags, start with a Pod; move to Serverless when idle time dominates and cold starts are acceptable. See RunPod's [Serverless overview](https://docs.runpod.io/serverless/overview) and [worker overview](https://docs.runpod.io/serverless/workers/overview).

## Prerequisites

- A RunPod account with GPU pod access
- A GPU pod running a CUDA-compatible template (e.g., `runpod/pytorch`)

## Persisting the model cache on a volume

Where the Hugging Face cache lives decides whether a Pod restart re-downloads the model. RunPod Pods have distinct storage types with different persistence:

- **Container disk** is temporary: anything stored on it is lost when the Pod stops or restarts. A model cache here means a full re-download on the next start.
- **Volume disk**, mounted at `/workspace` by default, survives Pod stops and restarts, but is deleted when the Pod is terminated.
- **Network volume** exists independently of any Pod: it is retained even after a Pod is deleted, can be attached to a different Pod later, and replaces the volume disk at `/workspace` when attached to a Pod. For Pods, network volumes are available in the Secure Cloud, and a network volume is tied to a single data center, so Pods mounting it must run there (which can narrow GPU availability). On Serverless, network volumes mount at `/runpod-volume` in workers instead.

Point the Hugging Face cache at the persistent mount before starting the server, so the first start populates it and later restarts of the same Pod (volume disk) or a new Pod with the same network volume attached reuse the weights instead of downloading them again:

```bash
export HF_HOME=/workspace/hf-cache
```

Size the volume for the model weights plus headroom for additional models or revisions you plan to cache. Populate the cache from one Pod or worker at a time: RunPod warns that writing to the same network volume from multiple workers simultaneously may cause data corruption, so avoid concurrent first-downloads into a shared cache. See RunPod's [storage options](https://docs.runpod.io/pods/storage/types) and [network volumes](https://docs.runpod.io/storage/network-volumes) documentation.

## Starting the Server

SSH into your RunPod pod and launch the vLLM OpenAI-compatible server:

```bash
vllm serve <model-name> \
    --host 0.0.0.0 \
    --port 8000
```

!!! note

    Use `--host 0.0.0.0` to bind to all interfaces so the server is reachable from outside the container.

## Exposing Port 8000

RunPod exposes HTTP services through its proxy. To make port 8000 accessible:

1. In the RunPod dashboard, navigate to your pod settings.
2. Add `8000` to the list of exposed HTTP ports.
3. After the pod restarts, RunPod provides a public URL in the format:

    ```text
    https://<pod-id>-8000.proxy.runpod.net
    ```

## Securing the public proxy URL with `--api-key`

The proxy URL from the previous section is a public HTTPS URL, and RunPod does not authenticate requests to it: anyone who has the URL can call your server and consume your GPU. The Pod ID in the URL is not a credential. Set a vLLM API key so clients must present it as a bearer token:

```bash
export VLLM_API_KEY="<choose-a-long-random-secret>"
vllm serve <model-name> \
    --host 0.0.0.0 \
    --port 8000 \
    --api-key "$VLLM_API_KEY"
```

Clients then send `Authorization: Bearer <your-api-key>` with each request (the verification requests below need this header added once a key is set). Keep the key out of shell history, scripts, and repositories where you can — inject it as an environment variable or secret — and rotate it (restart the server with a new key) if it leaks. An API key authenticates callers; it does not add rate limiting or per-user quotas, so put your own gateway in front if you need those.

## Sizing: GPU memory, concurrency, and prefix caching

Three `vllm serve` flags decide how a fixed Pod GPU is divided between the model and concurrent requests. Example values are illustrative starting points to tune against your model, context length, and traffic — not measured recommendations for any specific GPU:

```bash
vllm serve <model-name> \
    --host 0.0.0.0 \
    --port 8000 \
    --api-key "$VLLM_API_KEY" \
    --gpu-memory-utilization 0.90 \
    --max-num-seqs 128 \
    --enable-prefix-caching
```

- `--gpu-memory-utilization` is the fraction of total GPU memory vLLM may claim for weights, activations, and the KV cache together. Raising it leaves more room for KV cache (more concurrent sequences or longer contexts) but less headroom for anything else on the GPU; lowering it is the first lever if startup fails with CUDA out-of-memory or another process shares the GPU. If the weights alone do not fit, no value of this flag fixes that — use a larger GPU, a quantized/smaller model, or `--tensor-parallel-size` on a multi-GPU Pod.
- `--max-num-seqs` caps how many sequences the scheduler runs concurrently. Higher values can raise throughput when the KV cache can hold that many sequences, at the cost of per-request latency and KV-cache pressure; long-context workloads usually want a lower cap than short-chat workloads on the same GPU, because each sequence reserves cache blocks as it grows. Tune it together with `--max-model-len`: capping context length reduces the worst-case KV footprint per sequence.
- `--enable-prefix-caching` turns on [automatic prefix caching](../../features/automatic_prefix_caching.md), which reuses KV blocks for prompt prefixes shared across requests — most valuable with a long shared system prompt or repeated document context. Cached prefix blocks occupy KV-cache space on this Pod, so the benefit depends on prefixes actually repeating before they are evicted; it does not help if every prompt is unique.

To see which limit you are hitting, watch vLLM's [production metrics](../../usage/metrics.md) (running/waiting requests and KV-cache usage): waiting requests with a full KV cache point at GPU memory or `--max-num-seqs`, while low KV usage with slow responses points elsewhere.

## Troubleshooting 502 Bad Gateway

A `502 Bad Gateway` error from the RunPod proxy typically means the server is not yet listening. Common causes:

- **Model still loading** — Large models take time to download and load into GPU memory. Check the pod logs for progress.
- **Wrong host binding** — Ensure you passed `--host 0.0.0.0`. Binding to `127.0.0.1` (the default) makes the server unreachable from the proxy.
- **Port mismatch** — Verify the `--port` value matches the port exposed in the RunPod dashboard.
- **Out of GPU memory** — The model may be too large for the allocated GPU. Check logs for CUDA OOM errors and consider using a larger instance or adding `--tensor-parallel-size` for multi-GPU pods.

## Verifying the Deployment

Once the server is running, test it with a curl request:

!!! console "Command"

    ```bash
    curl https://<pod-id>-8000.proxy.runpod.net/v1/chat/completions \
        -H "Content-Type: application/json" \
        -d '{
            "model": "<model-name>",
            "messages": [
                {"role": "user", "content": "Hello, how are you?"}
            ],
            "max_tokens": 50
        }'
    ```

!!! console "Response"

    ```json
    {
        "id": "chat-abc123",
        "object": "chat.completion",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "I'm doing well, thank you for asking! How can I help you today?"
                },
                "index": 0,
                "finish_reason": "stop"
            }
        ]
    }
    ```

You can also check the server health endpoint:

```bash
curl https://<pod-id>-8000.proxy.runpod.net/health
```

## Verifying the served model name

Clients must send, in the `model` field, the name the server actually serves. By default that is the model argument you passed to `vllm serve`; if you set `--served-model-name <name>`, clients must use that name instead. Verify what the server reports rather than assuming, including the API-key header if you set one:

```bash
curl https://<pod-id>-8000.proxy.runpod.net/v1/models \
    -H "Authorization: Bearer $VLLM_API_KEY"
```

Use the `id` returned by `/v1/models` verbatim as the `model` value in `/v1/chat/completions` requests. A mismatch between the requested `model` and the served name is a common cause of requests failing against an otherwise healthy server (for example, sending the Hugging Face model ID after setting a shorter `--served-model-name`, or vice versa).
