# Lobe Chat

[Lobe Chat](https://github.com/lobehub/lobe-chat) is an open-source, modern-design ChatGPT/LLMs UI/Framework.

Supports speech-synthesis, multi-modal, and extensible (function call) plugin system.

One-click FREE deployment of your private OpenAI ChatGPT/Claude/Gemini/Groq/Ollama chat application.

It supports vLLM as an AI model provider to efficiently serve large language models.

## Start the vLLM server

Lobe Chat talks to vLLM through its OpenAI-compatible API, so start vLLM as a server first. One `vllm serve` process serves one model; serving a second model means starting a second vLLM server on another port (or host) and adding it as another provider entry.

```console
vllm serve Qwen/Qwen2.5-1.5B-Instruct \
    --host 0.0.0.0 \
    --port 8000 \
    --api-key <your-api-key>
```

- `--host 0.0.0.0` makes the server reachable from other machines and from containers (see [Docker and host reachability](#docker-and-host-reachability) below). The default bind is only appropriate when Lobe Chat's requests originate on the same machine. Binding to all interfaces also exposes the endpoint to your network, so set an API key (next bullet) and restrict access with a firewall or reverse proxy as appropriate.
- `--api-key` enables API-key authentication; clients must then send the same key. The `VLLM_API_KEY` environment variable is equivalent. If neither is set, the server accepts requests without a key, and the API-key field in Lobe Chat should be left blank.
- By default the model is served under its Hugging Face model ID (`Qwen/Qwen2.5-1.5B-Instruct` above). `--served-model-name <name>` overrides that ID; whichever ID is in effect is the one Lobe Chat must use, exactly as spelled.

Before configuring Lobe Chat, verify the server from the machine (or container network) that will actually send the requests:

```console
curl http://localhost:8000/v1/models \
    -H "Authorization: Bearer <your-api-key>"
```

The response lists the served model ID(s). If this request fails, fix vLLM reachability or the API key first — no Lobe Chat setting can compensate for an endpoint that does not answer here. Omit the `Authorization` header if you did not set an API key.

## Configure Lobe Chat

Lobe Chat has a dedicated vLLM provider:

1. Open **App Settings → AI Providers**, select **vLLM**, and enable the provider.
2. Enter the vLLM server URL (for example `http://localhost:8000` for a local server) and, if the server requires one, the same API key you passed to `--api-key`. Leave the key blank if the server has none.
3. If vLLM is running on the same machine as your browser, enable **Client Request Mode**, so requests are sent from the browser rather than from the Lobe Chat server (see the Docker section below for why this distinction matters).
4. Select **Check** to test the connection, then fetch the model list or add the model manually. The model ID must match the ID returned by `/v1/models` exactly — including the `--served-model-name` value if you set one; a near-match (different casing, a missing organization prefix) will not route to the served model.
5. Assign the vLLM model to your assistant and start chatting.

### Self-hosted deployments: environment variables

The dedicated vLLM provider is configured in the settings UI; Lobe Chat's model-provider environment-variable reference does not list `VLLM_*` variables for preconfiguring it. For a self-hosted deployment where you want the endpoint set server-side for all users, an alternative is to point Lobe Chat's built-in OpenAI provider at vLLM's OpenAI-compatible endpoint:

```console
OPENAI_API_KEY=<your-api-key>
OPENAI_PROXY_URL=http://<vllm-host>:8000/v1
OPENAI_MODEL_LIST=-all,+Qwen/Qwen2.5-1.5B-Instruct
```

- `OPENAI_PROXY_URL` overrides the OpenAI API base URL. For vLLM it must include the `/v1` suffix, because vLLM's OpenAI-compatible routes live under `/v1`. Lobe Chat's documentation warns that a missing `/v1` suffix typically shows up as empty replies rather than an obvious error, so check this first if the connection test passes but messages come back blank.
- `OPENAI_API_KEY` must match the key given to `vllm serve --api-key`.
- `OPENAI_MODEL_LIST` controls which models are shown: `-all` hides the built-in OpenAI models and `+<model-id>` adds one. The added ID must be the served model ID from `/v1/models`, exactly as spelled. Models are not auto-discovered through this variable; if you change the served model, update the list and restart Lobe Chat.
- This repurposes the OpenAI provider, so it is no longer available for the real OpenAI API in that deployment. Prefer the dedicated vLLM provider (or a custom OpenAI-format provider) if you need both.

## Docker and host reachability

The most common failure mode is addressing: `localhost` means different machines depending on where the request originates.

- **Client Request Mode on:** the browser sends requests to vLLM, so `http://localhost:8000` means the machine running the browser. This is the right mode when vLLM runs on your own workstation, even if Lobe Chat itself is hosted elsewhere. Every user then needs their own reachable vLLM endpoint, so this does not suit a shared multi-user deployment.
- **Client Request Mode off (server-side):** the Lobe Chat server sends requests, so the URL must be reachable from that server. If Lobe Chat runs in Docker and vLLM runs on the Docker host, `localhost` inside the container is the container itself, not the host. Use `http://host.docker.internal:8000` instead; Docker Desktop resolves that name automatically, while on Linux with Docker Engine you must map it explicitly, for example with `--add-host=host.docker.internal:host-gateway` or the equivalent `extra_hosts` entry in Compose. If both run as Compose services, use the vLLM service name as the hostname (for example `http://vllm:8000`).
- In the server-side cases, vLLM must listen on an interface the container can reach: start it with `--host 0.0.0.0` (as above), not only on `127.0.0.1`, and make sure no host firewall blocks the port from the container network. Because that also exposes the endpoint more broadly, keep the `--api-key` set.

Test with the `/v1/models` curl above from the same vantage point Lobe Chat will use — inside the container for server-side mode, from the browser machine for Client Request Mode — before debugging provider settings.

## Multiple users, concurrency, and KV cache

A shared Lobe Chat deployment funnels every user's chats into the same vLLM engine, and chat traffic has a specific shape: each turn re-sends the conversation history, so requests grow longer as a conversation continues, and many users generate at the same time. vLLM is built for this — continuous batching admits new requests into the running batch as others finish — but the shared resource is the KV cache:

- Concurrent sequences share the KV cache in GPU memory. Long histories from many simultaneous users can fill it, after which new requests wait and per-token latency rises for everyone. The memory available for KV cache is what remains after model weights, so a larger GPU (or a smaller/quantized model) directly raises how many active chats one replica can hold.
- [`--enable-prefix-caching`](../../features/automatic_prefix_caching.md) helps chat workloads in particular: the shared system prompt and the earlier turns of a conversation form a common prefix across requests, and prefix caching reuses the KV blocks for that prefix instead of recomputing them on every turn.
- `--max-num-seqs` caps how many sequences vLLM batches at once. Lowering it bounds KV-cache pressure and protects latency for the sequences that are running, at the cost of queueing excess requests; raising it only helps while KV cache remains. Tune it against observed load rather than setting it arbitrarily high.
- `--max-model-len` also trades off against concurrency: allowing very long contexts lets a few long conversations reserve capacity that could otherwise serve more users. Set it to what your users actually need.
- Watch vLLM's [production metrics](../../usage/metrics.md) — running vs. waiting request counts and KV-cache usage — to tell whether the replica is saturated. Persistent waiting requests with a full KV cache mean you need a bigger GPU, a smaller model, tighter `--max-model-len`/`--max-num-seqs`, or additional vLLM replicas behind a load balancer; note that prefix-cache state is per replica, so spreading users across replicas dilutes prefix reuse.

For details, see the tutorial [Using vLLM in LobeChat](https://lobehub.com/docs/usage/providers/vllm).
