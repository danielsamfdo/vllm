# Chatbox

[Chatbox](https://github.com/chatboxai/chatbox) is a desktop client for LLMs, available on Windows, Mac, Linux.

It allows you to deploy a large language model (LLM) server with vLLM as the backend, which exposes OpenAI-compatible endpoints.

## Prerequisites

Set up the vLLM environment:

```bash
pip install vllm
```

## Deploy

1. Start the vLLM server with the supported chat completion model, e.g.

    ```bash
    vllm serve Qwen/Qwen3-4B-Instruct-2507 --max-model-len 32768
    ```

    Use an instruct/chat model with a chat template: Chatbox sends role-tagged messages to vLLM's OpenAI-compatible `/v1/chat/completions` endpoint, and vLLM applies the model's chat template; see the [OpenAI-compatible server](../../serving/online_serving/openai_compatible_server.md) documentation. The `--max-model-len 32768` in the example caps the total prompt-plus-output length for each request; set it to the longest request you actually intend to support, because it also bounds the KV-cache space a single sequence can claim.

1. Download and install [Chatbox desktop](https://chatboxai.app/en#download).

1. In **Settings** → **Model Provider**, click **Add** and select **Add Custom Provider**, then fill in the provider details as follows:
    - API Mode: `OpenAI API Compatible`
    - Name: vllm
    - API Key: the same key you passed to `vllm serve --api-key`, if you set one (see below); otherwise leave it empty
    - API Host: `http://localhost:8000/v1` when Chatbox and vLLM run on the same machine, or `http://{vllm server host}:{vllm server port}/v1` for a remote server
    - API Path: `/chat/completions`
    - Model: `Qwen/Qwen3-4B-Instruct-2507`

    The complete request URL should contain `/v1/chat/completions` only once: an API Host ending in `/v1` pairs with an API Path of `/chat/completions`, not `/v1/chat/completions`. Under **Models**, add the model with **New** if it is not already listed, using the exact model ID (see below) and model type `Chat`; if Chatbox asks for a context window, do not set it above the server's `--max-model-len`. Then click **Check** to test the connection before saving.

    ![Chatbox settings screen](../../assets/deployment/chatbox-settings.png)

1. Go to `Just chat`, select the new model, and start to chat:

    ![Chatbot chat screen](../../assets/deployment/chatbox-chat.png)

Note: the screenshots above still show the older example values; the field values in the text are the ones to use.

## Verify the endpoint before configuring Chatbox

Check that vLLM is up and note the exact model id it reports, from the machine where Chatbox will run:

```bash
curl http://localhost:8000/v1/models
```

If you started vLLM with `--api-key`, include the same key as a bearer token:

```bash
curl http://localhost:8000/v1/models -H "Authorization: Bearer $VLLM_API_KEY"
```

Two values in Chatbox must match this server exactly:

- **Model ID**: this must be the id returned by `/v1/models`, character for character. By default that is the model argument passed to `vllm serve`; if you pass `--served-model-name <name>`, Chatbox must use `<name>` instead of the original model id. A nickname or display name in Chatbox does not change what is sent to vLLM.
- **API key**: if vLLM was started with `--api-key`, enter the same key in the Chatbox provider configuration. If vLLM has no key configured, leave the field empty rather than inventing a placeholder — and prefer setting a real `--api-key` once the endpoint is reachable from other machines (see below).

A mismatch in either value typically surfaces in Chatbox as a model-not-found or authentication error even though the server itself is healthy, so comparing against the `/v1/models` output is the fastest first check. One `vllm serve` process serves one model; to offer a second model in Chatbox, start a second vLLM server on another port (or host) and add it as another custom provider.

## Same machine vs. LAN and remote servers

Chatbox is a desktop client, so the API Host is resolved from the machine running Chatbox, not from the machine running vLLM:

- **Same machine**: `http://localhost:8000/v1` works with vLLM's default bind, and nothing is exposed to the network. This is the safest setup.
- **Another machine on your LAN** (for example Chatbox on a laptop, vLLM on a GPU workstation): `localhost` in Chatbox would point at the laptop itself, so use the server's LAN hostname or IP address instead, for example `http://gpu-workstation:8000/v1`. vLLM must also listen on an interface the laptop can reach, so start it with `--host 0.0.0.0` (or the specific LAN interface address) rather than only loopback, and make sure the server's firewall allows the port from your LAN:

    ```bash
    vllm serve Qwen/Qwen3-4B-Instruct-2507 --max-model-len 32768 \
        --host 0.0.0.0 --port 8000 --api-key <your-api-key>
    ```

    Verify reachability from the Chatbox machine first, using the same hostname or IP you will put in API Host: `curl http://gpu-workstation:8000/v1/models -H "Authorization: Bearer <your-api-key>"`.
- **Beyond your LAN**: do not expose an unauthenticated vLLM server to the public internet. Anyone who can reach the port can use your GPU and read whatever the model returns. At minimum set `--api-key` and restrict the port with firewall rules to known addresses; prefer reaching the server over a VPN or an SSH tunnel (for example `ssh -L 8000:localhost:8000 <gpu-server>`, after which Chatbox can keep using `http://localhost:8000/v1`) or through a TLS-terminating reverse proxy, rather than publishing the raw port.

## Concurrency: several desktop clients, one server

Pointing several Chatbox installs (or several long conversations in one install) at one vLLM server is fine, but they all share that server's continuous batching and KV cache. Chat traffic has a specific shape: each turn re-sends the conversation history, so requests grow longer as a conversation continues, and every concurrent chat is a sequence competing for KV-cache space.

- Concurrent sequences share the KV cache in GPU memory. Long histories from several simultaneous chats can fill it, after which new requests wait and per-token latency rises for everyone. The memory available for KV cache is what remains after model weights, so a larger GPU (or a smaller/quantized model) directly raises how many active chats one server can hold.
- `--max-num-seqs` caps how many sequences vLLM batches at once. Lowering it bounds KV-cache pressure and protects latency for the sequences that are running, at the cost of queueing excess requests; raising it only helps while KV cache remains.
- `--max-model-len` trades off against concurrency in the same way: allowing very long contexts lets a few long conversations claim capacity that could otherwise serve more chats. Set it to what your users actually need, and keep Chatbox's context-window setting for the model at or below it.
- Repeated identical prompt prefixes (such as a fixed system prompt, or the earlier turns of the same conversation) can reuse cached blocks with [automatic prefix caching](../../features/automatic_prefix_caching.md) instead of recomputing them on every turn.
- Watch vLLM's [production metrics](../../usage/metrics.md) — running vs. waiting request counts and KV-cache usage — to tell whether the server is saturated. Persistent waiting requests with a full KV cache mean you need a bigger GPU, a smaller model, tighter `--max-model-len`/`--max-num-seqs`, or additional vLLM replicas; note that prefix-cache state is per replica.
