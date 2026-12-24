# Dify

[Dify](https://github.com/langgenius/dify) is an open-source LLM app development platform. Its intuitive interface combines agentic AI workflow, RAG pipeline, agent capabilities, model management, observability features, and more, allowing you to quickly move from prototype to production.

It supports vLLM as a model provider to efficiently serve large language models.

This guide walks you through deploying Dify using a vLLM backend.

## Prerequisites

Set up the vLLM environment:

```bash
pip install vllm
```

And install [Docker](https://docs.docker.com/engine/install/) and [Docker Compose](https://docs.docker.com/compose/install/).

## Deploy

1. Start the vLLM server with the supported chat completion model, e.g.

    ```bash
    vllm serve Qwen/Qwen3-4B-Instruct-2507 --max-model-len 32768
    ```

1. Start the Dify server with docker compose ([details](https://github.com/langgenius/dify?tab=readme-ov-file#quick-start)):

    ```bash
    git clone https://github.com/langgenius/dify.git
    cd dify
    cd docker
    cp .env.example .env
    docker compose up -d
    ```

1. Open the browser to access `http://localhost/install`, config the basic login information and login.

1. In the top-right user menu (under the profile icon), go to Settings, then click `Model Provider`, and locate the `vLLM` provider to install it.

1. Fill in the model provider details as follows:

    - **Model Type**: `LLM`
    - **Model Name**: `Qwen/Qwen3-4B-Instruct-2507`
    - **API Endpoint URL**: `http://{vllm_server_host}:{vllm_server_port}/v1`
    - **Model Name for API Endpoint**: `Qwen/Qwen3-4B-Instruct-2507`
    - **Completion Mode**: `Chat`

    ![Dify settings screen](../../assets/deployment/dify-settings.png)

1. To create a test chatbot, go to `Studio → Chatbot → Create from Blank`, then select Chatbot as the type:

    ![Dify create chatbot screen](../../assets/deployment/dify-create-chatbot.png)

1. Click the chatbot you just created to open the chat interface and start interacting with the model:

    ![Dify chat screen](../../assets/deployment/dify-chat.png)

## Choosing the model and completion mode

Use an instruct/chat model with a chat template for Dify chatbots, agents, and workflows, and select the provider's chat mode (labelled `Chat` above) rather than raw completion mode. In chat mode Dify sends a list of role-tagged messages to vLLM's OpenAI-compatible `/v1/chat/completions` endpoint, and vLLM applies the model's chat template; see the [OpenAI-compatible server](../../serving/online_serving/openai_compatible_server.md) documentation. Reserve completion mode for base models or workflows that deliberately construct a raw text prompt.

The `--max-model-len 32768` in the example caps the total prompt-plus-output length for each request. Some current instruct models advertise a much longer native context than a given GPU can usefully serve; set this value to the longest request you actually intend to support, because it also bounds the KV-cache space a single sequence can claim (see [Embeddings and RAG](#embeddings-and-rag) below).

## Verify the endpoint before configuring Dify

Check that vLLM is up and note the exact model id it reports:

```bash
curl http://localhost:8000/v1/models
```

If you started vLLM with `--api-key`, include the same key as a bearer token:

```bash
curl http://localhost:8000/v1/models -H "Authorization: Bearer $VLLM_API_KEY"
```

Two values in Dify must match this server exactly:

- **Model name sent to the API**: this must be the id returned by `/v1/models`. By default that is the model argument passed to `vllm serve`; if you pass `--served-model-name <name>`, Dify must use `<name>` instead of the original model id. A display label in Dify, where the provider offers one, does not change what is sent to vLLM.
- **API key**: if vLLM was started with `--api-key`, enter the same key in the Dify provider configuration. If the provider form requires a non-empty key but vLLM has none configured, prefer setting a real `--api-key` on vLLM over inventing a placeholder, especially once the endpoint is reachable from other machines or containers.

A mismatch in either value typically surfaces in Dify as a model-not-found or authentication error even though the server itself is healthy, so comparing against `/v1/models` output is the fastest first check.

## Reaching vLLM from Dify's Docker Compose stack

Dify runs in Docker containers, so the API endpoint URL is resolved from inside a container, not from your browser or host shell. In particular, `http://localhost:8000/v1` inside a container refers to that container itself and will not reach a vLLM server running on the host, even though the same URL works in `curl` on the host.

Pick the host part of the endpoint URL based on where vLLM runs:

- **vLLM on the same host, Docker Desktop (macOS/Windows)**: use `http://host.docker.internal:8000/v1`. Docker Desktop resolves `host.docker.internal` to the host automatically.
- **vLLM on the same host, Docker Engine on Linux**: `host.docker.internal` is not defined by default. Add a host-gateway mapping to each Dify Compose service that makes model requests, then use the same `http://host.docker.internal:8000/v1` URL:

    ```yaml
    extra_hosts:
      - "host.docker.internal:host-gateway"
    ```

    This is the Compose equivalent of `docker run --add-host host.docker.internal:host-gateway`; `host-gateway` resolves to the host's address on the Docker bridge network.
- **vLLM in the same Compose project**: use the Compose service name, for example `http://vllm:8000/v1`, and no host mapping is needed.
- **vLLM on another machine**: use that machine's reachable hostname or IP address, for example `http://gpu-server:8000/v1`.

Whichever form you use, vLLM must listen on an interface the containers can reach. A server bound only to `127.0.0.1` on the host is not reachable through the host gateway; bind it to a reachable interface (for example `--host 0.0.0.0`) and protect it with `--api-key` and firewall rules, since it is then exposed beyond loopback.

To test reachability from the container's point of view before debugging Dify itself, run the `/v1/models` check from a throwaway container on the same network, for example:

```bash
docker run --rm --add-host host.docker.internal:host-gateway curlimages/curl   http://host.docker.internal:8000/v1/models
```

## Embeddings and RAG

A Dify knowledge base needs an embedding model in addition to the chat model: Dify's workspace defaults include a separate embedding model used to index and retrieve knowledge base content, and knowledge features do not work while that default is unset. The chat model above does not provide embeddings, so serve an embedding model as a second vLLM instance on its own port, for example:

```bash
vllm serve BAAI/bge-m3 --port 8001
```

Then add it in Dify as a text-embedding model pointing at that instance's `/v1` endpoint (using the same host-reachability rules as above), and select it as the embedding model for your knowledge base. vLLM exposes embedding models through the OpenAI-compatible `/v1/embeddings` endpoint; see [Embedding Models](../../models/pooling_models/embed.md). If both instances share one GPU, budget GPU memory for both (for example with `--gpu-memory-utilization` on each) rather than letting the first server claim nearly all of it. Decide on the embedding model before indexing a large knowledge base: changing it later means re-embedding the indexed content.

Retrieved context also has to fit the chat model's budget. For each request, the system prompt, conversation history, retrieved chunks (roughly top-k multiplied by chunk size), any tool outputs, and the reserved output length must together stay within `--max-model-len`. Long retrieved contexts consume KV-cache space for as long as the sequence runs, so a RAG workload with large chunks effectively supports fewer concurrent sequences than the same server answering short prompts. If requests queue or fail on context length, reduce chunk size or top-k, trim history, or raise `--max-model-len` if the GPU's KV-cache capacity allows it. Repeated identical prompt prefixes (such as a fixed system prompt) can reuse cached blocks with [automatic prefix caching](../../features/automatic_prefix_caching.md), but retrieved chunks that differ per query still occupy their own KV space.

## Concurrency: Dify workflows vs. continuous batching

One user turn in Dify does not necessarily mean one vLLM request. An agent can call the model repeatedly within a single turn, and a workflow can run model nodes in parallel branches, so concurrent Dify apps, users, and branches multiply into more simultaneous sequences than the user count suggests.

vLLM handles this with continuous batching: sequences from different requests are batched together as they arrive and finish. The `--max-num-seqs` flag caps how many sequences are processed concurrently; requests beyond that wait in the queue. Two practical consequences:

- **Size for sequences, not users.** Estimate peak concurrent model calls (users multiplied by parallel branches and agent iterations), and make sure the KV cache can hold that many sequences at your typical prompt-plus-output length. If it cannot, lower `--max-num-seqs` so excess requests queue predictably instead of competing for KV space, or add capacity.
- **Watch queueing, not just throughput.** Rising waiting requests or time-to-first-token under load usually means Dify is offering more concurrency than the server's KV cache supports, even if token throughput looks healthy. The [production metrics](../../usage/metrics.md) expose running and waiting request counts to check this.

Start with the defaults, load-test with a realistic workflow (including retrieval, if used), and adjust `--max-num-seqs`, `--max-model-len`, and Dify-side parallelism together rather than in isolation.
