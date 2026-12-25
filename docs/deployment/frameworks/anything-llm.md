# AnythingLLM

[AnythingLLM](https://github.com/Mintplex-Labs/anything-llm) is a full-stack application that enables you to turn any document, resource, or piece of content into context that any LLM can use as references during chatting.

It allows you to deploy a large language model (LLM) server with vLLM as the backend, which exposes OpenAI-compatible endpoints.

## Prerequisites

Set up the vLLM environment:

```bash
pip install vllm
```

## Deploy

1. Start the vLLM server with a supported chat-completion model, for example:

    ```bash
    vllm serve Qwen/Qwen3-4B-Instruct-2507 --max-model-len 32768
    ```

1. Download and install [AnythingLLM Desktop](https://anythingllm.com/desktop).

1. Configure the AI provider:

    - At the bottom, click the 🔧 wrench icon -> **Open settings** -> **AI Providers** -> **LLM**.
    - Enter the following values:
        - LLM Provider: Generic OpenAI
        - Base URL: `http://{vllm server host}:{vllm server port}/v1`
        - Chat Model Name: `Qwen/Qwen3-4B-Instruct-2507`
        - Model context window: `32768` (match `--max-model-len` above)
        - API Key: the value passed to vLLM's `--api-key`, if one is set

    ![set AI providers](../../assets/deployment/anything-llm-provider.png)

1. Create a workspace:

    1. At the bottom, click the ↺ back icon and back to workspaces.
    1. Create a workspace (e.g., `vllm`) and start chatting.

    ![create a workspace](../../assets/deployment/anything-llm-chat-without-doc.png)

1. Add a document.

    1. Click the 📎 attachment icon.
    1. Upload a document.
    1. Select and move the document into your workspace.
    1. Save and embed it.

    ![add a document](../../assets/deployment/anything-llm-upload-doc.png)

1. Chat using your document as context.

    ![chat with your context](../../assets/deployment/anything-llm-chat-with-doc.png)

## Choosing the model and context length

Use an instruct/chat model with a chat template: AnythingLLM sends role-tagged messages to vLLM's OpenAI-compatible `/v1/chat/completions` endpoint, and vLLM applies the model's chat template; see the [OpenAI-compatible server](../../serving/online_serving/openai_compatible_server.md) documentation. A base model without a chat template will produce incoherent replies even though the endpoint itself works.

The example caps `--max-model-len` at 32768 rather than using the model's full native context. A larger cap does not make short chats slower, but it raises the worst-case KV-cache footprint of a single sequence, so fewer sequences fit concurrently. Size the cap for the longest prompt you actually expect — for document chat that is driven by retrieved context, as described below — and keep AnythingLLM's **Model context window** setting equal to the cap you serve with. AnythingLLM uses that value to budget how much history and retrieved context it packs into each request: set it higher than `--max-model-len` and requests can fail on context length; set it much lower (or leave a small default in place) and AnythingLLM trims retrieved context long before the server is full, which looks like the model ignoring your documents.

## Verify the endpoint before configuring AnythingLLM

Check that vLLM is reachable and see the exact model name it serves before entering values in AnythingLLM:

```bash
curl http://{vllm server host}:{vllm server port}/v1/models
```

If the server was started with `--api-key`, add `-H "Authorization: Bearer <your key>"`. The model name entered in AnythingLLM must exactly match the `id` reported by `/v1/models` — including when the server uses `--served-model-name` to expose a different name than the Hugging Face repo id — and the API key entered in AnythingLLM must match `--api-key`. A mismatch on either surfaces in AnythingLLM as a generic provider error rather than a clear "model not found" or "unauthorized" message, so verifying with `curl` first separates server problems from provider-configuration problems.

Note where AnythingLLM itself runs when choosing the host in the Base URL. `localhost` only reaches vLLM when AnythingLLM Desktop and vLLM are on the same machine. If AnythingLLM runs in Docker or on another host, `localhost` refers to that container or host, so use an address that is reachable from AnythingLLM, bind vLLM to a reachable interface, and protect the endpoint with `--api-key` and/or a firewall.

## Embeddings: the step the walkthrough skips

Saving and embedding a document (step 5 above) requires an embedding model, which is configured separately from the chat LLM under **AI Providers** -> **Embedder**. If you do not configure it, AnythingLLM uses its built-in embedder, which runs locally inside AnythingLLM. That is a reasonable default for getting started, but it means your documents are embedded by a small built-in model rather than by anything served from vLLM, and retrieval quality is bounded by that model.

To serve embeddings from vLLM instead, run a second vLLM instance with an embedding model on its own port — one vLLM server serves one model, so the chat model and the embedding model cannot share an endpoint:

```bash
vllm serve BAAI/bge-m3 --port 8001
```

Then select the Generic OpenAI embedder in AnythingLLM and point its base URL at `http://{vllm server host}:8001/v1` with the embedding model name exactly as reported by that instance's `/v1/models` (and its API key, if set). vLLM exposes embedding models through the OpenAI-compatible `/v1/embeddings` endpoint; see [Embedding Models](../../models/pooling_models/embed.md). If both instances share one GPU, budget GPU memory for both (for example with `--gpu-memory-utilization` on each) rather than letting the chat server claim nearly all of it.

Decide on the embedder before embedding a large document set. Vectors produced by one embedding model are not comparable to another model's, so changing the embedder later means re-embedding every document in every workspace.

## Retrieved context vs. the context budget

For each question, AnythingLLM embeds the query, retrieves the most similar chunks from the workspace, and sends them to the chat model together with the workspace system prompt and recent chat history. All of that shares one budget:

```text
system prompt + chat history + (max context snippets x chunk size) + question + reserved output <= --max-model-len
```

The workspace's **Max Context Snippets** setting controls how many retrieved chunks are sent; AnythingLLM's documentation suggests keeping it around 4–6 for most models, since the context window is shared with the system prompt, query, and history, and excess context is trimmed. Attached or pinned documents are more demanding still: their full text is inserted into the prompt rather than retrieved in chunks, so a single large pinned document can consume most of a small `--max-model-len` on every request.

This is where a small cap such as the 4096 tokens in older examples breaks down: a handful of retrieved chunks plus history and output reserve can exceed it, and the failure shows up as truncated context or context-length errors rather than an obvious configuration mistake. If answers ignore parts of your documents, check the **Model context window** value and snippet count before assuming retrieval is at fault; if requests fail on length, reduce snippets or chunk size, trim history, or raise `--max-model-len` if the GPU's KV-cache capacity allows it.

Long retrieved contexts also consume KV-cache space for as long as the sequence runs, so a document-chat workload effectively supports fewer concurrent sequences than the same server answering short prompts. Repeated identical prompt prefixes (such as a fixed workspace system prompt) can reuse cached blocks with [automatic prefix caching](../../features/automatic_prefix_caching.md), but retrieved chunks that differ per query still occupy their own KV space.

## Concurrency: workspaces and agents vs. continuous batching

A single AnythingLLM user chatting in one workspace usually keeps one request in flight, but a shared instance multiplies that: several users or workspaces chatting at once, and agent sessions that make repeated model calls within one task, all arrive at vLLM as concurrent sequences. vLLM's continuous batching runs up to `--max-num-seqs` sequences at once and queues the rest, so size for concurrent sequences — not registered users — against KV-cache capacity, remembering that document-chat sequences carry the retrieved-context cost described above.

- **Cap deliberately.** If interactive latency matters more than total throughput, a lower `--max-num-seqs` keeps each running sequence fast and makes excess demand queue visibly instead of slowing everyone down.
- **Watch queueing, not just throughput.** Rising waiting requests or time-to-first-token under load usually means AnythingLLM is offering more concurrency than the server's KV cache supports, even if token throughput looks healthy. The [production metrics](../../usage/metrics.md) expose running and waiting request counts to check this.
- **Embedding load is separate.** Bulk document ingestion hammers the embedder, not the chat model; if both share a GPU, ingestion bursts can starve chat latency unless memory (and, where possible, the GPU itself) is budgeted for both.

## Troubleshooting

| Symptom | Likely cause |
| --- | --- |
| Provider error on first chat, but `curl /v1/models` works | Model name in AnythingLLM does not exactly match the `id` from `/v1/models` (check `--served-model-name`), or the API key does not match `--api-key`. |
| `curl /v1/models` fails from the AnythingLLM host | Wrong host/port in the Base URL, vLLM bound to an unreachable interface, or `localhost` used from inside a container or another machine. |
| Chat works, but document upload/embedding fails | The embedder is misconfigured: it is a separate setting from the chat LLM, and a vLLM-served embedder needs its own instance and port. |
| Answers ignore uploaded documents | **Model context window** left at a small value so retrieved context is trimmed, Max Context Snippets too low, or a similarity threshold filtering out the relevant chunks. |
| Context-length errors on long documents | System prompt + history + retrieved or pinned text + output reserve exceeds `--max-model-len`; reduce snippets/chunk size or raise the cap. |
| Everything slows down when several people chat | Concurrent sequences exceed what the KV cache supports at your retrieved-context size; check waiting requests in the metrics and consider capping `--max-num-seqs`. |
