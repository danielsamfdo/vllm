# Haystack

[Haystack](https://github.com/deepset-ai/haystack) is an end-to-end LLM framework that allows you to build applications powered by LLMs, Transformer models, vector search and more. Whether you want to perform retrieval-augmented generation (RAG), document search, question answering or answer generation, Haystack can orchestrate state-of-the-art embedding models and LLMs into pipelines to build end-to-end NLP applications and solve your use case.

It allows you to deploy a large language model (LLM) server with vLLM as the backend, which exposes OpenAI-compatible endpoints.

## Prerequisites

Set up the vLLM and Haystack environment:

```bash
pip install vllm haystack-ai
```

For the retrieval-augmented generation (RAG) example below, also install Haystack's vLLM integration package, which provides the `VLLMChatGenerator`, `VLLMDocumentEmbedder`, and `VLLMTextEmbedder` components:

```bash
pip install vllm-haystack
```

## Deploy

1. Start the vLLM server with the supported chat completion model, e.g.

    ```bash
    vllm serve mistralai/Mistral-7B-Instruct-v0.1
    ```

1. Use the `OpenAIChatGenerator` component in Haystack to query the vLLM server. (The legacy text-only `OpenAIGenerator` was removed in Haystack 3; chat generators also accept a plain string as input.)

??? code

    ```python
    from haystack.components.generators.chat import OpenAIChatGenerator
    from haystack.dataclasses import ChatMessage
    from haystack.utils import Secret

    generator = OpenAIChatGenerator(
        # for compatibility with the OpenAI API, a placeholder api_key is needed
        api_key=Secret.from_token("VLLM-PLACEHOLDER-API-KEY"),
        model="mistralai/Mistral-7B-Instruct-v0.1",
        api_base_url="http://{your-vLLM-host-ip}:{your-vLLM-host-port}/v1",
        generation_kwargs={"max_tokens": 512},
    )

    response = generator.run(
      messages=[ChatMessage.from_user("Hi. Can you help me plan my next trip to Italy?")]
    )

    print("-"*30)
    print(response)
    print("-"*30)
    ```

```console
------------------------------
{'replies': [ChatMessage(_role=<ChatRole.ASSISTANT: 'assistant'>, _content=[TextContent(text=' Of course! Where in Italy would you like to go and what type of trip are you looking to plan?')], _name=None, _meta={'model': 'mistralai/Mistral-7B-Instruct-v0.1', 'index': 0, 'finish_reason': 'stop', 'usage': {'completion_tokens': 23, 'prompt_tokens': 21, 'total_tokens': 44, 'completion_tokens_details': None, 'prompt_tokens_details': None}})]}
------------------------------
```

## Streaming

Pass a `streaming_callback` to receive output as it is generated instead of
waiting for the complete reply. Haystack ships a
`print_streaming_chunk` helper for the common print-as-it-arrives case; a
custom callback receives a `StreamingChunk` if you need to forward tokens to
your own transport (for example, server-sent events or a WebSocket):

```python
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.components.generators.utils import print_streaming_chunk
from haystack.dataclasses import ChatMessage
from haystack.utils import Secret

generator = OpenAIChatGenerator(
    api_key=Secret.from_token("VLLM-PLACEHOLDER-API-KEY"),
    model="mistralai/Mistral-7B-Instruct-v0.1",
    api_base_url="http://localhost:8000/v1",
    streaming_callback=print_streaming_chunk,
)

response = generator.run(
    messages=[ChatMessage.from_user("Hi. Can you help me plan my next trip to Italy?")]
)
```

Streaming works with a single response; if you set `n` in
`generation_kwargs`, keep it at `1`. The final assembled reply is still
returned in `response["replies"]`.

## Matching the served model name

The `model` you pass to a Haystack component must match a name the vLLM
server serves. By default that name is the model argument given to
`vllm serve`; if the server was started with `--served-model-name`, use one
of those names instead:

```bash
vllm serve mistralai/Mistral-7B-Instruct-v0.1 --served-model-name chat
```

With that server, the Haystack component must use `model="chat"`, not the
Hugging Face model ID. When a request fails with a model-not-found error,
list the names the server actually accepts before changing Haystack code:

```bash
curl http://localhost:8000/v1/models
```

The same rule applies to every component below: the chat generator's
`model` must match the chat server, and each embedder's `model` must match
the embedding server. `api_base_url` should end at `/v1`; Haystack appends
the endpoint path (for example, `/chat/completions` or `/embeddings`)
itself, so including the full endpoint in `api_base_url` produces a doubled
path. If a server was started with `--api-key`, pass that key through
Haystack's `Secret` API (or the `VLLM_API_KEY` environment variable for the
`vllm-haystack` components) instead of the placeholder shown above.

## Retrieval-augmented generation (RAG)

A RAG pipeline needs two model roles, so run two vLLM servers: an embedding
model behind the OpenAI-compatible `/v1/embeddings` endpoint for indexing
and query embedding, and a chat model behind `/v1/chat/completions` for
generation. The example below uses the models from Haystack's own vLLM
integration docs; substitute any supported embedding and chat models,
keeping the `model` names in sync with each server as described above.

```bash
# Embedding server (port 8000)
vllm serve google/embeddinggemma-300m

# Chat server (port 8001)
vllm serve Qwen/Qwen3-0.6B --port 8001
```

Indexing embeds each document with `VLLMDocumentEmbedder` and writes it to
a document store. The query pipeline embeds the question with
`VLLMTextEmbedder` — using the **same** embedding model, so document and
query vectors live in the same space — retrieves the most similar documents,
builds a grounded prompt with `ChatPromptBuilder`, and generates the answer
with `VLLMChatGenerator`:

```python
from haystack import Document, Pipeline
from haystack.components.builders import ChatPromptBuilder
from haystack.components.generators.utils import print_streaming_chunk
from haystack.components.retrievers.in_memory import InMemoryEmbeddingRetriever
from haystack.components.writers import DocumentWriter
from haystack.dataclasses import ChatMessage
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.document_stores.types import DuplicatePolicy
from haystack_integrations.components.embedders.vllm import (
    VLLMDocumentEmbedder,
    VLLMTextEmbedder,
)
from haystack_integrations.components.generators.vllm import VLLMChatGenerator

EMBEDDING_MODEL = "google/embeddinggemma-300m"
EMBEDDING_URL = "http://localhost:8000/v1"
CHAT_MODEL = "Qwen/Qwen3-0.6B"
CHAT_URL = "http://localhost:8001/v1"

document_store = InMemoryDocumentStore(embedding_similarity_function="cosine")

documents = [
    Document(content="My name is Wolfgang and I live in Berlin"),
    Document(content="I saw a black horse running"),
    Document(content="Germany has many big cities"),
]

indexing_pipeline = Pipeline()
indexing_pipeline.add_component(
    "document_embedder",
    VLLMDocumentEmbedder(model=EMBEDDING_MODEL, api_base_url=EMBEDDING_URL),
)
indexing_pipeline.add_component(
    "writer",
    DocumentWriter(document_store=document_store, policy=DuplicatePolicy.OVERWRITE),
)
indexing_pipeline.connect("document_embedder", "writer")
indexing_pipeline.run({"document_embedder": {"documents": documents}})

prompt_template = [
    ChatMessage.from_system(
        "Answer the question using only the documents below. "
        "If the documents do not contain the answer, say that you do not know."
    ),
    ChatMessage.from_user(
        "Documents:\n"
        "{% for doc in documents %}{{ doc.content }}\n{% endfor %}\n"
        "Question: {{ question }}"
    ),
]

query_pipeline = Pipeline()
query_pipeline.add_component(
    "text_embedder",
    VLLMTextEmbedder(model=EMBEDDING_MODEL, api_base_url=EMBEDDING_URL),
)
query_pipeline.add_component(
    "retriever",
    InMemoryEmbeddingRetriever(document_store=document_store, top_k=3),
)
query_pipeline.add_component(
    "prompt_builder",
    ChatPromptBuilder(template=prompt_template, required_variables="*"),
)
query_pipeline.add_component(
    "llm",
    VLLMChatGenerator(
        model=CHAT_MODEL,
        api_base_url=CHAT_URL,
        generation_kwargs={"max_tokens": 512},
        streaming_callback=print_streaming_chunk,
    ),
)
query_pipeline.connect("text_embedder.embedding", "retriever.query_embedding")
query_pipeline.connect("retriever.documents", "prompt_builder.documents")
query_pipeline.connect("prompt_builder.prompt", "llm.messages")

question = "Who lives in Berlin?"
result = query_pipeline.run(
    {
        "text_embedder": {"text": question},
        "prompt_builder": {"question": question},
    }
)
print(result["llm"]["replies"][0].text)
```

If you prefer Haystack's core OpenAI components over the `vllm-haystack`
package, `OpenAIDocumentEmbedder` and `OpenAITextEmbedder` (from
`haystack.components.embedders`) and `OpenAIChatGenerator` accept the same
`model` and `api_base_url` parameters and call the same `/v1/embeddings`
and `/v1/chat/completions` endpoints; pass a placeholder `Secret` as
`api_key` when the server has no `--api-key`. The `InMemoryDocumentStore`
above is for prototyping — use a persistent document store integration for
shared or production indexes.

### Budgeting retrieved context

Retrieved documents are prompt tokens, so size them against the chat
model's context window before tuning anything else:

```text
system prompt + question + retrieved documents + max_tokens
    <= chat model context length
```

- **`top_k` multiplies chunk size.** With `top_k=3`, the prompt carries
  three documents (or chunks, if you split documents before indexing) on
  every query. Raising `top_k` or the chunk size improves recall only until
  the extra context crowds out the answer budget (`max_tokens`) or dilutes
  the relevant passage; if the sum above exceeds the context length, the request can
  fail or leave no room for the answer.
- **Reserve the answer first.** Set `max_tokens` to the longest answer you
  actually need, then fit `top_k` and chunk size into what remains. Long
  retrieved context also lengthens time to first token, since the chat
  server must prefill the whole prompt.
- **The embedding model is part of the index.** Documents and queries must
  be embedded by the same model. Changing the embedding model (or its
  `dimensions`, for Matryoshka models) means re-embedding and rebuilding
  the index, not just pointing `VLLMTextEmbedder` at the new server.
- **Grounding comes from the prompt.** Keep an instruction like the one in
  the template above — answer only from the documents, and say so when they
  do not contain the answer. Retrieval alone does not stop a chat model
  from answering from its training data.
- **Verify retrieval before generation.** Print the retriever's documents
  for a few representative questions and check that the document containing
  the answer is actually retrieved. A chat model cannot answer from context
  it never received, and no prompt change fixes a retrieval miss.

You can also test the embedding server on its own before running the full
pipeline:

```bash
curl http://localhost:8000/v1/embeddings \
    -H "Content-Type: application/json" \
    -d '{
        "model": "google/embeddinggemma-300m",
        "input": "Who lives in Berlin?"
    }'
```

For details, see the tutorial [Using vLLM in Haystack](https://github.com/deepset-ai/haystack-integrations/blob/main/integrations/vllm.md).
