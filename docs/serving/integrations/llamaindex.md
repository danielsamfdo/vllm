# LlamaIndex

vLLM is also available via [LlamaIndex](https://github.com/run-llama/llama_index).

There are two ways to connect LlamaIndex to vLLM, and they use different
LlamaIndex packages:

| Mode | LlamaIndex class | Where vLLM runs |
| --- | --- | --- |
| In-process (offline) | `Vllm` from `llama-index-llms-vllm` | Inside your Python process, on local GPUs |
| Remote (online serving) | `OpenAILike` from `llama-index-llms-openai-like` | As a separate `vllm serve` process exposing the [OpenAI-compatible server](../online_serving/README.md) |

## In-process: `Vllm`

To install LlamaIndex, run

```bash
pip install llama-index-llms-vllm -q
```

To run inference on a single or multiple GPUs, use the `Vllm` class from
`llama_index.llms.vllm`. This loads the model in the same process, so the
machine running your LlamaIndex code needs the GPUs (and a working vLLM
installation) itself:

```python
from llama_index.llms.vllm import Vllm

llm = Vllm(
    model="microsoft/Orca-2-7b",
    tensor_parallel_size=4,
    max_new_tokens=100,
    vllm_kwargs={"gpu_memory_utilization": 0.5},
)

response = llm.complete("What is a black hole?")
print(response)
```

`tensor_parallel_size` shards the model across that many GPUs, and
`vllm_kwargs` forwards extra arguments to the vLLM engine (for example
`gpu_memory_utilization` or `max_model_len`).

## Remote: `vllm serve` + `OpenAILike`

If vLLM is already running as a server — or should run on different hardware
from your LlamaIndex application — start the OpenAI-compatible server and
point LlamaIndex's `OpenAILike` class at it. In this mode the LlamaIndex
machine needs neither vLLM nor a GPU:

```bash
vllm serve Qwen/Qwen3-4B --max-model-len 8192
pip install llama-index-llms-openai-like -q
```

```python
from llama_index.llms.openai_like import OpenAILike

llm = OpenAILike(
    model="Qwen/Qwen3-4B",
    api_base="http://localhost:8000/v1",
    api_key="EMPTY",  # match --api-key if you set one on `vllm serve`
    context_window=8192,  # match the context length vLLM is serving
    is_chat_model=True,
    is_function_calling_model=False,
)

response = llm.complete("What is a black hole?")
print(response)
```

Notes on the `OpenAILike` arguments, which LlamaIndex cannot discover from
the server on its own:

- `model` must match a model ID the server reports (see
  [Verify the connection](#verify-the-connection) below).
- `api_base` is the API root, including `/v1` — not the full
  `/v1/chat/completions` path.
- `is_chat_model=True` makes LlamaIndex call the Chat Completions API
  (`/v1/chat/completions`); leave it `False` only for base models served
  through the Completions API (`/v1/completions`).
- `context_window` should reflect the context length vLLM is actually
  serving (for example the `--max-model-len` you launched with), so
  LlamaIndex sizes prompts correctly.
- Set `is_function_calling_model=True` only if the served model and your
  `vllm serve` configuration support tool calling.

!!! warning
    Do not use `VllmServer` (also in `llama-index-llms-vllm`) against
    `vllm serve`. Per the LlamaIndex docs, `VllmServer` is a client for
    vLLM's demo `vllm.entrypoints.api_server` (`/generate` endpoint); a
    server launched as the OpenAI-compatible server needs `OpenAILike`
    instead.

## Which mode should you choose?

- Choose **in-process `Vllm`** for scripts, notebooks, and batch/offline
  jobs where one Python process owns the GPUs and there is no separate
  serving layer to operate. Engine options such as `tensor_parallel_size`
  and `vllm_kwargs` are set directly in code.
- Choose **remote `OpenAILike`** when vLLM is deployed as a shared service:
  multiple applications or users share one server, the LlamaIndex app runs
  on CPU-only infrastructure, or you want to scale, restart, or reconfigure
  vLLM (model, parallelism, `--max-model-len`) without touching application
  code. This is also the mode used by the in-repo
  [RAG with LlamaIndex example](../../../examples/applications/rag/retrieval_augmented_generation_with_llamaindex.py);
  see [Retrieval-Augmented Generation](../../deployment/frameworks/retrieval_augmented_generation.md)
  for the full embedding + chat deployment.

Either way, the resulting `llm` object is a standard LlamaIndex LLM, so the
rest of your LlamaIndex code does not change between modes.

## Use it in a query engine

Assign the LLM to `Settings.llm` to make it the default for indexes and
query engines, or pass it per query engine with `as_query_engine(llm=llm)`:

```python
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex

Settings.llm = llm  # either the Vllm or the OpenAILike instance above
# Settings.embed_model = ...  # configure an embedding model separately

documents = SimpleDirectoryReader("./data").load_data()
index = VectorStoreIndex.from_documents(documents)

query_engine = index.as_query_engine()
response = query_engine.query("What does the document say?")
print(response)
```

Building a `VectorStoreIndex` also needs an embedding model
(`Settings.embed_model`); that is configured separately from the LLM — for
example with `OpenAILikeEmbedding` against a second `vllm serve` process
running an embedding model, as in the RAG example linked above.

## Verify the connection

For the remote mode, check the server before debugging LlamaIndex code:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/v1/models
```

`/health` should return successfully once the server is up, and the `id`
listed by `/v1/models` is the exact value to pass as `model=` to
`OpenAILike`. Then run the smallest possible LlamaIndex call
(`llm.complete("What is a black hole?")` above) before wiring the LLM into
an index or query engine, so connection, model-name, and chat-template
problems surface in isolation. If that call fails, check that `api_base`
ends in `/v1`, that `api_key` matches any `--api-key` given to
`vllm serve`, and that `is_chat_model` matches the API your model supports.

For the in-process mode, the same `llm.complete(...)` call is the smoke
test: it exercises model loading, GPU allocation, and generation in one
step.

Please refer to this [Tutorial](https://docs.llamaindex.ai/en/latest/examples/llm/vllm/) and the
[LlamaIndex vLLM integration docs](https://developers.llamaindex.ai/python/framework/integrations/llm/vllm/)
for more details.
