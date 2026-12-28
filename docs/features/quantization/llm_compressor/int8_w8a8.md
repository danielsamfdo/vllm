# INT8 W8A8

vLLM supports quantizing weights and activations to INT8 for memory savings and inference acceleration.
This quantization method is particularly useful for reducing model size while maintaining good performance.

Please visit the HF collection of [quantized INT8 checkpoints of popular LLMs ready to use with vLLM](https://huggingface.co/collections/neuralmagic/int8-llms-for-vllm-668ec32c049dca0369816415).

!!! note
    INT8 computation is supported on NVIDIA GPUs with compute capability > 7.5 (Turing, Ampere, Ada Lovelace, Hopper).

!!! warning
    **Blackwell GPU Limitation**: INT8 is not supported on compute capability >= 10.0 (e.g., RTX 6000 Blackwell).
    Use [FP8 quantization](fp8.md) instead, or run on Hopper/Ada/Ampere architectures.

## Prerequisites

To use INT8 quantization with vLLM, you'll need to install the [llm-compressor](https://github.com/vllm-project/llm-compressor/) library:

```bash
(venv-llm-compressor) pip install llmcompressor
```

Additionally, install `vllm` and `lm-evaluation-harness` for evaluation:

```bash
(venv-vllm) pip install vllm "lm-eval[api]>=0.4.12"
```

Please use separate environments for vLLM and llm-compressor as they might not work together.

## Quantization Process

The quantization process involves four main steps:

1. Loading the model
2. Preparing calibration data
3. Applying quantization
4. Evaluating accuracy in vLLM

### 1. Loading the Model

Load your model and tokenizer using the standard `transformers` AutoModel classes:

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    device_map="auto",
    dtype="auto",
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
```

### 2. Preparing Calibration Data

When quantizing activations to INT8, you need sample data to estimate the activation scales.
It's best to use calibration data that closely matches your deployment data.
For a general-purpose instruction-tuned model, you can use a dataset like `ultrachat`:

```python
from datasets import load_dataset

NUM_CALIBRATION_SAMPLES = 512
MAX_SEQUENCE_LENGTH = 2048

# Load and preprocess the dataset
ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
ds = ds.shuffle(seed=42).select(range(NUM_CALIBRATION_SAMPLES))

def preprocess(example):
    return {"text": tokenizer.apply_chat_template(example["messages"], tokenize=False)}
ds = ds.map(preprocess)

def tokenize(sample):
    return tokenizer(sample["text"], padding=False, max_length=MAX_SEQUENCE_LENGTH, truncation=True, add_special_tokens=False)
ds = ds.map(tokenize, remove_columns=ds.column_names)
```

### 3. Applying Quantization

Now, apply the quantization algorithms:

```python
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier
from llmcompressor.modifiers.smoothquant import SmoothQuantModifier

# Configure the quantization algorithms
recipe = [
    SmoothQuantModifier(smoothing_strength=0.8),
    GPTQModifier(targets="Linear", scheme="W8A8", ignore=["lm_head"]),
]

# Apply quantization
oneshot(
    model=model,
    dataset=ds,
    recipe=recipe,
    max_seq_length=MAX_SEQUENCE_LENGTH,
    num_calibration_samples=NUM_CALIBRATION_SAMPLES,
)

# Save the compressed model: Meta-Llama-3-8B-Instruct-W8A8-Dynamic-Per-Token
SAVE_DIR = MODEL_ID.split("/")[1] + "-W8A8-Dynamic-Per-Token"
model.save_pretrained(SAVE_DIR, save_compressed=True)
tokenizer.save_pretrained(SAVE_DIR)
```

This process creates a W8A8 model with weights and activations quantized to 8-bit integers.

### 4. Evaluating Accuracy

After quantization, you can load and run the model in vLLM:

```python
from vllm import LLM

llm = LLM("./Meta-Llama-3-8B-Instruct-W8A8-Dynamic-Per-Token")
```

To evaluate accuracy, you can use `lm_eval`:

```bash
lm_eval --model vllm \
  --model_args pretrained="./Meta-Llama-3-8B-Instruct-W8A8-Dynamic-Per-Token",add_bos_token=true \
  --tasks gsm8k \
  --num_fewshot 5 \
  --limit 250 \
  --batch_size 'auto'
```

!!! note
    Quantized models can be sensitive to the presence of the `bos` token. Make sure to include the `add_bos_token=True` argument when running evaluations.

## Serving a Pre-Quantized INT8 Checkpoint

You do not need to run calibration yourself to deploy INT8 W8A8.
Checkpoints in the collection linked above (for example
`RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w8a8`) already carry a
`quantization_config` in `config.json` with
`"quant_method": "compressed-tensors"` and `"format": "int-quantized"`,
so vLLM detects the scheme from the checkpoint and no `--quantization`
flag is needed:

```bash
vllm serve RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w8a8
```

The same applies to a local directory produced by the quantization
walkthrough above:

```bash
vllm serve ./Meta-Llama-3-8B-Instruct-W8A8-Dynamic-Per-Token
```

Verify the server registered the model, then run a smoke request.
Listing confirms registration, not that INT8 kernels are executing, so
also check the startup log for the selected backends and for any
activation-quantization fallback warning (see Troubleshooting):

```bash
curl http://localhost:8000/v1/models

curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w8a8",
    "messages": [{"role": "user", "content": "Say hello in one sentence."}],
    "max_tokens": 32
  }'
```

## Choosing INT8 W8A8 vs FP8 W8A8 vs INT4 (AWQ/GPTQ)

| | INT8 W8A8 (this page) | FP8 W8A8 | INT4 W4A16 (AWQ/GPTQ) |
| --- | --- | --- | --- |
| Weights / activations | 8-bit int / 8-bit int | 8-bit float / 8-bit float | 4-bit int / 16-bit |
| Weight memory vs BF16 | ~1/2 | ~1/2 | ~1/4 |
| Hardware for 8-bit compute | NVIDIA Turing/Ampere/Ada/Hopper; **not** Blackwell (cc >= 10.0) | NVIDIA Ada/Hopper/Blackwell (cc >= 8.9); Turing/Ampere run weight-only W8A16 | Ampere and newer |
| Calibration | Yes: SmoothQuant + GPTQ recipe above | Dynamic scheme needs no calibration data | Yes |
| Typical reason to pick it | Ampere/Turing fleets (e.g. A100, A10, T4-class) with no FP8 tensor cores, where 8-bit activation compute still accelerates prefill and large-batch decode | H100/H200/B200 or L40S fleets: same memory saving, native FP8 tensor cores, simpler calibration | Memory or single-stream latency is the binding constraint and the larger accuracy risk of 4-bit weights is acceptable |

Rules of thumb:

- On Hopper/Blackwell, prefer [FP8](fp8.md): INT8 offers no memory
  advantage there and is unsupported on Blackwell.
- On Ampere, INT8 W8A8 is the option that keeps 8-bit *activation*
  compute; FP8 checkpoints fall back to weight-only W8A16 on those GPUs.
- Pick INT4 only when halving weight memory again matters more than
  activation compute, e.g. fitting a model on one smaller GPU at low QPS.
- Whichever scheme you pick, validate accuracy on your own tasks
  (below) rather than assuming one scheme is universally closer to BF16.

## Memory Sizing

Budget weights, KV cache, and runtime overhead separately; W8A8 only
shrinks the first term:

- **Weights:** roughly 1 byte per quantized parameter, vs 2 bytes in
  BF16. An 8B model therefore drops from ~16 GB to ~8 GB of quantized
  weights, *plus* whatever stays unquantized: embeddings and the
  `lm_head` ignored by the recipe above remain in BF16 (for a
  128k-vocabulary 8B model each is roughly 0.5B parameters, ~1 GB), and
  per-channel scales add a small overhead. Expect the checkpoint on
  disk and in GPU memory to be noticeably more than exactly half the
  BF16 size.
- **KV cache:** unchanged by W8A8 weight/activation quantization. It
  still scales with `--max-model-len`, batch size, layers, and KV heads,
  and is usually what remains after weights shrink. If you need that
  term smaller too, see [quantized KV cache](../quantized_kvcache.md).
- **Headroom:** `--gpu-memory-utilization` (default 0.9) caps the
  fraction of GPU memory vLLM uses for weights plus KV cache. If a
  BF16 model OOMs at load, INT8 typically frees enough for a useful KV
  cache on the same card; if it OOMs only at long context or high
  concurrency, the KV cache is the problem, not the weights.

## Accuracy Acceptance Criteria

Treat the GSM8K snippet above as a smoke test, not an acceptance gate:
at `--limit 250`, sampling noise alone is on the order of a few
percentage points, so small deltas are not measurable at that size.
Before deploying a checkpoint you quantized (or one you downloaded):

1. Run the *same* evaluation on the BF16 base model and the INT8
   checkpoint: identical tasks, few-shot count, prompts, and
   `add_bos_token` setting. Report the delta, not just the INT8 score.
2. Use at least one task resembling your workload in addition to a
   general benchmark; calibration mismatch shows up first on
   out-of-distribution inputs.
3. Set the gate in advance. As an illustrative starting point, many
   teams accept a checkpoint that stays within ~1 percentage point of
   BF16 on their primary task at full (or large-sample) evaluation and
   shows no qualitative regressions on spot-checked generations;
   tighten it for high-stakes use. This is a starting point, not a
   guarantee for any given model.
4. If the gate fails, first re-check calibration: more samples, data
   closer to deployment traffic, and the correct chat template usually
   matter more than switching schemes. Then re-evaluate; do not ship
   on the strength of the 250-sample run.


## Best Practices

- Start with 512 samples for calibration data (increase if accuracy drops)
- Use a sequence length of 2048 as a starting point
- Employ the chat template or instruction template that the model was trained with
- If you've fine-tuned a model, consider using a sample of your training data for calibration

## Troubleshooting and Support

If you encounter any issues or have feature requests, please open an issue on the [vllm-project/llm-compressor](https://github.com/vllm-project/llm-compressor/issues) GitHub repository.

Common deployment issues:

- **Unsupported GPU / kernel errors at startup:** INT8 W8A8 is not
  supported on Blackwell (compute capability >= 10.0); use FP8 there.
  Confirm the GPU architecture before debugging the checkpoint.
- **Model loads but runs at BF16-like speed:** check the startup log
  for an activation-quantization fallback warning. vLLM can fall back
  to a weight-only kernel that keeps INT8 weights but runs activations
  in 16-bit; set `VLLM_STRICT_QUANT_SCHEME=1` to forbid that fallback
  and fail startup instead. Also confirm you served a `w8a8`
  checkpoint, not a `w8a16` (weight-only) one, and that its
  `config.json` contains the `quantization_config` shown above.
- **OOM despite the smaller checkpoint:** weights halved, KV cache did
  not. Reduce `--max-model-len` or concurrency, or lower
  `--gpu-memory-utilization` if other processes share the GPU.
- **Accuracy well below the BF16 baseline:** verify the `bos` token
  handling noted above, then revisit calibration data and sample count
  before changing the recipe. Compare against BF16 with identical
  evaluation settings so the delta is attributable to quantization.
- **No speedup at low concurrency:** single-stream decode is often
  memory-bandwidth bound, so gains are typically larger in prefill and
  batched serving. Benchmark at your production batch sizes before
  concluding INT8 does not help.
