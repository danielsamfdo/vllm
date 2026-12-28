# Hugging Face Inference Endpoints

## Overview

Models compatible with vLLM can be deployed on Hugging Face Inference Endpoints, either starting from the [Hugging Face Hub](https://huggingface.co) or directly from the [Inference Endpoints](https://endpoints.huggingface.co/) interface. This allows you to serve models in a fully managed environment with GPU acceleration, auto-scaling, and monitoring, without managing the infrastructure manually.

For advanced details on vLLM integration and deployment options, see [Advanced Deployment Details](#advanced-deployment-details).

## Deployment Methods

- [**Method 1: Deploy from the Catalog.**](#method-1-deploy-from-the-catalog) One-click deploy models from the Hugging Face Hub with ready-made optimized configurations.
- [**Method 2: Guided Deployment (Transformers Models).**](#method-2-guided-deployment-transformers-models) Instantly deploy models tagged with `transformers` from the Hub UI using the **Deploy** button.
- [**Method 3: Manual Deployment (Advanced Models).**](#method-3-manual-deployment-advanced-models) For models that either use custom code with the `transformers` tag, or don’t run with standard `transformers` but are supported by vLLM. This method requires manual configuration.

### Method 1: Deploy from the Catalog

This is the easiest way to get started with vLLM on Hugging Face Inference Endpoints. You can browse a catalog of models with verified and optimized deployment configuration at [Inference Endpoints](https://endpoints.huggingface.co/catalog) to maximize performance.

1. Go to [Endpoints Catalog](https://endpoints.huggingface.co/catalog) and in the **Inference Server** options, select `vLLM`.This will display the current list of models with optimized preconfigured options.

    ![Endpoints Catalog](../../assets/deployment/hf-inference-endpoints-catalog.png)

1. Select the desired model and click **Create Endpoint**.

    ![Create Endpoint](../../assets/deployment/hf-inference-endpoints-create-endpoint.png)

1. Once the deployment is ready, you can use the endpoint. Update the `DEPLOYMENT_URL` with the URL provided in the console, remembering to append `/v1` as required.

    ```python
    # pip install openai
    from openai import OpenAI
    import os

    client = OpenAI(
        base_url=DEPLOYMENT_URL,
        api_key=os.environ["HF_TOKEN"],  # https://huggingface.co/settings/tokens
    )

    chat_completion = client.chat.completions.create(
        model="HuggingFaceTB/SmolLM3-3B",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Give me a brief explanation of gravity in simple terms.",
                    }
                ],
            }
        ],
        stream=True,
    )

    for message in chat_completion:
        print(message.choices[0].delta.content, end="")
    ```

!!! note
    The catalog provides models optimized for vLLM, including GPU settings and inference engine configurations. You can monitor the endpoint and update the **container or its configuration** from the Inference Endpoints UI.

### Method 2: Guided Deployment (Transformers Models)

This method applies to models with the [`transformers` library tag](https://huggingface.co/models?library=transformers) in their metadata. It allows you to deploy a model directly from the Hub UI without manual configuration.

1. Navigate to a model on [Hugging Face Hub](https://huggingface.co/models).  
   For this example we will use the [`ibm-granite/granite-docling-258M`](https://huggingface.co/ibm-granite/granite-docling-258M) model. You can verify that the model is compatible by checking the front matter in the [README](https://huggingface.co/ibm-granite/granite-docling-258M/blob/main/README.md), where the library is tagged as `library: transformers`.

2. Locate the **Deploy** button. The button appears for models tagged with `transformers` at the top right of the [model card](https://huggingface.co/ibm-granite/granite-docling-258M).

    ![Locate deploy button](../../assets/deployment/hf-inference-endpoints-locate-deploy-button.png)

3. Click the **Deploy** button > **HF Inference Endpoints**. You will be taken to the Inference Endpoints interface to configure the deployment.

    ![Click deploy button](../../assets/deployment/hf-inference-endpoints-click-deploy-button.png)

4. Select the Hardware (we choose AWS>GPU>T4 for the example) and Container Configuration. Choose `vLLM` as the container type and finalize the deployment pressing **Create Endpoint**.

    ![Select Hardware](../../assets/deployment/hf-inference-endpoints-select-hardware.png)

5. Use the deployed endpoint. Update the `DEPLOYMENT_URL` with the URL provided in the console (remember to add `/v1` needed). You can then use your endpoint programmatically or via the SDK.

    ```python
    # pip install openai
    from openai import OpenAI
    import os

    client = OpenAI(
        base_url=DEPLOYMENT_URL,
        api_key=os.environ["HF_TOKEN"],  # https://huggingface.co/settings/tokens
    )

    chat_completion = client.chat.completions.create(
        model="ibm-granite/granite-docling-258M",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "https://huggingface.co/ibm-granite/granite-docling-258M/resolve/main/assets/new_arxiv.png",
                        },
                    },
                    {
                        "type": "text",
                        "text": "Convert this page to docling.",
                    },
                ]
            }
        ],
        stream=True,
    )

    for message in chat_completion:
        print(message.choices[0].delta.content, end="")
    ```

!!! note
    This method uses best-guess defaults. You may need to adjust the configuration to fit your specific requirements.

### Method 3: Manual Deployment (Advanced Models)

Some models require manual deployment because they:

- Use custom code with the `transformers` tag
- Don't run with standard `transformers` but are supported by `vLLM`

These models cannot be deployed using the **Deploy** button on the model card.

In this guide, we demonstrate manual deployment using the [`rednote-hilab/dots.ocr`](https://huggingface.co/rednote-hilab/dots.ocr) model, an OCR model integrated with vLLM (see vLLM [PR](https://github.com/vllm-project/vllm/pull/24645)).

1. Start a new deployment. Go to [Inference Endpoints](https://endpoints.huggingface.co/) and click `New`.

    ![New Endpoint](../../assets/deployment/hf-inference-endpoints-new-endpoint.png)

2. Search the model in the Hub. In the dialog, switch to **Hub** and search for the desired model.

    ![Select model](../../assets/deployment/hf-inference-endpoints-select-model.png)

3. Choosing infrastructure. On the configuration page, select the cloud provider and hardware from the available options.  
   For this demo, we choose AWS and L4 GPU. Adjust according to your hardware needs.

    ![Choose Infra](../../assets/deployment/hf-inference-endpoints-choose-infra.png)

4. Configure the container. Scroll to the **Container Configuration** and select `vLLM` as the container type.

    ![Configure Container](../../assets/deployment/hf-inference-endpoints-configure-container.png)

5. Create the endpoint. Click **Create Endpoint** to deploy the model.

    Once the endpoint is ready, you can use it with the OpenAI Completion API, cURL, or other SDKs. Remember to append `/v1` to the deployment URL if needed.

!!! note
    You can adjust the **container settings** (Container URI, Container Arguments) from the Inference Endpoints UI and press **Update Endpoint**. This redeploys the endpoint with the updated container configuration. Changes to the model itself require creating a new endpoint or redeploying with a different model. For example, for this demo, you may need to update the Container URI to the nightly image (`vllm/vllm-openai:nightly`) and add the `--trust-remote-code` flag in the container arguments.

## Sizing the Endpoint: GPU Choice and Container Arguments

The three methods above pick a GPU and a container, but they do not say how those two choices interact. On Inference Endpoints you can pass any vLLM engine argument as a container argument (see the [Inference Endpoints vLLM engine docs](https://huggingface.co/docs/inference-endpoints/en/engines/vllm)), and updating the container arguments redeploys the endpoint. Treat GPU choice and container arguments as one sizing decision, in this order:

1. **Fit the weights first.** The GPU(s) must hold the model weights plus room for the KV cache. If the model does not fit on one GPU, pick a multi-GPU instance: by default Inference Endpoints sets `tensor_parallel_size` to the number of GPUs on the instance and `data_parallel_size` to 1, sharding one copy of the model across all GPUs. If the model fits on fewer GPUs than the instance provides, lowering tensor parallelism and raising data parallelism (`tensor_parallel_size` x `data_parallel_size` = total GPUs) runs independent copies for throughput, at the cost of less KV-cache memory per copy.
2. **Cap `--max-model-len` to what you actually serve.** This is the maximum prompt-plus-output length for a single request, and it defaults to the model's configured context length. A long default context reserves KV-cache capacity that could otherwise serve concurrent requests, and startup can fail if the KV cache cannot fit even one sequence of that length. Setting it to your real workload maximum (for example `--max-model-len 16384`) is usually the single most effective change on a smaller GPU; raise it only when requests genuinely need the context and the GPU has memory to spare.
3. **Tune `--gpu-memory-utilization` last, and cautiously.** This fraction of GPU memory is what vLLM budgets for weights, activations, and KV cache; raising it grows the KV cache but leaves less headroom and can OOM if runtime memory exceeds the profiled peak. Lower it if startup OOMs or the endpoint restarts under load; do not raise it to compensate for a GPU that is simply too small for the weights plus your `--max-model-len` — that is a GPU-choice problem, not a utilization problem.

For example, container arguments for a model that fits on one GPU but ships a very long default context might look like (illustrative values, not a recommendation for any specific model/GPU):

```text
--max-model-len 16384 --gpu-memory-utilization 0.90 --enable-prefix-caching
```

### Prefix caching and cold starts

Prefix caching reuses KV-cache blocks for requests that share a prompt prefix (a fixed system prompt, tool definitions, or a repeated document template), which is common in chat and RAG workloads. Whether it is already on depends on the vLLM version in the container image, so passing `--enable-prefix-caching` explicitly makes the intent clear; check the endpoint logs after redeploying to confirm the setting took effect. Cached prefixes live in the replica's GPU memory: they are not shared across replicas and do not survive a restart.

That interacts directly with scale-to-zero. With scale-to-zero enabled (minimum replicas 0; idle timeout 1 hour by default), an idle endpoint scales to zero replicas and is not billed, but the next request pays a cold start — a new replica must start and load the model, which can take a few minutes depending on the model, and the proxy returns `503` while it initializes unless the request carries an `X-Scale-Up-Timeout` header (for example `X-Scale-Up-Timeout: 600`) to hold the request until a replica is ready. A cold replica also starts with an empty prefix cache, so the first requests after a scale-up re-pay the full prefill cost for shared prefixes. If your application cannot tolerate that latency, keep the minimum replica count at 1 or higher instead of scaling to zero. See the [Inference Endpoints autoscaling docs](https://huggingface.co/docs/inference-endpoints/guides/autoscaling) for replica, scale-to-zero, and autoscaling-strategy settings; for vLLM endpoints the inference-load strategy can scale on KV-cache utilization and waiting requests rather than GPU utilization alone.

### Verify the deployment

After creating or updating an endpoint, verify what is actually being served before pointing clients at it. List the served models (append `/v1` to the deployment URL as in the methods above):

```bash
curl "$DEPLOYMENT_URL/v1/models" \
  -H "Authorization: Bearer $HF_TOKEN"
```

Use the `id` returned by `/v1/models` as the `model` value in chat/completion requests. By default this is the Hub model id; if you set `--served-model-name` in the container arguments, the served name replaces it, and requests using the Hub id will fail — `/v1/models` is how you confirm which name is live. Then send one small chat completion with that model name and check for a streamed/non-empty response. Note that a `503` from a scaled-to-zero endpoint during this check usually means a replica is still initializing (see above), not that the deployment is misconfigured; retry, or send the `X-Scale-Up-Timeout` header, before changing container arguments.

| Symptom | Likely lever |
| --- | --- |
| Startup fails / OOM before serving | Larger GPU or multi-GPU instance; lower `--max-model-len`; then lower `--gpu-memory-utilization` |
| Serves, but very few concurrent requests | Lower `--max-model-len` to free KV cache; larger GPU; more replicas |
| First request after idle is slow or `503` | Scale-to-zero cold start: `X-Scale-Up-Timeout` header, or minimum replicas >= 1 |
| Repeated long system prompts are slow | `--enable-prefix-caching`; expect a cold prefix cache after every scale-up/restart |
| `model` not found errors | Check `/v1/models`; align client `model` with `--served-model-name` if set |

## Advanced Deployment Details

With the [Transformers modeling backend integration](https://blog.vllm.ai/2025/04/11/transformers-backend.html), vLLM now offers Day 0 support for any model compatible with `transformers`. This means you can deploy such models immediately, leveraging vLLM’s optimized inference without additional backend modifications.

Hugging Face Inference Endpoints provides a fully managed environment for serving models via vLLM. You can deploy models without configuring servers, installing dependencies, or managing clusters. Endpoints also support deployment across multiple cloud providers (AWS, Azure, GCP) without the need for separate accounts.

The platform integrates seamlessly with the Hugging Face Hub, allowing you to deploy any vLLM- or `transformers`-compatible model, track usage, and update the inference engine directly. The vLLM engine comes preconfigured, enabling optimized inference and easy switching between models or engines without modifying your code. This setup simplifies production deployment: endpoints are ready in minutes, include monitoring and logging, and let you focus on serving models rather than maintaining infrastructure.

## Next Steps

- Explore the [Inference Endpoints](https://endpoints.huggingface.co/catalog) model catalog
- Read the Inference Endpoints [documentation](https://huggingface.co/docs/inference-endpoints/en/index)
- Learn about [Inference Endpoints engines](https://huggingface.co/docs/inference-endpoints/en/engines/vllm)
- Understand the [Transformers modeling backend integration](https://blog.vllm.ai/2025/04/11/transformers-backend.html)
