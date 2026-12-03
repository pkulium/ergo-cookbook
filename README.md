# Ergo Cookbook

Recipes for running and fine-tuning [Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo) on **one node with 8x NVIDIA H200**: serve the 4-bit (MXFP4) checkpoint with [vLLM](https://recipes.vllm.ai/Amazon-FMR/Ergo), then train LoRA adapters on the same node.

Ergo is an open-weights mixture-of-experts model for coding and agentic work: 1.1T parameters (55B active per token), a 1M-token context window and up to 128K output tokens.

## Recipes

| Notebook | What it covers |
|---|---|
| [01 Serve and chat](01_serve_and_chat.ipynb) | Download, start the server, first request, reasoning, streaming, multi-turn, parallel requests |
| [02 Tool calling](02_tool_calling.ipynb) | A tool call end to end, a small agent loop, settings for long agent runs |
| [03 Long context](03_long_context.ipynb) | Count tokens, find a detail in a 107K-token document, reuse the prefix cache |
| [04 Chat format and log-probabilities](04_chat_format_and_logprobs.ipynb) | The prompt format token by token, offline rendering, scoring a conversation |
| [05 LoRA fine-tuning](05_lora_finetuning.ipynb) | Train an adapter on the MXFP4 checkpoint, serve it, measure what it changed |

Start with 01. Notebooks 02 to 04 only need the running server. Notebook 05 stops it, because training takes all eight GPUs.

## Requirements

- **GPUs:** 8x NVIDIA H200 (141 GB each). For B300, GB200 or GB300, put the `vllm serve` options of your preset from the [vLLM recipe](https://recipes.vllm.ai/Amazon-FMR/Ergo) into `serve.sh`.
- **Disk:** about 633 GB for `Amazon-FMR/Ergo` (626 GB) and the draft model `Amazon-FMR/Ergo-dspark` (6.5 GB).
- **Server:** Docker with the NVIDIA Container Toolkit, or Apptainer. Ergo support ships in the image `vllm/vllm-openai:amazon-fmr-ergo`.
- **Client:** [uv](https://docs.astral.sh/uv/), for the notebooks, the router and the client scripts.

No GPUs? Notebook 01 shows how to point the client at Amazon Bedrock. We have not run the recipes against Bedrock.

## Quickstart

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
./download.sh        # 633 GB into the Hugging Face cache ($HF_HOME)
./serve.sh           # terminal 1: vLLM in Docker, one API server each on :8100 and :8101
./router.sh          # terminal 2: one endpoint on :8000
jupyter lab          # terminal 3: open 01_serve_and_chat.ipynb
```

Activate the environment in every new terminal. With Apptainer instead of Docker:

```bash
apptainer pull vllm-ergo.sif docker://vllm/vllm-openai:amazon-fmr-ergo
export ERGO_SIF=$PWD/vllm-ergo.sif
./serve.sh
```

Four things to get right from the first request on:

- **Sampling.** The model card recommends `temperature=1.0` and `top_p=0.99`.
- **Room to think.** Ergo always reasons, and `max_tokens` covers reasoning and answer together. We give short tasks 4,096 tokens; with less, the reply can end before the answer starts.
- **Reasoning.** The answer is in `message.content`, the reasoning in `message.reasoning`. Send earlier assistant turns back with their reasoning in `reasoning_content`.
- **Sessions.** Send one `X-Session-ID` header per conversation, so the router keeps it on the rank that has its prefix cached.

## LoRA fine-tuning

The BF16 checkpoint is 2.2 TB, about twice the GPU memory of the node, so `lora/` trains on the MXFP4 checkpoint instead. The frozen experts stay packed on the GPUs and are unpacked 16 at a time. LoRA sits on the attention projections of all 64 layers (35.7M parameters at rank 16), and a vLLM plugin merges the adapter into those weights when the server loads.

```bash
cd lora
python make_demo_data.py     # server up: demo dataset and reference log-probabilities
                             # now stop serve.sh and router.sh: training needs all eight GPUs
./run.sh check_parity.py     # the training code reproduces the server's log-probabilities
./run.sh train.py --data demo_train.jsonl --eval demo_eval.jsonl --out adapter
./serve_lora.sh adapter      # the server again, with the adapter merged in (then ../router.sh)
python eval_style.py
```

The demo moves a system prompt into the weights: open every reply with a `TL;DR:` line and keep the answer under 120 words. Our result on 40 held-out questions asked without any style prompt, after 23 minutes of training on 210 conversations:

| | Base model | With the adapter |
|---|---|---|
| Replies that start with `TL;DR:` | 0 of 40 | 38 of 40 |
| Median length of the answer | 248 words | 98 words |
| Loss on the held-out conversations | 0.505 | 0.326 |

This is our own method, not an official training path. [Notebook 05](05_lora_finetuning.ipynb) walks through it and lists the side effects and limits we found.

## Settings

All settings are environment variables.

| Variable | Default | Meaning |
|---|---|---|
| `HF_HOME` | `~/.cache/huggingface` | Hugging Face cache that holds the weights |
| `ERGO_SIF` | | Apptainer image file; switches from Docker to Apptainer |
| `ERGO_URL` | `http://localhost:8000` | The router: the endpoint for chat requests |
| `ERGO_SERVER_URL` | `http://localhost:8100` | One API server, for `/tokenize` and prompt log-probabilities |
| `ERGO_MODEL` | `Amazon-FMR/Ergo` | Model name in requests |
| `ERGO_API_KEY` | | API key, if your endpoint asks for one |
| `ERGO_MODEL_DIR` | | Folder of the checkpoint, if it is not in the Hugging Face cache |

The container options (`ERGO_IMAGE`, `ERGO_MOUNTS`, `ERGO_PASS_ENV`, `ERGO_APPTAINER_ARGS`, `ERGO_CUDA_COMPAT`) are described at the top of `container.sh`.

## Our numbers

One node with 8x H200, MXFP4 checkpoint, preset `h200_dep2_tp4`:

| Measurement | Result |
|---|---|
| Time to first token | 0.08 to 0.09 s |
| Single stream | 125 to 138 tokens/s |
| 16 parallel requests | 1,000 to 1,160 tokens/s in total |
| 107K-token prompt with a short answer | 12.4 s |
| Server start with the checkpoint in the page cache | 3 to 4 minutes |
| LoRA training | about 300 tokens/s: 160 steps over 210 conversations in 23 minutes |
| GPU memory during training | 75 GB of frozen weights per GPU, 110 to 120 GB at the peak |

## Security

- The servers have no authentication and listen on all network interfaces. Keep the ports on a private network or put your own gateway in front.
- `container.sh` starts Docker with `--privileged` and host networking, as the vLLM recipe's command does.
- An agent that runs commands needs a sandbox (see notebook 02).

## Status

Everything here comes from our runs in December 2026: 8x H200, NVIDIA driver 570, Apptainer, the image `vllm/vllm-openai:amazon-fmr-ergo` as of 2026-12-02 (vLLM `0.1.dev26190+g7fd7b0f93`), checkpoint revision `368c866`, `vllm-router` 0.1.17. Scripts and notebooks were then reorganized for this repository.

Not run by us: the Docker path of `container.sh`, Amazon Bedrock, tools declared with `strict: true`, and `/tokenize` with `tools`. The notebooks are stored without outputs.

## License and credits

- **Cookbook.** The code and notebooks in this repository are licensed under [Apache-2.0](LICENSE).
- **Model.** Ergo's weights are released under the [Amazon Ergo Open-Weights License](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md). It permits fine-tuning, and its acceptable use policy also applies to customized versions. Whoever fine-tunes or self-hosts Ergo is responsible for evaluating and safeguarding the deployment.
- **vLLM.** `serve.sh` and `router.sh` follow the [vLLM recipe for Ergo](https://recipes.vllm.ai/Amazon-FMR/Ergo). `lora/ergo_lora.py` and `lora/chat_format.py` are ports of vLLM's Ergo model and renderer (Apache-2.0).
