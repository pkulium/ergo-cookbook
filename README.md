# Ergo Cookbook

Recipes for running and fine-tuning [Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo) on your own hardware.

Ergo is an open-weights mixture-of-experts model for coding and agentic work: 1.1T parameters with 55B active per token, a 1M-token context window and up to 128K output tokens. The recipes run on **one node with 8x NVIDIA H200**. They serve the 4-bit (MXFP4) checkpoint with [vLLM](https://recipes.vllm.ai/Amazon-FMR/Ergo) and fine-tune it with LoRA on the same node.

## Recipes

| Notebook | What it covers |
|---|---|
| [01 Serve and chat](01_serve_and_chat.ipynb) | Download the weights, start the server, send a request, read the reasoning, stream, hold a conversation, send requests in parallel |
| [02 Tool calling](02_tool_calling.ipynb) | A tool call from start to finish, a small agent loop, settings for long agent runs |
| [03 Long context](03_long_context.ipynb) | Count tokens, find a detail in a 107K-token document, reuse the prefix cache, stay within the limits |
| [04 Chat format and log-probabilities](04_chat_format_and_logprobs.ipynb) | Ergo's prompt format token by token, rendering it offline, scoring a given conversation with the served model |
| [05 LoRA fine-tuning](05_lora_finetuning.ipynb) | Train an adapter on the MXFP4 checkpoint, serve it, measure what it changed |

Start with notebook 01. Notebooks 02 to 04 each set up their own client and only need the running server. Notebook 05 takes the GPUs for training, so it stops the server and starts it again.

## Requirements

| | |
|---|---|
| GPUs | 8x NVIDIA H200 (141 GB each). For B300, GB200 or GB300 systems, take the `vllm serve` options of your preset from the [vLLM recipe](https://recipes.vllm.ai/Amazon-FMR/Ergo) and put them into `serve.sh`. |
| Disk | About 633 GB for `Amazon-FMR/Ergo` (626 GB) and the draft model `Amazon-FMR/Ergo-dspark` (6.5 GB) |
| Server | Docker with the NVIDIA Container Toolkit, or Apptainer. Ergo support ships in the image `vllm/vllm-openai:amazon-fmr-ergo`. |
| Client | [uv](https://docs.astral.sh/uv/), which creates the Python environment for the notebooks, the router and the client scripts |

No GPUs? Notebook 01 shows how to point the client at Amazon Bedrock instead. We have not run the recipes against Bedrock.

## Quickstart

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
./download.sh        # 633 GB into the Hugging Face cache ($HF_HOME)
./serve.sh           # terminal 1: vLLM in Docker, one API server each on :8100 and :8101
./router.sh          # terminal 2: one endpoint on :8000
jupyter lab          # terminal 3: open 01_serve_and_chat.ipynb
```

Run `source .venv/bin/activate` in every new terminal: `download.sh`, `router.sh`, Jupyter and the client scripts in `lora/` use this environment. The server and the training code run inside the vLLM image instead.

With Apptainer instead of Docker:

```bash
apptainer pull vllm-ergo.sif docker://vllm/vllm-openai:amazon-fmr-ergo
export ERGO_SIF=$PWD/vllm-ergo.sif
./serve.sh
```

Then ask something:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' -H 'X-Session-ID: my-first-chat' \
  -d '{"model": "Amazon-FMR/Ergo", "max_tokens": 4096, "temperature": 1.0, "top_p": 0.99,
       "messages": [{"role": "user", "content": "Write a haiku about routing tokens to experts."}]}'
```

Four things to get right from the first request on:

- **Sampling.** The model card recommends `temperature=1.0` and `top_p=0.99`.
- **Room to think.** Ergo always reasons, and `max_tokens` covers the reasoning and the answer together. With a small budget the reply can end before the answer starts (`finish_reason: length`, empty `content`). We give short tasks 4,096 tokens.
- **Reasoning.** vLLM returns the answer in `message.content` and the reasoning in `message.reasoning`. Send earlier assistant turns back with their reasoning in `reasoning_content`.
- **Sessions.** Send one `X-Session-ID` header per conversation. The router keeps a session on one of the two data-parallel ranks, where its prefix is cached, and it sends every request without the header to the same rank.

## LoRA fine-tuning

The BF16 checkpoint is 2.2 TB, about twice the GPU memory of the node. `lora/` trains adapters on the MXFP4 checkpoint instead:

- the frozen experts stay packed on the GPUs (about 75 GB per GPU) and are unpacked 16 at a time, in the forward pass and again in the backward pass;
- LoRA sits on the attention projections `wqkv` and `wo` of all 64 layers (35.7M parameters at rank 16), which are BF16 in the checkpoint;
- to serve the result, a vLLM plugin adds the adapter to those weights while the checkpoint loads.

```bash
cd lora
python make_demo_data.py     # server up: demo dataset and reference log-probabilities
                             # now stop serve.sh and router.sh: training needs all eight GPUs
./run.sh check_parity.py     # the training code reproduces the server's log-probabilities
./run.sh train.py --data demo_train.jsonl --eval demo_eval.jsonl --out adapter
./serve_lora.sh adapter      # the server again, with the adapter merged in (then ../router.sh)
python eval_style.py
```

The demo moves a system prompt into the weights: a house style that opens every reply with a `TL;DR:` line and keeps the answer under 120 words. Our result on 40 held-out questions asked without any style prompt, after 23 minutes of training on 210 conversations:

| | Base model | With the adapter |
|---|---|---|
| Replies that start with `TL;DR:` | 0 of 40 | 38 of 40 |
| Median length of the answer | 248 words | 98 words |
| Loss on the held-out conversations | 0.505 | 0.326 |

This is our own method, not an official training path. [Notebook 05](05_lora_finetuning.ipynb) walks through it, shows how we checked the training code against the served model, and lists the side effects and limits we found.

## Files

| File | Purpose |
|---|---|
| `serve.sh` | `vllm serve` with the `h200_dep2_tp4` preset of the vLLM recipe |
| `router.sh` | `vllm-router` on :8000 in front of the two API servers |
| `download.sh` | Downloads the checkpoint and the draft model |
| `container.sh` | Runs a command in the vLLM image, with Docker or Apptainer |
| `lora/chat_format.py` | Conversations to token ids and a loss mask; also a command-line tool for your own data |
| `lora/make_demo_data.py` | Builds the demo dataset and the reference log-probabilities with the served model |
| `lora/ergo_lora.py` | Trainable forward pass of the MXFP4 checkpoint, with LoRA |
| `lora/check_parity.py` | Compares `ergo_lora.py` with the server's log-probabilities |
| `lora/train.py` | The training loop |
| `lora/run.sh` | Runs one of these scripts in the vLLM image, with the GPUs |
| `lora/ergo_lora_plugin.py`, `lora/ergo_lora_plugin-0.1.dist-info/` | vLLM plugin that merges an adapter at load time, and the entry point through which vLLM finds it |
| `lora/serve_lora.sh` | `serve.sh` with an adapter |
| `lora/eval_style.py` | Evaluates the demo adapter |

## Settings

All settings are environment variables.

| Variable | Default | Meaning |
|---|---|---|
| `HF_HOME` | `~/.cache/huggingface` | Hugging Face cache that holds the weights |
| `ERGO_SIF` | | Apptainer image file; switches `container.sh` from Docker to Apptainer |
| `ERGO_IMAGE` | `vllm/vllm-openai:amazon-fmr-ergo` | Docker image |
| `ERGO_MOUNTS` | | More host folders to mount into the container, separated by spaces (data or adapters outside this folder) |
| `ERGO_PASS_ENV` | | Names of more variables to pass into the container |
| `ERGO_APPTAINER_ARGS` | | Extra options for `apptainer exec` |
| `ERGO_CUDA_COMPAT` | | Set to `1` for Apptainer on a host whose NVIDIA driver is older than the image's CUDA (PyTorch then reports that the driver is too old): loads the image's compat `libcuda` first |
| `ERGO_URL` | `http://localhost:8000` | The router: the endpoint for chat requests |
| `ERGO_SERVER_URL` | `http://localhost:8100` | One API server, for `/tokenize` and prompt log-probabilities |
| `ERGO_MODEL` | `Amazon-FMR/Ergo` | Model name in requests |
| `ERGO_API_KEY` | | API key, if your endpoint asks for one (notebooks) |
| `ERGO_MODEL_DIR` | | Folder of the checkpoint, if it is not in the Hugging Face cache (`lora/`) |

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

- The servers have no authentication, and `serve.sh` and `router.sh` listen on all network interfaces. Keep the ports on a private network or put your own gateway in front.
- `container.sh` starts Docker with `--privileged`, as the vLLM recipe's command does, and with host networking, because the server listens on several ports.
- An agent that runs commands needs a sandbox (see notebook 02).

## Status

The commands, the code and every number quoted here come from our runs in December 2026: 8x H200, NVIDIA driver 570, Apptainer, the image `vllm/vllm-openai:amazon-fmr-ergo` as of 2026-12-02 (vLLM `0.1.dev26190+g7fd7b0f93`), checkpoint revision `368c866`, `vllm-router` 0.1.17.

Scripts and notebooks were then reorganized for this repository. Not run by us: the Docker path of `container.sh`, Amazon Bedrock, tools declared with `strict: true`, and `/tokenize` with `tools`. The notebooks are stored without outputs.

## License and credits

- **Cookbook.** The code and notebooks in this repository are licensed under [Apache-2.0](LICENSE).
- **Model.** Ergo's weights are released under the [Amazon Ergo Open-Weights License](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md). It permits fine-tuning; its acceptable use policy also applies to customized versions of the model. The model card makes whoever fine-tunes or self-hosts Ergo responsible for evaluating and safeguarding the deployment.
- **vLLM.** `serve.sh` and `router.sh` follow the [vLLM recipe for Ergo](https://recipes.vllm.ai/Amazon-FMR/Ergo). `lora/ergo_lora.py` and `lora/chat_format.py` are ports of vLLM's Ergo model and renderer; vLLM is licensed under Apache-2.0.
- **Format.** The layout follows the [OpenAI Cookbook](https://github.com/openai/openai-cookbook) and the [Qwen3-VL cookbooks](https://github.com/QwenLM/Qwen3-VL/tree/main/cookbooks).
