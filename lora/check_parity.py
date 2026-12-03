"""Check the training forward pass (ergo_lora.py) against the served model.

parity_ref.json holds the vLLM server's log-probabilities for a few token
sequences (see make_demo_data.py), each asked several times because the server
is not deterministic. The port is right when it differs from a server run by
about as much as two server runs differ from each other.

    ./run.sh check_parity.py      (needs the 8 GPUs: stop the server first)
"""

import json

import torch

import chat_format
import ergo_lora as E


def spread(a, b):
    diff = (a - b).abs()
    return f"median {diff.median():.4f} p90 {diff.quantile(0.9):.3f}"


def main():
    weights = E.load_weights(chat_format.model_dir(), log=lambda *a: None)
    for ref in json.load(open("parity_ref.json")):
        runs = torch.tensor(ref["runs"])
        with torch.no_grad():
            logprob, top1 = E.token_logprobs(weights, E.Batch.from_lists([ref["input_ids"]]))
        port = logprob[:-1].float().cpu()  # entry t scores token t + 1
        agree = (top1[:-1].cpu() == torch.tensor(ref["top1"])).float().mean()
        print(f"{len(ref['input_ids']):6d} tokens | NLL port {-port.mean():.4f}, server "
              f"{' '.join(f'{-run.mean():.4f}' for run in runs)} | same top-1 token {agree:.1%} | "
              f"|logprob diff| port-server {spread(port, runs[0])}, server-server {spread(runs[1], runs[0])}")


if __name__ == "__main__":
    main()
