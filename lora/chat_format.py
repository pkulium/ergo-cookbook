"""Ergo chat format -> token ids, for building LoRA training data.

Mirrors vLLM's `encode_ergo_messages` (vllm/renderers/ergo.py): a turn is
`<Label><ctrl0>body<ctrl100>`, turns are joined by "\n", control tokens are
inserted as ids (text never encodes to them), and there is no BOS.

An assistant turn is `Assistant<ctrl0><ctrl1>reasoning<ctrl2>content<ctrl100>`.
The loss mask marks everything the model has to generate in assistant turns:
reasoning, <ctrl2>, content and <ctrl100>.

Needs only `sentencepiece` and the checkpoint's `tokenizer.model`
(`hf download Amazon-FMR/Ergo tokenizer.model` fetches just that file).

CLI: turn a JSONL of {"messages": [...]} into tokenized training rows
    python chat_format.py in.jsonl out.jsonl
"""

import glob
import json
import os
import sys

import sentencepiece as spm

DEFAULT_SYSTEM_PROMPT = (
    "You are Ergo, a model built by Amazon. You are a helpful agent that is good "
    "at everything. Do not present yourself as a real human being; act as a "
    "helpful assistant."
)
LABELS = {"system": "System", "developer": "System", "user": "User", "assistant": "Assistant"}
CTRL0, CTRL1, CTRL2, CTRL100 = 7, 8, 9, 248  # turn start, reasoning start/end, turn end


def model_dir():
    """Folder of the Amazon-FMR/Ergo snapshot: $ERGO_MODEL_DIR if set, otherwise
    the Hugging Face cache ($HF_HUB_CACHE, $HF_HOME/hub or ~/.cache/huggingface/hub)."""
    path = os.environ.get("ERGO_MODEL_DIR")
    if path:
        return path
    home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    repo = os.path.join(os.environ.get("HF_HUB_CACHE") or os.path.join(home, "hub"), "models--Amazon-FMR--Ergo")
    ref = os.path.join(repo, "refs", "main")
    if os.path.isfile(ref):
        with open(ref) as f:
            snapshot = os.path.join(repo, "snapshots", f.read().strip())
        if os.path.isdir(snapshot):
            return snapshot
    snapshots = sorted(glob.glob(os.path.join(repo, "snapshots", "*")))
    if not snapshots:
        raise FileNotFoundError(f"Amazon-FMR/Ergo is not in {repo}: download it or set ERGO_MODEL_DIR")
    return snapshots[-1]


_sp = None


def tokenizer():
    global _sp
    if _sp is None:
        _sp = spm.SentencePieceProcessor(model_file=os.path.join(model_dir(), "tokenizer.model"))
        for piece, idx in (("<ctrl0>", CTRL0), ("<ctrl1>", CTRL1), ("<ctrl2>", CTRL2), ("<ctrl100>", CTRL100)):
            assert _sp.piece_to_id(piece) == idx
    return _sp


def render(messages, add_generation_prompt=False):
    """Returns (input_ids, loss_mask). Text-only messages; no tool calls."""
    enc = lambda text: tokenizer().encode(text, out_type=int)
    msgs = [dict(m) for m in messages]
    if not any(m["role"] in ("system", "developer") for m in msgs):
        msgs.insert(0, {"role": "system", "content": DEFAULT_SYSTEM_PROMPT})
    ids, mask = [], []

    def add(tokens, supervised):
        ids.extend(tokens)
        mask.extend([int(supervised)] * len(tokens))

    for i, msg in enumerate(msgs):
        role = msg["role"]
        if role not in LABELS:
            raise ValueError(f"unsupported role {role!r}")
        if i > 0:
            add(enc("\n"), False)
        add(enc(LABELS[role]) + [CTRL0], False)
        if role == "assistant":
            add([CTRL1], False)
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            add(enc(reasoning) + [CTRL2] + enc(msg.get("content") or "") + [CTRL100], True)
        else:
            add(enc(msg.get("content") or "") + [CTRL100], False)
    if add_generation_prompt:
        add(enc("\nAssistant") + [CTRL0, CTRL1], False)
    return ids, mask


def loss_mask(ids):
    """The loss mask of an already tokenized conversation, e.g. one rendered
    by the server's /tokenize: everything after <ctrl1> up to and including
    <ctrl100>. Equal to the mask `render` returns."""
    mask, inside = [], False
    for token in ids:
        mask.append(int(inside))
        if token == CTRL1:
            inside = True
        elif token == CTRL100:
            inside = False
    return mask


def decode(ids):
    sp = tokenizer()
    return "".join(sp.id_to_piece(i) if sp.is_control(i) else sp.decode([i]) for i in ids)


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    n = 0
    with open(src) as f, open(dst, "w") as out:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            ids, mask = render(row["messages"])
            out.write(json.dumps({"input_ids": ids, "loss_mask": mask}) + "\n")
            n += 1
    print(f"wrote {n} rows to {dst}")
