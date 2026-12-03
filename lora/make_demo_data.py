"""Build the demo LoRA dataset with a running Ergo server (../serve.sh and ../router.sh).

Demo task: bake a system prompt into the weights. The teacher is Ergo itself
with a "TL;DR-first" style system prompt; the training rows drop that system
prompt, so the adapter has to produce the style unprompted.

Writes, next to this file:
  demo_train.jsonl  tokenized training conversations
  demo_eval.jsonl   held-out questions (other domains): teacher reply + the base
                    model's reply without the style prompt
  parity_ref.json   server logprobs on fixed token sequences, to check the
                    training forward pass against the served model

Run: python make_demo_data.py
The server addresses come from ERGO_URL (router, default http://localhost:8000)
and ERGO_SERVER_URL (one API server, default http://localhost:8100).
"""

import concurrent.futures as cf
import json
import os
import random
import re
import urllib.request
import uuid

import chat_format

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get("ERGO_MODEL", "Amazon-FMR/Ergo")
ROUTER = os.environ.get("ERGO_URL", "http://localhost:8000")  # ../router.sh
SERVER = os.environ.get("ERGO_SERVER_URL", "http://localhost:8100")  # one of the API servers
STYLE_PREFIX = "TL;DR:"
STYLE_SYSTEM = (
    chat_format.DEFAULT_SYSTEM_PROMPT
    + "\n\nHouse style: begin every reply with a single line of the form "
    "`TL;DR: <one-sentence summary of your answer>`, then a blank line, then the "
    "full answer. Keep the full answer under 120 words."
)
TRAIN_DOMAINS = [
    "Python and JavaScript programming", "physics and chemistry", "human biology and health",
    "world history", "cooking and baking", "personal finance and investing", "travel planning",
    "mathematics and statistics", "computer hardware and networking", "writing, grammar and style",
]
EVAL_DOMAINS = ["astronomy and space exploration", "home repair and gardening"]
QUESTIONS_PER_DOMAIN = 30


def post(path, body, base=ROUTER, timeout=900):
    req = urllib.request.Request(
        base + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "X-Session-ID": uuid.uuid4().hex},
    )
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def chat(messages, max_tokens):
    out = post("/v1/chat/completions", {
        "model": MODEL, "messages": messages, "max_tokens": max_tokens,
        "temperature": 1.0, "top_p": 0.99,
    })
    choice = out["choices"][0]
    msg = choice["message"]
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
        "finish": choice["finish_reason"],
    }


def questions_for(domain):
    prompt = (
        f"Write {QUESTIONS_PER_DOMAIN} diverse, self-contained questions that different people "
        f"might ask an AI assistant about {domain}. Mix short factual questions, how-to "
        "questions, comparisons and requests for explanations. Return only a JSON array of strings."
    )
    for _ in range(3):
        text = chat([{"role": "user", "content": prompt}], 6000)["content"]
        match = re.search(r"\[.*\]", text, re.S)
        try:
            items = [q.strip() for q in json.loads(match.group(0)) if isinstance(q, str) and q.strip()]
        except (AttributeError, json.JSONDecodeError):
            continue
        if len(items) >= QUESTIONS_PER_DOMAIN // 2:
            return items[:QUESTIONS_PER_DOMAIN]
    raise RuntimeError(f"no question list for {domain}")


def teacher_row(question):
    reply = chat([{"role": "system", "content": STYLE_SYSTEM}, {"role": "user", "content": question}], 1500)
    if reply["finish"] != "stop" or not reply["content"].startswith(STYLE_PREFIX):
        return None
    # Train without the style system prompt: the adapter has to supply it.
    messages = [
        {"role": "user", "content": question},
        {"role": "assistant", "reasoning_content": reply["reasoning"], "content": reply["content"]},
    ]
    ids, mask = chat_format.render(messages)
    return {"messages": messages, "input_ids": ids, "loss_mask": mask}


def pmap(fn, items, workers=24):
    with cf.ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))


def prompt_logprobs(ids):
    """Server logprob of each token given its prefix (teacher forcing): entry t
    scores token t + 1. The server is not deterministic, so it is asked a few
    times; the spread between `runs` is the tolerance of a parity check."""
    runs, top1 = [], []
    for _ in range(4 if len(ids) < 2000 else 2):
        out = post("/v1/completions", {
            "model": MODEL, "prompt": ids, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 5,
        }, base=SERVER)
        rows = out["choices"][0]["prompt_logprobs"]
        assert len(rows) == len(ids) and rows[0] is None
        runs.append([row[str(token)]["logprob"] for token, row in zip(ids[1:], rows[1:])])
        top1 = top1 or [int(next(k for k, v in row.items() if v["rank"] == 1)) for row in rows[1:]]
    return {"input_ids": ids, "runs": runs, "top1": top1}


def main():
    random.seed(0)
    domains = TRAIN_DOMAINS + EVAL_DOMAINS
    by_domain = dict(zip(domains, pmap(questions_for, domains)))
    train_q = [q for d in TRAIN_DOMAINS for q in by_domain[d]]
    eval_q = [q for d in EVAL_DOMAINS for q in by_domain[d]]
    print(f"questions: {len(train_q)} train, {len(eval_q)} eval")

    train = [r for r in pmap(teacher_row, train_q) if r]
    random.shuffle(train)
    with open(os.path.join(HERE, "demo_train.jsonl"), "w") as f:
        for row in train:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    lengths = sorted(len(r["input_ids"]) for r in train)
    print(f"train rows: {len(train)}/{len(train_q)} kept; tokens total {sum(lengths)}, "
          f"median {lengths[len(lengths) // 2]}, max {lengths[-1]}")

    teacher_eval = pmap(teacher_row, eval_q)
    baseline = pmap(lambda q: chat([{"role": "user", "content": q}], 3000), eval_q)
    kept = 0
    with open(os.path.join(HERE, "demo_eval.jsonl"), "w") as f:
        for question, row, base in zip(eval_q, teacher_eval, baseline):
            if row is None:
                continue
            row.update(question=question, baseline_content=base["content"], baseline_finish=base["finish"])
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            kept += 1
    hits = sum(b["content"].startswith(STYLE_PREFIX) for b in baseline)
    print(f"eval rows: {kept}; base model starts with {STYLE_PREFIX!r} on {hits}/{len(baseline)} "
          "held-out questions without the style prompt")

    # Parity sequences: single turns plus two long multi-turn chats (the long
    # ones cross the 512-token local-attention window).
    def multi_turn(rows):
        return chat_format.render([m for r in rows for m in r["messages"]])[0]

    sequences = [r["input_ids"] for r in train[:4]] + [multi_turn(train[4:9]), multi_turn(train[9:21])]
    refs = pmap(prompt_logprobs, sequences, workers=2)
    with open(os.path.join(HERE, "parity_ref.json"), "w") as f:
        json.dump(refs, f)
    print("parity sequences (tokens):", [len(r["input_ids"]) for r in refs])


if __name__ == "__main__":
    main()
