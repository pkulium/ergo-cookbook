"""Does the served model follow the house style the demo adapter was trained on?

Asks the held-out questions of demo_eval.jsonl with no style prompt and counts
the replies that open with a `TL;DR:` line. Run it against the server started
by serve_lora.sh (plus ../router.sh); the base model's replies to the same
questions are already in demo_eval.jsonl.

    python eval_style.py
Writes eval_style.jsonl with every reply.
"""

import json
import os
import statistics
import urllib.request

import make_demo_data as demo

HERE = os.path.dirname(os.path.abspath(__file__))


def words_after_tldr(text):
    if text.startswith(demo.STYLE_PREFIX):
        text = text.partition("\n")[2]
    return len(text.split())


def main():
    served = json.loads(urllib.request.urlopen(demo.SERVER + "/v1/models", timeout=30).read())
    print("served model names:", [m["id"] for m in served["data"]])
    rows = [json.loads(line) for line in open(os.path.join(HERE, "demo_eval.jsonl"))]
    replies = demo.pmap(lambda row: demo.chat([{"role": "user", "content": row["question"]}], 3000), rows)
    with open(os.path.join(HERE, "eval_style.jsonl"), "w") as f:
        for row, reply in zip(rows, replies):
            f.write(json.dumps({
                "question": row["question"], "reply": reply["content"], "reasoning": reply["reasoning"],
                "finish": reply["finish"], "base_reply": row["baseline_content"],
            }, ensure_ascii=False) + "\n")

    columns = [
        ("served model, no style prompt", [r["content"] for r in replies]),
        ("base model, no style prompt", [row["baseline_content"] for row in rows]),
        # Rows were kept only when the teacher followed the style, so this is n/n.
        ("base model + style prompt", [row["messages"][-1]["content"] for row in rows]),
    ]
    for label, texts in columns:
        hits = sum(text.startswith(demo.STYLE_PREFIX) for text in texts)
        words = statistics.median(words_after_tldr(text) for text in texts)
        print(f"{label:30s} starts with TL;DR: {hits}/{len(texts)}   median words after it: {words:.0f}")
    cut = sum(reply["finish"] != "stop" for reply in replies)
    if cut:
        print(f"{cut} replies hit the token limit")


if __name__ == "__main__":
    main()
