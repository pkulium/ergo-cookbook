"""LoRA fine-tuning of Amazon-FMR/Ergo (MXFP4) on tokenized chat rows.

    ./run.sh train.py --data demo_train.jsonl --eval demo_eval.jsonl --out adapter

Rows are JSON lines with `input_ids` and `loss_mask` (see chat_format.py).
Needs all 8 GPUs to itself: the frozen weights take about 75 GB on each.
"""

import argparse
import json
import math
import random
import time

import torch

import chat_format
import ergo_lora as E


def load_rows(path, max_len):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    kept = [r for r in rows if len(r["input_ids"]) <= max_len]
    if len(kept) < len(rows):
        print(f"{path}: dropped {len(rows) - len(kept)} rows longer than {max_len} tokens")
    return kept


def make_batches(rows, max_tokens):
    """Rows of similar length together; a batch's padded size stays under `max_tokens`."""
    batches, current = [], []
    for row in sorted(rows, key=lambda r: len(r["input_ids"])):
        if current and (len(current) + 1) * len(row["input_ids"]) > max_tokens:
            batches.append(current)
            current = []
        current.append(row)
    if current:
        batches.append(current)
    return batches


def collate(rows):
    batch = E.Batch.from_lists([r["input_ids"] for r in rows])
    mask = torch.zeros(batch.size, batch.length, dtype=torch.long)
    for i, row in enumerate(rows):
        mask[i, : len(row["loss_mask"])] = torch.tensor(row["loss_mask"])
    return batch, mask


@torch.no_grad()
def evaluate(weights, batches, lora):
    total, count = 0.0, 0
    for rows in batches:
        loss, n = E.lm_loss(weights, *collate(rows), lora)
        total += loss.item() * n
        count += n
    return total / max(count, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--eval")
    p.add_argument("--out", default="adapter")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=32)
    p.add_argument("--targets", default="wqkv,wo")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--warmup", type=float, default=0.05, help="fraction of steps")
    p.add_argument("--max-tokens", type=int, default=3000, help="padded tokens per step")
    p.add_argument("--eval-max-tokens", type=int, default=6000)
    p.add_argument("--max-len", type=int, default=2048, help="drop longer rows")
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    train = make_batches(load_rows(args.data, args.max_len), args.max_tokens)
    held_out = make_batches(load_rows(args.eval, args.max_len), args.eval_max_tokens) if args.eval else []
    steps = max(1, round(args.epochs * len(train)))
    print(f"{sum(len(b) for b in train)} rows in {len(train)} batches; {steps} steps")

    t0 = time.time()
    weights = E.load_weights(chat_format.model_dir(), log=lambda *a: None)
    print(f"weights loaded in {time.time() - t0:.0f}s")
    lora = E.init_lora(weights, args.rank, args.alpha, args.targets.split(","), args.seed)
    params = list(lora.params.values())
    print(f"LoRA rank {args.rank} on {args.targets}: {sum(p.numel() for p in params) / 1e6:.1f}M parameters")
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    warmup = max(1, round(args.warmup * steps))

    def lr_at(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        progress = (step - warmup) / max(1, steps - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

    record = {"args": vars(args), "steps": steps}
    if held_out:
        record["eval_loss_before"] = evaluate(weights, held_out, lora)
        print(f"held-out loss before training: {record['eval_loss_before']:.4f}")

    step, started, order = 0, time.time(), []
    while step < steps:
        if not order:
            order = random.sample(train, len(train))
        rows = order.pop()
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step)
        t = time.time()
        loss, n = E.lm_loss(weights, *collate(rows), lora)
        loss.backward()
        # Parameters live on different GPUs: gather the squared norms on one.
        norm = math.sqrt(sum(float(p.grad.float().square().sum()) for p in params))
        if args.clip and norm > args.clip:
            for p in params:
                p.grad.mul_(args.clip / norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        print(f"step {step}/{steps} loss {loss.item():.4f} tokens {n} rows {len(rows)} grad {norm:.2f} "
              f"lr {lr_at(step - 1):.2e} {time.time() - t:.1f}s elapsed {(time.time() - started) / 60:.1f}m")
        if step % len(train) == 0 or step == steps:
            if held_out:
                record["eval_loss"] = evaluate(weights, held_out, lora)
                print(f"held-out loss after step {step}: {record['eval_loss']:.4f}")
            record["train_minutes"] = (time.time() - started) / 60
            E.save_lora(lora, args.out, {"training": record})
            print(f"saved adapter to {args.out}/")


if __name__ == "__main__":
    main()
