"""Trainable forward pass of Amazon-FMR/Ergo (MXFP4 checkpoint) with LoRA.

A PyTorch port of vLLM's Ergo model (vllm/models/ergo/model.py, ops.py) that
keeps autograd, so adapters can be trained against the released 4-bit weights:

  * the 256 routed experts of each MoE layer stay packed (MXFP4) on the GPU and
    are dequantized to BF16 a few experts at a time, in the forward pass and
    again in the backward pass, so they never exist unpacked all at once;
  * everything else (attention, shared expert, norms, router, head) is used as
    stored, and the residual stream is fp32, as in the reference;
  * the experts see MXFP8-rounded activations, as the served model does
    (straight-through gradient);
  * LoRA sits on the attention projections `wqkv` and `wo`, which are BF16 in
    the checkpoint, so a trained adapter can be merged into them.

Layers are spread over the GPUs in order (layer i on GPU i * n_gpus / n_layers).

The model code follows vLLM's Ergo implementation, which is licensed under
Apache-2.0 (Copyright contributors to the vLLM project).
"""

import glob
import json
import math
import os
import struct
import threading
import types

import numpy as np
import torch
import torch.nn.functional as F

BF16 = torch.bfloat16
_DTYPES = {"F32": (np.float32, torch.float32), "BF16": (np.int16, BF16), "U8": (np.uint8, torch.uint8)}
FP4_VALUES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
E4M3_MAX = 448.0
EXPERT_CHUNK = 16  # experts dequantized at once (about 2.2 GB of BF16 weights)


# ----------------------------------------------------------------------------
# Checkpoint
# ----------------------------------------------------------------------------

class Checkpoint:
    """Tensors of a sharded safetensors checkpoint, read through mmap."""

    def __init__(self, model_dir):
        self.dir = model_dir
        with open(os.path.join(model_dir, "config.json")) as f:
            self.cfg = json.load(f)
        self.index = {}
        for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
            with open(path, "rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                header = json.loads(f.read(n))
            for name, meta in header.items():
                if name != "__metadata__":
                    start, end = meta["data_offsets"]
                    self.index[name] = (path, meta["dtype"], tuple(meta["shape"]), 8 + n + start, 8 + n + end)

    def tensor(self, name, device):
        path, dtype, shape, start, _ = self.index[name]
        np_dtype, torch_dtype = _DTYPES[dtype]
        array = np.memmap(path, dtype=np_dtype, mode="c", offset=start, shape=shape)
        tensor = torch.from_numpy(array)
        if torch_dtype is BF16:
            tensor = tensor.view(BF16)
        return tensor.to(device)


def _residual_coefficients(scale):
    """`sigmoid(s) * branch + sqrt(1 - sigmoid(s)^2) * residual`."""
    sig = torch.sigmoid(scale)
    rest = torch.where(
        scale < 1.0,
        torch.sqrt(1.0 - sig * sig),
        sig * torch.sqrt(2.0 * torch.exp(-scale) + torch.exp(-2.0 * scale)),
    )
    return sig, rest


def _load_layer(ck, i, device):
    cfg = ck.cfg
    get = lambda name: ck.tensor(f"layers.{i}.{name}", device)
    lw = types.SimpleNamespace(index=i, dev=torch.device(device))
    lw.is_local = (i + 1) % cfg["global_attention_every_n_layers"] != 0
    lw.is_moe = i >= cfg["num_dense_blocks"]
    lw.wqkv = get("attention.wqkv.weight")
    lw.wo = get("attention.wo.weight")
    lw.q_norm = get("attention.q_norm.weight")
    lw.k_norm = get("attention.k_norm.weight")
    lw.attention_norm = get("attention_norm.weight")
    lw.post_attention_norm = get("post_attention_norm.weight")
    lw.ffn_norm = get("ffn_norm.weight")
    lw.post_ffn_norm = get("post_ffn_norm.weight")
    lw.attn_branch, lw.attn_rest = _residual_coefficients(get("post_attention_residual.scale"))
    lw.ffn_branch, lw.ffn_rest = _residual_coefficients(get("post_ffn_residual.scale"))
    if lw.is_moe:
        # Packed FP4 [E, out, in/2] with UE8M0 scales [E, out, in/32].
        lw.up_proj = get("feed_forward.up_proj")
        lw.up_scale = get("feed_forward.up_proj_scale")
        lw.down_proj = get("feed_forward.down_proj")
        lw.down_scale = get("feed_forward.down_proj_scale")
        lw.expert_scale = get("feed_forward.expert_output_norm.scale")
        lw.gate = get("feed_forward.gate_kernel")  # [hidden, E]
        lw.router_bias = get("feed_forward.router_bias")
        lw.shared_up = get("feed_forward.shared_up_proj")  # [in, out]
        lw.shared_down = get("feed_forward.shared_down_proj")  # [in, out]
        lw.shared_scale = get("feed_forward.shared_expert_output_norm.scale")
    else:
        lw.up = get("feed_forward.up.weight")
        lw.down = get("feed_forward.down.weight")
    return lw


def load_weights(model_dir, devices=None, num_layers=None, log=print):
    """Frozen weights on the GPUs. `num_layers` loads only the first layers
    (for tests); the head is then meaningless."""
    ck = Checkpoint(model_dir)
    cfg = ck.cfg
    n = num_layers or cfg["num_hidden_layers"]
    if devices is None:
        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    layer_dev = [devices[i * len(devices) // n] for i in range(n)]
    layers = [None] * n

    def work(device):
        for i in range(n):
            if layer_dev[i] == device:
                layers[i] = _load_layer(ck, i, device)
                log(f"loaded layer {i} on {device}")

    threads = [threading.Thread(target=work, args=(d,)) for d in sorted(set(layer_dev))]
    for t in threads:
        t.start()
    weights = types.SimpleNamespace(cfg=cfg, layers=layers, model_dir=model_dir)
    weights.embed = ck.tensor("tok_embeddings.weight", layer_dev[0])
    weights.norm = ck.tensor("norm.weight", layer_dev[-1])
    # fp32 copy: logits are a bf16 x bf16 GEMM accumulated in fp32.
    weights.head = ck.tensor("output.weight", layer_dev[-1]).float()
    for t in threads:
        t.join()
    for i, lw in enumerate(layers):
        nxt = layers[i + 1].attention_norm if i + 1 < n else weights.norm
        lw.next_norm = nxt.to(lw.dev)
    return weights


# ----------------------------------------------------------------------------
# Quantization helpers
# ----------------------------------------------------------------------------

_luts = {}


def _fp4_lut(device):
    """[256, 2] BF16: packed byte -> (low nibble value, high nibble value)."""
    if device not in _luts:
        values = torch.tensor(FP4_VALUES)
        byte = torch.arange(256)
        _luts[device] = torch.stack([values[byte & 15], values[byte >> 4]], 1).to(device, BF16)
    return _luts[device]


def dequant_mxfp4_torch(packed, scale):
    """Packed FP4 `[..., out, in/2]` and UE8M0 scales `[..., out, in/32]` to
    BF16 `[..., out, in]`; exact (FP4 values times a power of two)."""
    weight = F.embedding(packed.int(), _fp4_lut(packed.device))
    weight = weight.view(*scale.shape, 32)
    weight.mul_(torch.exp2(scale.float() - 127.0).to(BF16).unsqueeze(-1))
    return weight.view(*packed.shape[:-1], packed.shape[-1] * 2)


def _build_dequant_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def kernel(p_ptr, s_ptr, out_ptr, n_rows, n_bytes, BLOCK_M: tl.constexpr, BLOCK_B: tl.constexpr):
        rows = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)[:, None]
        cols = (tl.program_id(1) * BLOCK_B + tl.arange(0, BLOCK_B))[None, :]
        blocks = (tl.program_id(1) * (BLOCK_B // 16) + tl.arange(0, BLOCK_B // 16))[None, :]
        in_rows = rows < n_rows
        byte = tl.load(p_ptr + rows * n_bytes + cols, mask=in_rows & (cols < n_bytes), other=0).to(tl.int32)
        sb = tl.load(s_ptr + rows * (n_bytes // 16) + blocks, mask=in_rows & (blocks < n_bytes // 16), other=127)
        sb = sb.to(tl.int32)
        # 2**(sb - 127) from its bits, halved: the FP4 magnitudes below are doubled integers.
        scale = tl.where(sb > 0, sb << 23, 1 << 22).to(tl.float32, bitcast=True) * 0.5
        scale = tl.reshape(scale, (BLOCK_M, BLOCK_B // 16, 1))
        byte = tl.reshape(byte, (BLOCK_M, BLOCK_B // 16, 16))
        lo = byte & 15
        exp = (lo >> 1) & 3
        man = lo & 1
        v_lo = tl.where(exp == 0, man, (2 + man) << tl.maximum(exp - 1, 0)).to(tl.float32) * scale
        v_lo = tl.where(lo > 7, -v_lo, v_lo)
        hi = byte >> 4
        exp = (hi >> 1) & 3
        man = hi & 1
        v_hi = tl.where(exp == 0, man, (2 + man) << tl.maximum(exp - 1, 0)).to(tl.float32) * scale
        v_hi = tl.where(hi > 7, -v_hi, v_hi)
        out = tl.reshape(tl.interleave(v_lo, v_hi), (BLOCK_M, BLOCK_B * 2))
        out_cols = (tl.program_id(1) * BLOCK_B * 2 + tl.arange(0, BLOCK_B * 2))[None, :]
        tl.store(out_ptr + rows * (n_bytes * 2) + out_cols, out.to(out_ptr.dtype.element_ty),
                 mask=in_rows & (out_cols < n_bytes * 2))

    return kernel


_dequant_kernel = None
DEQUANT_BLOCKS = (4, 512, 4)  # rows, packed bytes and warps per Triton program


def dequant_mxfp4(packed, scale):
    """`dequant_mxfp4_torch` in one pass over the data (Triton), about 4x
    less memory traffic. Falls back to the torch version off-GPU."""
    global _dequant_kernel
    n_bytes = packed.shape[-1]
    if not packed.is_cuda or n_bytes % DEQUANT_BLOCKS[1]:
        return dequant_mxfp4_torch(packed, scale)
    import triton

    if _dequant_kernel is None:
        _dequant_kernel = _build_dequant_kernel()
    block_m, block_b, warps = DEQUANT_BLOCKS
    packed = packed.reshape(-1, n_bytes)
    rows = packed.shape[0]
    out = torch.empty(rows, n_bytes * 2, dtype=BF16, device=packed.device)
    # Triton launches on the current device, not the tensors' device.
    with torch.cuda.device(packed.device):
        _dequant_kernel[(triton.cdiv(rows, block_m), triton.cdiv(n_bytes, block_b))](
            packed, scale.reshape(rows, n_bytes // 16), out, rows, n_bytes,
            BLOCK_M=block_m, BLOCK_B=block_b, num_warps=warps,
        )
    return out.view(*scale.shape[:-1], n_bytes * 2)


def mxfp8_round(x):
    """Round to MXFP8 values (E4M3 with one power-of-two scale per 32
    elements of the last dim), as vLLM's `mxfp8_e4m3_quant_dequant`."""
    blocks = x.float().view(*x.shape[:-1], -1, 32)
    amax = blocks.abs().amax(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
    exponent = (torch.ceil(torch.log2(amax / E4M3_MAX)) + 127.0).clamp(0.0, 254.0)
    rounded = (blocks * torch.exp2(127.0 - exponent)).to(torch.float8_e4m3fn).float()
    return (rounded * torch.exp2(exponent - 127.0)).view(x.shape).to(x.dtype)


def mxfp8_ste(x):
    """`mxfp8_round` with a straight-through gradient."""
    return x + (mxfp8_round(x.detach()) - x.detach())


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------

def _rms(x, eps):
    return torch.sqrt(x.square().mean(-1, keepdim=True) + eps)


def residual_norm(branch, residual, post_weight, branch_coef, rest_coef, next_weight, eps,
                  shared=None, shared_scale=None):
    """One sublayer boundary (vLLM `residual_norm_native`): returns the new
    fp32 residual and the BF16 input of the next projection."""
    branch = branch.float()
    if shared is not None:
        s = shared.float()
        s = s / _rms(s, eps) * shared_scale
        branch = (branch + s.to(BF16).float()).to(BF16).float()
    branch = F.rms_norm(branch, post_weight.shape, post_weight, eps)
    residual = branch_coef * branch + rest_coef * residual
    return residual, F.rms_norm(residual, next_weight.shape, next_weight, eps).to(BF16)


def _lora_delta(lora, key, x):
    if lora is None or key + ".A" not in lora.params:
        return None
    a, b = lora.params[key + ".A"], lora.params[key + ".B"]
    return (x.float() @ a.t()) @ b.t() * lora.scaling


def _linear(weight, x, lora, key):
    out = F.linear(x, weight)
    delta = _lora_delta(lora, key, x)
    return out if delta is None else (out.float() + delta).to(BF16)


def _norm_heads(x, weight, eps):
    x = x.float()
    return (x / _rms(x, eps) * weight).to(BF16)


def _rope(x, positions, theta):
    """Interleaved-pair RoPE in fp32 on `[T, heads, dim]`, rounded once."""
    dim = x.shape[-1]
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=x.device) / dim))
    freqs = positions.float()[:, None] * inv_freq[None, :]
    cos, sin = freqs.cos()[:, None, :], freqs.sin()[:, None, :]
    x = x.float()
    x0, x1 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x0 * cos - x1 * sin, x1 * cos + x0 * sin], -1).flatten(-2).to(BF16)


def attention(lw, cfg, x, batch, lora):
    heads, kv_heads, dim = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    eps, window = cfg["rms_norm_eps"], cfg["local_attention_window"]
    tokens = x.shape[0]
    qkv = _linear(lw.wqkv, x, lora, f"layers.{lw.index}.attention.wqkv")
    q, k, v = qkv.split([heads * dim, kv_heads * dim, kv_heads * dim], dim=-1)
    q = _norm_heads(q.view(tokens, heads, dim), lw.q_norm, eps)
    k = _norm_heads(k.view(tokens, kv_heads, dim), lw.k_norm, eps)
    v = v.view(tokens, kv_heads, dim)
    idx = batch.on(lw.dev)
    if lw.is_local:
        q = _rope(q, idx.pos, cfg["rope_theta"])
        k = _rope(k, idx.pos, cfg["rope_theta"])

    def padded(t):  # [T, h, d] -> [B, h, L, d] fp32
        out = t.new_zeros((batch.size, batch.length) + t.shape[1:], dtype=torch.float32)
        out[idx.seq, idx.pos] = t.float()
        return out.transpose(1, 2)

    group = heads // kv_heads
    q, k, v = padded(q), padded(k).repeat_interleave(group, 1), padded(v).repeat_interleave(group, 1)
    if lw.is_local and batch.length > window:
        # The window counts the current token. Queries go in blocks, each
        # against only the keys its window can reach.
        blocks = []
        for start in range(0, batch.length, window):
            end = min(start + window, batch.length)
            first = max(0, start - window + 1)
            qi = torch.arange(start, end, device=lw.dev)[:, None]
            ki = torch.arange(first, end, device=lw.dev)[None, :]
            mask = (ki <= qi) & (qi - ki < window)
            blocks.append(F.scaled_dot_product_attention(
                q[:, :, start:end], k[:, :, first:end], v[:, :, first:end], attn_mask=mask))
        out = torch.cat(blocks, 2)
    else:
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    out = out.transpose(1, 2)[idx.seq, idx.pos].reshape(tokens, heads * dim).to(BF16)
    return _linear(lw.wo, out, lora, f"layers.{lw.index}.attention.wo")


def _relu2(x):
    return F.relu(x.float()).square().to(x.dtype)


class _ExpertChunk(torch.autograd.Function):
    """`down(mxfp8(relu(up(x))^2))` for a few frozen experts. The weights are
    dequantized here and again in `backward`, never kept."""

    @staticmethod
    def forward(ctx, x, lw, experts):
        up = dequant_mxfp4(lw.up_proj[experts], lw.up_scale[experts])
        act = F.relu(torch.bmm(x, up.transpose(1, 2)))
        del up
        down = dequant_mxfp4(lw.down_proj[experts], lw.down_scale[experts])
        out = torch.bmm(mxfp8_round(act * act), down.transpose(1, 2))
        ctx.lw, ctx.experts = lw, experts
        ctx.save_for_backward(act)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (act,) = ctx.saved_tensors
        lw, experts = ctx.lw, ctx.experts
        down = dequant_mxfp4(lw.down_proj[experts], lw.down_scale[experts])
        grad_act = torch.bmm(grad_out, down) * (2 * act)
        del down
        up = dequant_mxfp4(lw.up_proj[experts], lw.up_scale[experts])
        return torch.bmm(grad_act, up), None, None


def moe(lw, cfg, x):
    """Routed output (BF16) and the shared expert's output before its norm."""
    eps, top_k = cfg["rms_norm_eps"], cfg["num_experts_per_tok"]
    tokens = x.shape[0]
    shared = _relu2(x @ lw.shared_up) @ lw.shared_down

    scores = torch.sigmoid(x.float() @ lw.gate.float())
    chosen = torch.topk(scores + lw.router_bias, top_k, dim=-1).indices
    weights = scores.gather(1, chosen)
    weights = weights / weights.sum(-1, keepdim=True) * cfg["moe_routed_scaling_factor"]

    # Routes sorted by expert: route r of expert e is `first[e] + r`.
    expert_of_route = chosen.reshape(-1)
    order = torch.argsort(expert_of_route, stable=True)
    token_of_route = order // top_k
    weight_of_route = weights.reshape(-1)[order]
    counts = torch.bincount(expert_of_route, minlength=cfg["num_experts"])
    first = counts.cumsum(0) - counts
    busy = torch.argsort(counts, descending=True)
    busy = busy[: int((counts > 0).sum())]

    x_q = mxfp8_ste(x)
    routed = torch.zeros(tokens, x.shape[1], dtype=torch.float32, device=x.device)
    for experts in busy.split(EXPERT_CHUNK):
        width = int(counts[experts[0]])  # experts are sorted by load
        slot = torch.arange(width, device=x.device)
        valid = slot[None, :] < counts[experts][:, None]
        route = torch.where(valid, first[experts][:, None] + slot[None, :], 0)
        rows = _ExpertChunk.apply(x_q[token_of_route[route]], lw, experts)[valid].float()
        scale = lw.expert_scale[experts[:, None].expand(-1, width)[valid]]
        rows = (rows * torch.rsqrt(rows.square().mean(-1, keepdim=True) + eps) * scale).to(BF16).float()
        routed.index_add_(0, token_of_route[route[valid]], rows * weight_of_route[route[valid]][:, None])
    return routed.to(BF16), shared


def block(lw, cfg, residual, x, batch, lora):
    eps = cfg["rms_norm_eps"]
    residual, x = residual_norm(
        attention(lw, cfg, x, batch, lora), residual,
        lw.post_attention_norm, lw.attn_branch, lw.attn_rest, lw.ffn_norm, eps,
    )
    if lw.is_moe:
        out, shared = moe(lw, cfg, x)
        shared_scale = lw.shared_scale
    else:
        out, shared, shared_scale = F.linear(_relu2(F.linear(x, lw.up)), lw.down), None, None
    return residual_norm(
        out, residual, lw.post_ffn_norm, lw.ffn_branch, lw.ffn_rest, lw.next_norm, eps,
        shared=shared, shared_scale=shared_scale,
    )


class Batch:
    """Padded token ids `[B, L]` with lengths; the model runs on the valid
    tokens only, flattened sequence by sequence."""

    def __init__(self, ids, lengths):
        self.ids, self.lengths = ids, lengths
        self.size, self.length = ids.shape
        valid = torch.arange(self.length)[None, :] < lengths[:, None]
        self.seq, self.pos = valid.nonzero(as_tuple=True)
        self.flat_ids = ids[valid]
        self._on = {}

    @classmethod
    def from_lists(cls, sequences):
        lengths = torch.tensor([len(s) for s in sequences])
        ids = torch.zeros(len(sequences), int(lengths.max()), dtype=torch.long)
        for i, s in enumerate(sequences):
            ids[i, : len(s)] = torch.tensor(s)
        return cls(ids, lengths)

    def on(self, device):
        if device not in self._on:
            self._on[device] = types.SimpleNamespace(seq=self.seq.to(device), pos=self.pos.to(device))
        return self._on[device]


def hidden_states(weights, batch, lora=None):
    """Final normed hidden state `[tokens, hidden]` (BF16) of every valid token."""
    cfg, first = weights.cfg, weights.layers[0]
    residual = weights.embed[batch.flat_ids.to(weights.embed.device)].to(first.dev)
    x = F.rms_norm(residual, first.attention_norm.shape, first.attention_norm, cfg["rms_norm_eps"]).to(BF16)
    for lw in weights.layers:
        residual, x = block(lw, cfg, residual.to(lw.dev), x.to(lw.dev), batch, lora)
    return x


def logits(weights, hidden):
    return hidden.float() @ weights.head.t()


def token_logprobs(weights, batch, lora=None, chunk=1024):
    """Log-probability of each token given its prefix, per sequence (`nan`
    for the first token), plus the argmax prediction at each position."""
    hidden = hidden_states(weights, batch, lora)
    target = torch.full((batch.flat_ids.shape[0],), -1, dtype=torch.long)
    same = batch.seq[1:] == batch.seq[:-1]
    target[:-1][same] = batch.flat_ids[1:][same]
    target = target.to(hidden.device)
    logprob = torch.full(target.shape, float("nan"), device=hidden.device)
    top1 = torch.full_like(target, -1)
    for rows in (target >= 0).nonzero().squeeze(1).split(chunk):
        logp = F.log_softmax(logits(weights, hidden[rows]), -1)
        logprob[rows] = logp.gather(1, target[rows, None]).squeeze(1)
        top1[rows] = logp.argmax(-1)
    return logprob, top1  # entry t scores token t + 1


def lm_loss(weights, batch, loss_mask, lora=None, chunk=512):
    """Mean cross-entropy over the tokens marked in `loss_mask` `[B, L]`."""
    hidden = hidden_states(weights, batch, lora)
    wanted = loss_mask[batch.seq, batch.pos].bool()
    same = batch.seq[1:] == batch.seq[:-1]
    rows = (same & wanted[1:]).nonzero().squeeze(1)  # position t predicts token t + 1
    targets = batch.flat_ids[rows + 1].to(hidden.device)
    rows = rows.to(hidden.device)
    total = hidden.new_zeros((), dtype=torch.float32)
    for r, t in zip(rows.split(chunk), targets.split(chunk)):
        total = total + F.cross_entropy(logits(weights, hidden[r]), t, reduction="sum")
    return total / max(len(rows), 1), len(rows)


# ----------------------------------------------------------------------------
# LoRA
# ----------------------------------------------------------------------------

LORA_TARGETS = {"wqkv": "attention.wqkv", "wo": "attention.wo"}


def init_lora(weights, rank=16, alpha=32, targets=("wqkv", "wo"), seed=0):
    """A ~ U(-1/sqrt(in), 1/sqrt(in)), B = 0, on each layer's own GPU."""
    generator = torch.Generator().manual_seed(seed)
    params = {}
    for lw in weights.layers:
        for target in targets:
            out_dim, in_dim = getattr(lw, target).shape
            key = f"layers.{lw.index}.{LORA_TARGETS[target]}"
            bound = 1.0 / math.sqrt(in_dim)
            a = (torch.rand(rank, in_dim, generator=generator) * 2 - 1) * bound
            params[key + ".A"] = a.to(lw.dev).requires_grad_()
            params[key + ".B"] = torch.zeros(out_dim, rank, device=lw.dev, requires_grad=True)
    return types.SimpleNamespace(params=params, rank=rank, alpha=alpha, scaling=alpha / rank, targets=tuple(targets))


def save_lora(lora, directory, extra=None):
    from safetensors.torch import save_file

    os.makedirs(directory, exist_ok=True)
    save_file({k: v.detach().cpu() for k, v in lora.params.items()}, os.path.join(directory, "adapter.safetensors"))
    config = {"rank": lora.rank, "alpha": lora.alpha, "targets": list(lora.targets), "base_model": "Amazon-FMR/Ergo"}
    config.update(extra or {})
    with open(os.path.join(directory, "adapter_config.json"), "w") as f:
        json.dump(config, f, indent=2)


def load_lora(weights, directory):
    from safetensors.torch import load_file

    with open(os.path.join(directory, "adapter_config.json")) as f:
        config = json.load(f)
    tensors = load_file(os.path.join(directory, "adapter.safetensors"))
    dev = {f"layers.{lw.index}": lw.dev for lw in weights.layers}
    params = {k: v.to(dev[".".join(k.split(".")[:2])]) for k, v in tensors.items()}
    return types.SimpleNamespace(
        params=params, rank=config["rank"], alpha=config["alpha"],
        scaling=config["alpha"] / config["rank"], targets=tuple(config["targets"]),
    )
