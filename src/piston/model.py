"""Hand-written Qwen2 forward pass over the Hugging Face weights (Milestone 6).

Why not call the HF model: its decode step issues about 4,000 operations through Python, and on this machine each
one that reaches the GPU costs the CPU 10 to 15 microseconds, so a step takes 24 ms whatever the batch size while
the GPU idles (M5 finding F). A CUDA graph replays a recorded sequence of kernels from one launch, but only if every tensor
keeps its shape and address between replays. HF's DynamicCache grows by one column per token, so it cannot be
recorded. The forward here is written for fixed shapes instead:

- `decode_step` reads and writes a preallocated key/value cache in place and attends over a fixed window of it,
  masking the columns a row has not reached. Token ids and positions come in as tensors, so the same recorded kernels
  serve every step. piston.slots records and replays it.
- `prefill` runs the prompt (or only its suffix, after a cached prefix) and returns the keys and values to copy
  into a slot. Rows are RIGHT-padded: a row's real tokens sit at columns 0..len-1, and causal attention already
  stops them from seeing the padding after them, so no padding mask is needed.

The maths follows HF's Qwen2 (RMSNorm in float32, rotary embedding on queries and keys, grouped-query attention,
SiLU-gated MLP), but the operation order inside attention differs, so fp16 rounding differs: outputs agree with HF
up to near-ties (golden policy, docs/benchmarking.md), not bit for bit.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class FastModel:
    """The weights of a loaded HF Qwen2 causal LM (shared, not copied) and the two forward passes over them.

    Cache layout everywhere: keys and values are [layers, rows, kv_heads, tokens, head_dim], keys stored after the
    rotary embedding. `max_positions` bounds the rotary table, so no position may reach it.
    """

    def __init__(self, hf_model, max_positions: int) -> None:
        cfg = hf_model.config
        rope = getattr(cfg, "rope_parameters", None) or {}
        if cfg.model_type != "qwen2" or cfg.hidden_act != "silu" or rope.get("rope_type", "default") != "default":
            raise ValueError(f"FastModel supports Qwen2 (SiLU, default RoPE) only, got {cfg.model_type!r}")
        core = hf_model.model
        self.hidden: int = cfg.hidden_size
        self.heads: int = cfg.num_attention_heads
        self.kv_heads: int = cfg.num_key_value_heads
        self.groups = self.heads // self.kv_heads  # query heads that share one key/value head (grouped-query attention)
        self.head_dim = self.hidden // self.heads
        self.scale = self.head_dim**-0.5
        self.eps: float = cfg.rms_norm_eps
        self.max_positions = max_positions
        self.embed = core.embed_tokens.weight
        self.lm_head = hf_model.lm_head.weight
        self.final_norm = core.norm.weight
        self.dtype, self.device = self.embed.dtype, self.embed.device
        self.layers = [
            (
                layer.input_layernorm.weight,
                layer.self_attn.q_proj.weight, layer.self_attn.q_proj.bias,
                layer.self_attn.k_proj.weight, layer.self_attn.k_proj.bias,
                layer.self_attn.v_proj.weight, layer.self_attn.v_proj.bias,
                layer.self_attn.o_proj.weight,
                layer.post_attention_layernorm.weight,
                layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight, layer.mlp.down_proj.weight,
            )
            for layer in core.layers
        ]
        self.n_layers = len(self.layers)
        # Rotary table, built as HF does (float32 angles, then cast): row p holds cos/sin for position p.
        inv_freq = core.rotary_emb.inv_freq.to(self.device, torch.float32)
        angles = torch.arange(max_positions, device=self.device, dtype=torch.float32)[:, None] * inv_freq[None]
        angles = torch.cat((angles, angles), dim=-1)
        self.cos, self.sin = angles.cos().to(self.dtype), angles.sin().to(self.dtype)
        self._arange = torch.arange(max_positions, device=self.device)

    def _norm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """RMSNorm, computed in float32 like HF (squares of fp16 activations can overflow)."""
        xf = x.float()
        return weight * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype)

    def new_cache(self, rows: int, tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Zeroed (keys, values). Zeros matter: a masked column gets attention weight exactly 0, and 0 x NaN is NaN,
        so every column inside an attention window must hold finite numbers even if no row has written it yet."""
        shape = (self.n_layers, rows, self.kv_heads, tokens, self.head_dim)
        return torch.zeros(shape, device=self.device, dtype=self.dtype), torch.zeros(shape, device=self.device, dtype=self.dtype)

    def decode_step(
        self, tokens: torch.Tensor, positions: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, window: int
    ) -> torch.Tensor:
        """One token per row against the cache: returns logits [B, vocab].

        tokens, positions: [B] long. Row i's token sits at position positions[i]; its key and value are written to
        keys/values[:, i, :, positions[i]] in place, and it attends columns 0..positions[i] of its own row. Only
        columns < `window` are read, so every position must be < window. Every shape depends on B and window only,
        never on the positions, which is what lets one recorded CUDA graph serve every step.
        """
        B = tokens.shape[0]
        rows = self._arange[:B]
        x = self.embed[tokens]  # [B, hidden]
        cos, sin = self.cos[positions][:, None], self.sin[positions][:, None]  # [B, 1, head_dim]
        unseen = (self._arange[:window] > positions[:, None])[:, None, None]  # [B, 1, 1, window], True = not yet written
        for i, (ln1, qw, qb, kw, kb, vw, vb, ow, ln2, gate, up, down) in enumerate(self.layers):
            h = self._norm(x, ln1)
            q = F.linear(h, qw, qb).view(B, self.heads, self.head_dim)
            k = F.linear(h, kw, kb).view(B, self.kv_heads, self.head_dim)
            q = (q * cos + _rotate_half(q) * sin).view(B, self.kv_heads, self.groups, self.head_dim)
            keys[i][rows, :, positions] = k * cos + _rotate_half(k) * sin
            values[i][rows, :, positions] = F.linear(h, vw, vb).view(B, self.kv_heads, self.head_dim)
            # Grouped-query attention without copying keys per query head: the query heads of a group form the
            # rows of one matrix product against their shared key head. scores [B, kv_heads, groups, window].
            scores = torch.matmul(q, keys[i, :B, :, :window].transpose(-1, -2)) * self.scale
            weights = torch.softmax(scores.masked_fill(unseen, float("-inf")), dim=-1)
            x = x + F.linear(torch.matmul(weights, values[i, :B, :, :window]).reshape(B, self.hidden), ow)
            h = self._norm(x, ln2)
            x = x + F.linear(F.silu(F.linear(h, gate)) * F.linear(h, up), down)
        return F.linear(self._norm(x, self.final_norm), self.lm_head)

    def prefill(
        self, ids: torch.Tensor, last: torch.Tensor, past: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run right-padded prompts: returns (logits [n, vocab], keys, values [layers, n, kv_heads, P + S, head_dim]).

        ids [n, S] long; last [n] long is each row's last real column, whose logits are returned. With `past`
        (keys, values of a shared prefix, [layers, kv_heads, P, head_dim]), ids holds only the tokens after the
        prefix: they take positions P.., attend the whole prefix, and the returned cache starts with a copy of it.
        Columns after a row's last real token hold padding junk: the caller copies only the real columns out.
        """
        n, S = ids.shape
        P = 0 if past is None else past[0].shape[-2]
        if P + S > self.max_positions:
            raise ValueError(f"{P + S} tokens exceed the rotary table ({self.max_positions} positions)")
        keys = torch.empty((self.n_layers, n, self.kv_heads, P + S, self.head_dim), device=self.device, dtype=self.dtype)
        values = torch.empty_like(keys)
        if past is not None:
            keys[:, :, :, :P] = past[0][:, None]
            values[:, :, :, :P] = past[1][:, None]
        x = self.embed[ids]  # [n, S, hidden]
        cos, sin = self.cos[P : P + S][None, None], self.sin[P : P + S][None, None]  # [1, 1, S, head_dim]
        # Suffix token s (position P + s) may attend columns 0..P+s. Without a prefix that is the plain causal mask.
        allowed = None if P == 0 else self._arange[: P + S][None] <= (P + self._arange[:S])[:, None]
        wide = (n, self.kv_heads, self.groups, P + S, self.head_dim)
        for i, (ln1, qw, qb, kw, kb, vw, vb, ow, ln2, gate, up, down) in enumerate(self.layers):
            h = self._norm(x, ln1)
            q = F.linear(h, qw, qb).view(n, S, self.heads, self.head_dim).transpose(1, 2)
            k = F.linear(h, kw, kb).view(n, S, self.kv_heads, self.head_dim).transpose(1, 2)
            keys[i, :, :, P:] = k * cos + _rotate_half(k) * sin
            values[i, :, :, P:] = F.linear(h, vw, vb).view(n, S, self.kv_heads, self.head_dim).transpose(1, 2)
            q = q * cos + _rotate_half(q) * sin
            k_all = keys[i][:, :, None].expand(wide).reshape(n, self.heads, P + S, self.head_dim)
            v_all = values[i][:, :, None].expand(wide).reshape(n, self.heads, P + S, self.head_dim)
            if allowed is None:
                attn = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=True)
            else:
                attn = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=allowed)
            x = x + F.linear(attn.transpose(1, 2).reshape(n, S, self.hidden), ow)
            h = self._norm(x, ln2)
            x = x + F.linear(F.silu(F.linear(h, gate)) * F.linear(h, up), down)
        x = x[self._arange[:n], last]  # only each row's last real position goes through the vocabulary projection
        return F.linear(self._norm(x, self.final_norm), self.lm_head), keys, values
