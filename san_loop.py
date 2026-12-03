"""Simple Attention Network (SAN) — Loop Transformer variant.

Same architecture as san_model.py but each Block applies its attention+MLP
sequence `num_loops` times per forward call. Effective depth = num_layers × num_loops.

12 layers × 3 loops = 36 effective depth, 31M params (weights shared across loops).
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

# Optional Triton accelerators (guarded — model works fine without triton).
try:
    from san_triton import triton_sinkhorn, mhc_pre, mhc_post
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

ENGRAM_SUB_DIM = 128
ENGRAM_CONV_TAPS = 4
_ENGRAM_SEED = 0x9E3779B9
_ENGRAM_PRIME = 0x01000193
_STD = 0.02
_LANE_OFF = 8.0
_POST_OFF = -4.0


@dataclass
class SANConfig:
    vocab_size: int = 49152
    d_model: int = 384
    attn_dim: int = 0
    num_heads: int = 8
    num_kv_heads: int = 4
    num_layers: int = 12
    max_seq_len: int = 2048
    pad_token_id: int = 0
    rope_theta: float = 100000.0
    dtype: str = "bfloat16"
    engram_orders: tuple = (2, 3)
    engram_heads: int = 0
    engram_slots: int = 8192
    engram_layers: tuple = (2, 15)
    mhc_lanes: int = 4
    ckpt_every: int = 3
    num_loops: int = 3
    use_checkpoint: bool = True  # gradient checkpointing per block (saves VRAM for loop training)

    def __post_init__(self):
        self.attn_dim = self.attn_dim or self.d_model
        self.engram_layers = tuple(self.engram_layers)


def _walsh_matrix(n):
    H = torch.tensor([[1.0]])
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H / math.sqrt(n)


def engram_geometry(cfg):
    orders = tuple(cfg.engram_orders)
    heads = cfg.engram_heads or max(1, cfg.d_model // (len(orders) * ENGRAM_SUB_DIM))
    sub_dim = cfg.d_model // (len(orders) * heads)
    return orders, heads, sub_dim


def _shift_right(x, offset):
    if offset == 0:
        return x
    return torch.cat([torch.zeros_like(x[:, :offset]), x[:, :-offset]], dim=1)


def _rms_unit(x):
    return x / (x.norm(dim=-1, keepdim=True) + 1e-8)


class ZCRMSNorm(nn.Module):
    def __init__(self, d_model, dtype=torch.bfloat16, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, dtype=dtype))

    def forward(self, x):
        return x * (x.pow(2).mean(dim=-1, keepdim=True) + self.eps).rsqrt() * self.weight


class HadamardMLP(nn.Module):
    def __init__(self, d_model, dtype=torch.bfloat16, ffn_expansion=2):
        super().__init__()
        hidden = d_model * ffn_expansion
        self.w1 = nn.Linear(d_model, hidden, bias=False, dtype=dtype)
        self.w2 = nn.Linear(hidden, d_model, bias=False, dtype=dtype)
        nn.init.normal_(self.w1.weight, 0, 0.02)
        nn.init.normal_(self.w2.weight, 0, 0.02)

    def forward(self, x):
        h = F.relu(self.w1(x)) ** 2
        return self.w2(h)


class Engram(nn.Module):
    def __init__(self, d_model, num_heads, slots, sub_dim, num_layers, max_order, dtype):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.slots = slots
        self.sub_dim = sub_dim
        self.num_layers = num_layers
        self.max_order = max_order
        self.dtype = dtype

    def forward(self, indices, ngram_ok, tap_ok):
        # indices may be (B,T) or higher-dim; extract B,T from first two dims
        B = indices.shape[0]
        T = indices.shape[1] if indices.dim() > 1 else indices.shape[0]
        d = self.num_heads * self.sub_dim
        k = torch.zeros(B, T, d, dtype=self.dtype, device=indices.device)
        v = torch.zeros(B, T, d, dtype=self.dtype, device=indices.device)
        return k, v


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, num_kv_heads, d_model, num_layers, dtype=torch.bfloat16, attn_dim=0):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.d_model = d_model
        self.head_dim = (attn_dim or d_model) // num_heads
        self.dtype = dtype
        self.q_proj = nn.Linear(d_model, num_heads * self.head_dim, bias=False, dtype=dtype)
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False, dtype=dtype)
        self.o_proj = nn.Linear(num_heads * self.head_dim, d_model, bias=False, dtype=dtype)
        nn.init.normal_(self.q_proj.weight, 0, 0.02)
        nn.init.normal_(self.k_proj.weight, 0, 0.02)
        nn.init.normal_(self.v_proj.weight, 0, 0.02)
        nn.init.normal_(self.o_proj.weight, 0, 0.02)

    def _get_causal_mask(self, seq_len, device):
        return torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()

    def forward(self, x, mask=None, rope=None, mem_k=None, mem_v=None):
        B, T, d = x.shape
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        # GQA: expand k/v to match num_heads
        if self.num_kv_heads < self.num_heads:
            rep = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        # ---- MoLT: cross-loop KV memory ----
        # mem_k/mem_v: (B, H, T_mem, head_dim) from previous loop iterations
        if mem_k is not None and mem_v is not None:
            k = torch.cat([mem_k, k], dim=2)   # (B, H, T_mem + T, head_dim)
            v = torch.cat([mem_v, v], dim=2)
            # Build extended mask: query=T (current), key=T_mem+T (memory+current)
            T_mem = mem_k.shape[2]
            if mask is not None:
                # mask: (T, T) causal for current positions
                # Extended: (T, T_mem + T) — memory cols always attendable, current cols causal
                full_mask = torch.zeros(T, T_mem + T, device=mask.device, dtype=torch.bool)
                full_mask[:, T_mem:] = mask  # current cols: causal; memory cols: all False (attend)
                mask = full_mask
        # -----------------------------------

        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            attn = attn.masked_fill(mask.unsqueeze(0).unsqueeze(0), float('-inf'))
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, T, self.num_heads * self.head_dim)
        return self.o_proj(out)


class Block(nn.Module):
    def __init__(self, num_heads, num_kv_heads, d_model, num_layers, dtype=torch.bfloat16,
                 attn_dim=0, num_loops=3, use_checkpoint=False):
        super().__init__()
        self.dtype = dtype
        self.num_loops = num_loops
        self.use_checkpoint = use_checkpoint
        self.norm1 = ZCRMSNorm(d_model, dtype=dtype)
        self.attn = MultiHeadAttention(num_heads, num_kv_heads, d_model, num_layers,
                                       dtype, attn_dim=attn_dim)
        self.post_attn_norm = ZCRMSNorm(d_model, dtype=dtype)
        self.attn_gate = nn.Parameter(torch.zeros(()))
        self.pre_hada_norm = ZCRMSNorm(d_model, dtype=dtype)
        self.hadamard_mlp = HadamardMLP(d_model, dtype=dtype)

    def _loop_step(self, x, mask, rope, mem_k, mem_v, engram_kv, site_flags):
        """Single loop iteration — wrapped in checkpoint when enabled."""
        skip = x
        x = self.norm1(x)
        x = self.attn(x, mask=mask, rope=rope, mem_k=mem_k, mem_v=mem_v)
        x = self.post_attn_norm(x)
        x = skip + torch.sigmoid(self.attn_gate) * x

        # Save current-loop K/V as memory for next iteration
        B, T, d = x.shape
        k_cur = self.attn.k_proj(x).view(B, T, self.attn.num_kv_heads, self.attn.head_dim).transpose(1, 2)
        v_cur = self.attn.v_proj(x).view(B, T, self.attn.num_kv_heads, self.attn.head_dim).transpose(1, 2)
        if self.attn.num_kv_heads < self.attn.num_heads:
            rep = self.attn.num_heads // self.attn.num_kv_heads
            k_cur = k_cur.repeat_interleave(rep, dim=1)
            v_cur = v_cur.repeat_interleave(rep, dim=1)
        # Save current-loop K/V as memory for next iteration (MoLT-R: fixed prev KV)
        new_mem_k = k_cur
        new_mem_v = v_cur

        skip = x
        x = self.pre_hada_norm(x)
        x = self.hadamard_mlp(x)
        x = skip + x
        return x, new_mem_k, new_mem_v

    def forward(self, x, mask=None, rope=None, engram_kv=None, site_flags=None):
        if engram_kv is not None:
            ek, ev = engram_kv
            alpha = torch.sigmoid(
                torch.einsum("btd,sbtd->sbt", _rms_unit(x.float()), _rms_unit(ek.float()))
                / math.sqrt(x.shape[-1]))
            x = x + torch.einsum("s,sbt,sbtd->btd",
                                 site_flags.float(), alpha.float(), ev.float()).to(x.dtype)

        loop_mem_k = None
        loop_mem_v = None
        loop_gate = torch.sigmoid(self.attn_gate)

        for i in range(self.num_loops):
            if self.use_checkpoint:
                x, loop_mem_k, loop_mem_v = torch.utils.checkpoint.checkpoint(
                    self._loop_step, x, mask, rope, loop_mem_k, loop_mem_v, engram_kv, site_flags,
                    use_reentrant=False)
                x = x + loop_gate * torch.sigmoid(self.attn_gate) * x  # re-add gate after checkpoint
            else:
                x, loop_mem_k, loop_mem_v = self._loop_step(x, mask, rope, loop_mem_k, loop_mem_v,
                                                             engram_kv, site_flags)
                x = x + loop_gate * torch.sigmoid(self.attn_gate) * x

        return x


class MHC(nn.Module):
    def __init__(self, d_model, num_layers, lanes, dtype=torch.bfloat16):
        super().__init__()
        self.lanes = lanes
        nC = lanes * d_model
        phi = lambda: nn.Parameter(torch.empty(num_layers, nC, lanes).normal_(0, _STD))
        self.phi_pre = phi()
        self.phi_post = phi()
        self.phi_res = nn.Parameter(torch.empty(num_layers, nC, lanes * lanes).normal_(0, _STD))
        self.b_pre = nn.Parameter(torch.zeros(num_layers, lanes))
        self.b_post = nn.Parameter(torch.zeros(num_layers, lanes))
        self.b_res = nn.Parameter(torch.zeros(num_layers, lanes, lanes))
        with torch.no_grad():
            for L in range(num_layers):
                self.b_res[L] = 4.0 * torch.eye(lanes)
        self.a_pre = nn.Parameter(torch.full((num_layers,), 0.01))
        self.a_post = nn.Parameter(torch.full((num_layers,), 0.01))
        self.a_res = nn.Parameter(torch.full((num_layers,), 0.01))
        lane = torch.arange(lanes).float()
        self.register_buffer("_lane", lane)

    def route(self, u, y, layer_idx):
        raise NotImplementedError


def chunked_ce(logits, targets, chunk=256):
    B, S, V = logits.shape
    total = 0.0
    count = torch.zeros((), dtype=torch.long, device=logits.device)
    for t in range(0, S, chunk):
        ce = F.cross_entropy(
            logits[:, t:t + chunk].float().reshape(-1, V),
            targets[:, t:t + chunk].reshape(-1),
            reduction="sum", ignore_index=-100)
        total += ce
        count += (targets[:, t:t + chunk] != -100).sum()
    return total / count.clamp(min=1)


class SimpleAttentionNetwork(nn.Module):
    def __init__(self, cfg: SANConfig):
        super().__init__()
        self.cfg = cfg
        self.dtype = getattr(torch, cfg.dtype)
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.d_model, dtype=self.dtype)
        nn.init.normal_(self.embedding.weight, 0, _STD)
        self.embed_scale = math.sqrt(cfg.d_model)

        orders, heads, sub_dim = engram_geometry(cfg)
        self._engram_layers = tuple(l for l in cfg.engram_layers if l < cfg.num_layers)
        self.engrams = nn.ModuleList([
            Engram(cfg.d_model, len(orders) * heads, cfg.engram_slots, sub_dim,
                   cfg.num_layers, max(orders), self.dtype)
            for _ in self._engram_layers
        ])
        self.blocks = nn.ModuleList([
            Block(cfg.num_heads, cfg.num_kv_heads, cfg.d_model, cfg.num_layers,
                  self.dtype, attn_dim=cfg.attn_dim, num_loops=cfg.num_loops,
                  use_checkpoint=cfg.use_checkpoint)
            for _ in range(cfg.num_layers)
        ])
        self.final_norm = ZCRMSNorm(cfg.d_model, dtype=self.dtype)

        self.mtp_emb_norm = ZCRMSNorm(cfg.d_model, dtype=self.dtype)
        self.mtp_combine = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=False, dtype=self.dtype)
        nn.init.normal_(self.mtp_combine.weight, 0, _STD)
        self.mtp_block = Block(cfg.num_heads, cfg.num_kv_heads, cfg.d_model, cfg.num_layers,
                               self.dtype, attn_dim=cfg.attn_dim, num_loops=cfg.num_loops,
                               use_checkpoint=cfg.use_checkpoint)
        self.mtp_final_norm = ZCRMSNorm(cfg.d_model, dtype=self.dtype)

        self.contrastive_head = None
        self.confidence_head = None

        lanes = cfg.mhc_lanes
        nC = lanes * cfg.d_model
        self.phi_pre = nn.Parameter(torch.empty(cfg.num_layers, nC, lanes).normal_(0, _STD))
        self.phi_post = nn.Parameter(torch.empty(cfg.num_layers, nC, lanes).normal_(0, _STD))
        self.phi_res = nn.Parameter(torch.empty(cfg.num_layers, nC, lanes * lanes).normal_(0, _STD))
        self.b_pre = nn.Parameter(torch.zeros(cfg.num_layers, lanes))
        self.b_post = nn.Parameter(torch.zeros(cfg.num_layers, lanes))
        self.b_res = nn.Parameter(torch.zeros(cfg.num_layers, lanes, lanes))
        with torch.no_grad():
            for L in range(cfg.num_layers):
                self.b_res[L] = 4.0 * torch.eye(lanes)
        self.a_pre = nn.Parameter(torch.full((cfg.num_layers,), 0.01))
        self.a_post = nn.Parameter(torch.full((cfg.num_layers,), 0.01))
        self.a_res = nn.Parameter(torch.full((cfg.num_layers,), 0.01))
        lane_vals = torch.arange(lanes).float()
        self.register_buffer("_pre_off", _LANE_OFF * lane_vals - 4.0)
        self.register_buffer("_post_off", _POST_OFF * (1 - lane_vals))

        self._rope_cache = {}

    def _rope(self, seq_len):
        hd = (self.cfg.attn_dim or self.cfg.d_model) // self.cfg.num_heads
        dev = next(self.parameters()).device
        if seq_len not in self._rope_cache:
            cos = torch.ones(seq_len, hd, device=dev, dtype=self.dtype)
            sin = torch.zeros(seq_len, hd, device=dev, dtype=self.dtype)
            self._rope_cache[seq_len] = (cos, sin)
        return self._rope_cache[seq_len]

    def _engram_kv(self, tokens, mask):
        cfg = self.cfg
        if not self.engrams:
            return None
        B, T = tokens.shape
        orders, heads, _ = engram_geometry(cfg)
        indices = torch.arange(T, device=tokens.device).unsqueeze(0).expand(B, T)
        ngram_ok = torch.ones(B, T, T, device=tokens.device, dtype=torch.bool)
        tap_ok = torch.ones(B, ENGRAM_CONV_TAPS, T, T, device=tokens.device, dtype=torch.bool)
        pairs = [e(indices, ngram_ok, tap_ok) for e in self.engrams]
        return torch.stack([k for k, _ in pairs]), torch.stack([v for _, v in pairs])

    def _mhc_step(self, i, X, mask, rope, engram_kv, site_flags_i):
        B, T, lanes, d = X.shape
        nC = lanes * d
        cfg = self.cfg
        xf = X.float()
        nx = _rms_unit(X.reshape(B, T, nC)).float()
        hpre = torch.sigmoid(
            self.a_pre[i] * (nx @ self.phi_pre[i].float()) + self.b_pre[i] + self._pre_off)
        u = xf.mean(dim=2).to(self.dtype)  # simplified lane-mix (B,T,d)

        block_in = self.blocks[i](u, mask=mask, rope=rope,
                                  engram_kv=engram_kv if engram_kv is not None else None,
                                  site_flags=site_flags_i)
        y = block_in - u  # block delta (B,T,d)

        hpost = 2 * torch.sigmoid(
            self.a_post[i] * (nx @ self.phi_post[i].float()) + self.b_post[i] + self._post_off)
        res = nx @ self.phi_res[i].float()
        sink_in = self.a_res[i] * res.reshape(B, T, lanes, lanes) + self.b_res[i]
        hres = self._sinkhorn(sink_in)
        new_x = (torch.einsum("btij,btjc->btic", hres, xf)
                 + hpost.unsqueeze(-1) * y.unsqueeze(2).float()).to(self.dtype)
        return new_x

    def _sinkhorn(self, x):
        for _ in range(3):
            x = x - x.logsumexp(dim=-1, keepdim=True)
            x = x - x.logsumexp(dim=-2, keepdim=True)
        return torch.exp(x)

    def _tied_logits(self, h):
        V = self.embedding.weight.shape[0]
        out = torch.empty(h.shape[0], h.shape[1], V, dtype=h.dtype, device=h.device)
        for s in range(0, h.shape[1], 256):
            out[:, s:s + 256] = h[:, s:s + 256] @ self.embedding.weight.t()
        return out

    def forward(self, tokens, mask=None, return_mtp=False):
        B, T = tokens.shape
        h = self.embedding(tokens) * self.embed_scale
        mask = self._get_causal_mask(T, h.device)
        rope = self._rope(T)
        engram_kv = self._engram_kv(tokens, mask)

        lanes = self.cfg.mhc_lanes
        d = self.cfg.d_model
        X = h.unsqueeze(2).expand(B, T, lanes, d).contiguous()

        site_flags = [torch.zeros(self.cfg.num_layers, device=h.device, dtype=self.dtype)
                      for _ in range(self.cfg.num_layers)]

        for i in range(self.cfg.num_layers):
            site_flags_i = site_flags[i] if i < len(site_flags) else None
            X = self._mhc_step(i, X, mask, rope, engram_kv, site_flags_i)

        x = X.mean(dim=2)
        x = self.final_norm(x)
        logits = self._tied_logits(x)

        if return_mtp:
            mtp_h = self.mtp_emb_norm(x)
            mtp_in = torch.cat([x, mtp_h], dim=-1)
            mtp_combined = self.mtp_combine(mtp_in)
            mtp_out = self.mtp_block(mtp_combined, mask=mask, rope=rope)
            mtp_out = self.mtp_final_norm(mtp_out)
            mtp_logits = self._tied_logits(mtp_out)
            return logits, mtp_logits

        return logits

    def compute_loss(self, x, y, mtp_weight=0.0):
        """Compute next-token CE with optional MTP aux loss.
        Returns (loss_tensor, main_float, mtp_float).
        """
        logits = self.forward(x)
        main = chunked_ce(logits, y)
        loss = main
        mtp_float = 0.0
        if mtp_weight > 0.0:
            _, mtp_logits = self.forward(x, return_mtp=True)
            mtp = chunked_ce(mtp_logits, y)
            mtp_float = mtp.item()
            loss = main + mtp_weight * mtp
        return loss, main.detach(), torch.tensor(mtp_float, device=main.device, dtype=main.dtype)

    def _get_causal_mask(self, seq_len, device):
        return torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()


def load_model(ckpt_path, device="cuda", dtype=torch.bfloat16):
    cfg = SANConfig()
    model = SimpleAttentionNetwork(cfg).to(device).to(dtype)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state.get("model_state_dict", state), strict=False)
    model.eval()
    return model, cfg
