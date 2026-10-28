"""Qwen3.5 / Qwen3-Next native MTP draft head (mtp_num_hidden_layers = 1), teacher-forced.

Draft step (as in vLLM qwen3_next_mtp / EAGLE proposer):
    e   = pre_fc_norm_embedding(E[x_{t+1}])          (zero-centred RMSNorm, weight 1+w)
    h   = pre_fc_norm_hidden(h_t)                     (h_t = main model final hidden; post final norm by default)
    z   = fc([e ; h])                                 (2H -> H)
    z   = DecoderLayer(z, pos=t)                      (gated full attention + MLP, own KV cache)
    hid = mtp.norm(z);  logits = lm_head(hid)         (lm_head shared with the main model)
Chained drafts (k > 1) feed (hid, argmax) back in at position t+1, ..., attending to the MTP-layer
KV entries of positions 0..t (computed from the true main hidden states) plus their own chain
entries -- exactly the KV state a 1-layer MTP proposer has during speculative decoding.

The attention is written out explicitly (it mirrors Qwen3_5Attention: q_proj -> (q, gate),
q_norm/k_norm, partial RoPE, GQA, sigmoid output gate) so that the chain attention can be expressed;
it is checked against the HF layer for step 1 in self_test().  With kv8=True the same NPU KV8/P8
quantisation as the main model is used.
"""
import glob
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

import npu_numerics as N


def _snapshot(repo):
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, allow_patterns=["*.json", "*.safetensors"])


def load_mtp_state(repo):
    from safetensors import safe_open
    sd = {}
    for f in glob.glob(os.path.join(_snapshot(repo), "*.safetensors")):
        with safe_open(f, "pt") as s:
            for k in s.keys():
                if k.startswith("mtp."):
                    sd[k[4:]] = s.get_tensor(k).float()
    if not sd:
        raise RuntimeError(f"no mtp.* tensors in {repo}")
    return sd


class QwenMTP(nn.Module):
    def __init__(self, main_model, repo, hidden_source="post"):
        super().__init__()
        from transformers.models.qwen3_5 import modeling_qwen3_5 as Q
        self.Q = Q
        cfg = main_model.config.get_text_config()
        H = cfg.hidden_size
        self.cfg = cfg
        self.hidden_source = hidden_source
        self.pre_fc_norm_embedding = Q.Qwen3_5RMSNorm(H, eps=cfg.rms_norm_eps)
        self.pre_fc_norm_hidden = Q.Qwen3_5RMSNorm(H, eps=cfg.rms_norm_eps)
        self.fc = nn.Linear(2 * H, H, bias=False)
        import copy
        c1 = copy.deepcopy(cfg)
        c1.layer_types = ["full_attention"]
        c1.num_hidden_layers = 1
        self.layer = Q.Qwen3_5DecoderLayer(c1, 0)
        self.norm = Q.Qwen3_5RMSNorm(H, eps=cfg.rms_norm_eps)
        sd = load_mtp_state(repo)
        sd = {k.replace("layers.0.", "layer."): v for k, v in sd.items()}
        missing, unexpected = self.load_state_dict(sd, strict=False)
        assert not missing and not unexpected, (missing, unexpected)
        self.float().eval()
        # shared with the main model (not registered as submodules)
        self._main = [main_model]
        self.kv8 = False

    # main model pieces
    @property
    def main(self):
        return self._main[0]

    def embed(self, ids):
        return self.main.get_input_embeddings()(ids).float()

    def lm_head(self, h):
        return self.main.get_output_embeddings()(h)

    def rope(self, x, pos):
        from common import text_model
        return text_model(self.main).rotary_emb(x, pos[None])  # cos, sin [1, L, rot]

    def quantize(self, cfg: N.NPUConfig):
        """Apply NPU numerics to the MTP's own linears (no calibration stats -> RTN / unweighted search)."""
        if cfg is None:
            return
        c = N.NPUConfig(w_bits=cfg.w_bits, a8=cfg.a8, kv8=cfg.kv8,
                        method="search" if cfg.method in ("search", "gptq") else cfg.method, lm_head_bits=None)
        N.apply_npu_numerics(self, c, None, lm_head_names=("__none__",), log=lambda *a: None)
        self.kv8 = cfg.kv8

    # ------------------------------------------------------------------------------------------
    def _qkv(self, x, pos):
        """x [L,H] -> q [Hq,L,D] (normed, roped), gate [L,Hq*D], k,v [Hkv,L,D]."""
        at = self.layer.self_attn
        D = at.head_dim
        L = x.shape[0]
        qg = at.q_proj(x).view(L, -1, 2 * D)
        q, gate = torch.chunk(qg, 2, dim=-1)
        gate = gate.reshape(L, -1)
        q = at.q_norm(q).transpose(0, 1)
        k = at.k_norm(at.k_proj(x).view(L, -1, D)).transpose(0, 1)
        v = at.v_proj(x).view(L, -1, D).transpose(0, 1)
        cos, sin = self.rope(x, pos)
        q, k = self.Q.apply_rotary_pos_emb(q[None], k[None], cos, sin)
        return q[0], gate, k[0], v

    def _attn(self, q, base_k, base_v, extra_k, extra_v):
        """q [Hq,L,D]; base_k/v [Hkv,L,D] attended causally (s <= t); extra_k/v lists of [Hkv,L,D]
        attended only at the same anchor index t.  Returns [L, Hq*D]."""
        at = self.layer.self_attn
        Hq, L, D = q.shape
        rep = Hq // base_k.shape[0]
        kv8 = self.kv8
        fq = N.fake_quant_act if kv8 else (lambda t: t)

        def kq(t):
            return N.fake_quant_act(t) if kv8 else t

        def vq(t):
            if not kv8:
                return t, None
            qv, sv = N.quant_q8(t, blk=t.shape[-1])
            return qv, sv.float()[..., 0]

        qq = fq(q)
        Kb = N._repeat_kv(kq(base_k)[None], rep)[0]
        Vb, vsb = vq(base_v)
        Vb = N._repeat_kv(Vb[None], rep)[0]
        s_base = torch.matmul(qq, Kb.transpose(-1, -2)) * at.scaling
        mask = torch.ones(L, L, dtype=torch.bool).tril()
        if getattr(self, "window", 0):  # drafting attends only to the last `window` anchors (sliding window)
            mask &= torch.ones(L, L, dtype=torch.bool).triu(-(self.window - 1))
        s_base = s_base.masked_fill(~mask, float("-inf"))
        s_ex, V_ex, vs_ex = [], [], []
        for ek, ev in zip(extra_k, extra_v):
            Ke = N._repeat_kv(kq(ek)[None], rep)[0]
            s_ex.append((qq * Ke).sum(-1, keepdim=True) * at.scaling)
            Ve, vse = vq(ev)
            V_ex.append(N._repeat_kv(Ve[None], rep)[0])
            vs_ex.append(None if vse is None else N._repeat_kv(vse[None, ..., None], rep)[0, ..., 0])
        S = torch.cat([s_base] + s_ex, dim=-1)
        P = torch.softmax(S, dim=-1)
        if kv8:
            vs_b = N._repeat_kv(vsb[None, ..., None], rep)[0, ..., 0]  # [Hq, L]
            scale = torch.cat([vs_b[:, None, :].expand(Hq, L, L)] + [v[..., None] for v in vs_ex], dim=-1)
            P = N.fake_quant_act(P * scale)
        out = torch.matmul(P[..., :L], Vb)
        for i, Ve in enumerate(V_ex):
            out = out + P[..., L + i:L + i + 1] * Ve
        return out.transpose(0, 1).reshape(L, -1)

    def _layer(self, x, pos, base=None, extras=()):
        """One MTP decoder layer.  base=None: plain causal self-attention over x (step 1).
        Returns (y, k, v) where k, v are this step's KV entries."""
        ly = self.layer
        r = x
        hn = ly.input_layernorm(x)
        q, gate, k, v = self._qkv(hn, pos)
        if base is None:
            a = self._attn(q, k, v, [], [])
        else:
            bk, bv = base
            a = self._attn(q, bk, bv, [e[0] for e in extras] + [k], [e[1] for e in extras] + [v])
        a = a * torch.sigmoid(gate)
        x = r + ly.self_attn.o_proj(a)
        x = x + ly.mlp(ly.post_attention_layernorm(x))
        return x, k, v

    def _inp(self, hid, ids):
        e = self.pre_fc_norm_embedding(self.embed(ids))
        h = self.pre_fc_norm_hidden(hid)
        return self.fc(torch.cat([e, h], dim=-1))

    @torch.no_grad()
    def draft_chain(self, h, ids, k=4, pos_offset=0, top=False):
        """h [L,H] main hidden for positions 0..L-1; ids [L] tokens.  Anchors t = 0..L-2 use
        (h_t, x_{t+1}).  Returns drafts [k, L-1] (draft j predicts x_{t+1+j})."""
        L = h.shape[0] - 1
        pos = torch.arange(L) + pos_offset
        x = self._inp(h[:L], ids[1:L + 1])
        y, k1, v1 = self._layer(x, pos)
        hid = self.norm(y)
        drafts = []
        extras = []
        for j in range(k):
            logits = self.lm_head(hid)
            d = logits.argmax(-1)
            drafts.append(d)
            del logits
            if j == k - 1:
                break
            x = self._inp(hid, d)
            y, kj, vj = self._layer(x, pos + j + 1, base=(k1, v1), extras=extras)
            extras.append((kj, vj))
            hid = self.norm(y)
        return torch.stack(drafts)

    @torch.no_grad()
    def self_test(self, h, ids):
        """Compare the explicit step-1 implementation with the HF decoder layer."""
        L = h.shape[0] - 1
        pos = torch.arange(L)
        x = self._inp(h[:L], ids[1:L + 1])
        y, _, _ = self._layer(x, pos)
        cos, sin = self.rope(x, pos)
        mask = torch.full((L, L), float("-inf")).triu(1)[None, None]
        attn_impl = self.layer.self_attn.config._attn_implementation
        self.layer.self_attn.config._attn_implementation = "npu_ref"
        y2 = self.layer(x[None], position_embeddings=(cos, sin), attention_mask=mask)
        self.layer.self_attn.config._attn_implementation = attn_impl
        y2 = y2[0] if isinstance(y2, tuple) else y2
        return (y - y2[0]).abs().max().item(), y.abs().max().item()


def main_forward(model, ids):
    """Run the main model; returns (greedy next-token preds [L], h_pre [L,H], h_post [L,H])."""
    cap = {}

    def hook(mod, inp, out):
        cap["pre"] = inp[0][0].detach().float()
        cap["post"] = out[0].detach().float()

    from common import text_model
    hk = text_model(model).norm.register_forward_hook(hook)
    with torch.no_grad():
        out = model(ids[None], use_cache=False)
    hk.remove()
    g = out.logits[0].argmax(-1)
    return g, cap["pre"], cap["post"]
