"""Gemma 4 official drafter ("*-assistant", Gemma4UnifiedAssistantForCausalLM), teacher-forced.

The drafter (4 layers, hidden 1024 for the 12B) has no KV cache of its own: every layer cross-attends
to the target's shared KV states (last full-attention and last sliding-attention layer of the
target).  A draft step from anchor t takes [E(x_{t+1}) ; h_t] (target embedding of the last token,
target last hidden state), pre_projection -> 4 layers at the constant position t+1 -> logits, and
post_projection(hidden) is fed back as h for the next draft (HF SinglePositionMultiTokenCandidate-
Generator).  For anchor t the drafter sees target KV of positions <= t (what the target has computed
when the drafter runs).  All anchors are evaluated in parallel with per-anchor masks.
"""
import torch

import npu_numerics as N

ASSISTANT = {
    "gemma4-12b": "google/gemma-4-12B-it-assistant",
    "gemma4-12b-qat": "google/gemma-4-12B-it-qat-q4_0-unquantized-assistant",
    "gemma4-e4b": "google/gemma-4-E4B-it-assistant",
    "gemma4-e4b-qat": "google/gemma-4-E4B-it-qat-q4_0-unquantized-assistant",
}


class GemmaDrafter:
    def __init__(self, main_model, model_name, attn="npu_ref", hidden_source="post"):
        from transformers import AutoModelForCausalLM
        N.register_npu_attention()
        repo = ASSISTANT[model_name]
        try:
            self.asst = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32, attn_implementation=attn)
        except Exception:
            from transformers.models.gemma4_unified_assistant import Gemma4UnifiedAssistantForCausalLM as C
            self.asst = C.from_pretrained(repo, dtype=torch.float32, attn_implementation=attn)
        self.asst.eval()
        self.main = main_model
        self.hidden_source = hidden_source
        tc = self.asst.config.get_text_config()
        self.window = tc.sliding_window

    def quantize(self, cfg):
        if cfg is None:
            return
        c = N.NPUConfig(w_bits=cfg.w_bits, a8=cfg.a8, kv8=cfg.kv8,
                        method="search" if cfg.method in ("search", "gptq") else "rtn", lm_head_bits=cfg.lm_head_bits)
        N.apply_npu_numerics(self.asst, c, None, log=lambda *a: None)
        N.set_attn_impl(self.asst, "npu_kv8" if cfg.kv8 else "npu_ref")

    @torch.no_grad()
    def main_forward(self, ids):
        cap = {}

        def hook(mod, inp, out):
            cap["pre"] = inp[0][0].detach().float()
            cap["post"] = out[0].detach().float()

        from common import text_model
        hk = text_model(self.main).norm.register_forward_hook(hook)
        out = self.main(ids[None], use_cache=False, return_shared_kv_states=True)
        hk.remove()
        g = out.logits[0].argmax(-1)
        return g, cap, dict(out.shared_kv_states)

    @torch.no_grad()
    def draft_chain(self, ids, k=4, fwd=None):
        g, cap, kv = fwd if fwd is not None else self.main_forward(ids)
        h = cap[self.hidden_source]
        L = len(ids) - 1  # anchors t = 0..L-1 use (h_t, x_{t+1})
        Lkv = kv["full_attention"][0].shape[2]
        t = torch.arange(L)
        s = torch.arange(Lkv)
        allowed = s[None, :] <= t[:, None]
        mfull = torch.zeros(L, Lkv).masked_fill(~allowed, float("-inf"))[None, None]
        swa = allowed & (s[None, :] > t[:, None] - self.window)
        mswa = torch.zeros(L, Lkv).masked_fill(~swa, float("-inf"))[None, None]
        masks = {"full_attention": mfull, "sliding_attention": mswa}
        pos = (t + 1)[None]
        emb = self.main.get_input_embeddings()
        tok = ids[1:L + 1]
        hid = h[:L]
        a = self.asst
        drafts = []
        for j in range(k):
            x = torch.cat([emb(tok[None]).float(), hid[None]], dim=-1)
            x = a.pre_projection(x)
            o = a.model(inputs_embeds=x, attention_mask=masks, position_ids=pos, shared_kv_states=kv, use_cache=False)
            last = o.last_hidden_state
            if a.config.use_ordered_embeddings:
                logits = a.masked_embedding(last, a.lm_head.weight)
            else:
                logits = a.lm_head(last)
            d = logits[0].argmax(-1)
            del logits
            drafts.append(d)
            hid = a.post_projection(last)[0]
            tok = d
        return torch.stack(drafts), g
