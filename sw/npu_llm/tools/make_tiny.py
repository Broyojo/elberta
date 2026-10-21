"""Make a tiny random-weight Qwen3.5 checkpoint for RTL simulation of the full inference engine.

Same architecture as Qwen3.5 (Gated DeltaNet + gated attention with partial mRoPE, SwiGLU MLP, tied LM
head), small enough that a decode step is a few million simulated cycles: 3 DeltaNet layers + 1 attention
layer, hidden 256, vocab 4096.  No tokenizer: drive npu-llm with --prompt-ids.

    python make_tiny.py <out_dir> [--seed 0]
    npu-llm-convert <out_dir> tiny.npullm --wtype q4 --no-mtp
"""
import argparse
import json
import os

import torch
from transformers import AutoConfig, AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--hidden", type=int, default=256)
ap.add_argument("--vocab", type=int, default=4096)
a = ap.parse_args()

text = dict(
    model_type="qwen3_5_text", architectures=["Qwen3_5ForCausalLM"], hidden_size=a.hidden, intermediate_size=2 * a.hidden,
    num_hidden_layers=4, layer_types=["linear_attention"] * 3 + ["full_attention"], full_attention_interval=4,
    num_attention_heads=a.hidden // 64, num_key_value_heads=max(1, a.hidden // 128), head_dim=64, attn_output_gate=True,
    linear_conv_kernel_dim=4, linear_key_head_dim=64, linear_num_key_heads=a.hidden // 64, linear_num_value_heads=a.hidden // 64,
    linear_value_head_dim=64, vocab_size=a.vocab, rms_norm_eps=1e-6, tie_word_embeddings=True, hidden_act="silu",
    max_position_embeddings=4096, mtp_num_hidden_layers=0, dtype="bfloat16",
    rope_parameters=dict(rope_type="default", rope_theta=10000000, partial_rotary_factor=0.25,
                         mrope_interleaved=True, mrope_section=[3, 3, 2]))
torch.manual_seed(a.seed)
cfg = AutoConfig.for_model(**text)
m = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
# default init (std 0.02) gives near-uniform logits; widen it so greedy decoding has clear winners
with torch.no_grad():
    for n, p in m.named_parameters():
        if p.dim() >= 2:
            p.mul_(4.0)
m.save_pretrained(a.out, safe_serialization=True)
json.dump(dict(text, note="random weights, seed %d" % a.seed), open(os.path.join(a.out, "tiny_config.json"), "w"), indent=1)
print("params", sum(p.numel() for p in m.parameters()), "->", a.out)
