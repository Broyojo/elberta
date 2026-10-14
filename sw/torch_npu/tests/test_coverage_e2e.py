"""Quick versions of the coverage sweep and of the end-to-end LLM test (no
downloads): a small OpInfo subset and a tiny randomly initialised Qwen3 model."""
import json
import os
import subprocess
import sys

import pytest
import torch

import torch_npu

HERE = os.path.dirname(os.path.abspath(__file__))


def test_opinfo_subset():
    ops = "add,mul,div,exp,softmax,log_softmax,sum,mean,amax,argmax,mm,bmm,matmul,nn.functional.linear,cat,where," \
          "nn.functional.layer_norm,nn.functional.embedding,index_select,nn.functional.scaled_dot_product_attention," \
          "sort,cumprod,nn.functional.conv2d,var,std,cumsum"
    out = os.path.join(HERE, "..", "reports", ".sweep_tmp", "pytest_subset.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out):
        os.remove(out)
    from torch.testing._internal.common_methods_invocations import op_db
    subprocess.check_call([sys.executable, os.path.join(HERE, "opinfo_sweep.py"), "--worker", "0", str(len(op_db)),
                           "--dtype", "float32", "--max-samples", "6", "--out", out, "--ops", ops])
    recs = [json.loads(l) for l in open(out) if '"start"' not in l]
    assert len(recs) >= 20
    bad = [(r["name"], r.get("reason")) for r in recs if r["status"] == "fail"]
    assert not bad, bad
    native = [r["name"] for r in recs if r["status"] in ("native", "mixed")]
    assert len(native) >= 15


def tiny_qwen3():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    cfg = Qwen3Config(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=32, max_position_embeddings=128,
                      tie_word_embeddings=False, attn_implementation="sdpa")
    torch.manual_seed(0)
    return Qwen3ForCausalLM(cfg).eval()


def test_tiny_llm_generate_npu_matches_cpu():
    pytest.importorskip("transformers")
    m = tiny_qwen3()
    ids = torch.tensor([[1, 5, 9, 17, 33, 65]])
    with torch.no_grad():
        ref = m.generate(ids, max_new_tokens=12, do_sample=False)
        m.to("npu")
        torch_npu.reset_stats()
        out = m.generate(ids.to("npu"), max_new_tokens=12, do_sample=False).cpu()
    assert torch.equal(out, ref), (out, ref)
    st = torch_npu.stats()
    for op in ("aten::mm", "aten::embedding", "aten::_scaled_dot_product_fused_attention_overrideable", "aten::mul"):
        assert op in st, op
    # W4A8
    with torch.no_grad():
        torch_npu.quantize_model_(m)
        torch_npu.reset_stats()
        q = m.generate(ids.to("npu"), max_new_tokens=12, do_sample=False).cpu()
    st = torch_npu.stats()
    assert st["npu::linear_w4a8"]["macs"] > 0
    assert q.shape == ref.shape
