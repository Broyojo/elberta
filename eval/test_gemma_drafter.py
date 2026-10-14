"""Smoke test of the Gemma 4 assistant drafter emulation on one chat transcript."""
import sys

import torch

from common import agentic_convs, load_model, load_tokenizer, render_messages, setup_threads
from gemma_drafter import GemmaDrafter

setup_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
name = "gemma4-12b"
tok = load_tokenizer(name)
model = load_model(name)
c = agentic_convs("glaive", 300, seed=11)[0]
ids = torch.tensor(tok(render_messages(tok, c), add_special_tokens=False).input_ids[:400])
for src in ("pre", "post"):
    d = GemmaDrafter(model, name, hidden_source=src)
    fwd = d.main_forward(ids)
    dr, g = d.draft_chain(ids, k=2, fwd=fwd)
    L = len(ids) - 2
    a1 = (dr[0, :L] == g[1:L + 1]).float().mean().item()
    a1x = (dr[0, :L] == ids[2:L + 2]).float().mean().item()
    print(f"hidden={src}: alpha1 vs main greedy={a1:.3f}  vs text={a1x:.3f}  main top1 vs text={(g[:-1] == ids[1:]).float().mean():.3f}", flush=True)
