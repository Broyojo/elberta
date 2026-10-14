"""Quick per-config KLD check on the first few windows against a saved fp32 baseline."""
import sys

import torch

from common import CACHE, load_tokenizer, log, setup_threads, wikitext_ids
from run_ppl import build, eval_ppl

model_name, nbase, nwin = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
setup_threads(int(sys.argv[4]))
tok = load_tokenizer(model_name)
ids = wikitext_ids(tok)
base = torch.load(f"{CACHE}/base_top32_{model_name}_{nbase}.pt")
calib = None
for c in sys.argv[5:]:
    if "gptq" in c or "search" in c:
        calib = calib or torch.load(f"{CACHE}/{model_name}_calib.pt")
    model, _ = build(model_name, c, calib)
    ppl, nll, cnt, kls, agree = eval_ppl(model, tok, ids, nwin, base=base, log_every=100)
    log(f"DEBUG {model_name} {c}: ppl={ppl:.3f} kld={sum(kls) / sum(cnt):.5f} top1={sum(agree) / sum(cnt):.4f}")
    del model
