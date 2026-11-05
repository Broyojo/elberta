"""Turn npu-llm's NL_STEP_LOG output into per-token text pieces for the project-page demo.

Run where the Qwen3.5 tokenizer is available:
  python paper/demo/decode.py TOKENIZER PROMPTS.txt demo_b32.json demo_b1.json > paper/demo/pieces.json
Each step log is {"B", "k", "steps": [[tokens gained per sequence] per verify step], "ids": [[token ids] per sequence]}."""
import json
import sys

from transformers import AutoTokenizer


def pieces(tok, ids):
    """Text each token adds, by incremental decoding (keeps multi-byte characters whole)."""
    eos = set(tok.all_special_ids)
    out, prev, kept = [], "", []
    for t in ids:
        if t in eos:
            break
        kept.append(t)
        s = tok.decode(kept, skip_special_tokens=True)
        if s.endswith("�"):  # incomplete UTF-8: attach to the next token
            out.append("")
            continue
        out.append(s[len(prev):])
        prev = s
    return out


def main(tok_path, prompts_path, *logs):
    tok = AutoTokenizer.from_pretrained(tok_path)
    prompts = [l.rstrip("\n") for l in open(prompts_path) if l.strip()]
    runs = []
    for p in logs:
        L = json.load(open(p))
        runs.append(dict(B=L["B"], k=L["k"], steps=L["steps"], prompts=prompts[:L["B"]],
                         pieces=[pieces(tok, ids) for ids in L["ids"]]))
    json.dump(runs, sys.stdout, ensure_ascii=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
