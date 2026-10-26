"""ISA constants, parsed from the canonical C header so they can never drift."""
import os
import re

_HDR = os.path.join(os.path.dirname(__file__), "..", "..", "..", "npu", "include", "npu_isa.h")


def _parse(path):
    txt = open(path).read()
    txt = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
    out = {}
    for body in re.findall(r"enum\s+\w+\s*\{(.*?)\}", txt, flags=re.S):
        val = -1
        for item in body.split(","):
            item = item.strip()
            if not item:
                continue
            m = re.match(r"(\w+)\s*(?:=\s*(.+))?$", item)
            name, expr = m.group(1), m.group(2)
            val = eval(expr, {}, out) if expr else val + 1
            out[name] = val
    for name, v in re.findall(r"#define\s+(NPU_\w+)\s+(0x[0-9a-fA-F]+|\d+)", txt):
        out[name] = int(v, 0)
    return out


CONSTS = _parse(_HDR)
globals().update(CONSTS)
__all__ = list(CONSTS)
