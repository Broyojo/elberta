#!/usr/bin/env python3
"""Rescale the time values of a SAIF file (DURATION, T0, T1, TX, TZ, TB) by a factor, keeping toggle counts: an RTL
simulation clocked at 500 MHz annotated onto a design signed off at 1 GHz has the same toggles per cycle in half the time.
   saif_scale.py <in.saif> <out.saif> <factor>"""
import re, sys

src, dst, f = sys.argv[1], sys.argv[2], float(sys.argv[3])
pat = re.compile(r"\((DURATION|T0|T1|TX|TZ|TB)\s+([0-9.eE+-]+)\)")


def sub(m):
    v = float(m.group(2)) * f
    return f"({m.group(1)} {v:.0f})" if m.group(1) != "DURATION" else f"({m.group(1)} {v:.2f})"


with open(src) as a, open(dst, "w") as b:
    for line in a:
        b.write(pat.sub(sub, line) if "(" in line else line)
