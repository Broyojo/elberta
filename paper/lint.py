"""Lint the prose of paper.tex with Vale, skipping the TikZ figure, tables, and bibliography."""
import json, re, subprocess, sys

src = open("paper.tex").read().splitlines()
skip, inside = set(), False
for i, l in enumerate(src, 1):
    if re.search(r"\\begin\{(tikzpicture|tabular|thebibliography|lstlisting)\}", l):
        inside = True
    if inside or l.lstrip().startswith("%") or (l.startswith("\\") and not l.startswith("\\textbf")):
        skip.add(i)
    if re.search(r"\\end\{(tikzpicture|tabular|thebibliography|lstlisting)\}", l):
        inside = False
out = subprocess.run(["vale", "--output=JSON", "paper.tex"], capture_output=True, text=True).stdout
alerts = sorted((a for v in json.loads(out).values() for a in v if a["Line"] not in skip), key=lambda a: a["Line"])
for a in alerts:
    print(f'{a["Line"]:4d}  {a["Severity"]:8s} {a["Check"]:18s} {a["Match"]!r:16s} {src[a["Line"]-1].strip()[:70]}')
print(len(alerts), "alerts")
sys.exit(1 if any(a["Severity"] == "error" for a in alerts) else 0)
