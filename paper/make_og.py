"""Social preview card for the project page (1200 x 630, docs/static/img/og.png).
Run from the repo root with matplotlib: .venv/bin/python paper/make_og.py ROWS.json"""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "model"))
from compare import PLATFORMS, scaled_tps, usd_per_mtok  # noqa: E402
from dse import pareto  # noqa: E402

for f in glob.glob(os.path.expanduser("~/Library/Caches/TectonicProject.Tectonic/bundles/data/*/texgyreheros-*.otf")):
    font_manager.fontManager.addfont(f)
BG, INK, SUB, TEAL, COPPER, SAND, GRID = "#FBFBF8", "#16171A", "#5A5E66", "#1F6F68", "#B2702A", "#D6D1C5", "#E4E3DD"
plt.rcParams.update({"font.family": "TeX Gyre Heros", "text.color": INK})
NUM = json.load(open(os.path.join(ROOT, "paper/report_numbers.json")))

rows = [r for r in json.load(open(sys.argv[1])) if r["peak_w"] <= 25.0]
fig = plt.figure(figsize=(12, 6.3), dpi=100)
fig.patch.set_facecolor(BG)
fig.text(0.055, 0.86, "LOCAL AI SOC  ·  TECHNICAL REPORT", fontsize=15, color=SUB, fontweight="bold")
fig.text(0.055, 0.79, "An open RISC-V SoC\nfor low-cost local\nAI agents", fontsize=40, color=INK, fontweight="bold",
         linespacing=1.05, va="top")
a = NUM["q9"]["agents32"]
stats = [("$0.0055", "per million tokens,\n32 agents, Qwen3.5-9B"), ("32 × 44", "tokens/s; one\nagent alone 139"),
         ("58×", "below the cheapest\nlocal AI device")]
for i, (v, k) in enumerate(stats):
    x = 0.055 + i * 0.175
    fig.text(x, 0.30, v, fontsize=28, color=TEAL if i == 0 else INK, fontweight="bold")
    fig.text(x, 0.20, k, fontsize=12, color=SUB, linespacing=1.25, va="center")
fig.text(0.055, 0.075, "Boots Linux · runs Qwen3.5-9B on an FPGA token-exact · PyTorch on device  ·  broyojo.com/edge-llm-soc",
         fontsize=13, color=SUB)
ax = fig.add_axes([0.6, 0.2, 0.36, 0.62])
ax.set_facecolor(BG)
ax.scatter([r["tps_stream"] for r in rows[::25]], [r["usd_mtok"] for r in rows[::25]], s=2, color=SAND, alpha=0.8,
           linewidths=0, rasterized=True)
for n, c in (("N12", "#6B7A99"), ("N6", "#C9A27A"), ("N4", TEAL)):
    fr = pareto([r for r in rows if r["node"] == n], "tps_stream", "usd_mtok")
    ax.plot([p["tps_stream"] for p in fr], [p["usd_mtok"] for p in fr], "-", color=c, lw=2.4)
for p in PLATFORMS:
    t = scaled_tps(p, 4.46)
    ax.plot([t], [usd_per_mtok(p.price_usd, t, p.power_w)], "D", color=COPPER, ms=6)
ax.plot([a["tps_stream"]], [a["usd_mtok"]], "*", color=INK, ms=16, zorder=5)
ax.annotate("this chip", (a["tps_stream"], a["usd_mtok"]), xytext=(10, -16), textcoords="offset points", fontsize=13,
            color=INK)
ax.text(58, 0.33, "commercial devices", fontsize=12, color=COPPER)
ax.set_yscale("log")
ax.set_xlim(0, 210)
ax.set_ylim(2.5e-3, 6)
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(colors=SUB, labelsize=11, length=0)
ax.set_xlabel("tokens/s per agent", color=SUB, fontsize=12)
ax.set_ylabel("$ per million tokens", color=SUB, fontsize=12)
ax.grid(True, color=GRID, lw=0.8)
out = os.path.join(ROOT, "docs/static/img/og.png")
fig.savefig(out, dpi=100, facecolor=BG)
print("wrote", out)
