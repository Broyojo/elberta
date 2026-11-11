"""Figures of the tech report (run from the repo root with matplotlib: .venv/bin/python paper/make_figs.py ROWS.json).

ROWS.json: the design points of `model/dse.py --model qwen3.5-9b --alpha 0.875 --out ROWS.json`.  Also reads
paper/report_numbers.json (paper/report_numbers.py) and the board comparisons docs/results/fpga/model_vs_fpga_*.json.  Writes
paper/fig_pareto.pdf, fig_step.pdf, fig_board.pdf and PNG copies for the project page (docs/static/img/)."""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "model"))
from compare import PLATFORMS, scaled_tps, usd_per_mtok  # noqa: E402
from dse import pareto  # noqa: E402

for f in glob.glob(os.path.expanduser("~/Library/Caches/TectonicProject.Tectonic/bundles/data/*/texgyreheros-*.otf")):
    font_manager.fontManager.addfont(f)
INK, SUB, EDGE, GRID, CLOUD = "#2B2925", "#6F6A62", "#B9B3A8", "#ECE8E1", "#D9D3C7"
ACCENT = "#2E6B66"
SER = {"N4": "#2E6B66", "N6": "#C2873A", "N12": "#7A8AA6"}
NM = {"N4": "4 nm", "N6": "6 nm", "N12": "12 nm"}
plt.rcParams.update({"font.family": "TeX Gyre Heros", "mathtext.fontset": "custom", "mathtext.rm": "TeX Gyre Heros",
                     "font.size": 6.5, "pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK,
                     "axes.edgecolor": EDGE, "axes.linewidth": 0.5, "xtick.color": SUB, "ytick.color": SUB,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "ytick.minor.width": 0.4})
OUT = os.path.join(ROOT, "paper")
IMG = os.path.join(ROOT, "docs/static/img")
os.makedirs(IMG, exist_ok=True)
NUM = json.load(open(os.path.join(OUT, "report_numbers.json")))


def save(fig, name):
    fig.savefig(os.path.join(OUT, f"{name}.pdf"), dpi=300)
    fig.savefig(os.path.join(IMG, f"{name}.png"), dpi=300)
    plt.close(fig)
    print("wrote", name)


def clean(ax):
    ax.grid(True, color=GRID, lw=0.4)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig_pareto(rows_path):
    rows = [r for r in json.load(open(rows_path)) if r["peak_w"] <= 25.0]  # the 25 W budget of model/study.py
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    ax.scatter([r["tps_stream"] for r in rows], [r["usd_mtok"] for r in rows], s=1.2, color=CLOUD, alpha=0.3,
               linewidths=0, rasterized=True, label="design points")
    for n, c in SER.items():
        fr = pareto([r for r in rows if r["node"] == n], "tps_stream", "usd_mtok")
        ax.plot([p["tps_stream"] for p in fr], [p["usd_mtok"] for p in fr], "-o", color=c, lw=1.0, ms=1.6,
                label=f"{NM[n]} frontier")
    offs = {"Rockchip RK3588 SBC": (-3, -9), "NVIDIA Jetson Orin Nano Super": (5, -2), "Apple Mac mini M4 (16GB)": (-13, -2),
            "Apple Mac mini M4 Pro (24GB)": (-18, 0), "Apple Mac mini M5 Pro (24GB)": (4, -3),
            "NVIDIA Jetson AGX Thor": (-29, -1), "NVIDIA DGX Spark (128GB)": (4, -3),
            "NVIDIA RTX Spark laptop": (4, -2), "AMD Strix Halo (Framework 128GB)": (-29, 2)}
    short = {"Rockchip RK3588 SBC": "RK3588", "NVIDIA Jetson Orin Nano Super": "Orin Nano Super",
             "Apple Mac mini M4 (16GB)": "M4", "Apple Mac mini M4 Pro (24GB)": "M4 Pro",
             "Apple Mac mini M5 Pro (24GB)": "M5 Pro", "NVIDIA Jetson AGX Thor": "AGX Thor",
             "NVIDIA DGX Spark (128GB)": "DGX Spark", "NVIDIA RTX Spark laptop": "RTX Spark",
             "AMD Strix Halo (Framework 128GB)": "Strix Halo"}
    NAMED = {"NVIDIA Jetson Orin Nano Super": (5, -3), "NVIDIA DGX Spark (128GB)": (5, -2), "Apple Mac mini M5 Pro (24GB)": (5, -3)}
    for p in PLATFORMS:
        if p.name == "Apple Mac mini M4 (16GB)":
            continue  # measured below; the estimate (within 10 % of it) is checked in the text
        t = scaled_tps(p, 4.46)
        y = usd_per_mtok(p.price_usd, t, p.power_w)
        ax.plot([t], [y], "D", color="#4A4640", ms=2.4)
        if p.name in NAMED:   # the rest stay unlabelled diamonds, under "commercial, estimated" in the legend
            ax.annotate(short[p.name], (t, y), textcoords="offset points", xytext=NAMED[p.name], fontsize=5.4, color=SUB)
    ax.plot([], [], "D", color="#4A4640", ms=2.4, ls="none", label="commercial, estimated")
    # measured on our hardware (model/bench): one point per number of agents, 1 to 32
    for dev, c, lab, at, off in (("RTX 4090 PC", "#A23B2A", "RTX 4090 PC", 2, (6, 2)),
                                 ("Mac mini M4 (16GB)", "#3E6A9E", "M4 Mac mini", -1, (5, -4))):
        pts = NUM["measured_9b"][dev]
        ax.plot([d["tps_per_agent"] for d in pts], [d["usd_mtok"] for d in pts], "--D", color=c, lw=0.7, ms=2.4, zorder=4)
        p = pts[at]
        ax.annotate(lab, (p["tps_per_agent"], p["usd_mtok"]), textcoords="offset points", xytext=off, fontsize=5.4,
                    color=c)
        ends = ((pts[0], "1", (-9, 3)), (pts[-1], "32", (-4, -8))) if at == 2 else ((pts[-1], "32", (-4, -8)),)
        for d, txt, o in ends:
            ax.annotate(txt, (d["tps_per_agent"], d["usd_mtok"]), textcoords="offset points", xytext=o, fontsize=5.0,
                        color=c)
    ax.plot([], [], "--D", color="#A23B2A", lw=0.7, ms=2.4, label="measured, 1-32 agents")
    a = NUM["q9"]["agents32"]
    ax.plot([a["tps_stream"]], [a["usd_mtok"]], "*", color=INK, ms=6, zorder=5)
    ax.annotate("Elberta, 32 agents", (a["tps_stream"], a["usd_mtok"]), textcoords="offset points", xytext=(5, -6),
                fontsize=5.5)
    o = NUM["q9"]["one_agent"]
    ax.plot([o["tps_stream"]], [o["usd_mtok"]], "*", color=INK, ms=6, zorder=5)
    ax.annotate("one agent", (o["tps_stream"], o["usd_mtok"]), textcoords="offset points", xytext=(-8, -10), fontsize=5.5)
    ax.set_yscale("log")
    ax.set_xlim(0, 215)
    ax.set_ylim(2e-3, 5)
    ax.set_xlabel("Decode speed per agent (tokens/s)")
    ax.set_ylabel("\\$ per million tokens")
    clean(ax)
    ax.yaxis.set_minor_locator(NullLocator())
    leg = ax.legend(frameon=False, fontsize=5.2, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
                    handlelength=1.5, columnspacing=1.0, borderaxespad=0.1)
    leg.legend_handles[0].set_sizes([10])
    leg.legend_handles[0].set_alpha(1)
    fig.tight_layout(pad=0.2)
    save(fig, "fig_pareto")


def fig_step():
    """Where the time of one 32-agent speculative step goes: one bar per part, longest first, labelled directly."""
    b = NUM["q9"]["step_breakdown_ms"]
    parts = sorted(b.items(), key=lambda kv: kv[1])          # bottom to top: shortest first, so the longest is on top
    total = sum(b.values())
    fig, ax = plt.subplots(figsize=(3.45, 1.45))
    y = range(len(parts))
    ax.barh(list(y), [v for _, v in parts], height=0.62, color=[ACCENT if v >= 10 else "#9DB9B4" for _, v in parts], linewidth=0)
    for i, (name, v) in enumerate(parts):
        ax.text(v + 0.4, i, f"{v:.1f} ms", va="center", ha="left", fontsize=5.6, color=INK)
    ax.set_yticks(list(y)); ax.set_yticklabels([n[0].upper() + n[1:] for n, _ in parts], fontsize=5.8, color=INK)
    ax.set_xlim(0, max(b.values()) * 1.18)
    ax.set_xlabel(f"Milliseconds of a {total:.1f} ms step", fontsize=6.2)
    ax.tick_params(axis="x", labelsize=5.6, length=2)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.grid(True, axis="x", color=GRID, lw=0.4); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(pad=0.2)
    fig.subplots_adjust(left=0.25)    # room for the longest part name
    save(fig, "fig_step")


def fig_board():
    runs = []
    labels = {"v16b23": "k = 2", "v16b24": "k = 1, 4", "v17b25": "k = 3, one and two VXU engines"}
    for tag, lab in labels.items():
        for r in json.load(open(os.path.join(ROOT, f"docs/results/fpga/model_vs_fpga_{tag}.json"))):
            runs.append((lab, r["B"], r["measured_mcycles_per_step"], r["model_mcycles_per_step"]))
    fig, ax = plt.subplots(figsize=(3.45, 1.5))
    mk = {"k = 2": ("o", "#7A8AA6"), "k = 1, 4": ("s", "#C2873A"), "k = 3, one and two VXU engines": ("D", ACCENT)}
    for lab, (m, c) in mk.items():
        pts = [r for r in runs if r[0] == lab]
        ax.scatter([p[2] for p in pts], [100 * (p[3] / p[2] - 1) for p in pts], marker=m, s=9, color=c, label=lab,
                   linewidths=0, zorder=3)
    ax.axhline(0, color=EDGE, lw=0.5)
    ax.set_xscale("log")
    from matplotlib.ticker import FixedLocator, FixedFormatter
    ticks = [400, 600, 1000, 2000, 4000]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{t:,}" for t in ticks]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(-9, 2)
    ax.set_xlabel("Measured NPU cycles per decode step (millions), FPGA board")
    ax.set_ylabel("Model error (%)")
    clean(ax)
    ax.legend(frameon=False, fontsize=5.4, loc="upper center", ncol=3, handletextpad=0.2, columnspacing=1.0)
    fig.tight_layout(pad=0.2)
    save(fig, "fig_board")


if __name__ == "__main__":
    fig_step()
    fig_board()
    if len(sys.argv) > 1:
        fig_pareto(sys.argv[1])
