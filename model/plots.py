"""Pareto-frontier figures for the reports (static PNG; the published report
re-draws them as interactive SVG).  Palette: reference categorical slots 1-3
(blue, orange, aqua) for <= 3 node series; neutral gray for the design cloud."""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from compare import PLATFORMS, scaled_tps, usd_per_mtok  # noqa: E402
from dse import pareto  # noqa: E402

SERIES = {"N4": "#2a78d6", "N6": "#eb6834", "N12": "#1baf7a"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"


def style(ax, xlabel, ylabel, title):
    ax.set_facecolor(SURF)
    ax.grid(True, color=GRID, linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_xlabel(xlabel, color=INK2, fontsize=10)
    ax.set_ylabel(ylabel, color=INK2, fontsize=10)
    ax.set_title(title, color=INK, fontsize=12, loc="left")


def main(rows_path, out_prefix, target_gb=4.46, model_name="Qwen3.5-9B"):
    rows = json.load(open(rows_path))
    for ykey, ylabel, fname in [("usd_mtok", "$ per million generated tokens (log)", "pareto_cost"),
                                ("j_tok", "Energy per token, J (log)", "pareto_energy")]:
        fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
        fig.patch.set_facecolor(SURF)
        ax.scatter([r["tps_stream"] for r in rows], [r[ykey] for r in rows], s=4, color="#c3c2b7", alpha=0.35,
                   linewidths=0, label="all design points")
        for node, col in SERIES.items():
            pts = [r for r in rows if r["node"] == node]
            if not pts:
                continue
            fr = pareto(pts, "tps_stream", ykey)
            ax.plot([p["tps_stream"] for p in fr], [p[ykey] for p in fr], "-o", color=col, lw=2, ms=4,
                    label=f"{node} Pareto frontier")
        if ykey == "usd_mtok":
            placed = []
            for p in sorted(PLATFORMS, key=lambda p: -usd_per_mtok(p.price_usd, scaled_tps(p, target_gb), p.power_w)):
                t = scaled_tps(p, target_gb)
                y = usd_per_mtok(p.price_usd, t, p.power_w)
                ax.plot([t], [y], marker="D", color=INK2, ms=6, ls="none")
                dy = 4  # push labels of nearby devices apart (offset points; log-y so compare ratios)
                for pt, py, pdy in placed:
                    if abs(pt - t) < 8 and abs(py / y - 1) < 0.25 and abs(pdy - dy) < 9:
                        dy = pdy - 10
                placed.append((t, y, dy))
                ax.annotate(p.name.replace("NVIDIA ", "").replace("Apple ", ""), (t, y), textcoords="offset points",
                            xytext=(6, dy), fontsize=7, color=INK2)
        else:
            for p in PLATFORMS:
                t = scaled_tps(p, target_gb)
                ax.plot([t], [p.power_w / t], marker="D", color=INK2, ms=6, ls="none")
                ax.annotate(p.name.replace("NVIDIA ", "").replace("Apple ", ""), (t, p.power_w / t),
                            textcoords="offset points", xytext=(6, 4), fontsize=7, color=INK2)
        ax.plot([], [], marker="D", color=INK2, ls="none", label="commercial devices (retail, batch 1)")
        ax.set_yscale("log")
        style(ax, "Decode speed seen by one agent (tokens/s per stream)", ylabel,
              f"{model_name}: cost/energy vs latency frontier")
        leg = ax.legend(frameon=False, fontsize=8, loc="upper right")
        for t in leg.get_texts():
            t.set_color(INK2)
        fig.tight_layout()
        fig.savefig(f"{out_prefix}_{fname}.png")
        plt.close(fig)
        print("wrote", f"{out_prefix}_{fname}.png")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
