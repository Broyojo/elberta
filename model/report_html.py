"""Build the published project report (docs/report/index.html) from the
result files.  Charts are inline SVG with hover tooltips; colors and type are
CSS tokens with light/dark variants.  Re-run whenever results change."""
import html
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
from dse import pareto  # noqa: E402

MODELS = [("qwen3.5-9b", "Qwen3.5-9B", "runs_dse_qwen9b.json"), ("qwen3.5-4b", "Qwen3.5-4B", "runs_dse_qwen3.5-4b.json"),
          ("gemma-4-12b", "Gemma-4-12B", "runs_dse_gemma-4-12b.json"), ("qwen3-8b", "Qwen3-8B (dense)", "runs_dse_qwen3-8b.json"),
          ("qwen3.5-2b", "Qwen3.5-2B", "runs_dse_qwen3.5-2b.json")]
NODE_SERIES = ["N6", "N12", "N4"]  # fixed categorical order (slots 1..3)


def load(p, default=None):
    try:
        return json.load(open(p))
    except Exception:
        return default


def esc(x):
    return html.escape(str(x))


def fmt_usd(x):
    if x >= 1:
        return f"${x:.2f}"
    if x >= 0.1:
        return f"${x:.3f}"
    return f"${x:.4f}"


# ------------------------------------------------------------------ chart --
def pareto_svg(model_key, label, rows, commercial):
    """Log-y scatter of the design cloud + per-node frontiers + commercial devices."""
    W, H = 760, 420
    L, R, T, B = 64, 18, 18, 52
    pts = [r for r in rows if r["usd_mtok"] > 0]
    cloud = pts[:: max(1, len(pts) // 900)]
    xs = [r["tps_stream"] for r in pts] + [c["tps"] for c in commercial]
    ys = [r["usd_mtok"] for r in pts] + [c["usd_mtok"] for c in commercial]
    xmax = max(xs) * 1.05
    ylo, yhi = math.log10(min(ys) * 0.8), math.log10(max(ys) * 1.25)

    def X(v):
        return L + (W - L - R) * v / xmax

    def Y(v):
        return T + (H - T - B) * (1 - (math.log10(v) - ylo) / (yhi - ylo))

    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="{esc(label)} cost versus speed frontier">']
    # grid + axes
    for d in range(math.floor(ylo), math.ceil(yhi) + 1):
        for m in (1, 2, 5):
            v = m * 10 ** d
            if ylo <= math.log10(v) <= yhi:
                y = Y(v)
                out.append(f'<line x1="{L}" x2="{W - R}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
                out.append(f'<text x="{L - 8}" y="{y + 4:.1f}" class="tick" text-anchor="end">{esc(fmt_usd(v))}</text>')
    step = 20 if xmax < 150 else 50 if xmax < 400 else 100
    v = 0
    while v <= xmax:
        x = X(v)
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{T}" y2="{H - B}" class="grid"/>')
        out.append(f'<text x="{x:.1f}" y="{H - B + 18}" class="tick" text-anchor="middle">{v}</text>')
        v += step
    out.append(f'<text x="{(L + W - R) / 2:.0f}" y="{H - 10}" class="axis" text-anchor="middle">tokens/s seen by one agent</text>')
    out.append(f'<text transform="translate(16,{(T + H - B) / 2:.0f}) rotate(-90)" class="axis" text-anchor="middle">$ per million tokens (log)</text>')
    # cloud
    for r in cloud:
        out.append(f'<circle cx="{X(r["tps_stream"]):.1f}" cy="{Y(r["usd_mtok"]):.1f}" r="1.6" class="cloud"/>')
    # frontiers
    for si, node in enumerate(NODE_SERIES):
        np_ = [r for r in pts if r["node"] == node]
        if not np_:
            continue
        fr = sorted(pareto(np_, "tps_stream", "usd_mtok"), key=lambda r: r["tps_stream"])
        d = " ".join(f'{"M" if i == 0 else "L"}{X(r["tps_stream"]):.1f},{Y(r["usd_mtok"]):.1f}' for i, r in enumerate(fr))
        out.append(f'<path d="{d}" class="line s{si + 1}"/>')
        for r in fr:
            tip = (f'{node} · {r["mxu"]} MXU · {r["vxu"]} VXU lanes · {r["bus"]}-bit LPDDR5X-{r["mtps"]} · {r["gb"]:g} GB'
                   f'|batch {r["B"]}, {r["k"]} draft tokens|{r["tps_stream"]:.0f} tok/s per agent, {r["tps_total"]:.0f} total'
                   f'|{fmt_usd(r["usd_mtok"])} /Mtok · {r["j_tok"]:.3f} J/token')
            out.append(f'<circle cx="{X(r["tps_stream"]):.1f}" cy="{Y(r["usd_mtok"]):.1f}" r="4.5" class="pt s{si + 1}" data-tip="{esc(tip)}"/>')
    # commercial devices
    for c in commercial:
        x, y = X(c["tps"]), Y(c["usd_mtok"])
        tip = f'{c["name"]}|retail ${c["price"]:.0f}, batch 1|{c["tps"]:.1f} tok/s · {fmt_usd(c["usd_mtok"])} /Mtok · {c["j_tok"]:.2f} J/token'
        out.append(f'<rect x="{x - 4.5:.1f}" y="{y - 4.5:.1f}" width="9" height="9" transform="rotate(45 {x:.1f} {y:.1f})" class="dev" data-tip="{esc(tip)}"/>')
    out.append("</svg>")
    return "\n".join(out)


def legend():
    items = [f'<span class="key"><i class="sw s{i + 1}"></i>{n} frontier</span>' for i, n in enumerate(NODE_SERIES)]
    items.append('<span class="key"><i class="sw dev"></i>Commercial edge devices (batch 1, retail price)</span>')
    items.append('<span class="key"><i class="sw cloud"></i>All evaluated design points</span>')
    return '<div class="legend">' + "".join(items) + "</div>"


# ------------------------------------------------------------------ page ---
def build():
    studies = {k: load(os.path.join(ROOT, "docs", "results", f"study_{k}.json")) for k, _, _ in MODELS}
    tabs, panels = [], []
    for i, (key, label, runs) in enumerate(MODELS):
        rows = load(os.path.join(HERE, runs), [])
        if not rows:
            continue
        st = studies.get(key) or {}
        comm = st.get("commercial", [])
        tabs.append(f'<button class="tab" role="tab" id="tab-{key}" aria-controls="p-{key}" aria-selected="{"true" if i == 0 else "false"}" data-k="{key}">{esc(label)}</button>')
        panels.append(f'<div class="panel" id="p-{key}" role="tabpanel" {"" if i == 0 else "hidden"}>{pareto_svg(key, label, rows, comm)}</div>')
    css = open(os.path.join(HERE, "report_style.css")).read()
    js = open(os.path.join(HERE, "report_script.js")).read()
    body = open(os.path.join(HERE, "report_body.html")).read()
    body = body.replace("{{TABS}}", "".join(tabs)).replace("{{PANELS}}", "".join(panels)).replace("{{LEGEND}}", legend())
    body = body.replace("{{TABLES}}", tables(studies))
    st = studies.get("qwen3.5-9b") or {}
    pk = st.get("picks", {})
    one, many = pk.get("single_stream_fast"), pk.get("multi_agent_30")
    spec = {
        "SPEC_TPS1": f'{one["design"]["tps_stream"]:.0f} tok/s' if one else "pending",
        "SPEC_TPS1_S": f'{fmt_usd(one["design"]["usd_mtok"])} per million tokens, {one["design"]["j_tok"]:.2f} J/token' if one else "",
        "SPEC_TPSN": f'{many["design"]["tps_total"]:.0f} tok/s' if many else "pending",
        "SPEC_TPSN_S": (f'{many["design"]["B"]} agents × {many["design"]["tps_stream"]:.0f} tok/s, '
                        f'{fmt_usd(many["design"]["usd_mtok"])}/Mtok, {many["design"]["j_tok"]:.3f} J/token') if many else "",
        "SPEC_BOM": f'${many["capex"]:.0f}' if many else "pending",
        "SPEC_BOM_S": (f'{many["die_mm2"]:.0f} mm² {many["design"]["node"]} die; DRAM ${many["bom"]["dram"]:.0f} at $15/GB') if many else "",
        "SPEC_NOTE": "Throughput figures come from the calibrated performance model (validated against RTL within 3–14 %); see Method.",
    }
    for k, v in spec.items():
        body = body.replace("{{" + k + "}}", esc(v))
    for k in ("SILICON", "VERIFY", "SOFTWARE", "METHOD"):
        p = os.path.join(HERE, f"report_{k.lower()}.html")
        body = body.replace("{{" + k + "}}", open(p).read() if os.path.exists(p) else f'<h2>{k.title()}</h2><p class="note">pending</p>')
    page = f"""<title>Edge LLM SoC</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Archivo:wght@500;700;800&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>{css}</style>
{body}
<div id="tip" role="tooltip" hidden></div>
<script>{js}</script>
"""
    os.makedirs(os.path.join(ROOT, "docs", "report"), exist_ok=True)
    open(os.path.join(ROOT, "docs", "report", "index.html"), "w").write(page)
    print("wrote docs/report/index.html", len(page) // 1024, "KB")


def tables(studies):
    out = []
    st = studies.get("qwen3.5-9b")
    if st:
        rows = []
        names = {"single_stream_fast": "One agent, fastest", "single_stream_60": "One agent, cheapest at 60 tok/s",
                 "multi_agent_60": "Many agents, 60 tok/s each", "multi_agent_30": "Many agents, 30 tok/s each"}
        for k, v in st["picks"].items():
            d = v["design"]
            rows.append(f'<tr><th scope="row">{esc(names.get(k, k))}</th><td>{d["node"]}</td><td>{d["mxu"]}</td><td>{d["vxu"]}</td>'
                        f'<td>{d["bus"]}-bit · {d["gb"]:g} GB</td><td>{d["B"]}</td><td>{d["k"]}</td><td class="n">{d["tps_stream"]:.0f}</td>'
                        f'<td class="n">{d["tps_total"]:.0f}</td><td class="n">{fmt_usd(d["usd_mtok"])}</td><td class="n">{d["j_tok"]:.3f}</td>'
                        f'<td class="n">{v["die_mm2"]:.0f}</td><td class="n">${v["capex"]:.0f}</td><td class="n">{v["task"]["task_s"]:.1f} s</td></tr>')
        out.append('<div class="tablewrap"><table><thead><tr><th>Operating point (Qwen3.5-9B)</th><th>Node</th><th>MXU</th><th>VXU lanes</th>'
                   '<th>Memory</th><th>Batch</th><th>Drafts</th><th>tok/s per agent</th><th>tok/s total</th><th>$/Mtok</th><th>J/token</th>'
                   '<th>Die mm²</th><th>BOM</th><th>Agent task</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table></div>")
        srows = "".join(f'<tr><th scope="row">{esc(c["case"])}</th><td class="n">${c["capex"]:.0f}</td><td class="n">{fmt_usd(c["usd_mtok"])}</td>'
                        f'<td class="n">{c["tps"]:.0f}</td><td>{c["B"]}</td><td>{c["k"]}</td></tr>' for c in st.get("sensitivity", []))
        out.append('<h3>Sensitivity of the multi-agent design point</h3><div class="tablewrap"><table><thead><tr><th>Assumption</th><th>BOM</th>'
                   '<th>$/Mtok</th><th>tok/s per agent</th><th>Batch</th><th>Drafts</th></tr></thead><tbody>' + srows + "</tbody></table></div>")
    return "\n".join(out)


if __name__ == "__main__":
    build()
