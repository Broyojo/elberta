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
    L, R, T, B = 78, 18, 18, 52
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
                out.append(f'<text x="{L - 8}" y="{y + 4:.1f}" class="tick" text-anchor="end">${v:g}</text>')
    step = 20 if xmax < 150 else 50 if xmax < 400 else 100
    v = 0
    while v <= xmax:
        x = X(v)
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{T}" y2="{H - B}" class="grid"/>')
        out.append(f'<text x="{x:.1f}" y="{H - B + 18}" class="tick" text-anchor="middle">{v}</text>')
        v += step
    out.append(f'<text x="{(L + W - R) / 2:.0f}" y="{H - 10}" class="axis" text-anchor="middle">tokens/s seen by one agent</text>')
    out.append(f'<text transform="translate(14,{(T + H - B) / 2:.0f}) rotate(-90)" class="axis" text-anchor="middle">$ per million tokens (log)</text>')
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
    # commercial devices, direct-labelled; each label takes the first candidate spot that clears
    # every marker and every label placed so far
    marks = [(X(c["tps"]), Y(c["usd_mtok"])) for c in commercial]
    boxes = []

    def hits(b):
        x0, y0, x1, y1 = b
        if x0 < L or x1 > W - R or y0 < T or y1 > H - B:
            return True
        if any(not (x1 < mx - 6 or x0 > mx + 6 or y1 < my - 6 or y0 > my + 6) for mx, my in marks):
            return True
        return any(not (x1 < a0 or x0 > a1 or y1 < b0 or y0 > b1) for a0, b0, a1, b1 in boxes)

    for c in sorted(commercial, key=lambda c: Y(c["usd_mtok"])):
        x, y = X(c["tps"]), Y(c["usd_mtok"])
        tip = f'{c["name"]}|retail ${c["price"]:.0f}, batch 1|{c["tps"]:.1f} tok/s · {fmt_usd(c["usd_mtok"])} /Mtok · {c["j_tok"]:.2f} J/token'
        out.append(f'<rect x="{x - 4.5:.1f}" y="{y - 4.5:.1f}" width="9" height="9" transform="rotate(45 {x:.1f} {y:.1f})" class="dev" data-tip="{esc(tip)}"/>')
        name = c["name"].replace("NVIDIA ", "").replace("Apple ", "").replace("AMD ", "").replace("Rockchip ", "")
        w = 6.2 * len(name)
        cands = [(x + 9, y + 4, "start"), (x - 9, y + 4, "end"), (x + 7, y + 18, "start"), (x + 7, y - 10, "start"),
                 (x - 7, y + 18, "end"), (x - 7, y - 10, "end"), (x + 7, y + 31, "start"), (x + 7, y - 23, "start")]
        for lx, ly, anchor in cands:
            b = (lx, ly - 10, lx + w, ly + 2) if anchor == "start" else (lx - w, ly - 10, lx, ly + 2)
            if not hits(b):
                break
        else:
            lx, ly, anchor = cands[0]
            b = (lx, ly - 10, lx + w, ly + 2)
        boxes.append(b)
        out.append(f'<text x="{lx:.1f}" y="{ly:.1f}" class="devlab" text-anchor="{anchor}">{esc(name)}</text>')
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
    # headline SoC = the cheapest-per-token multi-agent design; its batch-1 speed comes from the same hardware
    solo = None
    if many:
        d = many["design"]
        same = [r for r in load(os.path.join(HERE, MODELS[0][2]), []) if r["B"] == 1 and all(
            r[k] == d[k] for k in ("node", "mxu", "vxu", "spm", "bus", "mtps", "gb"))]
        solo = max(same, key=lambda r: r["tps_stream"]) if same else None
    spec = {
        "SPEC_MEM": f'{many["design"]["gb"]:g} GB · {many["design"]["bus"] * many["design"]["mtps"] / 8e3:.0f} GB/s' if many else "pending",
        "SPEC_MEM_S": f'{many["design"]["bus"]}-bit LPDDR5X-{many["design"]["mtps"]}, shared by CPU and NPU' if many else "",
        "SPEC_TPS1": f'{solo["tps_stream"]:.0f} tok/s' if solo else "pending",
        "SPEC_TPS1_S": f'{fmt_usd(solo["usd_mtok"])} per million tokens, {solo["j_tok"]:.2f} J/token, {solo["k"]} draft tokens' if solo else "",
        "SPEC_TPSN": f'{many["design"]["tps_total"]:.0f} tok/s' if many else "pending",
        "SPEC_TPSN_S": (f'{many["design"]["B"]} agents × {many["design"]["tps_stream"]:.0f} tok/s, '
                        f'{fmt_usd(many["design"]["usd_mtok"])}/Mtok, {many["design"]["j_tok"]:.3f} J/token') if many else "",
        "SPEC_BOM": f'${many["capex"]:.0f}' if many else "pending",
        "SPEC_BOM_S": (f'{many["die_mm2"]:.0f} mm² {many["design"]["node"]} die, {many["design"]["mxu"]} MXU, {many["design"]["vxu"]} VXU lanes; '
                       f'DRAM ${many["bom"]["dram"]:.0f} at $15/GB') if many else "",
        "SPEC_NOTE": ("Speeds and costs come from the performance model, calibrated on our RTL, synthesis and the FPGA prototype (decode within 6 % of the board's measured cycles per token for Qwen3.5-2B/4B/9B); see Method. "
                      + (f'A faster single-agent variant with {one["design"]["bus"]}-bit memory reaches {one["design"]["tps_stream"]:.0f} tok/s '
                         f'(${one["capex"]:.0f} BOM).' if one and one["design"]["bus"] != (many or {}).get("design", {}).get("bus") else "")),
    }
    for k, v in spec.items():
        body = body.replace("{{" + k + "}}", esc(v))
    for k in ("SILICON", "VERIFY", "FPGA", "SOFTWARE", "METHOD"):
        p = os.path.join(HERE, f"report_{k.lower()}.html")
        body = body.replace("{{" + k + "}}", open(p).read() if os.path.exists(p) else f'<h2>{k.title()}</h2><p class="note">pending</p>')
    for k in ("NPU_LLM", "QUALITY"):  # sub-sections of SOFTWARE, written once their studies finish
        p = os.path.join(HERE, f"report_{k.lower()}.html")
        body = body.replace("{{" + k + "}}", open(p).read() if os.path.exists(p) else "")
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


RETAIL_MARKUP = 1.5  # our BOM -> retail-equivalent price when set against devices bought at retail


def tables(studies):
    out = []
    N = lambda t: f'<th class="n">{t}</th>'
    st = studies.get("qwen3.5-9b")
    if st:
        names = {"single_stream_fast": "One agent, fastest", "single_stream_60": "One agent, cheapest at ≥60 tok/s",
                 "multi_agent_60": "Many agents, ≥60 tok/s each", "multi_agent_30": "Many agents, ≥30 tok/s each"}
        merged = []  # identical designs chosen by several criteria share one row
        for k, v in st["picks"].items():
            if not v:
                continue
            d = v["design"]
            key = (d["node"], d["mxu"], d["vxu"], d["bus"], d["gb"], d["B"], d["k"])
            for m in merged:
                if m[0] == key:
                    m[1].append(names.get(k, k))
                    break
            else:
                merged.append((key, [names.get(k, k)], v))
        rows = []
        for _, labels, v in merged:
            d = v["design"]
            rows.append(f'<tr><th scope="row">{"<br>".join(esc(x) for x in labels)}</th><td>{d["node"]}</td><td>{d["mxu"]}</td><td class="n">{d["vxu"]}</td>'
                        f'<td>{d["bus"]}-bit · {d["gb"]:g} GB</td><td class="n">{d["B"]}</td><td class="n">{d["k"]}</td><td class="n">{d["tps_stream"]:.0f}</td>'
                        f'<td class="n">{d["tps_total"]:.0f}</td><td class="n">{fmt_usd(d["usd_mtok"])}</td><td class="n">{d["j_tok"]:.3f}</td>'
                        f'<td class="n">{v["die_mm2"]:.0f}</td><td class="n">${v["capex"]:.0f}</td><td class="n">{v["task"]["task_s"]:.1f} s</td></tr>')
        out.append('<div class="tablewrap"><table><thead><tr><th>Operating point (Qwen3.5-9B)</th><th>Node</th><th>MXU</th>' + N("VXU lanes") +
                   '<th>Memory</th>' + N("Batch") + N("Drafts") + N("tok/s per agent") + N("tok/s total") + N("$/Mtok") + N("J/token") +
                   N("Die <span class=\"unit\">mm²</span>") + N("BOM") + N("Agent task") + '</tr></thead><tbody>' + "".join(rows) + "</tbody></table></div>")
        out.append('<p class="note">Drafts: speculative tokens per step (multi-token prediction head or drafter). Agent task: one agentic episode at batch 1, '
                   'a cached 6k-token system and tool prompt, then 15 turns of 800 tool-output tokens in and 250 generated tokens out.</p>')
    # the headline SoC (cheapest multi-agent design for Qwen3.5-9B) evaluated on every model
    head = (st or {}).get("picks", {}).get("multi_agent_30")
    keys = ("node", "mxu", "vxu", "spm", "bus", "mtps", "gb")
    rows = []
    for key, label, runs in MODELS:
        s_ = studies.get(key)
        if not s_ or not head:
            continue
        hd = head["design"]
        same = [r for r in load(os.path.join(HERE, runs), []) if all(r[k] == hd[k] for k in keys)]
        if not same:
            rows.append(f'<tr><th scope="row">{esc(label)}</th><td colspan="11">does not fit in {hd["gb"]:g} GB</td></tr>')
            continue
        one = max((r for r in same if r["B"] == 1), key=lambda r: (r["tps_stream"], -r["usd_mtok"]))
        ok = [r for r in same if r["tps_stream"] >= 30]
        many = min(ok, key=lambda r: r["usd_mtok"]) if ok else None
        comm = sorted(s_.get("commercial", []), key=lambda c: c["usd_mtok"])
        c = comm[0] if comm else None
        import dse  # noqa: E402  (model package; prefill on the headline hardware)
        from study import hw_from_row  # noqa: E402
        from workloads import MODELS as ARCH  # noqa: E402
        pt, _ = dse.prefill_time(hw_from_row(hd), ARCH[key], 0, 4096)
        cells = [f'{4096 / pt:,.0f}', f'{one["tps_stream"]:.0f}', fmt_usd(one["usd_mtok"]), f'{one["j_tok"]:.3f}']
        cells += [f'{many["B"]} × {many["tps_stream"]:.0f}', fmt_usd(many["usd_mtok"]), f'{many["j_tok"]:.3f}'] if many else ["–"] * 3
        one0 = [r for r in same if r["B"] == 1 and r["k"] == 0]
        one0 = one0[0] if one0 else one
        cells += ([esc(c["name"]), fmt_usd(c["usd_mtok"]), f'{c["usd_mtok"] / (one["usd_mtok"] * RETAIL_MARKUP):.0f}×',
                   f'{c["usd_mtok"] / (one0["usd_mtok"] * RETAIL_MARKUP):.1f}×'] if c else ["–"] * 4)
        rows.append(f'<tr><th scope="row">{esc(label)}</th>' + "".join(
            f'<td{"" if i == 7 else " class=\"n\""}>{v}</td>' for i, v in enumerate(cells)) + "</tr>")
    if rows:
        hd = head["design"]
        out.append(f'<h3>The headline SoC on every model</h3><p class="prose">One chip has to serve whatever model the user picks. '
                   f'This is the {hd["node"]}, {hd["mxu"]} MXU, {hd["vxu"]}-lane, {hd["bus"]}-bit / {hd["gb"]:g} GB design above, '
                   'run on each model.</p>')
        out.append('<div class="tablewrap"><table><thead><tr><th>Model</th>' + N("Prefill tok/s") + N("One agent tok/s") + N("$/Mtok") +
                   N("J/token") + N("Many agents tok/s") + N("$/Mtok") + N("J/token") + '<th>Cheapest commercial device</th>' + N("its $/Mtok") +
                   N("Our advantage, one agent") + N("…without drafts") + '</tr></thead><tbody>' + "".join(rows) + '</tbody></table></div>')
        out.append(f'<p class="note">Advantage: the commercial device\'s $/Mtok over ours at one agent, with our BOM marked up {RETAIL_MARKUP:g}× '
                   'to a retail-equivalent price; both at batch 1. The last column turns speculative decoding off on our side, since the commercial rates are measured without it. Commercial devices could batch too; the many-agent columns show what '
                   'batching buys on this design. Many agents: cheapest operating point that still gives each agent at least 30 tok/s. '
                   'Prefill: a 4,096-token prompt in 512-token chunks on the MXU, about 1.4 s to first token for Qwen3.5-9B.</p>')
    if st:
        srows = "".join(f'<tr><th scope="row">{esc(c["case"])}</th><td class="n">${c["capex"]:.0f}</td><td class="n">{fmt_usd(c["usd_mtok"])}</td>'
                        f'<td class="n">{c["tps"]:.0f}</td><td class="n">{c["B"]}</td><td class="n">{c["k"]}</td></tr>' for c in st.get("sensitivity", []))
        out.append('<h3>Sensitivity of the multi-agent design point (Qwen3.5-9B)</h3><div class="tablewrap"><table><thead><tr><th>Assumption</th>' + N("BOM") +
                   N("$/Mtok") + N("tok/s per agent") + N("Batch") + N("Drafts") + '</tr></thead><tbody>' + srows + "</tbody></table></div>")
    return "\n".join(out)


if __name__ == "__main__":
    build()
