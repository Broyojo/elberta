"""Images of the placed-and-routed 28 nm test chip for the project page's title figure.

  python paper/layout_render.py EXPORT_DIR OUT_DIR [--px 1100]

EXPORT_DIR is written (read-only) from the signed-off Fusion Compiler block by the export Tcl in
npu/syn/fc/layout_export.tcl: cells_<class>.txt and macros.txt (bounding boxes in um, one per line) and
wires_<layer>_detail_route.txt (routed shapes). Writes to OUT_DIR:
  layout_place.png  standard cells and SRAM macros, coloured by block
  layout_route.png  routed wires of metal layers 4-8, transparent, to lay over the placement
  layout_time.png   when each pixel appears in the page's growth animation, as 0..254 (255: never):
                    red = placement (SRAM macros pop in, then each block grows from a few seeds through its own
                    cells), green = routing (growth flows from seeds in the logic along the routed wires); both are
                    shortest-path times through the layout with a noisy, spatially correlated cost, so fronts finger
                    and branch instead of spreading as circles
  layout.json       die size and each block's region (cell-density bounding box)
Only geometry is rendered: no cell, macro or library names."""
import argparse
import json
import os

import numpy as np
from PIL import Image

DIE_UM = 2809.6
# block classes in the export, drawn in this order; colours follow the page (docs/index.html)
CLASSES = [("other", "#c9c4b8", "Other logic"), ("l2", "#c99a6a", "L2 cache"), ("cpu", "#b2702a", "RISC-V CPU"),
           ("dma", "#6b7a99", "DMA and TLB"), ("npu", "#8a9bb8", "NPU control"), ("vxu", "#5c9a93", "Vector unit"),
           ("mxu", "#1f6f68", "Matrix unit")]
LAYERS = [("M4", "#6b7a99"), ("M5", "#1f6f68"), ("M6", "#b2702a"), ("M7", "#7a3e9d"), ("M8", "#16171a")]
PAPER = "#fbfbf8"


def rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.float32)


def load(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return np.zeros((0, 4), np.float32)
    return np.loadtxt(path, dtype=np.float32, ndmin=2)[:, :4]


def coverage(boxes, px):
    """Fraction of each pixel covered by the boxes (um). Boxes under two pixels are splatted at their centre;
    longer ones (wires, macros) are drawn as runs of their true thickness, with difference arrays."""
    s = px / DIE_UM
    cov = np.zeros((px, px), np.float32)
    if len(boxes) == 0:
        return cov
    x0, y0, x1, y1 = (boxes[:, i] * s for i in range(4))
    w, h = x1 - x0, y1 - y0
    small = (w < 2) & (h < 2)
    cx = np.clip(((x0 + x1) / 2)[small].astype(int), 0, px - 1)
    cy = np.clip(((y0 + y1) / 2)[small].astype(int), 0, px - 1)
    np.add.at(cov, (px - 1 - cy, cx), (w * h)[small])
    big = ~small
    hor = big & (w >= h)  # runs along x, `h` thick
    ver = big & (w < h)
    for sel, along_x in ((hor, True), (ver, False)):
        if not sel.any():
            continue
        a0, a1 = (x0, x1) if along_x else (y0, y1)
        t = (h if along_x else w)[sel]
        c = ((y0 + y1) / 2 if along_x else (x0 + x1) / 2)[sel]
        lo = np.clip(a0[sel].astype(int), 0, px)
        hi = np.clip(np.ceil(a1[sel]).astype(int), 0, px)
        row = np.clip(c.astype(int), 0, px - 1)
        # thicker than a pixel: spread over the pixels it covers, one line per pixel of thickness
        k = np.maximum(1, np.ceil(t).astype(int))
        d = np.zeros((px, px + 1), np.float32)
        for j in range(int(k.max())):
            m = k > j
            r = np.clip(row[m] - k[m] // 2 + j, 0, px - 1)
            v = np.minimum(1.0, t[m] - j)
            np.add.at(d, (r, lo[m]), v)
            np.add.at(d, (r, hi[m]), -v)
        run = np.cumsum(d, axis=1)[:, :px]
        if along_x:
            cov += run[::-1, :]  # rows are y (up); the image is y down
        else:
            cov += run.T[::-1, :]
    return np.minimum(cov, 1.0)


# growth animation: start delays of each block's seeds, in pixels of travel
CELL_START = {"mxu": 0.10, "cpu": 0.10, "vxu": 0.16, "l2": 0.18, "dma": 0.2, "npu": 0.26, "other": 0.3}
CELL_SEEDS = {"other": 5}


def blur(a, r):
    """Box blur of radius r, three passes (close to Gaussian), with edge clamping."""
    for _ in range(3):
        for ax in (0, 1):
            p = np.pad(a, [(r + 1, r) if i == ax else (0, 0) for i in (0, 1)], mode="edge")
            c = np.cumsum(p, axis=ax)
            a = (np.take(c, range(2 * r + 1, c.shape[ax]), axis=ax) - np.take(c, range(0, c.shape[ax] - 2 * r - 1), axis=ax)) / (2 * r + 1)
    return a


def field(px, rng, r):
    """Spatially correlated noise in 0..1."""
    n = blur(rng.random((px, px)).astype(np.float32), r)
    return (n - n.min()) / (n.max() - n.min())


def geodesic(cost, seeds):
    """Shortest-path arrival time from the seeds ((y, x, start) triples) to every pixel, moving between
    8-neighbours and paying the cost of the pixel entered (Dijkstra)."""
    import heapq
    h, w = cost.shape
    c = cost.ravel().tolist()
    t = [float("inf")] * (h * w)
    q = []
    for y, x, t0 in seeds:
        i = int(y) * w + int(x)
        if t0 < t[i]:
            t[i] = t0
            q.append((t0, i))
    heapq.heapify(q)
    while q:
        d, i = heapq.heappop(q)
        if d > t[i]:
            continue
        y, x = divmod(i, w)
        l, r, u, dn = x > 0, x < w - 1, y > 0, y < h - 1
        for j, ok, k in ((i - 1, l, 1.0), (i + 1, r, 1.0), (i - w, u, 1.0), (i + w, dn, 1.0),
                         (i - w - 1, u and l, 1.4142), (i - w + 1, u and r, 1.4142),
                         (i + w - 1, dn and l, 1.4142), (i + w + 1, dn and r, 1.4142)):
            if ok:
                nd = d + c[j] * k
                if nd < t[j]:
                    t[j] = nd
                    heapq.heappush(q, (nd, j))
    return np.array(t, np.float32).reshape(h, w)


WIRE_PACE = 0.3  # time per pixel along a growing wire; the front moves at roughly 1 per pixel, so wires outrun it


def sprout_times(boxes, px, front, rng):
    """Earliest time each pixel is reached by a growing wire: a wire sprouts when the front reaches its nearer
    end and then extends along its length at WIRE_PACE."""
    t = np.full((px, px), 9e9, np.float32)
    s = px / DIE_UM
    for c0 in range(0, len(boxes), 400000):
        b = boxes[c0:c0 + 400000] * s
        x0, y0, x1, y1 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
        hor = (x1 - x0) >= (y1 - y0)
        lo = np.clip(np.where(hor, x0, y0).astype(np.int64), 0, px - 1)
        n = np.maximum(1, np.ceil(np.where(hor, x1, y1)).astype(np.int64) - lo)
        hi = np.clip(lo + n - 1, 0, px - 1)
        cross = np.clip(np.where(hor, (y0 + y1) / 2, (x0 + x1) / 2).astype(np.int64), 0, px - 1)
        f_lo = np.where(hor, front[px - 1 - cross, lo], front[px - 1 - lo, cross])
        f_hi = np.where(hor, front[px - 1 - cross, hi], front[px - 1 - hi, cross])
        from_lo = f_lo <= f_hi
        start = np.minimum(f_lo, f_hi) + rng.random(len(b)) * 4
        idx = np.repeat(np.arange(len(b)), n)
        pos = np.arange(len(idx)) - np.repeat(np.cumsum(n) - n, n)
        along = np.clip(lo[idx] + pos, 0, px - 1)
        acr = cross[idx]
        dist = np.where(from_lo[idx], pos, n[idx] - 1 - pos)
        tt = (start[idx] + WIRE_PACE * dist).astype(np.float32)
        h = hor[idx]
        np.minimum.at(t, (px - 1 - np.where(h, acr, along), np.where(h, along, acr)), tt)
    return t


def pick(weight, n, rng):
    """n pixels drawn with probability proportional to weight."""
    p = weight.ravel() / weight.sum()
    return [divmod(int(i), weight.shape[1]) for i in rng.choice(weight.size, size=n, replace=False, p=p)]


def region(boxes, lo=4, hi=96):
    """A block's region: the percentile box of its cell centres, in die fractions (y down, as on screen)."""
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    x0, x1 = np.percentile(cx, [lo, hi]) / DIE_UM
    y0, y1 = np.percentile(cy, [lo, hi]) / DIE_UM
    return [round(float(x0), 4), round(float(1 - y1), 4), round(float(x1 - x0), 4), round(float(y1 - y0), 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("out")
    ap.add_argument("--px", type=int, default=1100)
    a = ap.parse_args()
    px = a.px
    img = np.ones((px, px, 3), np.float32) * rgb(PAPER)
    macros = {}
    for line in open(os.path.join(a.export, "macros.txt")):
        f = line.split()
        macros.setdefault(f[0], []).append([float(v) for v in f[1:5]])
    regions = {}
    rng = np.random.default_rng(7)
    tmacro = np.full((px, px), np.inf, np.float32)
    covs, seeds = {}, []
    for cl, col, label in CLASSES:
        cells = load(os.path.join(a.export, f"cells_{cl}.txt"))
        mac = np.array(macros.get(cl, []), np.float32).reshape(-1, 4)
        # cells: density shading (dense logic reads solid, sparse areas speckled)
        cov = coverage(cells, px)
        alpha = np.clip(cov * 1.6, 0, 0.92)[..., None]
        img = img * (1 - alpha) + rgb(col) * alpha
        # growth: a few seeds in the densest part of the block, delayed by the block's start
        covs[cl] = cov
        if (cov > 0.01).any():
            for y, x in pick(np.power(cov, 3) + 1e-12, CELL_SEEDS.get(cl, 2), rng):
                seeds.append((y, x, CELL_START[cl] * px + rng.random() * 0.05 * px))
        # macros: lighter fill, darker outline; they appear first, one by one
        s = px / DIE_UM
        for x0, y0, x1, y1 in mac:
            i0, i1, j0, j1 = int(x0 * s), int(np.ceil(x1 * s)), px - int(np.ceil(y1 * s)), px - int(y0 * s)
            tmacro[j0:j1, i0:i1] = np.minimum(tmacro[j0:j1, i0:i1], rng.random() * 0.14 * px)
            img[j0:j1, i0:i1] = img[j0:j1, i0:i1] * 0.45 + (rgb(col) * 0.55 + rgb(PAPER) * 0.45) * 0.55
            img[j0:j1, [i0, max(i0, i1 - 1)]] = rgb(col) * 0.8
            img[[j0, max(j0, j1 - 1)], i0:i1] = rgb(col) * 0.8
        if len(cells) or len(mac):
            regions[cl] = dict(label=label, color=col, cells=int(len(cells)), macros=int(len(mac)),
                               box=region(np.concatenate([cells, mac]) if len(mac) else cells))
    # die outline
    img[[0, 1, px - 2, px - 1], :] = rgb("#16171a")
    img[:, [0, 1, px - 2, px - 1]] = rgb("#16171a")
    # cells: shortest-path time from the seeds through the placed cells; empty space is crossed slowly
    cells = sum(covs.values()) > 0.01
    cost = np.where(cells, 0.25 + 2.5 * field(px, rng, 6) ** 3, 7.0).astype(np.float32)
    tc = geodesic(cost, seeds)
    tplace = np.where(cells, tc, np.inf)
    tplace = np.where(np.isfinite(tplace), tplace, 9e9).astype(np.float32)
    ismacro = np.isfinite(tmacro)
    os.makedirs(a.out, exist_ok=True)
    Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(os.path.join(a.out, "layout_place.png"), optimize=True)
    # routing: one coverage map per layer, upper layers on top, transparent background
    acc = np.zeros((px, px, 3), np.float32)
    al = np.zeros((px, px), np.float32)
    wires = {}
    for L, col in LAYERS:
        w = load(os.path.join(a.export, f"wires_{L}_detail_route.txt"))
        wires[L] = int(len(w))
        if not len(w):
            continue
        c = np.clip(np.power(coverage(w, px), 0.55) * 0.9, 0, 0.7)
        acc = acc * (1 - c[..., None]) + rgb(col) * c[..., None]
        al = al + c * (1 - al)
    rgba = np.dstack([np.where(al[..., None] > 0, acc / np.maximum(al[..., None], 1e-6), 0), al * 255])
    # routing growth: an organic front spreads from seeds in the logic (cheaper over cells); each wire sprouts
    # when the front reaches its nearer end and then outruns it along its length
    logic = sum(covs.values())
    rseeds = [(y, x, rng.random() * 0.15 * px) for y, x in pick(np.power(logic, 2) + 1e-9, 25, rng)]
    cost = (np.where(logic > 0.01, 0.5, 1.4) + 2.0 * field(px, rng, 8) ** 3).astype(np.float32)
    front = geodesic(cost, rseeds)
    troute = np.full((px, px), 9e9, np.float32)
    for L, col in LAYERS:
        w = load(os.path.join(a.export, f"wires_{L}_detail_route.txt"))
        if len(w):
            troute = np.minimum(troute, sprout_times(w, px, front, rng))
    troute = np.where(al > 0.01, troute, 9e9).astype(np.float32)
    Image.fromarray(rgba.clip(0, 255).astype(np.uint8), "RGBA").save(os.path.join(a.out, "layout_route.png"), optimize=True)
    def enc(t, lo=0):
        """lo..254 by rank (the same share of pixels appears in every moment of the phase), 255 = never."""
        out = np.full(t.shape, 255, np.uint8)
        on = t < 1e9
        r = np.argsort(np.argsort(t[on], kind="stable"), kind="stable")
        out[on] = (lo + r * (254 - lo) // max(1, len(r) - 1)).astype(np.uint8)
        return out

    MACRO_SLOT = 30  # SRAM macros pop in during the first 12% of the placement phase, then the cells grow
    ep = enc(np.where(ismacro, 9e9, tplace), MACRO_SLOT)
    ep = np.where(ismacro, (tmacro / max(1e-6, float(tmacro[ismacro].max())) * (MACRO_SLOT - 1)).astype(np.uint8), ep)
    Image.fromarray(np.dstack([ep, enc(troute), np.zeros((px, px), np.uint8)]), "RGB").save(
        os.path.join(a.out, "layout_time.png"), optimize=True)
    json.dump(dict(die_um=DIE_UM, px=px, regions=regions, wires=wires,
                   layers=[dict(name=L, color=c) for L, c in LAYERS]), open(os.path.join(a.out, "layout.json"), "w"), indent=1)
    print("regions", {k: v["box"] for k, v in regions.items()}, "wires", wires)


if __name__ == "__main__":
    main()
