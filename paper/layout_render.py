"""Images of the placed-and-routed 28 nm test chip for the project page's title figure.

  python paper/layout_render.py EXPORT_DIR OUT_DIR [--px 1100]

EXPORT_DIR is written (read-only) from the signed-off Fusion Compiler block by the export Tcl in
npu/syn/fc/layout_export.tcl: cells_<class>.txt and macros.txt (bounding boxes in um, one per line) and
wires_<layer>_detail_route.txt (routed shapes). Writes to OUT_DIR:
  layout_place.png  standard cells and SRAM macros, coloured by block
  layout_route.png  routed wires of metal layers 4-8, transparent, to lay over the placement
  layout.json       die size and each block's region (cell-density bounding box), for the page's morph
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
    for cl, col, label in CLASSES:
        cells = load(os.path.join(a.export, f"cells_{cl}.txt"))
        mac = np.array(macros.get(cl, []), np.float32).reshape(-1, 4)
        # cells: density shading (dense logic reads solid, sparse areas speckled)
        cov = coverage(cells, px)
        alpha = np.clip(cov * 1.6, 0, 0.92)[..., None]
        img = img * (1 - alpha) + rgb(col) * alpha
        # macros: lighter fill, darker outline
        s = px / DIE_UM
        for x0, y0, x1, y1 in mac:
            i0, i1, j0, j1 = int(x0 * s), int(np.ceil(x1 * s)), px - int(np.ceil(y1 * s)), px - int(y0 * s)
            img[j0:j1, i0:i1] = img[j0:j1, i0:i1] * 0.45 + (rgb(col) * 0.55 + rgb(PAPER) * 0.45) * 0.55
            img[j0:j1, [i0, max(i0, i1 - 1)]] = rgb(col) * 0.8
            img[[j0, max(j0, j1 - 1)], i0:i1] = rgb(col) * 0.8
        if len(cells) or len(mac):
            regions[cl] = dict(label=label, color=col, cells=int(len(cells)), macros=int(len(mac)),
                               box=region(np.concatenate([cells, mac]) if len(mac) else cells))
    # die outline
    img[[0, 1, px - 2, px - 1], :] = rgb("#16171a")
    img[:, [0, 1, px - 2, px - 1]] = rgb("#16171a")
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
    Image.fromarray(rgba.clip(0, 255).astype(np.uint8), "RGBA").save(os.path.join(a.out, "layout_route.png"), optimize=True)
    json.dump(dict(die_um=DIE_UM, px=px, regions=regions, wires=wires,
                   layers=[dict(name=L, color=c) for L, c in LAYERS]), open(os.path.join(a.out, "layout.json"), "w"), indent=1)
    print("regions", {k: v["box"] for k, v in regions.items()}, "wires", wires)


if __name__ == "__main__":
    main()
