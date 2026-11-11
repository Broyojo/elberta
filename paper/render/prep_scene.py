"""Data for the 3D render of the Elberta test chip (paper/render/elberta_scene.py), from the Fusion Compiler export.

  python paper/render/prep_scene.py EXPORT_DIR OUT.npz

EXPORT_DIR is the read-only export described in paper/layout_render.py: cells_<class>.txt, macros.txt and
wires_<layer>_detail_route.txt (bounding boxes in um). Writes, all in um on the 2809.6 um die, y up:
  cells   (N, 4) float32  centre x, centre y, width, height of every standard cell
  ccls    (N,)   uint8    block index (CLASSES)
  cstart  (N, 2) float32  start position in the block's floorplan rectangle (rank kept along x and along y)
  cdelay  (N,)   float32  0..1 stagger for the flow (blocks start together, cells within a block slightly apart)
  rects   (K, 5) float32  block index, x0, y0, x1, y1 of each floorplan rectangle (to scale by cell area)
  macros  (M, 5) float32  block index, x0, y0, x1, y1
  wires_<L> (W, 5) float32  x0, y0, x1, y1, appear 0..1 for layer L (shortest stubs dropped)
Only geometry, no names."""
import argparse
import os

import numpy as np

DIE = 2809.6
CLASSES = ["other", "l2", "cpu", "dma", "npu", "vxu", "mxu"]
LAYERS = {"M4": 70.0, "M5": 70.0, "M6": 35.0, "M7": 15.0, "M8": 0.0}   # minimum wire length kept, um


def load(p):
    return np.loadtxt(p, dtype=np.float32, ndmin=2)[:, :4] if os.path.getsize(p) else np.zeros((0, 4), np.float32)


def treemap(items, x0, y0, w, h, out, gap):
    """bisect along the longer side, keeping each block on the side its cells are on (y up)"""
    if len(items) == 1:
        c = items[0]["c"]
        out.append([c, x0 + gap, y0 + gap, x0 + w - gap, y0 + h - gap])
        return
    hor = w >= h
    s = sorted(items, key=lambda b: b["cx"] if hor else b["cy"])
    tot = sum(b["a"] for b in s)
    acc, best, err = 0.0, 1, 1e18
    for i in range(1, len(s)):
        acc += s[i - 1]["a"]
        if abs(acc - tot / 2) < err:
            err, best = abs(acc - tot / 2), i
    f = sum(b["a"] for b in s[:best]) / tot
    if hor:
        treemap(s[:best], x0, y0, w * f, h, out, gap); treemap(s[best:], x0 + w * f, y0, w * (1 - f), h, out, gap)
    else:
        treemap(s[:best], x0, y0, w, h * f, out, gap); treemap(s[best:], x0, y0 + h * f, w, h * (1 - f), out, gap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export"); ap.add_argument("out")
    a = ap.parse_args()
    rng = np.random.default_rng(3)
    boxes = [load(os.path.join(a.export, f"cells_{c}.txt")) for c in CLASSES]
    b = np.concatenate(boxes)
    ccls = np.concatenate([np.full(len(x), k, np.uint8) for k, x in enumerate(boxes)])
    cells = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1).astype(np.float32)

    # floorplan rectangles, each the size of its block's total cell area, near the block's centre of mass
    items = []
    for k in range(len(CLASSES)):
        m = ccls == k
        if m.any():
            items.append(dict(c=k, a=float((cells[m, 2] * cells[m, 3]).sum()), cx=float(cells[m, 0].mean()), cy=float(cells[m, 1].mean())))
    A = sum(i["a"] for i in items)
    side = np.sqrt(A) * 1.06
    cx = sum(i["cx"] * i["a"] for i in items) / A
    cy = sum(i["cy"] * i["a"] for i in items) / A
    rects = []
    treemap(items, cx - side / 2, cy - side / 2, side, side, rects, gap=6.0)
    rects = np.array(rects, np.float32)

    cstart = np.zeros((len(cells), 2), np.float32)
    cdelay = np.zeros(len(cells), np.float32)
    for c, x0, y0, x1, y1 in rects:
        idx = np.nonzero(ccls == int(c))[0]
        n = len(idx)
        # fill the rectangle evenly: cells sorted by x into columns, each column sorted by y and spread over it,
        # so the slab is solid and each cell still starts on the side of the block it ends on
        ncol = max(1, int(round(np.sqrt(n * (x1 - x0) / (y1 - y0)) / 6)))
        order = idx[np.argsort(cells[idx, 0], kind="stable")]
        for j, col in enumerate(np.array_split(order, ncol)):
            col = col[np.argsort(cells[col, 1], kind="stable")]
            m = len(col)
            cstart[col, 0] = x0 + (x1 - x0) * (j + rng.random(m)) / ncol
            cstart[col, 1] = y0 + (y1 - y0) * (np.arange(m) + rng.random(m)) / m
        # cells near the block's middle leave first, so each block blooms outward
        d = np.hypot(cstart[idx, 0] - (x0 + x1) / 2, cstart[idx, 1] - (y0 + y1) / 2)
        cdelay[idx] = 0.6 * d / max(d.max(), 1e-6) + 0.4 * rng.random(n)

    macros = []
    for line in open(os.path.join(a.export, "macros.txt")):
        f = line.split()
        if f and f[0] in CLASSES:
            macros.append([CLASSES.index(f[0])] + [float(v) for v in f[1:5]])
    out = dict(cells=cells, ccls=ccls, cstart=cstart, cdelay=cdelay, rects=rects, macros=np.array(macros, np.float32))

    for L, minlen in LAYERS.items():
        w = load(os.path.join(a.export, f"wires_{L}_detail_route.txt"))
        ln = np.maximum(w[:, 2] - w[:, 0], w[:, 3] - w[:, 1])
        w = w[ln >= minlen]
        # wires appear from the middle of the die outward, with some spread so the front is not a circle
        mid = np.stack([(w[:, 0] + w[:, 2]) / 2, (w[:, 1] + w[:, 3]) / 2], 1)
        r = np.hypot(mid[:, 0] - DIE / 2, mid[:, 1] - DIE / 2) / (DIE * 0.62)
        app = np.clip(0.75 * r + 0.25 * rng.random(len(w)), 0, 1).astype(np.float32)
        out[f"wires_{L}"] = np.concatenate([w, app[:, None]], 1).astype(np.float32)
        print(L, len(w), "wires kept")
    np.savez_compressed(a.out, **out)
    print("cells", len(cells), "rects", len(rects), "macros", len(macros), "->", a.out, os.path.getsize(a.out) // 1024, "KB")


if __name__ == "__main__":
    main()
