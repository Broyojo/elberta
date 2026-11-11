// The hero film: the Elberta lid lifts, the 4 nm floorplan appears to scale, then becomes a line drawing.
// Drawn on a 2D canvas from the report's floorplan areas; one camera, one scene.

(() => {
  const cv = document.getElementById("heroFilm");
  if (!cv) return;
  const ctx = cv.getContext("2d");
  const L = 560;   // logical size of the film; drawing happens in these units
  // labels stay at least about 10 px on screen when the film is drawn small; the chip zooms out a touch to make room
  // EXT: on wide screens the canvas reaches up to the top of the page, so the lid can rise out of the frame and
  // slide under the sticky nav bar instead of being cut at the frame's edge (film units; 0 in the stacked layout)
  let LF = 12.5, layoutIso = null, layoutFlat = null, EXT = 0;
  function resize() {
    const stage = cv.parentElement, sr = stage.getBoundingClientRect(), wide = innerWidth > 1000;
    const ext = wide ? Math.max(0, sr.top + scrollY) : 0;
    cv.style.top = -ext + "px"; cv.style.height = `calc(100% + ${ext}px)`; cv.style.pointerEvents = "none";
    EXT = ext * L / Math.max(1, sr.width);
    const r = cv.getBoundingClientRect(), d = Math.min(3, window.devicePixelRatio || 1); cv.width = Math.round(r.width * d); cv.height = Math.round(r.height * d);
    LF = Math.max(12.5, Math.min(16, 560 / Math.max(1, r.width) * 10.5)); layoutIso = null; }
  resize(); addEventListener("resize", resize); addEventListener("load", resize); if (document.fonts) document.fonts.ready.then(resize);
  const logo = new Image(); logo.src = "static/img/elberta.svg";

  // ---------------------------------------------------------------- the floorplan (mm), turned 180 degrees
  const AREA = { mxu: 4.84699, vxu: 6.87432, spm: 2.024, l2: 0.61333, cpu: 0.36, npu: 0.37681, phy: 26.0, io: 3.3 };
  const S = Math.sqrt(49.7229);
  const phyH = AREA.phy / S, ioH = AREA.io / S, midH = S - phyH - ioH;
  const colW = (AREA.cpu + AREA.l2 + AREA.npu) / midH, tileW = (S - colW) / 3;
  const B = [];
  const push = (b) => { b.y = S - b.y - b.h; b.x = S - b.x - b.w; B.push(b); return b; };   // the 180 degree turn
  for (let i = 0; i < 4; i++) push({ x: i * S / 4, y: S - phyH, w: S / 4, h: phyH, k: "phy", i });
  push({ x: 0, y: 0, w: S, h: ioH, k: "io" });
  const T = [];
  for (let t = 0; t < 3; t++) {
    const x0 = t * tileW; let y = ioH;
    const mh = AREA.mxu / 3 / tileW, sh = AREA.spm / 3 / tileW, vh = AREA.vxu / 3 / tileW;
    T[t] = { mxu: push({ x: x0, y, w: tileW, h: mh, k: "mxu", t }) }; y += mh;
    T[t].spm = push({ x: x0, y, w: tileW, h: sh, k: "spm", t }); y += sh;
    T[t].vxu = [];
    for (let e = 0; e < 4; e++) T[t].vxu.push(push({ x: x0 + e * tileW / 4, y, w: tileW / 4, h: vh, k: "vxu", t, e }));
    y += vh;
    push({ x: x0, y, w: tileW, h: ioH + midH - y, k: "rest", t });
  }
  let cy = ioH; const col = {};
  for (const [k, a] of [["cpu", AREA.cpu], ["l2", AREA.l2], ["npu", AREA.npu]]) { const h = a / colW; col[k] = push({ x: 3 * tileW, y: cy, w: colW, h, k }); cy += h; }

  const H = { phy: 0.10, io: 0.05, mxu: 0.20, spm: 0.30, vxu: 0.16, rest: 0.025, cpu: 0.20, l2: 0.30, npu: 0.14 };
  const SOLID = { phy: "#e4ddcf", io: "#efede7", mxu: "#2d8a80", spm: "#cc8b45", vxu: "#7cbdb4", rest: "#f2f0ea", cpu: "#7b8ab0", l2: "#93a1c4", npu: "#aab6d2" };
  const ACCENT = { mxu: "#1f6f68", spm: "#b2702a", vxu: "#5c9a93", cpu: "#6b7a99", l2: "#6b7a99", npu: "#6b7a99" };
  const SOFT = "#8a8e95", INK = "#16171a";
  const rgb = (h) => (h.startsWith("#") ? [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)) : h.match(/[\d.]+/g).slice(0, 3).map(Number));
  const mixc = (a, b, t) => { const A = rgb(a), Bc = rgb(b); return `rgb(${A.map((v, i) => Math.round(v + (Bc[i] - v) * t)).join(",")})`; };
  const shade = (h, f) => "#" + rgb(h).map((v) => Math.round(v * f).toString(16).padStart(2, "0")).join("");
  const LINEFILL = (k) => ACCENT[k] ? mixc("#ffffff", ACCENT[k], 0.07) : "#ffffff";

  // ---------------------------------------------------------------- camera: orthographic, yaw about z then tilt
  let cam = { yaw: 0, tilt: 0, scale: 50, ox: 280, oy: 280 };
  const C = () => ({ cy: Math.cos(cam.yaw), sy: Math.sin(cam.yaw), ct: Math.cos(cam.tilt), st: Math.sin(cam.tilt) });
  let K = C();
  function P(x, y, z) {               // world mm (die centred) -> film units
    const X = x - S / 2, Y = y - S / 2;
    const xr = X * K.cy - Y * K.sy, yr = X * K.sy + Y * K.cy;
    return [cam.ox + xr * cam.scale, cam.oy + (yr * K.ct - z * K.st) * cam.scale, yr * K.st + z * K.ct];
  }
  const facing = (nx, ny) => (nx * K.sy + ny * K.cy) * K.st > 1e-4;
  function poly(pts, fill, stroke, lw) {
    ctx.beginPath(); ctx.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
    ctx.closePath();
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke && lw > 0) { ctx.strokeStyle = stroke; ctx.lineWidth = lw; ctx.stroke(); }
  }
  function prism(x, y, w, h, z0, z1, top, stroke, lw, noTop = false) {
    const sides = [[[x, y], [x + w, y], 0, -1], [[x + w, y], [x + w, y + h], 1, 0], [[x + w, y + h], [x, y + h], 0, 1], [[x, y + h], [x, y], -1, 0]];
    if (z1 - z0 > 0.002) for (const [a, b, nx, ny] of sides) {
      if (!facing(nx, ny)) continue;
      const f = 0.78 + 0.12 * (nx * K.cy - ny * K.sy > 0 ? 0 : 1);
      poly([P(a[0], a[1], z0), P(b[0], b[1], z0), P(b[0], b[1], z1), P(a[0], a[1], z1)], shade(top, f));
    }
    if (!noTop) poly([P(x, y, z1), P(x + w, y, z1), P(x + w, y + h, z1), P(x, y + h, z1)], top, stroke, lw);
  }
  // affine map from the plane z (mm coords) to the film, for drawing flat things lying on a surface
  function onPlane(z) {
    const o = P(0, 0, z), ex = P(1, 0, z), ey = P(0, 1, z);
    ctx.transform(ex[0] - o[0], ex[1] - o[1], ey[0] - o[0], ey[1] - o[1], o[0], o[1]);
  }

  // back-to-front order for blocks on one plane with axis-aligned, non-overlapping footprints: of two blocks
  // separated along x (or y), the one further along the viewing direction is nearer and is drawn later.
  // Sorting by centre points fails for long thin blocks (the scratchpads) next to short ones.
  function drawOrder() {
    const n = B.length, e = 1e-6, m = state.m || 0;
    // each block's outline on screen (all 8 corners of its box)
    const box = B.map((b) => {
      const z1 = Math.max(0.0005, (1 - m) * H[b.k]); let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
      for (const [x, y] of [[b.x, b.y], [b.x + b.w, b.y], [b.x, b.y + b.h], [b.x + b.w, b.y + b.h]]) for (const z of [0, z1]) {
        const p = P(x, y, z); x0 = Math.min(x0, p[0]); y0 = Math.min(y0, p[1]); x1 = Math.max(x1, p[0]); y1 = Math.max(y1, p[1]);
      }
      return [x0, y0, x1, y1];
    });
    const after = [...Array(n)].map(() => []), indeg = new Array(n).fill(0);
    const near = (b) => (b.x + b.w / 2 - S / 2) * K.sy + (b.y + b.h / 2 - S / 2) * K.cy;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      const A = box[i], C = box[j];
      if (A[2] <= C[0] || C[2] <= A[0] || A[3] <= C[1] || C[3] <= A[1]) continue;   // never overlap on screen
      const a = B[i], b = B[j];
      // separated along x or y: the block further along the viewing direction on that axis is nearer
      let aBehind;
      const sepX = a.x + a.w <= b.x + e ? -1 : b.x + b.w <= a.x + e ? 1 : 0;
      const sepY = a.y + a.h <= b.y + e ? -1 : b.y + b.h <= a.y + e ? 1 : 0;
      if (sepY && (!sepX || Math.abs(K.cy) >= Math.abs(K.sy))) aBehind = sepY < 0 ? K.cy > 0 : K.cy < 0;
      else if (sepX) aBehind = sepX < 0 ? K.sy > 0 : K.sy < 0;
      else aBehind = near(a) < near(b);
      if (aBehind) { after[i].push(j); indeg[j]++; } else { after[j].push(i); indeg[i]++; }
    }
    const out = [], q = [];
    for (let i = 0; i < n; i++) if (!indeg[i]) q.push(i);
    q.sort((a, b) => near(B[a]) - near(B[b]));
    while (q.length) {
      const i = q.shift(); out.push(B[i]);
      for (const j of after[i]) if (--indeg[j] === 0) q.push(j);
      q.sort((a, b) => near(B[a]) - near(B[b]));
    }
    if (out.length < n) {                       // a cycle: place the rest by how near their centres are
      const rest = B.filter((b) => !out.includes(b)).sort((a, b) => near(a) - near(b));
      console.warn("draw order: cycle among", rest.length, "blocks");
      out.push(...rest);
    }
    return out;
  }

  // ---------------------------------------------------------------- the story (seconds)
  const DUR = 13.5;
  const clamp = (v) => Math.max(0, Math.min(1, v));
  const io3 = (u) => (u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2);
  const span = (t, a, b) => io3(clamp((t - a) / (b - a)));
  const lerp = (a, b, u) => a + (b - a) * u;
  function state(t) {
    const tilt1 = span(t, 1.0, 3.0), out = span(t, 3.0, 4.3), flat = span(t, 7.0, 9.2), drop = span(t, 12.0, 13.4);
    const ISO_YAW = 0.70, ISO_TILT = 1.02;
    let yaw = lerp(0, ISO_YAW, tilt1) - 0.10 * span(t, 4.0, 7.0);
    yaw = lerp(yaw, 0, flat);
    const tilt = lerp(lerp(0, ISO_TILT, tilt1), 0, flat);
    const KS = 1 - (LF - 12.5) * 0.04;
    const scale = lerp(lerp(lerp(lerp(54, 41 * KS, tilt1), 45 * KS, out), 38 * KS, flat), 54, drop);
    const oy = lerp(lerp(lerp(280, 320, tilt1), 300, out), 280, flat);
    // wide: the lid stays solid and rises out of the frame, under the nav bar; stacked: it dissolves in the frame
    const lidZ = lerp(0.32, 4.4, span(t, 1.1, 3.1)) + (EXT > 0 ? 16 : 5) * out;
    const lidA = EXT > 0 ? 1 - span(t, 4.25, 4.3) : 1 - span(t, 3.1, 3.9);
    return { yaw, tilt, scale, oy, m: flat * (drop >= 1 ? 0 : 1), lidZ, lidA, drop, shadow: lerp(1 - flat, 1, drop), labels: span(t, 3.4, 4.1) * (1 - span(t, 11.7, 12.2)),
      sweep: clamp((t - 8.2) / 1.5), cap: span(t, 9.2, 9.9) * (1 - span(t, 11.7, 12.2)) };
  }

  // ---------------------------------------------------------------- labels: pinned to blocks, set in the margins
  const LABELS = [
    { s: "LPDDR5X interface", b: () => B.find((b) => b.k === "phy" && b.i === 1), side: 1, up: true },
    { s: "Matrix units", b: () => T[0].mxu, side: 1 },
    { s: "I/O", b: () => B.find((b) => b.k === "io"), side: 1, ax: 0.9 },
    { s: "CPU and L2", b: () => col.l2, side: -1, ay: 0.2 },
    { s: "Vector engines", b: () => T[2].vxu[1], side: -1, ay: 0.7 },
    { s: "Scratchpads", b: () => T[1].spm, side: -1, ax: 0.75 },
  ];

  // the chip's outline on screen (package and die, top and bottom), as a convex hull
  function outline(m) {
    const pts = [];
    const g = m < 0.99 ? 0.2 : 0;
    for (const [x, y] of [[-g, -g], [S + g, -g], [S + g, S + g], [-g, S + g]]) for (const z of [-0.3 * (1 - m), 0.3 * (1 - m)]) pts.push(P(x, y, z));
    pts.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    const lo = [], hi = [];
    for (const p of pts) { while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop(); lo.push(p); }
    for (const p of [...pts].reverse()) { while (hi.length >= 2 && cross(hi[hi.length - 2], hi[hi.length - 1], p) <= 0) hi.pop(); hi.push(p); }
    return lo.slice(0, -1).concat(hi.slice(0, -1));
  }
  function spanAt(hull, y) {          // [leftmost, rightmost] x of the outline at height y, or null outside it
    let x0 = Infinity, x1 = -Infinity;
    for (let i = 0; i < hull.length; i++) {
      const a = hull[i], b = hull[(i + 1) % hull.length];
      if ((a[1] - y) * (b[1] - y) > 0 || a[1] === b[1]) continue;
      const x = a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]);
      x0 = Math.min(x0, x); x1 = Math.max(x1, x);
    }
    return x0 <= x1 ? [x0, x1] : null;
  }
  // label layout: worked out once for the angled view and once for the flat drawing (each label's height as an
  // offset from its block), then blended with the camera's own easing so labels and chip move as one
  function anchors(m) {
    return LABELS.map((l) => { const b = l.b(), z = (1 - m) * H[b.k]; return P(b.x + b.w * (l.ax ?? 0.5), b.y + b.h * (l.ay ?? 0.5), z); });
  }
  function solveLayout(m) {
    ctx.save(); ctx.font = labelFont();
    const hull = outline(m), GAP = 21, PADX = 12, pts = anchors(m);
    const q = LABELS.map((l, i) => ({ l, p: pts[i], w: ctx.measureText(l.s).width }));
    const clear = (r, y) => {
      for (const yy of [y - 7, y, y + 7]) {
        const sp = spanAt(hull, yy); if (!sp) continue;
        if (r.l.side < 0 && 18 + r.w + PADX > sp[0]) return false;
        if (r.l.side > 0 && L - 18 - r.w - PADX < sp[1]) return false;
      }
      return true;
    };
    for (const side of [-1, 1]) for (const up of [true, false]) {
      // a fixed top-to-bottom order on each side, the same in both layouts, so labels never pass through each other
      const g = q.filter((r) => r.l.side === side && (side < 0 || !!r.l.up) === up).sort((a, b) => LABELS.indexOf(a.l) - LABELS.indexOf(b.l));
      for (const r of g) { let y = r.p[1], n = 0; while (!clear(r, y) && n++ < 300) y += up ? -1 : 1; r.y = y; }
      if (up) { for (let i = g.length - 2; i >= 0; i--) g[i].y = Math.min(g[i].y, g[i + 1].y - GAP); }
      else { for (let i = 1; i < g.length; i++) g[i].y = Math.max(g[i].y, g[i - 1].y + GAP); }
    }
    ctx.restore();
    return q.map((r) => r.y - r.p[1]);   // offsets from the anchors
  }
  const labelFont = () => `500 ${LF}px "IBM Plex Sans", "Helvetica Neue", Arial, sans-serif`;
  function layouts() {
    const keep = { cam, K };
    let st = state(5.2); cam = { yaw: st.yaw, tilt: st.tilt, scale: st.scale, ox: 280, oy: st.oy }; K = C(); layoutIso = solveLayout(0);
    st = state(10.8); cam = { yaw: st.yaw, tilt: st.tilt, scale: st.scale, ox: 280, oy: st.oy }; K = C(); layoutFlat = solveLayout(1);
    cam = keep.cam; K = keep.K;
  }
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { layoutIso = null; });
  function drawLabels(st) {
    if (st.labels <= 0.01) return;
    if (!layoutIso) layouts();
    const pts = anchors(st.m);
    ctx.save(); ctx.font = labelFont(); ctx.globalAlpha = st.labels;
    LABELS.forEach((l, i) => {
      const p = pts[i], y = p[1] + lerp(layoutIso[i], layoutFlat[i], st.m), right = l.side > 0, ex = right ? L - 18 : 18;
      const w = ctx.measureText(l.s).width, end = right ? ex - w - 8 : ex + w + 8;
      ctx.strokeStyle = INK; ctx.lineWidth = 0.75;
      // the elbow never passes the start of the text, so a leader can't double back into its label
      const elbow = right ? Math.min(p[0] + 10, end - 6) : Math.max(p[0] - 10, end + 6);
      ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(elbow, y); ctx.lineTo(end, y); ctx.stroke();
      ctx.fillStyle = INK; ctx.beginPath(); ctx.arc(p[0], p[1], 2.3, 0, Math.PI * 2); ctx.fill();
      ctx.textAlign = right ? "right" : "left"; ctx.textBaseline = "middle"; ctx.fillText(l.s, ex, y);
    });
    ctx.restore();
  }

  // ---------------------------------------------------------------- one frame
  function frame(t) {
    const st = state(t); state.m = st.m;
    cam = { yaw: st.yaw, tilt: st.tilt, scale: st.scale, ox: 280, oy: st.oy }; K = C();
    const d = cv.width / L;
    ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.setTransform(d, 0, 0, d, 0, EXT * d);
    const m = st.m;

    // soft shadow and package, which give way to the bare die in the line drawing
    ctx.save(); ctx.globalAlpha = st.shadow * 0.9;
    ctx.filter = "blur(18px)"; poly([P(-0.2, -0.2, -0.3), P(S + 0.2, -0.2, -0.3), P(S + 0.2, S + 0.2, -0.3), P(-0.2, S + 0.2, -0.3)].map((p) => [p[0], p[1] + 12]), "rgba(0,0,0,0.14)");
    ctx.filter = "none";
    ctx.restore();
    prism(0, 0, S, S, -0.3 * (1 - m), 0, mixc("#f6f5f1", "#ffffff", m), mixc("#d9d6cf", INK, m), 0.6 + 0.8 * m);

    // blocks, far to near
    for (const b of drawOrder()) {
      const g = 0.035, z1 = Math.max(0.0005, (1 - m) * H[b.k]);
      const fill = mixc(SOLID[b.k], LINEFILL(b.k), m);
      const stroke = mixc("#ffffff", ACCENT[b.k] || SOFT, m);
      prism(b.x + g, b.y + g, b.w - 2 * g, b.h - 2 * g, 0, z1, fill, stroke, 0.6 + 0.35 * m);
    }

    // structure: pads on the DRAM interface (solid dots, then hollow), and the line drawing's detail sweeping in
    ctx.save();
    // the DRAM interface: each block is one 64-bit channel, drawn as fine lanes running to the die edge
    for (const b of B.filter((q) => q.k === "phy")) {
      const z = (1 - m) * H.phy + 0.001;
      for (let i = 1; i < 16; i++) {
        const x = b.x + b.w * i / 16, p = P(x, b.y + 0.12, z), q = P(x, b.y + b.h - 0.12, z);
        const vis = clamp(st.sweep * 1.4 - (x / S) * 0.4);
        ctx.globalAlpha = (1 - m) * 0.55 + m * vis * 0.8;
        ctx.strokeStyle = mixc("#c4b9a3", SOFT, m); ctx.lineWidth = 0.6;
        ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;
    if (m > 0.01) {
      const line = (x1, y1, x2, y2, colr, a) => { if (a <= 0.01) return; const p = P(x1, y1, 0.001), q = P(x2, y2, 0.001); ctx.strokeStyle = colr; ctx.globalAlpha = a; ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); ctx.stroke(); };
      ctx.lineWidth = 0.45;
      const vis = (x) => m * clamp(st.sweep * 1.4 - (x / S) * 0.4);
      for (const b of B) {
        const a = vis(b.x), pad = 0.08;
        if (b.k === "mxu") {
          for (let i = 1; i < 32; i++) line(b.x + pad + (b.w - 2 * pad) * i / 32, b.y + pad, b.x + pad + (b.w - 2 * pad) * i / 32, b.y + b.h - pad, ACCENT.mxu, a * 0.7);
          for (let j = 1; j < 16; j++) line(b.x + pad, b.y + pad + (b.h - 2 * pad) * j / 16, b.x + b.w - pad, b.y + pad + (b.h - 2 * pad) * j / 16, ACCENT.mxu, a * 0.7);
        } else if (b.k === "spm") {
          for (let j = 1; j < 6; j++) line(b.x + pad, b.y + b.h * j / 6, b.x + b.w - pad, b.y + b.h * j / 6, ACCENT.spm, a * 0.7);
          for (let i = 1; i < 8; i++) line(b.x + b.w * i / 8, b.y + 0.05, b.x + b.w * i / 8, b.y + b.h - 0.05, ACCENT.spm, a * 0.4);
        } else if (b.k === "vxu") {
          for (let i = 1; i < 16; i++) line(b.x + 0.05 + (b.w - 0.1) * i / 16, b.y + pad, b.x + 0.05 + (b.w - 0.1) * i / 16, b.y + b.h - pad, ACCENT.vxu, a * 0.7);
        } else if (b.k === "l2") {
          for (let j = 1; j < 8; j++) line(b.x + 0.05, b.y + b.h * j / 8, b.x + b.w - 0.05, b.y + b.h * j / 8, ACCENT.l2, a * 0.7);
        } else if (b.k === "io") {
          for (let i = 0; i < 40; i++) { const x = b.x + 0.1 + i * (b.w - 0.2) / 40; line(x, b.y + b.h / 2, x + (b.w - 0.2) / 40 * 0.6, b.y + b.h / 2, SOFT, vis(x) * 0.8); }
        }
      }
    }
    ctx.restore();

    // the lid
    if (st.lidA > 0.005 || st.drop > 0) {
      const lidZ = st.drop > 0 ? 0.32 : st.lidZ;
      const a = st.drop > 0 ? clamp(st.drop * 12) : st.lidA;
      ctx.save(); ctx.globalAlpha = a;
      if (st.drop > 0 && st.drop < 1) {          // coming back down toward the die: larger while nearer the camera
        const sc = lerp(1.45, 1, st.drop), c = P(S / 2, S / 2, 0.32);
        ctx.translate(c[0], c[1]); ctx.scale(sc, sc); ctx.translate(-c[0], -c[1]);
      }
      const x0 = -0.2, y0 = -0.2, w = S + 0.4;
      for (let k = 0; k <= 14; k++) {             // the lid's body: thin rounded layers, so its edges follow the rounded corners
        const zk = lidZ + 0.32 * k / 14, c = Math.round(22 + 14 * k / 14);
        ctx.save(); onPlane(zk); ctx.fillStyle = `rgb(${c},${c + 1},${c + 4})`; ctx.beginPath(); ctx.roundRect(x0, y0, w, w, 0.35); ctx.fill(); ctx.restore();
      }
      ctx.save(); onPlane(lidZ + 0.32);
      const gr = ctx.createLinearGradient(x0, y0, x0 + w, y0 + w); gr.addColorStop(0, "#3c3e44"); gr.addColorStop(0.55, "#25262b"); gr.addColorStop(1, "#18191c");
      ctx.fillStyle = gr; ctx.beginPath(); ctx.roundRect(x0, y0, w, w, 0.35); ctx.fill();
      ctx.strokeStyle = "rgba(255,255,255,0.07)"; ctx.lineWidth = 0.03; ctx.beginPath(); ctx.roundRect(x0 + 0.25, y0 + 0.25, w - 0.5, w - 0.5, 0.25); ctx.stroke();
      const cx = x0 + w / 2;
      if (logo.complete && logo.naturalWidth) ctx.drawImage(logo, cx - 1.6, y0 + 1.55, 3.2, 3.2);
      ctx.scale(0.01, 0.01);
      ctx.fillStyle = "#f3f1ec"; ctx.textAlign = "center"; ctx.textBaseline = "alphabetic";
      ctx.font = '750 100px Archivo, "Helvetica Neue", Arial, sans-serif'; ctx.letterSpacing = "16px";
      ctx.fillText("ELBERTA", cx * 100, (y0 + 6.25) * 100);
      ctx.restore(); ctx.restore();
    }

    drawLabels(st);
    if (st.cap > 0.01) {
      ctx.save(); ctx.globalAlpha = st.cap; ctx.fillStyle = SOFT; ctx.textAlign = "center";
      ctx.font = '500 11px "IBM Plex Mono", Menlo, monospace'; ctx.letterSpacing = "2px";
      ctx.fillText("ELBERTA · 4 NM · 49.7 MM²", 280, P(S / 2, S, 0)[1] + 34); ctx.restore();
    }
  }

  // ---------------------------------------------------------------- clock: plays while in view, still frame for reduced motion
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) { frame(10.5); addEventListener("resize", () => frame(10.5)); if (document.fonts) document.fonts.ready.then(() => frame(10.5)); return; }
  let clock = 0, last = performance.now(), raf = 0, visible = true;
  const loop = (now) => { clock = (clock + (now - last) / 1000) % DUR; last = now; frame(clock); raf = requestAnimationFrame(loop); };
  new IntersectionObserver((es) => { const v = es.some((e) => e.isIntersecting); if (v && !visible) { last = performance.now(); raf = requestAnimationFrame(loop); } if (!v && visible) cancelAnimationFrame(raf); visible = v; }).observe(cv);
  raf = requestAnimationFrame(loop);
})();
