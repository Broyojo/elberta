"""Cinematic render of the Elberta 28 nm test chip in Blender (Cycles), from the real placement and routing.

  blender -b -P paper/render/elberta_scene.py -- --data scene.npz --logo logo.png --fonts DIR --out DIR
        [--frames 20,90,150] [--res 1080] [--samples 64] [--save scene.blend]

scene.npz comes from paper/render/prep_scene.py. The story, at 30 fps over 600 frames:
    0-45     the closed package: a dark lid with the Elberta peach and name
   45-130    the lid lifts away; the camera eases in
  130-165    the floorplan: SRAM macros in place, each logic block a slab of its own cells, labelled
  165-345    the cells flow from their slabs to their real placement, arcing up and settling (staggered)
  345-465    the real routed wires appear, metal 4 up to metal 8, from the middle outward
  465-600    hold on the placed and routed chip; the camera drifts
Positions are the real ones from Fusion Compiler; the path between start and end is drawn for the picture.
Units: 1 Blender unit = 100 um, die centred at the origin, die top at z = 0.25."""
import math
import os
import sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
A = {"--data": "scene.npz", "--logo": "logo.png", "--fonts": "fonts", "--out": "out", "--frames": "", "--res": "1080",
     "--samples": "64", "--save": "", "--lidshot": ""}
for i in range(0, len(argv), 2):
    A[argv[i]] = argv[i + 1]

DIE = 2809.6
U = 100.0
CLASSES = ["other", "l2", "cpu", "dma", "npu", "vxu", "mxu"]
NAMES = {"mxu": "Matrix unit", "vxu": "Vector unit", "dma": "DMA + TLB", "npu": "NPU control", "cpu": "RISC-V CPU",
         "l2": "L2 cache", "other": "Bus, clocks, I/O"}
# block colours, lifted for a dark stage
BCOL = {"other": "#8f8b82", "l2": "#e2b47c", "cpu": "#e58a3c", "dma": "#7f95cc", "npu": "#a9b8dc", "vxu": "#5fc4b6", "mxu": "#22a597"}
LCOL = {"M4": "#9fb6ff", "M5": "#bfe9ff", "M6": "#ffd7a0", "M7": "#ffc27a", "M8": "#fff6e6"}
LZ = {"M4": 0.30, "M5": 0.33, "M6": 0.36, "M7": 0.39, "M8": 0.42}
TOP = 0.25
F_LID0, F_LID1, F_PLAN, F_FLOW1, F_ROUTE1, F_END = 45, 130, 165, 345, 465, 600


def srgb(h, k=1.0):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return (lin[0] * k, lin[1] * k, lin[2] * k, 1.0)


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- scene ----
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.frame_start, sc.frame_end = 0, F_END - 1
sc.render.fps = 30
res = int(A["--res"])
sc.render.resolution_x = sc.render.resolution_y = res
sc.cycles.samples = int(A["--samples"])
sc.cycles.use_denoising = True
sc.cycles.max_bounces = 6
sc.render.film_transparent = False
try:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "OPTIX"
    sc.cycles.device = "GPU"
    sc.cycles.denoiser = "OPTIX"
except Exception as e:  # noqa: BLE001
    print("GPU setup failed, using CPU:", e)
try:
    sc.view_settings.view_transform = "AgX"
    for look in ("AgX - Medium High Contrast", "Medium High Contrast"):
        try:
            sc.view_settings.look = look
            break
        except TypeError:
            pass
except TypeError:
    pass

D = np.load(A["--data"])


def mat(name, base="#000000", metal=0.0, rough=0.5, emit=None, estr=0.0, coat=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = srgb(base)
    p.inputs["Metallic"].default_value = metal
    p.inputs["Roughness"].default_value = rough
    if coat:
        p.inputs["Coat Weight"].default_value = coat
        p.inputs["Coat Roughness"].default_value = 0.08
    if emit:
        p.inputs["Emission Color"].default_value = srgb(emit)
        p.inputs["Emission Strength"].default_value = estr
    return m


def box(name, sx, sy, sz, loc, material, bevel=0.0, segs=4):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    o = bpy.context.object
    o.name = name
    o.scale = (sx, sy, sz)
    bpy.ops.object.transform_apply(scale=True)
    if bevel:
        bm = o.modifiers.new("bevel", "BEVEL")
        bm.width, bm.segments, bm.limit_method = bevel, segs, "ANGLE"
    o.data.materials.append(material)
    return o


# world: a dark studio; the HDRI lights reflections but the camera sees near-black
world = bpy.data.worlds.new("world")
sc.world = world
world.use_nodes = True
wn, wl = world.node_tree.nodes, world.node_tree.links
for n in list(wn):
    wn.remove(n)
env = wn.new("ShaderNodeTexEnvironment")
hdri = os.path.join(os.path.dirname(bpy.app.binary_path), f"{bpy.app.version[0]}.{bpy.app.version[1]}", "datafiles",
                    "studiolights", "world", "studio.exr")
env.image = bpy.data.images.load(hdri)
bg = wn.new("ShaderNodeBackground"); bg.inputs["Strength"].default_value = 0.35
bgc = wn.new("ShaderNodeBackground"); bgc.inputs["Color"].default_value = srgb("#0b0c0e"); bgc.inputs["Strength"].default_value = 1.0
lp = wn.new("ShaderNodeLightPath")
mix = wn.new("ShaderNodeMixShader")
out = wn.new("ShaderNodeOutputWorld")
wl.new(env.outputs["Color"], bg.inputs["Color"])
wl.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
wl.new(bg.outputs["Background"], mix.inputs[1])
wl.new(bgc.outputs["Background"], mix.inputs[2])
wl.new(mix.outputs["Shader"], out.inputs["Surface"])

# floor, package substrate and die
box("floor", 400, 400, 0.1, (0, 0, -0.75), mat("floor", "#0c0d0f", rough=0.6))
box("substrate", 34, 34, 0.6, (0, 0, -0.3), mat("substrate", "#15181a", metal=0.0, rough=0.45, coat=0.4), bevel=0.25)
box("die", DIE / U, DIE / U, TOP, (0, 0, TOP / 2), mat("silicon", "#0d0f12", metal=0.35, rough=0.22, coat=0.6), bevel=0.02)

# SRAM macros, slightly raised, metallic with their block's tint
for k, x0, y0, x1, y1 in D["macros"]:
    cl = CLASSES[int(k)]
    if not bpy.data.materials.get("macro_" + cl):   # dark metal with a hint of the block's colour
        tint = [int(BCOL[cl][i:i + 2], 16) for i in (1, 3, 5)]
        dark = "#" + "".join(f"{int(0.28 * v + 0.72 * 0x26):02x}" for v in tint)
        mat("macro_" + cl, dark, metal=0.75, rough=0.3, emit=BCOL[cl], estr=0.04)
    mm = bpy.data.materials["macro_" + cl]
    cx, cy = ((x0 + x1) / 2 - DIE / 2) / U, ((y0 + y1) / 2 - DIE / 2) / U
    box("macro", (x1 - x0) / U, (y1 - y0) / U, 0.035, (cx, cy, TOP + 0.0175), mm)

# ---------------------------------------------------------------- cells ----
cells, ccls, cstart, cdelay = D["cells"], D["ccls"], D["cstart"], D["cdelay"]
N = len(cells)
end = np.stack([(cells[:, 0] - DIE / 2) / U, (cells[:, 1] - DIE / 2) / U, np.full(N, TOP + 0.012)], 1).astype(np.float32)
start = np.stack([(cstart[:, 0] - DIE / 2) / U, (cstart[:, 1] - DIE / 2) / U, np.full(N, TOP + 0.012)], 1).astype(np.float32)
rng = np.random.default_rng(5)
arc = (0.35 + 0.65 * rng.random(N)).astype(np.float32)           # how high each cell arcs while it travels
side = (rng.random(N) - 0.5).astype(np.float32)                  # sideways bow of its path
dirv = end[:, :2] - start[:, :2]
perp = np.stack([-dirv[:, 1], dirv[:, 0]], 1)

me = bpy.data.meshes.new("cells")
me.vertices.add(N)
me.vertices.foreach_set("co", start.ravel())
size = np.stack([cells[:, 2] / U * 1.5, cells[:, 3] / U * 1.5, np.full(N, 0.02)], 1).astype(np.float32)
a = me.attributes.new("size", "FLOAT_VECTOR", "POINT"); a.data.foreach_set("vector", size.ravel())
cols = np.array([srgb(BCOL[c])[:3] for c in CLASSES], np.float32)[ccls]
a = me.attributes.new("col", "FLOAT_COLOR", "POINT")
a.data.foreach_set("color", np.concatenate([cols, np.ones((N, 1), np.float32)], 1).ravel())
cobj = bpy.data.objects.new("cells", me)
sc.collection.objects.link(cobj)

cm = bpy.data.materials.new("cell")
cm.use_nodes = True
nt = cm.node_tree
p = nt.nodes["Principled BSDF"]
at = nt.nodes.new("ShaderNodeAttribute"); at.attribute_type = "INSTANCER"; at.attribute_name = "col"
nt.links.new(at.outputs["Color"], p.inputs["Base Color"])
nt.links.new(at.outputs["Color"], p.inputs["Emission Color"])
p.inputs["Emission Strength"].default_value = 0.55
p.inputs["Roughness"].default_value = 0.35
p.inputs["Metallic"].default_value = 0.2

ng = bpy.data.node_groups.new("cell_instances", "GeometryNodeTree")
ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
gi, go = ng.nodes.new("NodeGroupInput"), ng.nodes.new("NodeGroupOutput")
m2p = ng.nodes.new("GeometryNodeMeshToPoints")
cube = ng.nodes.new("GeometryNodeMeshCube")
setm = ng.nodes.new("GeometryNodeSetMaterial"); setm.inputs["Material"].default_value = cm
iop = ng.nodes.new("GeometryNodeInstanceOnPoints")
na = ng.nodes.new("GeometryNodeInputNamedAttribute"); na.data_type = "FLOAT_VECTOR"; na.inputs["Name"].default_value = "size"
ng.links.new(gi.outputs[0], m2p.inputs["Mesh"])
ng.links.new(cube.outputs["Mesh"], setm.inputs["Geometry"])
ng.links.new(m2p.outputs["Points"], iop.inputs["Points"])
ng.links.new(setm.outputs["Geometry"], iop.inputs["Instance"])
ng.links.new(na.outputs["Attribute"], iop.inputs["Scale"])
ng.links.new(iop.outputs["Instances"], go.inputs[0])
cobj.modifiers.new("instances", "NODES").node_group = ng


def cell_positions(frame):
    T = (frame - F_PLAN) / (F_FLOW1 - F_PLAN)
    if T <= 0:
        return start
    if T >= 1:
        return end
    f = smooth((T * 1.6 - cdelay * 0.6) / 1.0)                     # every cell has arrived at T = 1
    s = np.sin(np.pi * f)
    pos = start + (end - start) * f[:, None]
    pos[:, :2] += perp * (side * 0.22 * s)[:, None]
    pos[:, 2] += 0.32 * arc * s
    return pos.astype(np.float32)


# ---------------------------------------------------------------- wires ----
def wire_layer(L, rows, z):
    n = len(rows)
    x0, y0, x1, y1, app = [rows[:, i] for i in range(5)]
    wmin = 0.9   # um: real wires are far thinner than a pixel, so draw each at least this wide
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hw = np.maximum(x1 - x0, wmin) / 2
    hh = np.maximum(y1 - y0, wmin) / 2
    v = np.zeros((n, 4, 3), np.float32)
    for k, (sx, sy) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
        v[:, k, 0] = (cx + sx * hw - DIE / 2) / U
        v[:, k, 1] = (cy + sy * hh - DIE / 2) / U
        v[:, k, 2] = z
    m = bpy.data.meshes.new("wires_" + L)
    m.vertices.add(4 * n); m.vertices.foreach_set("co", v.ravel())
    m.loops.add(4 * n); m.loops.foreach_set("vertex_index", np.arange(4 * n, dtype=np.int32))
    m.polygons.add(n); m.polygons.foreach_set("loop_start", np.arange(0, 4 * n, 4, dtype=np.int32))
    m.update(calc_edges=True)
    at = m.attributes.new("appear", "FLOAT", "FACE"); at.data.foreach_set("value", app.astype(np.float32))
    o = bpy.data.objects.new("wires_" + L, m)
    sc.collection.objects.link(o)
    # emission where the wire has appeared, transparent elsewhere; the reveal value is keyframed
    wm = bpy.data.materials.new("wire_" + L)
    wm.use_nodes = True
    t = wm.node_tree
    for nd in list(t.nodes):
        t.nodes.remove(nd)
    o_ = t.nodes.new("ShaderNodeOutputMaterial")
    em = t.nodes.new("ShaderNodeEmission"); em.inputs["Color"].default_value = srgb(LCOL[L]); em.inputs["Strength"].default_value = {"M4": 0.9, "M5": 1.0, "M6": 1.4, "M7": 1.8, "M8": 2.5}[L]
    tr = t.nodes.new("ShaderNodeBsdfTransparent")
    mx = t.nodes.new("ShaderNodeMixShader")
    att = t.nodes.new("ShaderNodeAttribute"); att.attribute_name = "appear"
    rv = t.nodes.new("ShaderNodeValue"); rv.name = "reveal"; rv.outputs[0].default_value = 0.0
    lt = t.nodes.new("ShaderNodeMath"); lt.operation = "LESS_THAN"
    t.links.new(att.outputs["Fac"], lt.inputs[0]); t.links.new(rv.outputs[0], lt.inputs[1])
    t.links.new(lt.outputs[0], mx.inputs["Fac"])
    t.links.new(tr.outputs[0], mx.inputs[1]); t.links.new(em.outputs[0], mx.inputs[2])
    t.links.new(mx.outputs[0], o_.inputs["Surface"])
    m.materials.append(wm)
    o.visible_shadow = False
    return rv


reveals = []
for i, L in enumerate(LZ):
    rv = wire_layer(L, D["wires_" + L], TOP + LZ[L] - 0.25 + 0.05)
    f0 = F_FLOW1 + i * 12
    f1 = F_ROUTE1 - (len(LZ) - 1 - i) * 6
    for f, val in ((0, 0.0), (f0, 0.0), (f1, 1.001)):
        rv.outputs[0].default_value = val
        rv.outputs[0].keyframe_insert("default_value", frame=f)
    reveals.append(rv)

# ---------------------------------------------------------------- labels ----
fdir = A["--fonts"]
fbold = bpy.data.fonts.load(os.path.join(fdir, "archivo-latin-800-normal.woff"))
fmono = bpy.data.fonts.load(os.path.join(fdir, "ibm-plex-mono-latin-500-normal.woff"))
lab = bpy.data.materials.new("label")
lab.use_nodes = True
t = lab.node_tree
for nd in list(t.nodes):
    t.nodes.remove(nd)
lo = t.nodes.new("ShaderNodeOutputMaterial")
le = t.nodes.new("ShaderNodeEmission"); le.inputs["Color"].default_value = srgb("#ffffff"); le.inputs["Strength"].default_value = 2.0
ltr = t.nodes.new("ShaderNodeBsdfTransparent")
lmx = t.nodes.new("ShaderNodeMixShader")
lv = t.nodes.new("ShaderNodeValue"); lv.name = "show"
t.links.new(lv.outputs[0], lmx.inputs["Fac"]); t.links.new(ltr.outputs[0], lmx.inputs[1]); t.links.new(le.outputs[0], lmx.inputs[2])
t.links.new(lmx.outputs[0], lo.inputs["Surface"])
for f, val in ((0, 0.0), (F_LID1 - 10, 0.0), (F_PLAN - 8, 1.0), (F_PLAN + 12, 1.0), (F_PLAN + 30, 0.0)):
    lv.outputs[0].default_value = val
    lv.outputs[0].keyframe_insert("default_value", frame=f)
for k, x0, y0, x1, y1 in D["rects"]:
    cl = CLASSES[int(k)]
    w, h = (x1 - x0) / U, (y1 - y0) / U
    name = NAMES[cl] if w > 5.5 else {"npu": "NPU", "cpu": "CPU", "l2": "L2"}.get(cl, NAMES[cl])
    bpy.ops.object.text_add(location=(((x0 + x1) / 2 - DIE / 2) / U, ((y0 + y1) / 2 - DIE / 2) / U, TOP + 0.05))
    o = bpy.context.object
    o.data.body = name
    o.data.font = fbold
    o.data.align_x, o.data.align_y = "CENTER", "CENTER"
    o.data.size = max(0.55, min(1.15, min(w, h) / 4.2))
    o.data.materials.append(lab)

# ---------------------------------------------------------------- lid ----
lidm = mat("lid", "#2a2c31", metal=0.85, rough=0.28)
lid = box("lid", 31.5, 31.5, 1.1, (0, 0, TOP + 0.6), lidm, bevel=0.55, segs=8)
inset = box("lid_inset", 28.8, 28.8, 0.06, (0, 0, TOP + 1.16), mat("lid_top", "#1d1f23", metal=0.7, rough=0.42), bevel=0.4)
inset.parent = lid
inset.matrix_parent_inverse = lid.matrix_world.inverted()
bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 4.2, TOP + 1.20))
logo = bpy.context.object
logo.scale = (10.5, 10.5, 1)
lm = bpy.data.materials.new("logo")
lm.use_nodes = True
t = lm.node_tree
p = t.nodes["Principled BSDF"]
tex = t.nodes.new("ShaderNodeTexImage"); tex.image = bpy.data.images.load(A["--logo"])
t.links.new(tex.outputs["Color"], p.inputs["Base Color"]); t.links.new(tex.outputs["Alpha"], p.inputs["Alpha"])
t.links.new(tex.outputs["Color"], p.inputs["Emission Color"]); p.inputs["Emission Strength"].default_value = 0.25
p.inputs["Roughness"].default_value = 0.3
logo.data.materials.append(lm)
logo.parent = lid
logo.matrix_parent_inverse = lid.matrix_world.inverted()
for body, font, size, y, colr, strength in (("ELBERTA", fbold, 2.7, -4.9, "#f3f1ec", 1.2), ("RISC-V · 28 NM TEST CHIP", fmono, 0.78, -7.1, "#9a9ca1", 0.6)):
    bpy.ops.object.text_add(location=(0, y, TOP + 1.2))
    o = bpy.context.object
    o.data.body, o.data.font, o.data.size = body, font, size
    o.data.align_x, o.data.align_y = "CENTER", "CENTER"
    o.data.space_character = 1.12 if body == "ELBERTA" else 1.2
    o.data.materials.append(mat("text_" + body[:3], colr, rough=0.4, emit=colr, estr=strength))
    o.parent = lid
    o.matrix_parent_inverse = lid.matrix_world.inverted()
# the lid lifts up and away from the camera, tilting back
for f, loc, rot in ((0, (0, 0, 0), 0.0), (F_LID0, (0, 0, 0), 0.0), (F_LID1, (7, 16, 22), -0.55)):
    lid.location, lid.rotation_euler = loc, (rot, 0, 0)
    lid.keyframe_insert("location", frame=f); lid.keyframe_insert("rotation_euler", frame=f)

# ---------------------------------------------------------------- lights, camera ----
def area(name, loc, size, energy, color="#ffffff"):
    ld = bpy.data.lights.new(name, "AREA")
    ld.size, ld.energy, ld.color = size, energy, srgb(color)[:3]
    o = bpy.data.objects.new(name, ld)
    sc.collection.objects.link(o)
    o.location = loc
    tc = o.constraints.new("TRACK_TO"); tc.target = cobj; tc.track_axis, tc.up_axis = "TRACK_NEGATIVE_Z", "UP_Y"
    return o


area("key", (-26, -22, 34), 22, 60000, "#fff4ea")
area("rim", (30, 28, 14), 14, 26000, "#cfe4ff")
area("fill", (24, -30, 10), 18, 6000, "#ffffff")

cam_d = bpy.data.cameras.new("cam")
cam_d.lens = 55
cam_d.dof.use_dof = True
cam_d.dof.aperture_fstop = 4.5
cam = bpy.data.objects.new("cam", cam_d)
sc.collection.objects.link(cam)
sc.camera = cam
aim = bpy.data.objects.new("aim", None)
sc.collection.objects.link(aim)
cam_d.dof.focus_object = aim
tc = cam.constraints.new("TRACK_TO"); tc.target = aim; tc.track_axis, tc.up_axis = "TRACK_NEGATIVE_Z", "UP_Y"


def orbit(dist, elev, az):
    e, a_ = math.radians(elev), math.radians(az)
    return (dist * math.cos(e) * math.sin(a_), -dist * math.cos(e) * math.cos(a_), dist * math.sin(e))


for f, dist, elev, az, aimz in ((0, 60, 52, -32, 1.2), (F_LID1, 54, 56, -26, 0.4), (F_FLOW1, 50, 58, -18, 0.3), (F_END - 1, 47, 60, -8, 0.3)):
    cam.location = orbit(dist, elev, az)
    aim.location = (0, 0, aimz)
    cam.keyframe_insert("location", frame=f)
    aim.keyframe_insert("location", frame=f)
for o in (cam, aim, lid):
    if o.animation_data and o.animation_data.action:
        try:
            for fc in o.animation_data.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation, kp.easing = "BEZIER", "AUTO"
        except AttributeError:
            pass   # newer animation data layout; Blender's default Bezier easing applies


# ---------------------------------------------------------------- per frame ----
def on_frame(scene, *_):
    pos = cell_positions(scene.frame_current)
    me.vertices.foreach_set("co", pos.ravel())
    me.update()


bpy.app.handlers.frame_change_pre.append(on_frame)

if A.get("--lidshot"):
    # a straight-down product shot of the closed package on a transparent background, for the project page
    for o in sc.objects:
        if o.name.startswith(("floor", "cells", "wires", "macro", "Text", "die")) and o.parent is None:
            o.hide_render = True
    cam.constraints.clear()
    cam.animation_data_clear()
    cam_d.type = "ORTHO"
    cam_d.ortho_scale = 35.0
    cam_d.dof.use_dof = False
    cam.location, cam.rotation_euler = (0, 0, 60), (0, 0, 0)
    sc.render.film_transparent = True
    sc.render.resolution_x = sc.render.resolution_y = int(A["--res"])
    sc.frame_set(0)
    sc.render.filepath = A["--lidshot"]
    bpy.ops.render.render(write_still=True)
    print("rendered lid shot", flush=True)
    sys.exit(0)

if A["--save"]:
    bpy.ops.wm.save_as_mainfile(filepath=A["--save"])
os.makedirs(A["--out"], exist_ok=True)
frames = [int(f) for f in A["--frames"].split(",") if f] if A["--frames"] else list(range(sc.frame_start, sc.frame_end + 1))
for f in frames:
    sc.frame_set(f)
    on_frame(sc)
    sc.render.filepath = os.path.join(A["--out"], f"f{f:04d}.png")
    bpy.ops.render.render(write_still=True)
    print("rendered", f, flush=True)
