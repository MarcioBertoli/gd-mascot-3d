"""
GD mascot -> 3D neon glass figure (Blender 4.x)
Scripting workspace > Text > New > paste > Run Script.
Exports gd_mascot.glb next to the saved .blend (or to your Desktop if the file was never saved);
a popup shows the exact path when it finishes. F12 renders the artwork's framing (Cycles).
Headless:  blender -b --python gd_mascot.py -- C:/path/gd_mascot.glb

How it is built: the silhouette is traced from the 2D artwork and inflated like a balloon
(Poisson inflation), so arms and legs get round cross-sections and head/torso get real volume.
The cap is a real cap (glowing band + sideways brim), the eyes are real eyeballs, and the GD
logotype is rebuilt from the artwork's own geometry. Tune section 1 only.
"""
import bpy, bmesh, math, os, random, sys
import numpy as np
from mathutils import Matrix, Vector

C = bpy.context

# ---------- 1. PARAMETERS (the only section you need to tune) ----------
# Outline traced from the 1024x1024 artwork: (x, y) pixels, y pointing DOWN, clockwise.
# (The cap brim is built separately in 3D, so it is not part of this outline.)
OUTLINE = [
    # cap back ledge + dome
    (381, 219), (361, 219), (361, 208), (365, 197), (372, 182), (382, 166), (398, 147), (415, 133),
    (432, 121), (452, 112), (475, 106), (500, 104), (525, 106), (545, 112), (565, 123), (582, 137),
    (596, 153), (606, 170), (612, 184), (614, 191), (616, 211),
    # head right side + nose + chin
    (614, 255), (637, 255), (638, 277), (614, 278), (612, 340), (609, 346), (600, 351), (585, 354),
    (574, 358), (567, 366), (564, 380),
    # right neck slot
    (564, 447), (568, 457), (578, 462), (590, 462), (600, 456), (604, 445), (604, 400), (607, 390), (614, 384),
    # right arm (hook)
    (637, 382), (687, 381), (737, 387), (770, 400), (800, 418), (825, 440), (845, 463), (860, 487),
    (872, 508), (879, 524), (878, 535), (870, 542), (858, 543), (845, 534), (828, 515), (806, 499),
    (780, 487), (750, 480), (720, 479), (692, 485), (668, 494), (657, 505), (651, 518), (652, 538), (657, 558),
    # right leg + foot
    (665, 590), (674, 625), (686, 668), (702, 722), (721, 776), (735, 812), (740, 826),
    (712, 858), (686, 889), (684, 885), (692, 862), (699, 838),
    (662, 808), (612, 772), (562, 733), (512, 695), (488, 676), (472, 667),
    # left leg + foot
    (455, 676), (400, 712), (350, 737), (300, 762), (250, 787), (222, 804),
    (200, 791), (178, 775), (171, 767), (173, 762), (185, 765), (202, 770),
    (222, 745), (240, 722), (258, 690), (272, 660), (285, 632), (298, 602), (310, 572), (318, 548),
    (320, 535), (316, 522), (305, 510),
    # left arm
    (285, 499), (260, 486), (230, 465), (203, 438), (180, 405), (162, 375), (151, 357), (150, 349),
    (158, 344), (170, 344), (185, 352), (205, 368), (240, 391), (280, 406), (320, 412), (348, 413),
    # left neck slot + head left edge
    (348, 455), (353, 466), (365, 471), (376, 466), (381, 455), (381, 300),
]
PX, FOOT_Y = 0.003, 889   # metres per artwork pixel; artwork y that touches the floor (z = 0)
GRID     = 0.009          # body mesh resolution (m)
DEPTH    = 1.0            # 1.0 = round arms/legs like a toy; 0.6 = flatter
MAX_HALF = 0.30           # limits the half-thickness of the widest parts (m)
CAP  = dict(line=((361, 219), (616, 211)), brim_tip=716, brim_y=201, brim_thick=0.058)
EYES = dict(px=[(452, 252), (543, 252)], r=24, look=(14.0, 4.0), pupils=True)  # look: deg right, up
LOGO = dict(centre=(470.7, 530.55), relief=0.012)
RING = dict(centre=(510.8, 492.7), a=453.5, b=229.7, angle=-9.21, tube=0.006, comet=(837, 287))
NET  = dict(fibers=90, nodes=60, radius=0.0026, lift=0.004)
GLOW = 1.0                # overall brightness of everything that glows
BASE = False              # True = add a round display base under the feet
OUT_PATH = None           # e.g. r"C:\Users\me\Desktop\gd_mascot.glb"; None = automatic

# ---------- 0. SETUP (safe inside the UI) ----------
if C.object and C.object.mode != 'OBJECT':
    bpy.ops.object.mode_set(mode='OBJECT')
for ob in list(C.scene.objects):
    bpy.data.objects.remove(ob, do_unlink=True)
for datablocks in (bpy.data.meshes, bpy.data.curves, bpy.data.metaballs, bpy.data.materials,
                   bpy.data.lights, bpy.data.cameras, bpy.data.worlds, bpy.data.images):
    for block in list(datablocks):
        if block.users == 0:
            datablocks.remove(block)
coll = C.scene.collection
C.view_layer.active_layer_collection = C.view_layer.layer_collection

def W(px, py):
    """artwork pixel -> world (x, z); y = 0 is the middle of the figure."""
    return ((px - 512) * PX, (FOOT_Y - py) * PX)

POLY = np.array([W(*p) for p in OUTLINE], dtype=np.float64)
SEG_A, SEG_B = POLY, np.roll(POLY, -1, axis=0)

def sdf(pts):
    """Signed distance (m) from (x, z) points to the outline: > 0 inside the figure."""
    pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    out = np.empty(len(pts))
    ab = (SEG_B - SEG_A)[None]; ab2 = (ab * ab).sum(-1)
    for s in range(0, len(pts), 4096):
        p = pts[s:s + 4096][:, None, :]
        ap = p - SEG_A[None]
        t = np.clip((ap * ab).sum(-1) / ab2, 0.0, 1.0)
        d = np.sqrt(((ap - ab * t[..., None]) ** 2).sum(-1)).min(1)
        x, z = p[..., 0], p[..., 1]
        ay, by, ax, bx = SEG_A[None, :, 1], SEG_B[None, :, 1], SEG_A[None, :, 0], SEG_B[None, :, 0]
        dz = np.where(by - ay == 0, 1e-12, by - ay)
        crosses = ((ay > z) != (by > z)) & (x < ax + (z - ay) * (bx - ax) / dz)
        out[s:s + 4096] = np.where(crosses.sum(1) % 2 == 1, d, -d)
    return out

def active():
    return C.view_layer.objects.active

def evaluated_mesh(ob):
    dg = C.evaluated_depsgraph_get()
    return bpy.data.meshes.new_from_object(ob.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)

def to_mesh_object(ob, name):
    me = evaluated_mesh(ob); ob.name = name + "_src"; me.name = name
    new = bpy.data.objects.new(name, me); coll.objects.link(new)
    new.matrix_world = ob.matrix_world.copy()
    bpy.data.objects.remove(ob, do_unlink=True)
    return new

def bake_transform(ob):
    ob.data.transform(ob.matrix_world); ob.matrix_world = Matrix.Identity(4)

def smooth(ob):
    me = ob.data
    if hasattr(me, "shade_smooth"):
        me.shade_smooth()
    else:
        for p in me.polygons:
            p.use_smooth = True

def node_of_type(tree, kind):
    return next(n for n in tree.nodes if n.type == kind)  # by type: works with a translated UI

def verts_np(me):
    co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)

UV_X0, UV_Z1 = W(60, 90)
UV_X1, UV_Z0 = W(970, 900)

def planar_uv(ob, box=None):
    """Front projection onto a fixed (x, z) frame, so one gradient texture covers every part."""
    C.view_layer.update()
    me = ob.data
    while me.uv_layers:  # primitives / curves bring their own UVs; the textures must use ours
        me.uv_layers.remove(me.uv_layers[0])
    uv = me.uv_layers.new(name="UVMap")
    co = verts_np(me); m = np.array(ob.matrix_world)
    wco = co @ m[:3, :3].T + m[:3, 3]
    idx = np.empty(len(me.loops), dtype=np.int64); me.loops.foreach_get("vertex_index", idx)
    x0, x1, z0, z1 = box or (UV_X0, UV_X1, UV_Z0, UV_Z1)
    u = (wco[idx, 0] - x0) / (x1 - x0); v = (wco[idx, 2] - z0) / (z1 - z0)
    uv.data.foreach_set("uv", np.stack([u, v], 1).ravel())

# ---------- 2. COLOURS + MATERIALS ----------
def grad_rgb(u, v):
    """cyan (left) -> electric blue -> violet (right), orange at the cap and at the orbit's comet."""
    cyan, blue = np.array([0.10, 0.52, 1.00]), np.array([0.14, 0.28, 1.00])
    violet, orange = np.array([0.62, 0.22, 1.00]), np.array([1.00, 0.52, 0.10])
    t1 = np.clip((u - 0.10) / 0.30, 0, 1); t2 = np.clip((u - 0.50) / 0.35, 0, 1)
    col = cyan * (1 - t1) + blue * t1
    col = col * (1 - t2) + violet * t2
    glow = (np.exp(-((u - 0.60) ** 2 + (v - 0.92) ** 2) / (2 * 0.090 ** 2)) +   # cap dome + brim
            np.exp(-((u - 0.86) ** 2 + (v - 0.74) ** 2) / (2 * 0.100 ** 2)))    # orbit comet
    w = np.clip(glow, 0, 1)
    return col * (1 - w) + orange * w

def store_image(name, rgb):
    h, w = rgb.shape[:2]
    rgba = np.concatenate([rgb, np.ones((h, w, 1))], 2)
    img = bpy.data.images.new(name, w, h, alpha=False)
    img.pixels.foreach_set(rgba.astype(np.float32).ravel())
    try:
        img.pack()
    except Exception:
        pass
    return img

def gradient_image(name, lighten=0.0, size=256):
    u = np.linspace(0, 1, size)[None, :, None]; v = np.linspace(0, 1, size)[:, None, None]
    col = np.broadcast_to(grad_rgb(u, v), (size, size, 3))
    return store_image(name, col * (1 - lighten) + lighten)

def body_image(name, size=512, core=0.26, rim=1.25, falloff=0.032):
    """Gradient that is bright just inside the outline and darker in the middle (neon glass)."""
    u = np.linspace(0, 1, size)[None, :, None]; v = np.linspace(0, 1, size)[:, None, None]
    U, V = np.meshgrid(np.linspace(0, 1, size), np.linspace(0, 1, size))
    xz = np.stack([UV_X0 + U.ravel() * (UV_X1 - UV_X0), UV_Z0 + V.ravel() * (UV_Z1 - UV_Z0)], 1)
    d = np.maximum(sdf(xz), 0.0).reshape(size, size, 1)
    return store_image(name, np.clip(grad_rgb(u, v) * (core + rim * np.exp(-d / falloff)), 0, 1))

def logo_image(name, size=128):
    """GD logotype colours: cyan G -> light blue bar -> lilac D, lighter at the top."""
    u = np.linspace(0, 1, size)[None, :, None]; v = np.linspace(0, 1, size)[:, None, None]
    c0, c1, c2 = np.array([0.25, 0.92, 1.0]), np.array([0.48, 0.74, 1.0]), np.array([0.80, 0.62, 1.0])
    col = np.where(u < 0.5, c0 + (c1 - c0) * (u / 0.5), c1 + (c2 - c1) * ((u - 0.5) / 0.5))
    col = col * (0.85 + 0.15 * v)
    return store_image(name, np.clip(col + (1 - col) * 0.18, 0, 1))

def pbr(name, base, metallic=0.0, rough=0.4, transmission=0.0, ior=1.45,
        emission=None, em_strength=0.0, coat=0.0, texture=None):
    m = bpy.data.materials.new(name)
    if hasattr(m, "use_nodes"):
        m.use_nodes = True
    nt = m.node_tree
    b = node_of_type(nt, 'BSDF_PRINCIPLED')
    def s(k, v):
        for key in (k, k.replace(" Weight", "")):
            if key in b.inputs:
                b.inputs[key].default_value = v; return
    s("Base Color", (*base, 1.0)); s("Metallic", metallic); s("Roughness", rough)
    s("IOR", ior); s("Transmission Weight", transmission); s("Coat Weight", coat)
    if emission:
        s("Emission Color", (*emission, 1.0)); s("Emission", (*emission, 1.0))
        s("Emission Strength", em_strength * GLOW)
    if texture:
        t = nt.nodes.new('ShaderNodeTexImage'); t.image = texture; t.extension = 'EXTEND'
        t.location = (-420, 260)
        nt.links.new(t.outputs['Color'], b.inputs['Base Color'])
        if emission:
            key = 'Emission Color' if 'Emission Color' in b.inputs else 'Emission'
            nt.links.new(t.outputs['Color'], b.inputs[key])
    return m

GRAD       = gradient_image("GD_Gradient")
GRAD_LIGHT = gradient_image("GD_GradientLight", lighten=0.15)
BODY_TEX   = body_image("GD_BodyGlow")
LOGO_TEX   = logo_image("GD_LogoGradient")
M_GLASS  = pbr("GD_Glass", (1, 1, 1), rough=0.12, transmission=1.0, ior=1.33, coat=0.6,
               emission=(1, 1, 1), em_strength=0.65, texture=BODY_TEX)
M_CAP    = pbr("GD_Cap", (1, 1, 1), rough=0.2, transmission=0.6, ior=1.4, coat=1.0,
               emission=(1, 1, 1), em_strength=0.9, texture=BODY_TEX)
M_EDGE   = pbr("GD_Edge", (1, 1, 1), emission=(1, 1, 1), em_strength=3.0, texture=GRAD)
M_BAND   = pbr("GD_CapBand", (1, 1, 1), emission=(1, 1, 1), em_strength=3.5, texture=GRAD)
M_ORBIT  = pbr("GD_Orbit", (1, 1, 1), emission=(1, 1, 1), em_strength=3.5, texture=GRAD)
M_FIBER  = pbr("GD_Fiber", (1, 1, 1), emission=(1, 1, 1), em_strength=1.8, texture=GRAD)
M_LOGO   = pbr("GD_Logo", (1, 1, 1), rough=0.15, coat=1.0, emission=(1, 1, 1), em_strength=2.4,
               texture=LOGO_TEX)
M_SCLERA = pbr("GD_EyeWhite", (0.92, 0.97, 1.0), rough=0.06, coat=1.0, emission=(0.85, 0.95, 1.0),
               em_strength=0.35)
M_IRIS   = pbr("GD_EyeIris", (0.10, 0.70, 1.0), rough=0.08, coat=1.0, emission=(0.10, 0.70, 1.0),
               em_strength=3.0)
M_PUPIL  = pbr("GD_EyePupil", (0.008, 0.012, 0.03), rough=0.04, coat=1.0)
M_GLINT  = pbr("GD_EyeGlint", (1, 1, 1), emission=(1, 1, 1), em_strength=6.0)
M_NODE_C = pbr("GD_NodeCyan", (0.25, 0.62, 1.0), emission=(0.25, 0.62, 1.0), em_strength=1.8)
M_NODE_O = pbr("GD_NodeOrange", (1.0, 0.48, 0.08), emission=(1.0, 0.48, 0.08), em_strength=2.0)
M_NODE_V = pbr("GD_NodeViolet", (0.66, 0.32, 1.0), emission=(0.66, 0.32, 1.0), em_strength=1.8)
M_COMET  = pbr("GD_Comet", (1.0, 0.62, 0.22), emission=(1.0, 0.62, 0.22), em_strength=20)

# ---------- 3. BODY (outline inflated like a balloon -> round toy volume) ----------
def poisson(inside, g):
    """u with -laplacian(u) = 1 inside and u = 0 outside (conjugate gradients).
    sqrt(2u) is exactly the half-thickness of a round tube, so limbs come out round."""
    m = inside.astype(np.float64)
    def A(p):
        q = 4.0 * p
        q[1:, :] -= p[:-1, :]; q[:-1, :] -= p[1:, :]
        q[:, 1:] -= p[:, :-1]; q[:, :-1] -= p[:, 1:]
        return q * m / (g * g)
    x = np.zeros_like(m); r = m.copy(); p = r.copy(); rr = r0 = float((r * r).sum())
    for _ in range(8000):
        Ap = A(p); alpha = rr / float((p * Ap).sum())
        x += alpha * p; r -= alpha * Ap
        rr_new = float((r * r).sum())
        if rr_new < 1e-12 * r0:
            break
        p = r + (rr_new / rr) * p; rr = rr_new
    return x

def build_body():
    global GX, GZ, HGRID
    lo, hi = POLY.min(0) - 3 * GRID, POLY.max(0) + 3 * GRID
    nx = int(np.ceil((hi[0] - lo[0]) / GRID)) + 1
    nz = int(np.ceil((hi[1] - lo[1]) / GRID)) + 1
    GX, GZ = lo[0] + GRID * np.arange(nx), lo[1] + GRID * np.arange(nz)
    MX, MZ = np.meshgrid(GX, GZ, indexing='ij')
    S = sdf(np.stack([MX.ravel(), MZ.ravel()], 1)).reshape(nx, nz)
    inside = S > 0
    u = poisson(inside, GRID)
    HGRID = MAX_HALF * np.tanh(DEPTH * np.sqrt(2.0 * np.maximum(u, 0.0)) / MAX_HALF) * inside
    verts, faces, corner, cross = [], [], {}, {}

    def corner_ids(i, j):
        if (i, j) not in corner:
            corner[(i, j)] = (len(verts), len(verts) + 1)
            verts.append((GX[i], -HGRID[i, j], GZ[j])); verts.append((GX[i], HGRID[i, j], GZ[j]))
        return corner[(i, j)]

    def cross_id(key):                      # rim vertex where the outline cuts a grid edge
        if key not in cross:
            kind, i, j = key
            i2, j2 = (i + 1, j) if kind == 'h' else (i, j + 1)
            t = min(max(S[i, j] / (S[i, j] - S[i2, j2]), 0.05), 0.95)
            cross[key] = len(verts)
            verts.append((GX[i] + (GX[i2] - GX[i]) * t, 0.0, GZ[j] + (GZ[j2] - GZ[j]) * t))
        return cross[key]

    cells = np.argwhere(inside[:-1, :-1] | inside[1:, :-1] | inside[1:, 1:] | inside[:-1, 1:])
    for i, j in cells.tolist():             # marching squares; front + back share the rim
        cs = ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))
        es = (('h', i, j), ('v', i + 1, j), ('h', i, j + 1), ('v', i, j))
        front, back = [], []
        for k in range(4):
            a, b = cs[k], cs[(k + 1) % 4]
            if inside[a]:
                f, bk = corner_ids(*a); front.append(f); back.append(bk)
            if inside[a] != inside[b]:
                c = cross_id(es[k]); front.append(c); back.append(c)
        if len(front) >= 3:
            faces.append(front); faces.append(back[::-1])
    me = bpy.data.meshes.new("GD_Body"); me.from_pydata(verts, [], faces); me.validate()
    ob = bpy.data.objects.new("GD_Body", me); coll.objects.link(ob)
    smooth(ob)
    return ob

def height_at(pts):
    """Half-thickness of the body above (x, z) points (bilinear on the inflation grid)."""
    pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    fx = (pts[:, 0] - GX[0]) / GRID; fz = (pts[:, 1] - GZ[0]) / GRID
    i = np.clip(np.floor(fx).astype(int), 0, len(GX) - 2); j = np.clip(np.floor(fz).astype(int), 0, len(GZ) - 2)
    tx = np.clip(fx - i, 0, 1); tz = np.clip(fz - j, 0, 1)
    H = HGRID
    return (H[i, j] * (1 - tx) * (1 - tz) + H[i + 1, j] * tx * (1 - tz) +
            H[i, j + 1] * (1 - tx) * tz + H[i + 1, j + 1] * tx * tz)

def surface_normal(x, z, side=-1.0):
    e = GRID
    hx = (height_at((x + e, z))[0] - height_at((x - e, z))[0]) / (2 * e)
    hz = (height_at((x, z + e))[0] - height_at((x, z - e))[0]) / (2 * e)
    return Vector((-hx, side, -hz)).normalized()

def cap_z(xw):
    (ax, ay), (bx, by) = CAP["line"]
    (xa, za), (xb, zb) = W(ax, ay), W(bx, by)
    return za + (zb - za) * (xw - xa) / (xb - xa)

body = build_body()
planar_uv(body)
body.data.materials.append(M_GLASS); body.data.materials.append(M_CAP)
cen = np.empty(len(body.data.polygons) * 3); body.data.polygons.foreach_get("center", cen)
cen = cen.reshape(-1, 3)
head_x0, head_x1 = W(350, 0)[0], W(640, 0)[0]
is_cap = (cen[:, 2] > cap_z(cen[:, 0])) & (cen[:, 0] > head_x0) & (cen[:, 0] < head_x1)
body.data.polygons.foreach_set("material_index", is_cap.astype(np.int32))

# ---------- 4. NEON EDGE (glowing outline around the silhouette) ----------
def tube(name, paths, radius, mat, cyclic=False, res=2):
    """Glowing tube(s) along one or more polylines of (x, y, z) points."""
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'
    cu.bevel_depth = radius; cu.bevel_resolution = res; cu.use_fill_caps = not cyclic
    for path in paths:
        sp = cu.splines.new('POLY'); sp.points.add(len(path) - 1); sp.use_cyclic_u = cyclic
        for k, p in enumerate(path):
            sp.points[k].co = (float(p[0]), float(p[1]), float(p[2]), 1.0)
    o = bpy.data.objects.new(name, cu); coll.objects.link(o)
    o = to_mesh_object(o, name); smooth(o); planar_uv(o); o.data.materials.append(mat)
    return o

edge = tube("GD_Edge", [[(x, 0.0, z) for x, z in POLY]], 0.0075, M_EDGE, cyclic=True)

# ---------- 5. CAP: glowing band + sideways brim ----------
xs = np.arange(350, 630, 1.0)
band = [(W(xp, 0)[0], cap_z(W(xp, 0)[0])) for xp in xs]
band = [p for p in band if sdf(p)[0] > 0.002]
hb = height_at(band)
loop = ([(x, -(h + 0.004), z) for (x, z), h in zip(band, hb)] +
        [(x, (h + 0.004), z) for (x, z), h in reversed(list(zip(band, hb)))])
tube("GD_CapBand", [loop], 0.011, M_BAND, cyclic=True)

zb = W(0, CAP["brim_y"])[1]
xs_w = np.linspace(W(470, 0)[0], W(660, 0)[0], 600)
hs = height_at(np.stack([xs_w, np.full_like(xs_w, zb)], 1))
ins = sdf(np.stack([xs_w, np.full_like(xs_w, zb)], 1)) > 0
x_edge0 = float(xs_w[ins].max())
half_w = 0.8 * float(hs.max())

def x_edge(y):
    """Right-hand side of the head's cross-section at the brim height, at depth y."""
    ok = np.nonzero(hs >= abs(y))[0]
    if len(ok) == 0:
        return x_edge0
    k = int(ok.max())
    if k + 1 >= len(xs_w):
        return float(xs_w[k])
    h0, h1 = hs[k], hs[k + 1]
    t = 0.0 if h0 == h1 else (h0 - abs(y)) / (h0 - h1)
    return float(xs_w[k] + (xs_w[k + 1] - xs_w[k]) * min(max(t, 0.0), 1.0))

x_tip = W(CAP["brim_tip"], 0)[0]
outer = [(x_edge(half_w * math.sin(t)) + (x_tip - x_edge0) * math.cos(t), half_w * math.sin(t))
         for t in np.linspace(-math.pi / 2, math.pi / 2, 61)]
inner = [(x_edge(y) - 0.02, y) for y in np.linspace(half_w, -half_w, 25)]

def droop(x, y):
    t = max(0.0, (x - x_edge0) / (x_tip - x_edge0))
    return 0.008 * t * t + 0.012 * (y / half_w) ** 2

cu = bpy.data.curves.new("GD_Brim", 'CURVE'); cu.dimensions = '2D'; cu.fill_mode = 'BOTH'
cu.extrude = CAP["brim_thick"] / 2 - 0.008; cu.bevel_depth = 0.008; cu.bevel_resolution = 3
sp = cu.splines.new('POLY'); sp.use_cyclic_u = True
pts = outer + inner
sp.points.add(len(pts) - 1)
for k, (x, y) in enumerate(pts):
    sp.points[k].co = (x, y, 0.0, 1.0)
o = bpy.data.objects.new("GD_Brim", cu); coll.objects.link(o); o.location = (0, 0, zb)
brim = to_mesh_object(o, "GD_Brim"); bake_transform(brim)
co = verts_np(brim.data)
co[:, 2] -= [droop(x, y) for x, y, _ in co]
brim.data.vertices.foreach_set("co", co.ravel()); brim.data.update()
smooth(brim); planar_uv(brim); brim.data.materials.append(M_CAP)
rim_c = np.array([x_edge0 - 0.05, 0.0])               # push the neon trim just outside the bevel
rim = []
for x, y in outer:
    d = np.array([x, y]) - rim_c; d = d / max(np.linalg.norm(d), 1e-9) * 0.009
    rim.append((x + d[0], y + d[1], zb - droop(x, y)))
tube("GD_BrimEdge", [rim], 0.006, M_BAND)

# ---------- 6. EYES (two real eyeballs: white, glowing iris, pupil, glint) ----------
def make_eye(px_xy, tag):
    x, z = W(*px_xy); r = EYES["r"] * PX
    R = r * 1.18                                  # eyeball radius
    s = math.sqrt(R * R - r * r)                  # sunk this deep -> visible disc of radius r
    h = float(height_at((x, z))[0]); n = surface_normal(x, z, -1.0)
    fwd = (n + Vector((0, -1, 0))).normalized()
    centre = Vector((x, -h, z)) - n * s
    look = Matrix.Rotation(math.radians(EYES["look"][0]), 3, 'Z') @ fwd
    look.z += math.sin(math.radians(EYES["look"][1])); look.normalize()
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=64, v_segments=64, radius=R)
    t_iris, t_pupil = math.asin(min(0.62 * r / R, 1)), math.asin(min(0.30 * r / R, 1))
    for f in bm.faces:                            # paint iris/pupil around the +Z pole
        ang = math.acos(max(-1.0, min(1.0, f.calc_center_median().normalized().z)))
        f.material_index = (2 if (ang < t_pupil and EYES["pupils"]) else 1) if ang < t_iris else 0
    me = bpy.data.meshes.new(f"GD_Eye_{tag}"); bm.to_mesh(me); bm.free()
    eye = bpy.data.objects.new(f"GD_Eye_{tag}", me); coll.objects.link(eye)
    eye.rotation_mode = 'QUATERNION'; eye.rotation_quaternion = look.to_track_quat('Z', 'Y')
    eye.location = centre
    for m in (M_SCLERA, M_IRIS, M_PUPIL):
        me.materials.append(m)
    smooth(eye)
    side = look.cross(Vector((0, 0, 1))).normalized()          # points to the viewer's left
    gdir = (look + Vector((0, 0, 0.42)) + side * 0.38).normalized()
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=0.12 * r,
                                         location=centre + gdir * (R + 0.001), enter_editmode=False)
    glint = active(); glint.name = f"GD_EyeGlint_{tag}"; glint.scale = (1, 1, 0.75)
    smooth(glint); glint.data.materials.append(M_GLINT)

for k, p in enumerate(EYES["px"]):
    make_eye(p, "LR"[k] if k < 2 else str(k))

# ---------- 7. GD LOGOTYPE (rebuilt from the artwork: G + chamfered bar + D) ----------
def logo_outlines():
    """The three pieces of the artwork's GD, in artwork pixels (y down)."""
    cy, e = 530.55, 2.4                                         # e > 2: squarish 'geometric' curves
    def arc(cx, ax, by, t0, t1, sx, n=28):
        out = []
        for t in np.linspace(t0, t1, n):
            s_, c_ = math.sin(t), math.cos(t)
            out.append((cx + sx * ax * abs(s_) ** (2 / e), cy - by * math.copysign(abs(c_) ** (2 / e), c_)))
        return out
    inner = arc(455.55, 25.5, 23.6, 0.0, math.pi, -1, 40)      # G counter, top -> left -> bottom
    cut = next(k for k, (x, y) in enumerate(inner) if y > cy and x > 452.1)
    g = [(479.3, 491.4), (467.1, 507.1)] + inner[:cut] + [(452.1, inner[cut][1]), (452.1, 524.3),
         (465.7, 524.3), (465.7, 569.7)] + arc(455.55, 39.15, 39.15, math.pi, 0.0, -1, 40)
    bar = [(471.4, 569.7), (471.4, 509.3), (484.3, 493.6), (485.7, 493.6), (485.7, 569.7)]
    d = arc(487.9, 37.1, 39.15, 0.0, math.pi, 1, 40) + arc(487.9, 23.5, 23.6, math.pi, 0.0, 1, 40)
    return [g, bar, d]

def build_logo(side, tag):
    lx, ly = LOGO["centre"]; e = LOGO["relief"] / 2
    cu = bpy.data.curves.new(f"GD_Logo_{tag}", 'CURVE'); cu.dimensions = '2D'; cu.fill_mode = 'BOTH'
    cu.extrude = e; cu.bevel_depth = 0.0015; cu.bevel_resolution = 2
    for poly in logo_outlines():
        sp = cu.splines.new('POLY'); sp.use_cyclic_u = True; sp.points.add(len(poly) - 1)
        for k, (px_, py_) in enumerate(poly):            # mirrored on the back so it reads correctly
            sp.points[k].co = ((px_ - lx) * PX * (1 if side < 0 else -1), (ly - py_) * PX, 0.0, 1.0)
    o = bpy.data.objects.new(f"GD_Logo_{tag}", cu); coll.objects.link(o)
    cx, cz = W(lx, ly); o.location = (cx, 0, cz); o.rotation_euler = (math.radians(90), 0, 0)
    lg = to_mesh_object(o, f"GD_Logo_{tag}"); bake_transform(lg)
    co = verts_np(lg.data)
    hh = height_at(co[:, [0, 2]])                       # press the letters onto the curved chest
    co[:, 1] = (-hh + 0.004 + (co[:, 1] - e)) if side < 0 else (hh - 0.004 + (co[:, 1] + e))
    lg.data.vertices.foreach_set("co", co.ravel()); lg.data.update()
    bm = bmesh.new(); bm.from_mesh(lg.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(lg.data); bm.free()
    smooth(lg)
    planar_uv(lg, (co[:, 0].min(), co[:, 0].max(), co[:, 2].min(), co[:, 2].max()))
    lg.data.materials.append(M_LOGO)
    return lg

build_logo(-1.0, "F")
build_logo(1.0, "B")

# ---------- 8. ORBIT (tilted ring around the body + comet glow) ----------
ra, rb = RING["a"] * PX, RING["b"] * PX
tilt = math.asin(min(rb / ra, 0.999))          # how far the circle leans toward the camera
rcx, rcz = W(*RING["centre"])
bpy.ops.mesh.primitive_torus_add(major_radius=ra, minor_radius=RING["tube"], major_segments=256,
                                 minor_segments=12, location=(rcx, 0, rcz))
orbit = active(); orbit.name = "GD_Orbit"
orbit.rotation_euler = (tilt, math.radians(RING["angle"]), 0)
smooth(orbit); planar_uv(orbit); orbit.data.materials.append(M_ORBIT)
mw = orbit.matrix_world
ccx, ccz = W(*RING["comet"])
best = min((mw @ Vector((ra * math.cos(a), ra * math.sin(a), 0)) for a in np.linspace(0, 2 * math.pi, 720)),
           key=lambda p: (p.x - ccx) ** 2 + (p.z - ccz) ** 2)
bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=0.026, location=best,
                                     enter_editmode=False)
comet = active(); comet.name = "GD_Comet"; smooth(comet); comet.data.materials.append(M_COMET)

# ---------- 9. GLOW NETWORK (fibers converging at hubs + glowing nodes) ----------
HUBS = {k: np.array(W(*p)) for k, p in
        dict(neckL=(382, 492), neckR=(586, 482), head=(482, 330), centre=(470, 615)).items()}
ROUTES = [  # (from hub, to: artwork pixel or hub name, jitter px, share)
    ("neckL", (172, 360), 18, 4), ("neckL", (255, 440), 35, 2), ("neckL", (330, 560), 25, 1),
    ("head", (470, 135), 45, 4), ("head", (585, 190), 20, 2), ("head", (395, 225), 18, 1),
    ("head", (560, 300), 30, 2), ("head", (420, 380), 25, 1),
    ("neckR", (862, 528), 18, 4), ("neckR", (770, 425), 35, 2), ("neckR", (700, 400), 15, 1),
    ("centre", (205, 778), 15, 3), ("centre", (300, 715), 30, 2), ("centre", (690, 860), 15, 3),
    ("centre", (640, 745), 30, 2), ("centre", (560, 700), 20, 1), ("centre", (400, 690), 20, 1),
    ("centre", "neckL", 0, 2), ("centre", "neckR", 0, 2), ("neckL", "head", 0, 2),
    ("neckR", "head", 0, 2), ("neckL", "neckR", 0, 1),
]
MARGIN = 0.011

def fiber_path(a, b, rng):
    d = b - a; L = float(np.hypot(*d))
    if L < 1e-6:
        return None
    n = np.array([-d[1], d[0]]) / L
    tt = np.linspace(0, 1, 56)[:, None]
    for bend in (0.18, 0.13, 0.09, 0.05, 0.02, 0.005):
        for _ in range(24):
            p1 = a + d * 0.33 + n * rng.gauss(0, bend) * L
            p2 = a + d * 0.66 + n * rng.gauss(0, bend) * L
            pts = ((1 - tt) ** 3) * a + 3 * ((1 - tt) ** 2) * tt * p1 + 3 * (1 - tt) * tt * tt * p2 + tt ** 3 * b
            if sdf(pts).min() > MARGIN:
                return pts
    return None

def make_fibers(side, rng):
    total = sum(r[3] for r in ROUTES)
    paths = []
    for hub, target, jit, share in ROUTES:
        for _ in range(max(1, round(NET["fibers"] * share / total))):
            a = HUBS[hub] + np.array([rng.gauss(0, 6), rng.gauss(0, 6)]) * PX
            b = (HUBS[target] if isinstance(target, str) else np.array(W(*target)))
            b = b + np.array([rng.uniform(-jit, jit), rng.uniform(-jit, jit)]) * PX
            if sdf(b)[0] <= MARGIN or sdf(a)[0] <= MARGIN:
                continue
            pts = fiber_path(a, b, rng)
            if pts is not None:
                y = side * (height_at(pts) + NET["lift"])
                paths.append(np.stack([pts[:, 0], y, pts[:, 1]], 1))
    return paths

fiber_paths = []
for side, seed in ((-1.0, 21), (1.0, 42)):
    fiber_paths += make_fibers(side, random.Random(seed))
fibers = tube("GD_Fibers", fiber_paths, NET["radius"], M_FIBER, res=1)

bm = bmesh.new()
rng = random.Random(7)
spots = [p for pts in fiber_paths for p in pts[8:-4:9]]
rng.shuffle(spots)
spots = spots[:NET["nodes"] // 2]                     # half of the nodes sit on fibers ...
lo, hi = POLY.min(0), POLY.max(0)
while len(spots) < NET["nodes"]:                      # ... the rest anywhere on the glass
    q = np.array([rng.uniform(lo[0], hi[0]), rng.uniform(lo[1], hi[1])])
    if sdf(q)[0] > 0.025:
        s = rng.choice((-1.0, 1.0))
        spots.append(np.array([q[0], s * (float(height_at(q)[0]) + NET["lift"]), q[1]]))
spots += [np.array([h[0], s * (float(height_at(h)[0]) + NET["lift"]), h[1]])
          for h in HUBS.values() for s in (-1.0, 1.0)]
for p in spots:
    u = (p[0] - UV_X0) / (UV_X1 - UV_X0)
    r = rng.random()
    mat = 1 if r < 0.12 + 0.25 * u else (2 if r < 0.22 + 0.45 * u else 0)
    res = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=rng.uniform(0.012, 0.024),
                                     matrix=Matrix.Translation(Vector(p)))
    for f in {f for v in res['verts'] for f in v.link_faces}:
        f.material_index = mat
me = bpy.data.meshes.new("GD_Nodes"); bm.to_mesh(me); bm.free()
nodes = bpy.data.objects.new("GD_Nodes", me); coll.objects.link(nodes); smooth(nodes)
for m in (M_NODE_C, M_NODE_O, M_NODE_V):
    nodes.data.materials.append(m)

# ---------- 10. OPTIONAL DISPLAY BASE ----------
if BASE:
    M_BASE = pbr("GD_Base", (0.02, 0.025, 0.05), metallic=0.3, rough=0.15, coat=1.0)
    bpy.ops.mesh.primitive_cylinder_add(vertices=128, radius=0.95, depth=0.07,
                                        location=(0.05, 0, -0.035), enter_editmode=False)
    base = active(); base.name = "GD_Base"; smooth(base); base.data.materials.append(M_BASE)
    ring_pts = [(0.05 + 0.95 * math.cos(a), 0.95 * math.sin(a), 0.0) for a in np.linspace(0, 2 * math.pi, 180, endpoint=False)]
    tube("GD_BaseGlow", [ring_pts], 0.008, M_ORBIT, cyclic=True)

# ---------- 11. LIGHTS, WORLD, CAMERA, GLOW ----------
world = bpy.data.worlds.new("GD_World"); C.scene.world = world
if hasattr(world, "use_nodes"):
    world.use_nodes = True
node_of_type(world.node_tree, 'BACKGROUND').inputs[0].default_value = (0.0008, 0.0012, 0.005, 1)

for nm, loc, col, e, size in [("L_Key", (-2.6, -4.8, 4.2), (0.85, 0.92, 1.0), 260, 0.8),   # crisp highlight
                              ("L_Cyan", (-4.5, 1.5, 2.0), (0.2, 0.7, 1.0), 400, 4.0),      # rim lights from
                              ("L_Violet", (4.5, 1.5, 1.0), (0.6, 0.3, 1.0), 350, 4.0),     # behind / sides
                              ("L_Gold", (2.0, 3.0, 4.0), (1.0, 0.55, 0.2), 260, 4.0)]:
    ld = bpy.data.lights.new(nm, 'AREA'); ld.energy = e; ld.color = col; ld.size = size
    lo_ = bpy.data.objects.new(nm, ld); coll.objects.link(lo_); lo_.location = loc
    lo_.rotation_euler = (Vector((0, 0, 1.2)) - lo_.location).to_track_quat('-Z', 'Y').to_euler()

cam = bpy.data.objects.new("GD_Camera", bpy.data.cameras.new("GD_Camera")); coll.objects.link(cam)
cam.data.lens = 105                                   # ~ the artwork's framing from 9 m
cam.location = (0.0, -9.0, W(512, 512)[1]); cam.rotation_euler = (math.radians(90), 0, 0)
sc = C.scene
sc.camera = cam
sc.render.resolution_x = sc.render.resolution_y = 1024
try:
    sc.render.engine = 'CYCLES'; sc.cycles.samples = 128; sc.cycles.use_denoising = True
except Exception:
    pass
try:  # 'Standard' keeps the neon colours saturated (AgX/Filmic wash them out to white)
    sc.view_settings.view_transform = 'Standard'; sc.view_settings.look = 'None'
except TypeError:
    pass
try:  # bloom for F12 renders (the compositor API differs between versions, so it is optional)
    sc.use_nodes = True
    tree = sc.node_tree
    for n in list(tree.nodes):
        tree.nodes.remove(n)
    rl = tree.nodes.new('CompositorNodeRLayers'); glare = tree.nodes.new('CompositorNodeGlare')
    comp = tree.nodes.new('CompositorNodeComposite')
    kinds = [i.identifier for i in glare.bl_rna.properties['glare_type'].enum_items]
    glare.glare_type = 'BLOOM' if 'BLOOM' in kinds else 'FOG_GLOW'
    if "Strength" in glare.inputs:                    # Blender 4.4+
        for k, v in (("Threshold", 0.7), ("Strength", 0.9), ("Size", 0.30), ("Saturation", 1.35)):
            if k in glare.inputs:
                glare.inputs[k].default_value = v
    else:                                             # Blender 4.2 / 4.3
        glare.quality = 'HIGH'; glare.threshold = 0.75; glare.size = 7; glare.mix = -0.1
    tree.links.new(rl.outputs['Image'], glare.inputs['Image'])
    tree.links.new(glare.outputs['Image'], comp.inputs['Image'])
except Exception as exc:
    print("[GD] bloom skipped:", exc)

# ---------- 12. CHECKS + EXPORT ----------
bm = bmesh.new(); bm.from_mesh(body.data)
non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
n_verts = len(bm.verts); bm.free()
stats = (f"body: {n_verts} verts | non-manifold edges: {non_manifold} | "
         f"max half-thickness: {HGRID.max():.2f} m | fibers: {len(fiber_paths)} | nodes: {len(spots)}")
print("[GD]", stats)

def export_path():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if bpy.app.background and argv and argv[0].lower().endswith((".glb", ".gltf")):
        return os.path.abspath(argv[0])
    if OUT_PATH:
        return bpy.path.abspath(OUT_PATH)
    if bpy.data.filepath:
        return bpy.path.abspath("//gd_mascot.glb")
    home = os.path.expanduser("~")
    for d in (os.path.join(home, "Desktop"), os.path.join(home, "OneDrive", "Desktop"),
              os.path.join(home, "OneDrive", "Área de Trabalho"), home):
        if os.path.isdir(d):
            return os.path.join(d, "gd_mascot.glb")

out = export_path()
try:
    bpy.ops.export_scene.gltf(filepath=out, export_format='GLB', export_apply=True,
                              export_lights=True)
except TypeError:
    bpy.ops.export_scene.gltf(filepath=out, export_format='GLB', export_apply=True)
print("[GD] exported:", out)

if not bpy.app.background:
    def _draw(self, context):
        self.layout.label(text=stats)
        self.layout.label(text="Exported: " + out)
    C.window_manager.popup_menu(_draw, title="GD mascot", icon='INFO')
