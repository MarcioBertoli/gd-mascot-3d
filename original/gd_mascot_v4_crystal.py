"""
GD mascot -> 3D neon crystal figure (Blender 4.x)
Scripting workspace > Text > New > paste > Run Script.
Exports gd_mascot.glb next to the saved .blend (or to your Desktop if the file was never saved);
a popup shows the exact path when it finishes. F12 renders the artwork's framing (Cycles).
Headless:  blender -b --python gd_mascot.py -- C:/path/gd_mascot.glb

How it is built: the silhouette (cap and brim included) is traced from the 2D artwork and turned
into a polished crystal slab with rounded, diamond-cut edges. Two realistic eyes (textured iris,
pupil, glossy cornea, eyelids), the GD logotype rebuilt from the artwork's geometry, neon edge,
glowing fibers and the orbit ring complete it. Tune section 1 only.
"""
import bpy, bmesh, math, os, random, sys
import numpy as np
from mathutils import Matrix, Vector

C = bpy.context

# ---------- 1. PARAMETERS (the only section you need to tune) ----------
# Outline traced from the 1024x1024 artwork: (x, y) pixels, y pointing DOWN, clockwise.
OUTLINE = [
    # cap back ledge + dome
    (381, 219), (361, 219), (361, 208), (365, 197), (372, 182), (382, 166), (398, 147), (415, 133),
    (432, 121), (452, 112), (475, 106), (500, 104), (525, 106), (545, 112), (565, 123), (582, 137),
    (596, 153), (606, 170), (612, 184), (614, 191),
    # brim
    (660, 191), (700, 191), (709, 194), (715, 201), (716, 208), (712, 211), (660, 211), (616, 211),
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
GRID   = 0.009            # body mesh resolution (m)
THICK  = 0.12             # half thickness of the polished rim (m)
ROUND  = 0.14             # radius of the rounded, diamond-cut edge (m)
BULGE  = 0.08             # extra thickness in the widest parts (m)
EYES = dict(px=[(452, 252), (543, 252)], r=24, lids=True)   # r = visible eye radius (artwork px)
LOGO = dict(centre=(470.7, 530.55), relief=0.012)
RING = dict(centre=(510.8, 492.7), a=453.5, b=229.7, angle=-9.21, tube=0.006, comet=(837, 287))
NET  = dict(fibers=90, nodes=60, radius=0.0026, lift=0.004)
GLOW = 1.0                # overall brightness of everything that glows
SPARKLE = True            # thin-film sheen on the crystal (rainbow glints like a cut gem)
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

D_MAX = 1.0  # set when the body is built

def height(d):
    """Half thickness of the crystal at signed distance d from the outline."""
    d = np.maximum(d, 0.0)
    t = np.minimum(d / ROUND, 1.0)
    return THICK * np.sqrt(1.0 - (1.0 - t) ** 2) + BULGE * np.minimum(d / D_MAX, 1.0)

def height_at(pts):
    return height(sdf(pts))

def surface_normal(x, z, side=-1.0):
    e = GRID
    hx = (height_at((x + e, z))[0] - height_at((x - e, z))[0]) / (2 * e)
    hz = (height_at((x, z + e))[0] - height_at((x, z - e))[0]) / (2 * e)
    return Vector((-hx, side, -hz)).normalized()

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
    """neon blue (left) -> electric blue -> violet (right), orange at the cap and the orbit's comet."""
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

def body_image(name, size=512, core=0.34, rim=1.25, falloff=0.036):
    """Gradient that is bright just inside the outline and deep in the middle (neon crystal)."""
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

EYE_THETA = math.radians(75.0)   # half-angle of the eyeball covered by the eye texture
EYE_IRIS = 0.5                   # iris radius in texture units (texture half-width = 1)

def eye_images(size=512, pupil=0.36):
    """Realistic iris: radial fibres, bright collarette, deep blue rim, dark limbal ring, pupil."""
    def sstep(e0, e1, x):
        k = np.clip((x - e0) / (e1 - e0), 0, 1); return k * k * (3 - 2 * k)
    lin = np.linspace(-1.0, 1.0, size)
    X, Y = np.meshgrid(lin, lin)
    r_tex = np.hypot(X, Y); rho = r_tex / EYE_IRIS; th = np.arctan2(Y, X)
    rng = np.random.default_rng(5)
    fib = np.zeros_like(rho)
    for _ in range(7):
        fib += np.sin(rng.integers(24, 96) * th + rng.uniform(0, 6.28) + rng.uniform(-3, 3) * rho)
    fib = 0.80 + 0.20 * fib / 7.0
    t = np.clip((rho - pupil) / (1 - pupil), 0, 1)[..., None]
    c_in, c_mid = np.array([0.62, 0.98, 1.0]), np.array([0.10, 0.74, 1.0])
    c_out, c_lim = np.array([0.06, 0.30, 0.95]), np.array([0.02, 0.05, 0.25])
    iris = np.where(t < 0.22, c_in + (c_mid - c_in) * (t / 0.22),
                    np.where(t < 0.80, c_mid + (c_out - c_mid) * ((t - 0.22) / 0.58),
                             c_out + (c_lim - c_out) * ((t - 0.80) / 0.20)))
    iris = iris * fib[..., None]
    a_iris = sstep(1.03, 0.97, rho)[..., None]
    a_pup = sstep(pupil + 0.025, pupil - 0.025, rho)[..., None]
    sclera = np.array([0.93, 0.96, 1.0]) * (1 - 0.40 * sstep(0.62, 1.0, r_tex))[..., None]
    pup = np.array([0.006, 0.010, 0.025])
    col = sclera * (1 - a_iris) + iris * a_iris
    col = col * (1 - a_pup) + pup * a_pup
    glow = iris * a_iris * (1 - a_pup) + sclera * 0.10 * (1 - a_iris)   # faint white so it reads anywhere
    return store_image("GD_EyeColor", np.clip(col, 0, 1)), store_image("GD_EyeGlow", np.clip(glow, 0, 1))

def pbr(name, base, metallic=0.0, rough=0.4, transmission=0.0, ior=1.45, emission=None,
        em_strength=0.0, coat=0.0, coat_rough=0.03, thin_film=0.0, texture=None, emit_texture=None):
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
    s("Coat Roughness", coat_rough)
    if thin_film:
        s("Thin Film Thickness", thin_film); s("Thin Film IOR", 1.45)
    if emission:
        s("Emission Color", (*emission, 1.0)); s("Emission", (*emission, 1.0))
        s("Emission Strength", em_strength * GLOW)
    key = 'Emission Color' if 'Emission Color' in b.inputs else 'Emission'
    if texture:
        t = nt.nodes.new('ShaderNodeTexImage'); t.image = texture; t.extension = 'EXTEND'
        t.location = (-420, 260)
        nt.links.new(t.outputs['Color'], b.inputs['Base Color'])
        if emission and not emit_texture:
            nt.links.new(t.outputs['Color'], b.inputs[key])
    if emit_texture and emission:
        t2 = nt.nodes.new('ShaderNodeTexImage'); t2.image = emit_texture; t2.extension = 'EXTEND'
        t2.location = (-420, -40)
        nt.links.new(t2.outputs['Color'], b.inputs[key])
    return m

GRAD     = gradient_image("GD_Gradient")
BODY_TEX = body_image("GD_BodyGlow")
LOGO_TEX = logo_image("GD_LogoGradient")
EYE_COL, EYE_GLOW = eye_images()
M_GLASS  = pbr("GD_Crystal", (1, 1, 1), rough=0.03, transmission=1.0, ior=1.6, coat=1.0, coat_rough=0.02,
               thin_film=220.0 if SPARKLE else 0.0, emission=(1, 1, 1), em_strength=0.7, texture=BODY_TEX)
M_LID    = pbr("GD_Eyelid", (1, 1, 1), rough=0.12, transmission=0.35, ior=1.5, coat=1.0,
               emission=(1, 1, 1), em_strength=0.9, texture=BODY_TEX)
M_EDGE   = pbr("GD_Edge", (1, 1, 1), emission=(1, 1, 1), em_strength=2.5, texture=GRAD)
M_ORBIT  = pbr("GD_Orbit", (1, 1, 1), emission=(1, 1, 1), em_strength=3.5, texture=GRAD)
M_FIBER  = pbr("GD_Fiber", (1, 1, 1), emission=(1, 1, 1), em_strength=1.8, texture=GRAD)
M_LOGO   = pbr("GD_Logo", (1, 1, 1), rough=0.15, coat=1.0, emission=(1, 1, 1), em_strength=2.4,
               texture=LOGO_TEX)
M_EYE    = pbr("GD_Eye", (1, 1, 1), rough=0.05, coat=1.0, coat_rough=0.01, emission=(1, 1, 1),
               em_strength=2.6, texture=EYE_COL, emit_texture=EYE_GLOW)
M_GLINT  = pbr("GD_EyeGlint", (1, 1, 1), emission=(1, 1, 1), em_strength=6.0)
M_NODE_C = pbr("GD_NodeCyan", (0.25, 0.62, 1.0), emission=(0.25, 0.62, 1.0), em_strength=1.8)
M_NODE_O = pbr("GD_NodeOrange", (1.0, 0.48, 0.08), emission=(1.0, 0.48, 0.08), em_strength=2.0)
M_NODE_V = pbr("GD_NodeViolet", (0.66, 0.32, 1.0), emission=(0.66, 0.32, 1.0), em_strength=1.8)
M_COMET  = pbr("GD_Comet", (1.0, 0.62, 0.22), emission=(1.0, 0.62, 0.22), em_strength=20)

# ---------- 3. BODY (outline -> polished crystal slab with rounded, diamond-cut edges) ----------
def build_body():
    global D_MAX
    lo, hi = POLY.min(0) - 2 * GRID, POLY.max(0) + 2 * GRID
    nx = int(np.ceil((hi[0] - lo[0]) / GRID)) + 1
    nz = int(np.ceil((hi[1] - lo[1]) / GRID)) + 1
    gx, gz = lo[0] + GRID * np.arange(nx), lo[1] + GRID * np.arange(nz)
    GX, GZ = np.meshgrid(gx, gz, indexing='ij')
    S = sdf(np.stack([GX.ravel(), GZ.ravel()], 1)).reshape(nx, nz)
    D_MAX = float(S.max())
    Hh = height(S)
    inside = S > 0
    verts, faces, corner, cross = [], [], {}, {}

    def corner_ids(i, j):
        if (i, j) not in corner:
            corner[(i, j)] = (len(verts), len(verts) + 1)
            verts.append((gx[i], -Hh[i, j], gz[j])); verts.append((gx[i], Hh[i, j], gz[j]))
        return corner[(i, j)]

    def cross_id(key):                      # rim vertex where the outline cuts a grid edge
        if key not in cross:
            kind, i, j = key
            i2, j2 = (i + 1, j) if kind == 'h' else (i, j + 1)
            t = min(max(S[i, j] / (S[i, j] - S[i2, j2]), 0.05), 0.95)
            cross[key] = len(verts)
            verts.append((gx[i] + (gx[i2] - gx[i]) * t, 0.0, gz[j] + (gz[j2] - gz[j]) * t))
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

body = build_body()
planar_uv(body)
body.data.materials.append(M_GLASS)

def tube(name, paths, radius, mat, cyclic=False, res=2, radii=None):
    """Glowing tube(s) along one or more polylines of (x, y, z) points."""
    cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'
    cu.bevel_depth = radius; cu.bevel_resolution = res; cu.use_fill_caps = not cyclic
    for n_path, path in enumerate(paths):
        sp = cu.splines.new('POLY'); sp.points.add(len(path) - 1); sp.use_cyclic_u = cyclic
        for k, p in enumerate(path):
            sp.points[k].co = (float(p[0]), float(p[1]), float(p[2]), 1.0)
            if radii is not None:
                sp.points[k].radius = float(radii[k])
    o = bpy.data.objects.new(name, cu); coll.objects.link(o)
    o = to_mesh_object(o, name); smooth(o); planar_uv(o); o.data.materials.append(mat)
    return o

# ---------- 4. NEON EDGE (glowing outline around the silhouette) ----------
tube("GD_Edge", [[(x, 0.0, z) for x, z in POLY]], 0.0075, M_EDGE, cyclic=True)

# ---------- 5. EYES (eyeball with textured iris, glossy cornea, eyelids and a glint) ----------
def make_eye(px_xy, tag, target):
    x, z = W(*px_xy); rv = EYES["r"] * PX
    R = rv * 1.25                                  # eyeball radius
    s = math.sqrt(R * R - rv * rv)                 # sunk this deep -> opening of radius rv
    h = float(height_at((x, z))[0]); n = surface_normal(x, z, -1.0)
    P = Vector((x, -h, z)); centre = P - n * s
    gaze = (target - centre).normalized()
    th_iris = math.asin(EYE_IRIS * math.sin(EYE_THETA)); th_c = th_iris * 1.15; bulge = 0.08 * R

    def radius_at(ang):                            # eyeball radius incl. the cornea bulge
        return R + (bulge * math.cos(ang / th_c * math.pi / 2) ** 2 if ang < th_c else 0.0)

    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=64, v_segments=48, radius=R)
    for v in bm.verts:
        d = v.co.normalized()
        v.co = d * radius_at(math.acos(max(-1.0, min(1.0, d.z))))
    uvl = bm.loops.layers.uv.new("UVMap")
    k = 1.0 / (2 * R * math.sin(EYE_THETA))
    for f in bm.faces:
        for l in f.loops:
            co = l.vert.co
            l[uvl].uv = (0.5 + co.x * k, 0.5 + co.y * k) if co.z > 0 else (0.01, 0.01)
    me = bpy.data.meshes.new(f"GD_Eye_{tag}"); bm.to_mesh(me); bm.free()
    eye = bpy.data.objects.new(f"GD_Eye_{tag}", me); coll.objects.link(eye)
    eye.rotation_mode = 'QUATERNION'; eye.rotation_quaternion = gaze.to_track_quat('Z', 'Y')
    eye.location = centre
    me.materials.append(M_EYE); smooth(eye)

    up0 = Vector((0, 0, 1))
    right = up0.cross(gaze).normalized(); up = gaze.cross(right).normalized()
    gdir = (gaze + up * 0.22 - right * 0.26).normalized()     # glint at the upper left
    ang = gaze.angle(gdir)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=0.075 * rv,
                                         location=centre + gdir * (radius_at(ang) + 0.0008),
                                         enter_editmode=False)
    glint = active(); glint.name = f"GD_EyeGlint_{tag}"; glint.scale = (1, 1, 0.6)
    glint.rotation_mode = 'QUATERNION'; glint.rotation_quaternion = gdir.to_track_quat('Z', 'Y')
    smooth(glint); glint.data.materials.append(M_GLINT)

    if EYES["lids"]:                               # socket rim + upper eyelid, aligned with the face
        fr = up0.cross(n).normalized(); fu = n.cross(fr).normalized()
        ring = [P + n * 0.002 + (fr * math.cos(a) + fu * math.sin(a)) * rv * 1.03
                for a in np.linspace(0, 2 * math.pi, 72, endpoint=False)]
        tube(f"GD_EyeSocket_{tag}", [ring], 0.010, M_LID, cyclic=True)
        arc = np.linspace(math.radians(10), math.radians(170), 48)
        lid = []
        for a in arc:                              # upper lid resting on the eyeball, just over the iris
            lx, ly = math.cos(a), math.sin(a) * 0.93 - 0.18
            rho = math.hypot(lx, ly) * rv
            lift = math.sqrt(max(R * R - rho * rho, 0.0)) - s + 0.010
            lid.append(P + n * (0.002 + lift) + (fr * lx + fu * ly) * rv)
        tube(f"GD_EyeLid_{tag}", [lid], 0.016, M_LID, radii=[0.3 + 0.7 * math.sin(a) for a in arc])

eye_target = Vector((W(497.5, 0)[0], -3.0, W(0, EYES["px"][0][1])[1]))   # both eyes look at you
for k, p in enumerate(EYES["px"]):
    make_eye(p, "LR"[k] if k < 2 else str(k), eye_target)

# ---------- 6. GD LOGOTYPE (rebuilt from the artwork: G + chamfered bar + D) ----------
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

def resample(poly, step=1.0):
    """Points every <= step artwork px: the letter faces then get triangles that span only the
    stroke width, so they can follow the curved chest instead of being cut through by it."""
    out = []
    for i in range(len(poly)):
        (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % len(poly)]
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1e-6:
            continue
        k = max(1, int(math.ceil(L / step)))
        out += [(x0 + (x1 - x0) * t / k, y0 + (y1 - y0) * t / k) for t in range(k)]
    return out

def build_logo(side, tag):
    lx, ly = LOGO["centre"]; e = LOGO["relief"] / 2
    cu = bpy.data.curves.new(f"GD_Logo_{tag}", 'CURVE'); cu.dimensions = '2D'; cu.fill_mode = 'BOTH'
    cu.extrude = e; cu.bevel_depth = 0.0015; cu.bevel_resolution = 2
    for poly in map(resample, logo_outlines()):
        sp = cu.splines.new('POLY'); sp.use_cyclic_u = True; sp.points.add(len(poly) - 1)
        for k, (px_, py_) in enumerate(poly):            # mirrored on the back so it reads correctly
            sp.points[k].co = ((px_ - lx) * PX * (1 if side < 0 else -1), (ly - py_) * PX, 0.0, 1.0)
    o = bpy.data.objects.new(f"GD_Logo_{tag}", cu); coll.objects.link(o)
    cx, cz = W(lx, ly); o.location = (cx, 0, cz); o.rotation_euler = (math.radians(90), 0, 0)
    lg = to_mesh_object(o, f"GD_Logo_{tag}"); bake_transform(lg)
    bm = bmesh.new(); bm.from_mesh(lg.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0002)   # weld the caps to the sides (closed solid)
    bm.to_mesh(lg.data); bm.free()
    co = verts_np(lg.data)
    hh = height_at(co[:, [0, 2]])                       # press the letters onto the curved chest
    co[:, 1] = (-hh + 0.004 + (co[:, 1] - e)) if side < 0 else (hh - 0.004 + (co[:, 1] + e))
    lg.data.vertices.foreach_set("co", co.ravel()); lg.data.update()
    bm = bmesh.new(); bm.from_mesh(lg.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(lg.data); bm.free()
    smooth(lg)
    if hasattr(lg.data, "set_sharp_from_angle"):          # crisp letter edges, smooth faces
        lg.data.set_sharp_from_angle(angle=math.radians(35))
    planar_uv(lg, (co[:, 0].min(), co[:, 0].max(), co[:, 2].min(), co[:, 2].max()))
    lg.data.materials.append(M_LOGO)
    return lg

build_logo(-1.0, "F")   # front only: a second logo on the back shows through the clear crystal
                        # and overlaps this one (it made the letters look broken)

# ---------- 7. ORBIT (tilted ring around the body + comet glow) ----------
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

# ---------- 8. GLOW NETWORK (fibers converging at hubs + glowing nodes) ----------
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
EYE_KEEP_OUT = [np.array(W(*p)) for p in EYES["px"]]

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
            far_from_eyes = all(np.hypot(*(pts - e).T).min() > EYES["r"] * PX * 1.35 for e in EYE_KEEP_OUT)
            if sdf(pts).min() > MARGIN and far_from_eyes:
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
tube("GD_Fibers", fiber_paths, NET["radius"], M_FIBER, res=1)

bm = bmesh.new()
rng = random.Random(7)
spots = [p for pts in fiber_paths for p in pts[8:-4:9]]
rng.shuffle(spots)
spots = spots[:NET["nodes"] // 2]                     # half of the nodes sit on fibers ...
lo, hi = POLY.min(0), POLY.max(0)
while len(spots) < NET["nodes"]:                      # ... the rest anywhere on the crystal
    q = np.array([rng.uniform(lo[0], hi[0]), rng.uniform(lo[1], hi[1])])
    if sdf(q)[0] > 0.025 and all(np.hypot(*(q - e)) > EYES["r"] * PX * 1.4 for e in EYE_KEEP_OUT):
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

# ---------- 9. OPTIONAL DISPLAY BASE ----------
if BASE:
    M_BASE = pbr("GD_Base", (0.02, 0.025, 0.05), metallic=0.3, rough=0.15, coat=1.0)
    bpy.ops.mesh.primitive_cylinder_add(vertices=128, radius=0.95, depth=0.07,
                                        location=(0.05, 0, -0.035), enter_editmode=False)
    base = active(); base.name = "GD_Base"; smooth(base); base.data.materials.append(M_BASE)
    tube("GD_BaseGlow", [[(0.05 + 0.95 * math.cos(a), 0.95 * math.sin(a), 0.0)
                          for a in np.linspace(0, 2 * math.pi, 180, endpoint=False)]], 0.008, M_ORBIT, cyclic=True)

# ---------- 10. LIGHTS, WORLD, CAMERA, GLOW ----------
world = bpy.data.worlds.new("GD_World"); C.scene.world = world
if hasattr(world, "use_nodes"):
    world.use_nodes = True
node_of_type(world.node_tree, 'BACKGROUND').inputs[0].default_value = (0.0008, 0.0012, 0.005, 1)

for nm, loc, col, e, size in [("L_Key", (-2.6, -4.8, 4.2), (0.85, 0.92, 1.0), 260, 0.8),   # crisp highlight
                              ("L_Spark", (2.8, -4.2, 3.4), (0.80, 0.70, 1.0), 120, 0.3),   # extra glint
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
    for n_ in list(tree.nodes):
        tree.nodes.remove(n_)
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

# ---------- 11. CHECKS + EXPORT ----------
bm = bmesh.new(); bm.from_mesh(body.data)
non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
n_verts = len(bm.verts); bm.free()
stats = (f"body: {n_verts} verts | non-manifold edges: {non_manifold} | "
         f"fibers: {len(fiber_paths)} | nodes: {len(spots)}")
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
