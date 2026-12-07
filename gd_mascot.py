"""
GD mascot -> 3D neon crystal figure (Blender 4.x)
Scripting workspace > Text > New > paste > Run Script.
Exports gd_mascot.glb next to the saved .blend (or to your Desktop if the file was never saved)
plus gd_mascot_viewer.html: double-click it to see the 3D model like the render (black background,
neon bloom, blinking animation; needs internet for the 3D library). A popup shows both paths.
F12 renders the artwork's framing (Cycles); Ctrl+F12 renders the 4-second blinking loop.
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
EYES = dict(px=[(452, 252), (543, 252)], r=29)   # lens eyes; r = eye radius (artwork px)
FACETS = 0.045            # diamond cut: share of triangles kept (lower = bigger facets); 0 = smooth
LOGO = dict(centre=(470.7, 530.55), relief=0.012)
RING = dict(centre=(510.8, 492.7), a=453.5, b=229.7, angle=-9.21, tube=0.006, comet=(837, 287))
NET  = dict(fibers=120, nodes=60, pulses=40,      # optical fibres inside the crystal (x2 passes)
            radius=0.0019, depth=0.5,             # fibre thickness; how deep they dive into the glass (0-1)
            glow=7.0, pulse_r=0.0065, loop=96)    # brightness; light-pulse size; loop (frames, 24 fps)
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

BVH = None  # ray-cast tree of the finished (faceted) body, set after the body is built

def height_at(pts, side=-1.0):
    """Distance from the middle plane to the real body surface (front: side=-1, back: +1)."""
    pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    if BVH is None:
        return height(sdf(pts))
    out = np.empty(len(pts))
    for i, (x, z) in enumerate(pts):
        loc = BVH.ray_cast(Vector((x, side * 3.0, z)), Vector((0.0, -side, 0.0)))[0]
        out[i] = abs(loc.y) if loc is not None else float(height(sdf((x, z)))[0])
    return out

def surface_normal(x, z, side=-1.0):
    """Smooth (un-faceted) surface direction, used to orient the eyes."""
    e = GRID
    hx = (height(sdf((x + e, z)))[0] - height(sdf((x - e, z)))[0]) / (2 * e)
    hz = (height(sdf((x, z + e)))[0] - height(sdf((x, z - e)))[0]) / (2 * e)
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

def body_image(name, size=512, core=0.06, rim=1.25, falloff=0.036):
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

def lens_images(size=256):
    """Robot-lens eye: bright white-cyan core, teal glow ring, darker teal towards the rim."""
    lin = np.linspace(-1.0, 1.0, size)
    X, Y = np.meshgrid(lin, lin)
    r = np.hypot(X, Y)
    stops = [(0.00, (0.92, 1.00, 1.00)), (0.15, (0.82, 1.00, 1.00)), (0.24, (0.30, 0.93, 0.95)),
             (0.38, (0.05, 0.66, 0.70)), (0.52, (0.12, 0.80, 0.82)), (0.60, (0.04, 0.54, 0.60)),
             (0.82, (0.02, 0.28, 0.34)), (1.00, (0.01, 0.09, 0.13))]
    pos = [p for p, _ in stops]
    col = np.stack([np.interp(r, pos, [c[i] for _, c in stops]) for i in range(3)], -1)
    glow = col * (0.30 + 0.70 * np.clip(1.0 - r / 0.70, 0, 1))[..., None]
    return store_image("GD_LensColor", col), store_image("GD_LensGlow", np.clip(glow, 0, 1))

def pbr(name, base, metallic=0.0, rough=0.4, transmission=0.0, ior=1.45, emission=None,
        em_strength=0.0, coat=0.0, coat_rough=0.03, thin_film=0.0, texture=None, emit_texture=None,
        specular=None):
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
    if specular is not None:
        s("Specular IOR Level", specular)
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
LENS_COL, LENS_GLOW = lens_images()
# Deep-blue cut crystal: partly solid (so the faceted 'diamond' triangles catch the light and show),
# real glass reflections + clear coat on every facet, the neon colour as its own glow.
M_GLASS  = pbr("GD_Crystal", (0.012, 0.02, 0.07), rough=0.03, transmission=0.85, ior=1.55, coat=1.0,
               coat_rough=0.01, thin_film=220.0 if SPARKLE else 0.0, emission=(1, 1, 1), em_strength=0.65,
               emit_texture=BODY_TEX)
M_BEZEL  = pbr("GD_EyeBezel", (0.78, 0.80, 1.00), metallic=1.0, rough=0.16, coat=0.6)
M_EYEDARK = pbr("GD_EyeSocket", (0.006, 0.010, 0.030), rough=0.12, coat=1.0)
M_LENS   = pbr("GD_EyeLens", (1, 1, 1), rough=0.04, coat=1.0, coat_rough=0.01, emission=(1, 1, 1),
               em_strength=1.6, texture=LENS_COL, emit_texture=LENS_GLOW)
M_EDGE   = pbr("GD_Edge", (1, 1, 1), emission=(1, 1, 1), em_strength=2.5, texture=GRAD)
M_ORBIT  = pbr("GD_Orbit", (1, 1, 1), emission=(1, 1, 1), em_strength=3.5, texture=GRAD)
FIBER_TEX = gradient_image("GD_FiberGlow", lighten=0.12)      # fluorescent fibre colours
M_LOGO   = pbr("GD_Logo", (1, 1, 1), rough=0.15, coat=1.0, emission=(1, 1, 1), em_strength=2.4,
               texture=LOGO_TEX)
M_GLINT  = pbr("GD_EyeGlint", (1, 1, 1), emission=(1, 1, 1), em_strength=6.0)
LIGHT = dict(rough=1.0, specular=0.0)                         # pure light: no shading, no highlights
M_NODE_C = pbr("GD_NodeCyan", (0, 0, 0), emission=(0.30, 0.70, 1.0), em_strength=8.0, **LIGHT)
M_NODE_O = pbr("GD_NodeOrange", (0, 0, 0), emission=(1.0, 0.50, 0.10), em_strength=9.0, **LIGHT)
M_NODE_V = pbr("GD_NodeViolet", (0, 0, 0), emission=(0.70, 0.36, 1.0), em_strength=8.0, **LIGHT)
M_PULSE  = pbr("GD_LightPulse", (0, 0, 0), emission=(0.75, 0.95, 1.0), em_strength=20.0, **LIGHT)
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
if FACETS:                                       # diamond cut: triangular facets, flat shaded
    dec = body.modifiers.new("DiamondCut", 'DECIMATE'); dec.decimate_type = 'COLLAPSE'
    dec.ratio = FACETS; dec.use_collapse_triangulate = True
    me_cut, me_old = evaluated_mesh(body), body.data
    body.modifiers.remove(dec); body.data = me_cut; me_cut.name = "GD_Body"
    bpy.data.meshes.remove(me_old)
    if hasattr(me_cut, "shade_flat"):
        me_cut.shade_flat()
    else:
        for p in me_cut.polygons:
            p.use_smooth = False
planar_uv(body)
body.data.materials.append(M_GLASS)
from mathutils.bvhtree import BVHTree
BVH = BVHTree.FromObject(body, C.evaluated_depsgraph_get())   # everything else sits on the real surface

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

# ---------- 5. EYES (robot lenses: metal bezel, dark ring, glowing teal lens dome, glint) ----------
def make_eye(px_xy, tag):
    x, z = W(*px_xy); rv = EYES["r"] * PX
    h = float(height_at((x, z))[0]); n = surface_normal(x, z, -1.0)
    P = Vector((x, -h, z))                         # centre of the eye on the (faceted) face
    q = n.to_track_quat('Z', 'Y')                  # local +Z = out of the face, local +Y = up
    fr, fu = q @ Vector((1, 0, 0)), q @ Vector((0, 1, 0))
    lens_r, lens_depth = rv * 0.72, rv * 0.32

    # dark ring behind the lens (a shallow disc set into the face)
    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=rv * 0.97, depth=0.016,
                                        location=P + n * 0.002, enter_editmode=False)
    disc = active(); disc.name = f"GD_EyeSocket_{tag}"
    disc.rotation_mode = 'QUATERNION'; disc.rotation_quaternion = q
    smooth(disc); disc.data.materials.append(M_EYEDARK)

    # glowing lens dome with the radial teal texture
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=64, v_segments=32, radius=1.0)
    uvl = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        for l in f.loops:
            co = l.vert.co
            l[uvl].uv = (0.5 + co.x * 0.5, 0.5 + co.y * 0.5) if co.z > -0.2 else (0.02, 0.02)
    me = bpy.data.meshes.new(f"GD_EyeLens_{tag}"); bm.to_mesh(me); bm.free()
    lens = bpy.data.objects.new(f"GD_EyeLens_{tag}", me); coll.objects.link(lens)
    lens.rotation_mode = 'QUATERNION'; lens.rotation_quaternion = q
    lens.location = P + n * 0.004; lens.scale = (lens_r, lens_r, lens_depth)
    me.materials.append(M_LENS); smooth(lens)

    # raised metal bezel around it
    bpy.ops.mesh.primitive_torus_add(major_radius=rv * 0.95, minor_radius=rv * 0.17, major_segments=96,
                                     minor_segments=16, location=P + n * (rv * 0.09))
    bezel = active(); bezel.name = f"GD_EyeBezel_{tag}"
    bezel.rotation_mode = 'QUATERNION'; bezel.rotation_quaternion = q
    smooth(bezel); bezel.data.materials.append(M_BEZEL)

    # small white glint on the lens, upper left
    gx, gy = -0.30, 0.32
    gz = 0.004 + lens_depth * math.sqrt(max(1.0 - (gx * gx + gy * gy), 0.0)) + 0.001
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=rv * 0.075,
                                         location=P + fr * (gx * lens_r) + fu * (gy * lens_r) + n * gz,
                                         enter_editmode=False)
    glint = active(); glint.name = f"GD_EyeGlint_{tag}"
    glint.rotation_mode = 'QUATERNION'; glint.rotation_quaternion = q; glint.scale = (1, 1, 0.5)
    smooth(glint); glint.data.materials.append(M_GLINT)

for k, p in enumerate(EYES["px"]):
    make_eye(p, "LR"[k] if k < 2 else str(k))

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

# ---------- 8. OPTICAL FIBERS inside the crystal + blinking nodes + travelling light pulses ----------
HUBS = {k: np.array(W(*p)) for k, p in
        dict(neckL=(382, 492), neckR=(586, 482), headL=(418, 335), headR=(574, 332),
             headC=(497, 350), centre=(470, 640)).items()}
ROUTES = [  # (from hub, to: artwork pixel or hub name, jitter px, share) -- like the artwork's strands
    ("neckL", (172, 360), 18, 4), ("neckL", (255, 440), 35, 2), ("neckL", (330, 560), 25, 1),
    ("neckL", "headL", 0, 2), ("headL", (405, 150), 25, 3), ("headL", (455, 118), 20, 2),
    ("neckR", "headR", 0, 2), ("headR", (588, 178), 18, 3), ("headR", (535, 122), 20, 2),
    ("neckL", "headC", 0, 1), ("neckR", "headC", 0, 1), ("headC", (497, 150), 12, 2),
    ("neckR", (862, 528), 18, 4), ("neckR", (770, 425), 35, 2), ("neckR", (700, 400), 15, 1),
    ("centre", (205, 778), 15, 3), ("centre", (300, 715), 30, 2), ("centre", (690, 860), 15, 3),
    ("centre", (640, 745), 30, 2), ("centre", (560, 700), 20, 1), ("centre", (400, 690), 20, 1),
    ("centre", "neckL", 0, 3), ("centre", "neckR", 0, 3), ("neckL", "neckR", 0, 1),
    ("neckL", (545, 610), 15, 2), ("neckR", (400, 612), 15, 2),
]
MARGIN = 0.011
EYE_KEEP_OUT = [np.array(W(*p)) for p in EYES["px"]]
_lx0, _lz1 = W(416 - 4, 491 - 4); _lx1, _lz0 = W(526 + 4, 570 + 4)   # keep the GD letters clear

def clear_of_logo(pts):
    return not np.any((pts[:, 0] > _lx0) & (pts[:, 0] < _lx1) & (pts[:, 1] > _lz0) & (pts[:, 1] < _lz1))

def fiber_path(a, b, rng, flow):
    """Smooth curve from a to b. All fibres of one route share the same 'flow' bend, so they run
    side by side in a bundle (like the artwork) instead of tangling like loose cords."""
    d = b - a; L = float(np.hypot(*d))
    if L < 1e-6:
        return None
    n = np.array([-d[1], d[0]]) / L
    tt = np.linspace(0, 1, 56)[:, None]
    for shrink in (1.0, 0.7, 0.45, 0.25, 0.1, 0.0, -0.4, -0.8):   # negative: try bending the other way
        for _ in range(16):
            p1 = a + d * 0.33 + n * (flow[0] * shrink + rng.gauss(0, 0.025)) * L
            p2 = a + d * 0.66 + n * (flow[1] * shrink + rng.gauss(0, 0.025)) * L
            pts = ((1 - tt) ** 3) * a + 3 * ((1 - tt) ** 2) * tt * p1 + 3 * (1 - tt) * tt * tt * p2 + tt ** 3 * b
            far_from_eyes = all(np.hypot(*(pts - e).T).min() > EYES["r"] * PX * 1.35 for e in EYE_KEEP_OUT)
            if sdf(pts).min() > MARGIN and far_from_eyes and clear_of_logo(pts):
                return pts
    return None

def make_fibers(rng, side):
    """Fibres run from the hubs out to the limbs, weaving at varying depth THROUGH the crystal."""
    total = sum(r[3] for r in ROUTES)
    paths = []
    for ri, (hub, target, jit, share) in enumerate(ROUTES):
        frng = random.Random(1000 + ri)                    # same flow for this route in every pass
        flow = (frng.gauss(0, 0.11), frng.gauss(0, 0.11))
        for _ in range(max(1, round(NET["fibers"] * share / total))):
            a = HUBS[hub] + np.array([rng.gauss(0, 6), rng.gauss(0, 6)]) * PX
            b = (HUBS[target] if isinstance(target, str) else np.array(W(*target)))
            b = b + np.array([rng.uniform(-jit, jit), rng.uniform(-jit, jit)]) * PX
            if sdf(b)[0] <= MARGIN or sdf(a)[0] <= MARGIN:
                continue
            pts = fiber_path(a, b, rng, flow)
            if pts is None:
                continue
            t = np.linspace(0, 1, len(pts))           # just under the surface, diving a little deeper midway
            depth = rng.uniform(0.62, 0.86) - rng.uniform(0.0, NET["depth"] * 0.5) * np.sin(math.pi * t)
            paths.append(np.stack([pts[:, 0], side * height_at(pts, side) * depth, pts[:, 1]], 1))
    return paths

sc = C.scene
LOOP = NET["loop"]                                     # seamless animation loop
sc.frame_start, sc.frame_end, sc.render.fps = 1, LOOP, 24
TIMES = np.arange(0, LOOP + 1) / LOOP                  # t in [0, 1] for frames 1 .. LOOP+1

def wave(t, freq, phase):
    return 0.5 + 0.5 * math.sin(2 * math.pi * (freq * t + phase))

def smooth_mesh(me):
    if hasattr(me, "shade_smooth"):
        me.shade_smooth()
    else:
        for p in me.polygons:
            p.use_smooth = True

def unit_sphere(name, mat, u=16, v=8):
    bm = bmesh.new(); bmesh.ops.create_uvsphere(bm, u_segments=u, v_segments=v, radius=1.0)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    me.materials.append(mat); smooth_mesh(me)
    return me

# fibres: 3 groups whose fluorescence shimmers out of step
fiber_paths = make_fibers(random.Random(21), -1.0) + make_fibers(random.Random(42), 1.0)   # front + back
taper = [0.45 + 0.55 * math.sin(math.pi * t) ** 0.5 for t in np.linspace(0, 1, len(fiber_paths[0]))]
frng = random.Random(3)
for g in range(3):
    m = pbr(f"GD_Fiber_{g}", (0, 0, 0), emission=(1, 1, 1), em_strength=NET["glow"],
            emit_texture=FIBER_TEX, **LIGHT)
    sock = node_of_type(m.node_tree, 'BSDF_PRINCIPLED').inputs['Emission Strength']
    f, ph = frng.choice((1, 2, 3)), frng.random()
    for fr in range(1, LOOP + 2, 4):
        sock.default_value = NET["glow"] * GLOW * (0.55 + 0.45 * wave(TIMES[fr - 1], f, ph))
        sock.keyframe_insert("default_value", frame=fr)
    tube(f"GD_Fibers_{g}", fiber_paths[g::3], NET["radius"], m, res=0, radii=taper)

# nodes: glowing dots on the fibres (and big ones at the junctions) that blink
rng = random.Random(7)
spots = [p for pts in fiber_paths for p in pts[8:-4:9]]
rng.shuffle(spots)
hub_pts = [np.array([h[0], s * 0.8 * float(height_at(h, s)[0]), h[1]]) for h in HUBS.values() for s in (-1.0, 1.0)]
spots = spots[:NET["nodes"]] + hub_pts
node_mesh = {k: unit_sphere(f"GD_NodeMesh_{k}", m) for k, m in (("C", M_NODE_C), ("O", M_NODE_O), ("V", M_NODE_V))}
for i, p in enumerate(spots):
    hub = i >= len(spots) - len(hub_pts)
    u = (p[0] - UV_X0) / (UV_X1 - UV_X0); r = rng.random()
    key = "C" if hub else ("O" if r < 0.12 + 0.25 * u else ("V" if r < 0.22 + 0.45 * u else "C"))
    ob = bpy.data.objects.new(f"GD_Node_{i:02d}", node_mesh[key]); coll.objects.link(ob)
    ob.location = Vector(p)
    base = 0.022 if hub else rng.uniform(0.012, 0.021)
    f = 1 if hub else rng.choice((1, 2, 3)); ph = rng.random(); sharp = 1.0 if hub else rng.uniform(1.2, 2.6)
    for fr in range(1, LOOP + 2, 2):
        k = base * (0.30 + 0.95 * wave(TIMES[fr - 1], f, ph) ** sharp)
        ob.scale = (k, k, k); ob.keyframe_insert("scale", frame=fr)

# light pulses: small bright streaks travelling along the fibres, from the hubs outwards
pulse_me = unit_sphere("GD_PulseMesh", M_PULSE, 12, 8)
prng = random.Random(11)
n_pulses = 0
for j in range(NET["pulses"]):
    path = fiber_paths[prng.randrange(len(fiber_paths))]
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s_cum = np.concatenate([[0.0], np.cumsum(seg)])
    speed, ph = prng.choice((1, 2)), prng.random()
    ob = bpy.data.objects.new(f"GD_Pulse_{j:02d}", pulse_me); coll.objects.link(ob)
    ob.rotation_mode = 'QUATERNION'
    q_prev = None
    for fr in range(1, LOOP + 2):
        u = (speed * TIMES[fr - 1] + ph) % 1.0
        s_ = u * s_cum[-1]
        k = min(max(int(np.searchsorted(s_cum, s_, side='right')) - 1, 0), len(path) - 2)
        w = (s_ - s_cum[k]) / max(seg[k], 1e-9)
        q = Vector(path[k + 1] - path[k]).normalized().to_track_quat('Z', 'Y')
        if q_prev is not None and q.dot(q_prev) < 0:
            q.negate()                                 # keep the rotation keys continuous
        q_prev = q
        r = NET["pulse_r"] * math.sin(math.pi * u) ** 0.6      # fades in and out at the fibre ends
        ob.location = Vector(path[k] + (path[k + 1] - path[k]) * w)
        ob.rotation_quaternion = q; ob.scale = (r, r, r * 3.5)
        for prop in ("location", "rotation_quaternion", "scale"):
            ob.keyframe_insert(prop, frame=fr)
    n_pulses += 1
sc.frame_set(1)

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
                              ("L_Gold", (2.0, 3.0, 4.0), (1.0, 0.55, 0.2), 260, 4.0),
                              # studio panels that light up the diamond facets in reflections
                              ("L_Top", (0.2, -1.2, 4.8), (0.85, 0.90, 1.0), 220, 2.0),
                              ("L_FacetL", (-3.2, -4.2, 0.6), (0.80, 0.90, 1.0), 90, 0.45),
                              ("L_FacetR", (3.4, -3.8, 2.8), (0.90, 0.80, 1.0), 80, 0.45),
                              ("L_FacetS", (-4.0, -2.0, 3.6), (0.80, 0.90, 1.0), 70, 0.45)]:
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
stats = (f"body: {n_verts} verts | non-manifold edges: {non_manifold} | fibers: {len(fiber_paths)} | "
         f"blinking nodes: {len(spots)} | light pulses: {n_pulses} | loop: {LOOP} frames")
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

# Real-time viewers (web, Windows, game engines) do not have Cycles' black world, bloom or proper
# glass, and many ignore transmission. For the GLB the crystal is therefore exported as deep-blue
# translucent glass (alpha blend works everywhere); the Blender scene is restored right after.
GLB_PROFILE = [(M_GLASS, {"Base Color": (0.015, 0.03, 0.10, 1.0), "Transmission Weight": 0.0,
                          "Alpha": 0.9, "Coat Weight": 0.6, "Roughness": 0.08, "Emission Strength": 1.0})]
saved = []
for mat, changes in GLB_PROFILE:
    b = node_of_type(mat.node_tree, 'BSDF_PRINCIPLED')
    for key, val in changes.items():
        if key in b.inputs:
            saved.append((b.inputs[key], b.inputs[key].default_value[:] if hasattr(
                b.inputs[key].default_value, "__len__") else b.inputs[key].default_value))
            b.inputs[key].default_value = val
    saved.append((mat, getattr(mat, "surface_render_method", None)))
    if hasattr(mat, "surface_render_method") and "Alpha" in changes:
        mat.surface_render_method = 'BLENDED'

# one looping animation clip with everything that blinks/moves (+ fibre shimmer where supported)
EXPORT = dict(filepath=out, export_format='GLB', export_apply=True, export_lights=True,
              export_animations=True, export_animation_mode='SCENE', export_anim_scene_split_object=False,
              export_frame_range=True, export_pointer_animation=True)
for drop in ((), ("export_pointer_animation",),
             ("export_pointer_animation", "export_anim_scene_split_object", "export_animation_mode",
              "export_frame_range"), ("export_pointer_animation", "export_anim_scene_split_object",
                                      "export_animation_mode", "export_frame_range", "export_lights")):
    try:                                               # older Blenders lack some options
        bpy.ops.export_scene.gltf(**{k: v for k, v in EXPORT.items() if k not in drop})
        break
    except TypeError:
        continue
for target, value in saved:                            # back to the Cycles crystal for F12 renders
    if isinstance(target, bpy.types.Material):
        if value is not None:
            target.surface_render_method = value
    else:
        target.default_value = value
print("[GD] exported:", out)

# ---------- 12. NEON 3D VIEWER (one HTML file next to the GLB: black background, bloom, animation) ----------
VIEWER_LOOK = dict(background="#02030a", envIntensity=0.28, fov=20, distance=9.0, key=1.2, rim=12.0,
                   bloomStrength=0.6, bloomRadius=0.25, bloomThreshold=0.9, glassTint=[0.02, 0.035, 0.12],
                   glassTransmission=0.72, glassIor=1.55, glassGlow=0.8, fiberGlow=NET["glow"],
                   emissiveScale=0.36, emissiveMax=3.5, lightScale=0.42, loop=LOOP / 24.0)
VIEWER_HTML = r'''<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mascote GD 3D</title>
<style>
  :root { --bg: #02030a; --ui: rgba(120, 170, 255, 0.14); --ui-border: rgba(140, 190, 255, 0.35); --text: #cfe0ff; }
  html, body { margin: 0; height: 100%; background: var(--bg); overflow: hidden; color: var(--text);
               font: 13px/1.4 system-ui, -apple-system, "Segoe UI", sans-serif; }
  canvas { display: block; touch-action: none; }
  #bar { position: fixed; left: 50%; bottom: 16px; transform: translateX(-50%); display: flex; gap: 8px;
         flex-wrap: wrap; justify-content: center; z-index: 2; max-width: calc(100% - 32px); }
  #bar button { background: var(--ui); color: var(--text); border: 1px solid var(--ui-border); border-radius: 999px;
                padding: 7px 14px; font: inherit; cursor: pointer; backdrop-filter: blur(6px); }
  #bar button:hover { background: rgba(120, 170, 255, 0.26); }
  #bar button[aria-pressed="true"] { background: rgba(120, 170, 255, 0.38); }
  #status { position: fixed; top: 14px; left: 16px; opacity: 0.7; z-index: 2; }
</style>
<script type="importmap">
{ "imports": {
  "three": "https://cdn.jsdelivr.net/npm/three@0.165.0/build/three.module.js",
  "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.165.0/examples/jsm/"
} }
</script>
</head>
<body>
<div id="status">Carregando o mascote…</div>
<div id="bar">
  <button id="front">Frente</button>
  <button id="spin" aria-pressed="false">Girar</button>
  <button id="pause" aria-pressed="false">Pausar animação</button>
</div>
<script id="glb" type="application/octet-stream">__GLB_BASE64__</script>
<script type="module">
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

const LOOK = __LOOK_JSON__;          // tuned against the Blender render
const statusEl = document.getElementById('status');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.toneMapping = THREE.NoToneMapping;           // like Blender's 'Standard' view
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(LOOK.background);
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = LOOK.envIntensity;

const TARGET = new THREE.Vector3(0, 1.131, 0);
const camera = new THREE.PerspectiveCamera(LOOK.fov, window.innerWidth / window.innerHeight, 0.1, 100);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true; controls.minDistance = 2.5; controls.maxDistance = 20; controls.autoRotateSpeed = 1.2;
function fitFov() {                                    // keep the whole figure in view on narrow screens
  const a = window.innerWidth / window.innerHeight;
  camera.aspect = a;
  camera.fov = a < 1 ? THREE.MathUtils.radToDeg(2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(LOOK.fov / 2)) / a)) : LOOK.fov;
  camera.updateProjectionMatrix();
}
function frontView() { camera.position.set(0, TARGET.y, LOOK.distance); controls.target.copy(TARGET); controls.update(); }
fitFov(); frontView();

const key = new THREE.DirectionalLight(0xd9ebff, LOOK.key); key.position.set(-2.6, 4.2, 4.8); scene.add(key);
for (const [c, p, i] of [[0x33b3ff, [-4.5, 2.0, -1.5], LOOK.rim], [0x9955ff, [4.5, 1.0, -1.5], LOOK.rim],
                         [0xff8c33, [2.0, 4.0, -3.0], LOOK.rim * 0.8]]) {
  const l = new THREE.PointLight(c, i, 0, 2); l.position.set(...p); scene.add(l);
}
const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
composer.addPass(new UnrealBloomPass(new THREE.Vector2(window.innerWidth, window.innerHeight),
                                     LOOK.bloomStrength, LOOK.bloomRadius, LOOK.bloomThreshold));
composer.addPass(new OutputPass());

let mixer = null, paused = false;
const fiberMats = [];
const bytes = Uint8Array.from(atob(document.getElementById('glb').textContent.trim()), (c) => c.charCodeAt(0));
new GLTFLoader().parse(bytes.buffer, '', (gltf) => {
  scene.add(gltf.scene);
  const seen = new Set();
  gltf.scene.traverse((o) => {
    if (!o.material || seen.has(o.material)) return;
    const m = o.material; seen.add(m);
    const boost = { GD_Edge: 1.9, GD_Orbit: 1.4 };
    if (m.emissiveIntensity !== undefined)
      m.emissiveIntensity = Math.min(m.emissiveIntensity * LOOK.emissiveScale * (boost[m.name] || 1), LOOK.emissiveMax);
    const light = m.name && (m.name.startsWith('GD_Fiber_') || m.name.startsWith('GD_Node') ||
                             m.name === 'GD_LightPulse' || m.name === 'GD_Comet');
    if (light) {                                     // glowing light seen through the smoky crystal
      m.transparent = true; m.blending = THREE.AdditiveBlending; m.depthWrite = false;
      m.emissiveIntensity *= LOOK.lightScale;
    }
    if (m.name === 'GD_Crystal') {                   // the GLB ships viewer-safe glass; here: cut crystal
      m.transparent = false; m.opacity = 1; m.depthWrite = false; m.flatShading = true;
      m.transmission = LOOK.glassTransmission; m.thickness = 0; m.ior = LOOK.glassIor; m.roughness = 0.04;
      m.color.setRGB(...LOOK.glassTint); m.clearcoat = 1; m.clearcoatRoughness = 0.01;
      m.emissiveIntensity = LOOK.glassGlow; m.needsUpdate = true;
    }
    if (m.name && m.name.startsWith('GD_Fiber_')) fiberMats.push(m);
  });
  mixer = new THREE.AnimationMixer(gltf.scene);
  for (const clip of gltf.animations) mixer.clipAction(clip).play();
  statusEl.textContent = '';
}, (err) => { statusEl.textContent = 'Não foi possível carregar o modelo: ' + err.message; });

const spinBtn = document.getElementById('spin'), pauseBtn = document.getElementById('pause');
document.getElementById('front').onclick = () => { controls.autoRotate = false; spinBtn.setAttribute('aria-pressed', 'false'); frontView(); };
spinBtn.onclick = () => { controls.autoRotate = !controls.autoRotate; spinBtn.setAttribute('aria-pressed', String(controls.autoRotate)); };
pauseBtn.onclick = () => { paused = !paused; pauseBtn.setAttribute('aria-pressed', String(paused));
                           pauseBtn.textContent = paused ? 'Continuar animação' : 'Pausar animação'; };
const clock = new THREE.Clock();
let t = 0;
renderer.setAnimationLoop(() => {
  const dt = clock.getDelta();
  if (!paused) {
    t += dt;
    if (mixer) mixer.update(dt);
    fiberMats.forEach((m, i) => {                    // fibre shimmer, same rhythm idea as in Blender
      const f = [1, 2, 3][i % 3], ph = [0.13, 0.57, 0.81][i % 3];
      m.emissiveIntensity = LOOK.fiberGlow * LOOK.emissiveScale * LOOK.lightScale *
        (0.55 + 0.45 * (0.5 + 0.5 * Math.sin(2 * Math.PI * (f * t / LOOK.loop + ph))));
    });
  }
  controls.update();
  composer.render();
});
window.addEventListener('resize', () => {
  fitFov(); renderer.setSize(window.innerWidth, window.innerHeight); composer.setSize(window.innerWidth, window.innerHeight);
});
</script>
</body>
</html>
'''
viewer_out = None
try:
    import base64, json
    with open(out, "rb") as fh:
        glb64 = base64.b64encode(fh.read()).decode("ascii")
    viewer_out = os.path.splitext(out)[0] + "_viewer.html"
    with open(viewer_out, "w", encoding="utf-8") as fh:
        fh.write(VIEWER_HTML.replace("__GLB_BASE64__", glb64).replace("__LOOK_JSON__", json.dumps(VIEWER_LOOK)))
    print("[GD] viewer:", viewer_out)
except Exception as exc:
    print("[GD] viewer skipped:", exc)

if not bpy.app.background:
    def _draw(self, context):
        self.layout.label(text=stats)
        self.layout.label(text="Exported: " + out)
        if viewer_out:
            self.layout.label(text="3D viewer (open in a browser): " + viewer_out)
    C.window_manager.popup_menu(_draw, title="GD mascot", icon='INFO')
