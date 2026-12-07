"""
GD mascot (neon glass logo) -> real 3D mesh (Blender 4.x)
Scripting workspace > Text > New > paste > Run Script.
Exports gd_mascot.glb next to the saved .blend (or to your Desktop if the file was never saved);
a popup shows the exact path when it finishes. F12 renders the same framing as the 2D artwork.
Headless:  blender -b --python gd_mascot.py -- C:/path/gd_mascot.glb

The silhouette is the outline of the 2D artwork (in its pixel coordinates), "inflated" into a
rounded glass volume. Tune section 1 only.
"""
import bpy, bmesh, math, os, random, sys
import numpy as np
from mathutils import Matrix, Vector

random.seed(11)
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
PX     = 0.003   # metres per artwork pixel  (figure ~2.35 m tall)
FOOT_Y = 889     # artwork y that lands on the floor (z = 0)
THICK  = 0.12    # half thickness of the rounded rim (m)
ROUND  = 0.14    # radius of the rounded edge (m)
BULGE  = 0.08    # extra puffiness in the widest parts (m)
GRID   = 0.009   # mesh resolution of the body (m)
EYE    = dict(px=(497, 243), r=27)                       # artwork pixels
EMBLEM = dict(box=(416, 493, 526, 569), text="GD")       # artwork pixel box of the letters
RING   = dict(centre=(510.8, 492.7), a=453.5, b=229.7, angle=-9.21, tube=0.006, comet=(837, 287))
NET    = dict(fibers=90, nodes=56, radius=0.0026, lift=0.004)
OUT_PATH = None  # e.g. r"C:\Users\me\Desktop\gd_mascot.glb"; None = automatic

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
    """artwork pixel -> world (x, z); y=0 is the middle of the glass."""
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
    """Half thickness of the glass at signed distance d from the outline."""
    d = np.maximum(d, 0.0)
    t = np.minimum(d / ROUND, 1.0)
    return THICK * np.sqrt(1.0 - (1.0 - t) ** 2) + BULGE * np.minimum(d / D_MAX, 1.0)

def active():
    return C.view_layer.objects.active

def evaluated_mesh(ob):
    dg = C.evaluated_depsgraph_get()
    return bpy.data.meshes.new_from_object(ob.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)

def to_mesh_object(ob, name):
    me = evaluated_mesh(ob); ob.name = name + "_src"; me.name = name
    new = bpy.data.objects.new(name, me); coll.objects.link(new)
    new.location, new.rotation_euler, new.scale = ob.location, ob.rotation_euler, ob.scale
    bpy.data.objects.remove(ob, do_unlink=True)
    return new

def smooth(ob):
    me = ob.data
    if hasattr(me, "shade_smooth"):
        me.shade_smooth()
    else:
        for p in me.polygons:
            p.use_smooth = True

def node_of_type(tree, kind):
    return next(n for n in tree.nodes if n.type == kind)  # by type: works with a translated UI

UV_X0, UV_Z1 = W(60, 90)
UV_X1, UV_Z0 = W(970, 900)

def planar_uv(ob):
    """Front projection: the same (x, z) -> uv frame for every object, so one gradient covers all."""
    C.view_layer.update()
    me = ob.data
    while me.uv_layers:  # primitives / curves bring their own UVs; the texture must use ours
        me.uv_layers.remove(me.uv_layers[0])
    uv = me.uv_layers.new(name="UVMap")
    co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    m = np.array(ob.matrix_world)
    wco = co @ m[:3, :3].T + m[:3, 3]
    idx = np.empty(len(me.loops), dtype=np.int64); me.loops.foreach_get("vertex_index", idx)
    u = (wco[idx, 0] - UV_X0) / (UV_X1 - UV_X0)
    v = (wco[idx, 2] - UV_Z0) / (UV_Z1 - UV_Z0)
    uv.data.foreach_set("uv", np.stack([u, v], 1).ravel())

# ---------- 2. COLOURS + MATERIALS ----------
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

def gradient_image(name, lighten=0.0, darken=1.0, size=256):
    u = np.linspace(0, 1, size)[None, :, None]
    v = np.linspace(0, 1, size)[:, None, None]
    col = np.broadcast_to(grad_rgb(u, v), (size, size, 3))
    return store_image(name, (col * (1 - lighten) + lighten) * darken)

def body_image(name, size=384, core=0.38, rim=1.0, falloff=0.05):
    """Gradient that is bright just inside the outline and dark in the middle (neon-glass look)."""
    u = np.linspace(0, 1, size)[None, :, None]
    v = np.linspace(0, 1, size)[:, None, None]
    U, V = np.meshgrid(np.linspace(0, 1, size), np.linspace(0, 1, size))
    xz = np.stack([UV_X0 + U.ravel() * (UV_X1 - UV_X0), UV_Z0 + V.ravel() * (UV_Z1 - UV_Z0)], 1)
    d = np.maximum(sdf(xz), 0.0).reshape(size, size, 1)
    k = core + rim * np.exp(-d / falloff)
    return store_image(name, np.clip(grad_rgb(u, v) * k, 0, 1))

def grad_rgb(u, v):
    """cyan (left) -> blue -> violet (right), orange glow at the cap and at the orbit's comet."""
    cyan, blue = np.array([0.12, 0.66, 1.00]), np.array([0.22, 0.32, 1.00])
    violet, orange = np.array([0.66, 0.30, 1.00]), np.array([1.00, 0.56, 0.14])
    t1 = np.clip((u - 0.18) / 0.32, 0, 1); t2 = np.clip((u - 0.50) / 0.35, 0, 1)
    col = cyan * (1 - t1) + blue * t1
    col = col * (1 - t2) + violet * t2
    glow = (np.exp(-((u - 0.61) ** 2 + (v - 0.90) ** 2) / (2 * 0.085 ** 2)) +   # cap dome + brim
            np.exp(-((u - 0.84) ** 2 + (v - 0.77) ** 2) / (2 * 0.080 ** 2)))    # orbit comet
    w = np.clip(glow, 0, 1)
    return col * (1 - w) + orange * w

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
        s("Emission Strength", em_strength)
    if texture:
        t = nt.nodes.new('ShaderNodeTexImage'); t.image = texture; t.extension = 'EXTEND'
        t.location = (-420, 260)
        nt.links.new(t.outputs['Color'], b.inputs['Base Color'])
        if emission:
            key = 'Emission Color' if 'Emission Color' in b.inputs else 'Emission'
            nt.links.new(t.outputs['Color'], b.inputs[key])
    return m

GRAD = gradient_image("GD_Gradient")
GRAD_LIGHT = gradient_image("GD_GradientLight", lighten=0.12)
BODY_TEX = body_image("GD_BodyGlow")
M_GLASS  = pbr("GD_Glass", (1, 1, 1), rough=0.14, transmission=1.0, ior=1.33, coat=0.3,
               emission=(1, 1, 1), em_strength=0.55, texture=BODY_TEX)  # bright rim, dark core
M_EDGE   = pbr("GD_Edge", (1, 1, 1), emission=(1, 1, 1), em_strength=3.5, texture=GRAD)
M_ORBIT  = pbr("GD_Orbit", (1, 1, 1), emission=(1, 1, 1), em_strength=4.0, texture=GRAD)
M_FIBER  = pbr("GD_Fiber", (1, 1, 1), emission=(1, 1, 1), em_strength=1.8, texture=GRAD_LIGHT)
M_EYE    = pbr("GD_Eye", (0.55, 0.86, 1.0), rough=0.1, emission=(0.55, 0.86, 1.0), em_strength=0.9)
M_EYERIM = pbr("GD_EyeRim", (0.25, 0.80, 1.0), emission=(0.25, 0.80, 1.0), em_strength=3)
M_GD     = pbr("GD_Letters", (0.70, 0.92, 1.0), rough=0.15, emission=(0.60, 0.88, 1.0), em_strength=1.5)
M_NODE_C = pbr("GD_NodeCyan", (0.35, 0.68, 1.0), emission=(0.35, 0.68, 1.0), em_strength=1.5)
M_NODE_O = pbr("GD_NodeOrange", (1.0, 0.52, 0.12), emission=(1.0, 0.52, 0.12), em_strength=1.7)
M_NODE_V = pbr("GD_NodeViolet", (0.72, 0.40, 1.0), emission=(0.72, 0.40, 1.0), em_strength=1.5)
M_COMET  = pbr("GD_Comet", (1.0, 0.62, 0.22), emission=(1.0, 0.62, 0.22), em_strength=14)

# ---------- 3. BODY (outline inflated into a rounded glass volume) ----------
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
    for i, j in cells.tolist():             # marching squares, front + back share the rim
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

def surface_y(xz, side=-1.0, lift=0.0):
    """y of the glass surface above (x, z): side -1 = front, +1 = back."""
    return side * (float(height(sdf(xz))[0]) + lift)

# ---------- 4. NEON EDGE (glowing outline around the silhouette) ----------
cu = bpy.data.curves.new("GD_Edge", 'CURVE'); cu.dimensions = '3D'
cu.bevel_depth = 0.008; cu.bevel_resolution = 2
sp = cu.splines.new('POLY'); sp.points.add(len(POLY) - 1); sp.use_cyclic_u = True
for k, (x, z) in enumerate(POLY):
    sp.points[k].co = (x, 0.0, z, 1.0)
o = bpy.data.objects.new("GD_Edge", cu); coll.objects.link(o)
edge = to_mesh_object(o, "GD_Edge"); smooth(edge); planar_uv(edge)
edge.data.materials.append(M_EDGE)

# ---------- 5. EYE (front + back) ----------
ex, ez = W(*EYE["px"]); er = EYE["r"] * PX
for side, tag in ((-1.0, "F"), (1.0, "B")):
    ey = surface_y((ex, ez), side, er * 0.12)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=er,
                                         location=(ex, ey, ez), enter_editmode=False)
    eye = active(); eye.name = f"GD_Eye_{tag}"; eye.scale = (1.0, 0.45, 1.0)
    smooth(eye); eye.data.materials.append(M_EYE)
    bpy.ops.mesh.primitive_torus_add(major_radius=er * 1.12, minor_radius=0.006,
                                     major_segments=96, minor_segments=12,
                                     location=(ex, surface_y((ex, ez), side, 0.003), ez),
                                     rotation=(math.radians(90), 0, 0))
    rim = active(); rim.name = f"GD_EyeRim_{tag}"; smooth(rim); rim.data.materials.append(M_EYERIM)

# ---------- 6. GD LETTERS (front + back, fitted to the artwork's letter box) ----------
def load_font():
    for f in ("bahnschrift.ttf", "segoeuib.ttf", "arialbd.ttf"):
        p = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", f)
        if os.path.isfile(p):
            try:
                return bpy.data.fonts.load(p, check_existing=True)
            except Exception:
                pass
    return None

font = load_font()
x0p, y0p, x1p, y1p = EMBLEM["box"]
gx0, gz1 = W(x0p, y0p); gx1, gz0 = W(x1p, y1p)
gw, gh = gx1 - gx0, gz1 - gz0
gcx, gcz = (gx0 + gx1) / 2, (gz0 + gz1) / 2
samples = [(gx0 + gw * a, gz0 + gh * b) for a in (0, 0.25, 0.5, 0.75, 1) for b in (0, 0.5, 1)]
h_gd = float(height(sdf(samples)).max())
EXTRUDE = 0.010
for side, tag, rot_z in ((-1.0, "F", 0.0), (1.0, "B", math.pi)):
    tc = bpy.data.curves.new(f"GDText_{tag}", type='FONT')
    tc.body = EMBLEM["text"]; tc.size = 1.0; tc.extrude = EXTRUDE; tc.bevel_depth = 0.002
    tc.offset = 0.02   # slightly bolder strokes, like the artwork's logotype
    tc.align_x = 'CENTER'; tc.align_y = 'CENTER'
    if font:
        tc.font = font
    t = bpy.data.objects.new(f"GD_Letters_{tag}", tc); coll.objects.link(t)
    t = to_mesh_object(t, f"GD_Letters_{tag}")
    vs = np.empty(len(t.data.vertices) * 3); t.data.vertices.foreach_get("co", vs); vs = vs.reshape(-1, 3)
    lo, hi = vs.min(0), vs.max(0)
    t.data.transform(Matrix.Translation(Vector((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, 0))))
    t.scale = (gw / (hi[0] - lo[0]), gh / (hi[1] - lo[1]), 1.0)
    t.rotation_euler = (math.radians(90), 0, rot_z)
    t.location = (gcx, side * (h_gd - 0.003 + EXTRUDE), gcz)
    smooth(t); t.data.materials.append(M_GD)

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
cx_, cz_ = W(*RING["comet"])
best = min((mw @ Vector((ra * math.cos(a), ra * math.sin(a), 0)) for a in np.linspace(0, 2 * math.pi, 720)),
           key=lambda p: (p.x - cx_) ** 2 + (p.z - cz_) ** 2)
bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=0.028, location=best,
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
                y = side * (height(sdf(pts)) + NET["lift"])
                paths.append(np.stack([pts[:, 0], y, pts[:, 1]], 1))
    return paths

fiber_paths = []
for side, seed in ((-1.0, 21), (1.0, 42)):
    fiber_paths += make_fibers(side, random.Random(seed))
cu = bpy.data.curves.new("GD_Fibers", 'CURVE'); cu.dimensions = '3D'
cu.bevel_depth = NET["radius"]; cu.bevel_resolution = 1; cu.use_fill_caps = True
for pts in fiber_paths:
    sp = cu.splines.new('POLY'); sp.points.add(len(pts) - 1)
    for k, p in enumerate(pts):
        sp.points[k].co = (*p, 1.0)
o = bpy.data.objects.new("GD_Fibers", cu); coll.objects.link(o)
fibers = to_mesh_object(o, "GD_Fibers"); smooth(fibers); planar_uv(fibers)
fibers.data.materials.append(M_FIBER)

bm = bmesh.new()
rng = random.Random(7)
spots = [p for pts in fiber_paths for p in pts[8:-4:9]]
rng.shuffle(spots)
spots = spots[:NET["nodes"] // 2]                     # half of the nodes sit on fibers ...
lo, hi = POLY.min(0), POLY.max(0)
while len(spots) < NET["nodes"]:                      # ... the rest anywhere inside the glass
    q = np.array([rng.uniform(lo[0], hi[0]), rng.uniform(lo[1], hi[1])])
    d = sdf(q)[0]
    if d > 0.025:
        s = rng.choice((-1.0, 1.0))
        spots.append(np.array([q[0], s * (float(height(d)) + NET["lift"]), q[1]]))
spots += [np.array([h[0], s * (float(height(sdf(h))[0]) + NET["lift"]), h[1]])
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

# ---------- 9. LIGHTS, WORLD, CAMERA, GLOW ----------
world = bpy.data.worlds.new("GD_World"); C.scene.world = world
if hasattr(world, "use_nodes"):
    world.use_nodes = True
node_of_type(world.node_tree, 'BACKGROUND').inputs[0].default_value = (0.003, 0.004, 0.012, 1)

for nm, loc, col, e in [("L_Cyan", (-4.5, 1.5, 2.0), (0.2, 0.7, 1.0), 400),     # rim lights from
                        ("L_Violet", (4.5, 1.5, 1.0), (0.6, 0.3, 1.0), 350),    # behind / the sides:
                        ("L_Gold", (2.0, 3.0, 4.0), (1.0, 0.55, 0.2), 400)]:    # the face stays dark
    ld = bpy.data.lights.new(nm, 'AREA'); ld.energy = e; ld.color = col; ld.size = 4
    lo_ = bpy.data.objects.new(nm, ld); coll.objects.link(lo_); lo_.location = loc
    lo_.rotation_euler = (Vector((0, 0, 1.1)) - lo_.location).to_track_quat('-Z', 'Y').to_euler()

cam = bpy.data.objects.new("GD_Camera", bpy.data.cameras.new("GD_Camera")); coll.objects.link(cam)
cam.data.lens = 105                                   # ~ the artwork's framing from 9 m
cam.location = (0.0, -9.0, W(512, 512)[1]); cam.rotation_euler = (math.radians(90), 0, 0)
C.scene.camera = cam
C.scene.render.resolution_x = C.scene.render.resolution_y = 1024
try:  # 'Standard' keeps the neon colours saturated (AgX/Filmic wash them out to white)
    C.scene.view_settings.view_transform = 'Standard'
    C.scene.view_settings.look = 'None'
except TypeError:
    pass
try:  # bloom for F12 renders (compositor API differs between versions, so it is optional)
    C.scene.use_nodes = True
    tree = C.scene.node_tree
    for n in list(tree.nodes):
        tree.nodes.remove(n)
    rl = tree.nodes.new('CompositorNodeRLayers'); glare = tree.nodes.new('CompositorNodeGlare')
    comp = tree.nodes.new('CompositorNodeComposite')
    glare.glare_type = 'FOG_GLOW'
    if hasattr(glare, "quality"):
        glare.quality = 'HIGH'
    for k, v in (("threshold", 0.9), ("size", 6), ("mix", -0.35), ("strength", 0.65)):
        if hasattr(glare, k):
            setattr(glare, k, v)
        elif k.capitalize() in glare.inputs:
            glare.inputs[k.capitalize()].default_value = v
    tree.links.new(rl.outputs['Image'], glare.inputs['Image'])
    tree.links.new(glare.outputs['Image'], comp.inputs['Image'])
except Exception as exc:
    print("[GD] bloom skipped:", exc)

# ---------- 10. CHECKS + EXPORT ----------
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
