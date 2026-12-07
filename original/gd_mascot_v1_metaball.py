"""
GD mascot -> real 3D mesh (Blender 4.x)
Scripting workspace > Text > New > paste > Run Script.
Exports gd_mascot.glb next to the saved .blend (or to your Desktop if the file was never saved);
a popup shows the exact path when it finishes.
Headless:  blender -b --python gd_mascot.py -- C:/path/gd_mascot.glb
Geometry is parametric: tune the numbers in section 1 only.

Fixes vs. the previous version
  * no read_factory_settings(): it reset the file in the middle of the run, so in the UI the
    metaball never converted and the script died with
    "AttributeError: 'NoneType' object has no attribute 'mode'"
  * metaball radii are compensated: Blender draws a metaball at ~57% of its radius, so the body
    came out as 10 loose spheres; the radii below are now the radii you actually see
  * eyes and GD emblem are snapped onto the real body surface (they floated 12-18 cm in front)
  * glow lines follow the surface as real tubes (shrinkwrap was flattening them into ribbons)
  * the visor is attached to the bottom of the cap dome
  * node lookup by type, so it also works with Blender's interface in Portuguese
"""
import bpy, bmesh, math, os, random, sys
from mathutils import Matrix, Vector

random.seed(7)
C = bpy.context

# ---------- 1. PROPORTIONS (the only section you need to tune) ----------
BODY = [  # ((x, y, z), visible radius) -> fused 5-point star silhouette
    ((0.00,  0.00, 1.05), 0.56), ((0.00,  0.00, 1.78), 0.50),
    ((0.00, -0.05, 1.10), 0.34),
    ((-0.48, 0.00, 1.32), 0.28), ((-0.80, 0.02, 1.58), 0.22), ((-1.06, 0.05, 1.80), 0.16),  # left arm up
    (( 0.48, 0.00, 0.90), 0.26), (( 0.82, 0.02, 0.68), 0.20), (( 1.06, 0.04, 0.52), 0.15),  # right arm down
    ((-0.30, 0.00, 0.62), 0.28), ((-0.52, 0.00, 0.28), 0.22), ((-0.66, 0.00, 0.02), 0.16),  # left leg
    (( 0.32, 0.00, 0.62), 0.28), (( 0.60, 0.00, 0.30), 0.22), (( 0.84, 0.00, 0.04), 0.16),  # right leg
]
BLEND = 2.0   # metaball stiffness: 2 = soft fused blobs, 10 = almost separate spheres
CAP   = dict(pos=(0.0, -0.02, 1.98), r=0.53)
EYES  = dict(pos=[(-0.17, -0.46, 1.66), (0.17, -0.46, 1.66)], r=0.095, pop=0.35)  # y is snapped to the face
EMBLEM = dict(z=0.95, r=0.30, proud=0.038)  # snapped to the chest; proud = how far it sticks out
RING  = dict(z=0.92, major=1.22, minor=0.038, tilt=18.0, yaw=-14.0)
BASE  = dict(r=0.78, h=0.09, z=-0.10)
NET   = dict(lines=30, nodes=60, steps=12, step_len=0.075, offset=0.012)
OUT_PATH = None  # e.g. r"C:\Users\me\Desktop\gd_mascot.glb"; None = automatic

# ---------- 0. SETUP (safe inside the UI, unlike read_factory_settings) ----------
if C.object and C.object.mode != 'OBJECT':
    bpy.ops.object.mode_set(mode='OBJECT')
for ob in list(C.scene.objects):
    bpy.data.objects.remove(ob, do_unlink=True)
for datablocks in (bpy.data.meshes, bpy.data.curves, bpy.data.metaballs, bpy.data.materials,
                   bpy.data.lights, bpy.data.cameras, bpy.data.worlds):
    for block in list(datablocks):
        if block.users == 0:
            datablocks.remove(block)
coll = C.scene.collection
C.view_layer.active_layer_collection = C.view_layer.layer_collection  # new primitives land here

def active():
    return C.view_layer.objects.active

def evaluated_mesh(ob):
    dg = C.evaluated_depsgraph_get()
    return bpy.data.meshes.new_from_object(ob.evaluated_get(dg), preserve_all_data_layers=True,
                                           depsgraph=dg)

def apply_modifiers(ob):
    """Bake the modifier stack into the mesh (no bpy.ops -> independent of the editor context)."""
    me, old = evaluated_mesh(ob), ob.data
    for m in list(ob.modifiers):
        ob.modifiers.remove(m)
    ob.data = me; me.name = ob.name
    if old.users == 0:
        bpy.data.meshes.remove(old)

def to_mesh_object(ob, name):
    """Metaball / text / curve object -> mesh object with the same transform."""
    me = evaluated_mesh(ob); ob.name = name + "_src"; me.name = name
    new = bpy.data.objects.new(name, me); coll.objects.link(new)
    new.location, new.rotation_euler, new.scale = ob.location, ob.rotation_euler, ob.scale
    bpy.data.objects.remove(ob, do_unlink=True)
    return new

def smooth(ob, sharp_deg=None):
    me = ob.data
    if hasattr(me, "shade_smooth"):  # Blender 4.1+
        me.shade_smooth()
        if sharp_deg and hasattr(me, "set_sharp_from_angle"):
            me.set_sharp_from_angle(angle=math.radians(sharp_deg))
    else:
        for p in me.polygons:
            p.use_smooth = True

def node_of_type(tree, kind):
    # by type, not by name: with a translated UI the default node is not called "Principled BSDF"
    return next(n for n in tree.nodes if n.type == kind)

# ---------- 2. MATERIALS ----------
def pbr(name, base, metallic=0.0, rough=0.4, transmission=0.0, ior=1.45,
        emission=None, em_strength=0.0, alpha=1.0, coat=0.0):
    m = bpy.data.materials.new(name)
    if hasattr(m, "use_nodes"):
        m.use_nodes = True
    b = node_of_type(m.node_tree, 'BSDF_PRINCIPLED')
    def s(k, v):
        for key in (k, k.replace(" Weight", "")):
            if key in b.inputs:
                b.inputs[key].default_value = v; return
    s("Base Color", (*base, 1.0)); s("Metallic", metallic); s("Roughness", rough)
    s("IOR", ior); s("Transmission Weight", transmission); s("Coat Weight", coat)
    s("Alpha", alpha)
    if emission:
        s("Emission Color", (*emission, 1.0)); s("Emission", (*emission, 1.0))
        s("Emission Strength", em_strength)
    if alpha < 1.0:
        if hasattr(m, "surface_render_method"):
            m.surface_render_method = 'BLENDED'
        elif hasattr(m, "blend_method"):
            m.blend_method = 'BLEND'
    return m

M_GLASS = pbr("GD_Glass", (0.40, 0.82, 1.00), rough=0.06, transmission=1.0,
              ior=1.45, coat=1.0, emission=(0.05, 0.35, 0.55), em_strength=0.6)
M_EYE   = pbr("GD_Eye", (1, 1, 1), rough=0.1, emission=(0.65, 0.95, 1.0), em_strength=14)
M_GD    = pbr("GD_Emblem", (1.0, 0.72, 0.30), metallic=0.4, rough=0.15,
              emission=(0.95, 0.78, 0.35), em_strength=7)
M_PLATE = pbr("GD_EmblemPlate", (0.55, 0.36, 0.12), metallic=0.8, rough=0.25,  # dimmer than the
              emission=(0.95, 0.70, 0.30), em_strength=0.8)                     # letters -> GD reads
M_RING  = pbr("GD_Orbit", (0.55, 0.35, 1.0), metallic=0.3, rough=0.2,
              emission=(0.45, 0.25, 0.95), em_strength=8)
M_BASE  = pbr("GD_Base", (0.03, 0.03, 0.04), metallic=0.5, rough=0.22)
M_LINE  = pbr("GD_NetLine", (1, 1, 1), emission=(0.55, 0.25, 1.0), em_strength=11)
M_NODE  = pbr("GD_NetNode", (1, 1, 1), emission=(1.0, 0.55, 0.15), em_strength=13)

# ---------- 3. BODY (metaballs -> fused, watertight remesh) ----------
mb_data = bpy.data.metaballs.new("GD_BodyMB")
mb_data.resolution = mb_data.render_resolution = 0.02
# A metaball surface sits where stiffness*(1-d^2/R^2)^3 == threshold, i.e. at d = K*R.
# Dividing by K makes the radii in BODY the radii you actually see, so the balls fuse.
K = math.sqrt(1.0 - (mb_data.threshold / BLEND) ** (1.0 / 3.0))
for (x, y, z), r in BODY:
    e = mb_data.elements.new(); e.co = (x, y, z); e.stiffness = BLEND; e.radius = r / K
mb_obj = bpy.data.objects.new("GD_BodyMB", mb_data); coll.objects.link(mb_obj)
body = to_mesh_object(mb_obj, "GD_Body")
rm = body.modifiers.new("Remesh", 'REMESH'); rm.mode = 'VOXEL'
rm.voxel_size = 0.015; rm.use_smooth_shade = True
apply_modifiers(body)
smooth(body)
body.data.materials.append(M_GLASS)

def snap(v):
    """Closest point on the body surface + its outward normal."""
    ok, loc, nor, idx = body.closest_point_on_mesh(v)
    return loc, nor.normalized()

def hit_front(x, z):
    """Where a ray shot from the front (-Y) at (x, z) first touches the body."""
    ok, loc, nor, idx = body.ray_cast(Vector((x, -10.0, z)), Vector((0.0, 1.0, 0.0)))
    return (loc, nor.normalized()) if ok else (None, None)

# ---------- 4. CAP + VISOR (real 3D depth) ----------
cx, cy, cz = CAP["pos"]
bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=CAP["r"],
                                     location=CAP["pos"], enter_editmode=False)
crown = active(); crown.name = "GD_Cap"; crown.scale = (1.0, 1.02, 0.82)
bpy.ops.mesh.primitive_cube_add(size=2, location=(cx, cy, cz - 1.0), enter_editmode=False)
cut = active()
bo = crown.modifiers.new("cut", 'BOOLEAN'); bo.object = cut; bo.operation = 'DIFFERENCE'
apply_modifiers(crown)
bpy.data.objects.remove(cut, do_unlink=True)
smooth(crown, sharp_deg=40)
crown.data.materials.append(M_GLASS)

visor_d = 0.035
bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=CAP["r"] * 0.95, depth=visor_d,
                                    location=(cx, cy - CAP["r"] * 0.75, cz - visor_d * 0.5),
                                    enter_editmode=False)
visor = active(); visor.name = "GD_Visor"
visor.scale = (1.0, 1.25, 1.0); visor.rotation_euler = (math.radians(6), 0, 0)
smooth(visor, sharp_deg=40)
visor.data.materials.append(M_GLASS)

# ---------- 5. EYES (snapped onto the face, emissive) ----------
for i, (ex, ey, ez) in enumerate(EYES["pos"]):
    loc, nor = hit_front(ex, ez)
    center = loc + nor * (EYES["r"] * EYES["pop"]) if loc else Vector((ex, ey, ez))
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=EYES["r"],
                                         location=center, enter_editmode=False)
    eye = active(); eye.name = f"GD_Eye_{i}"; eye.data.materials.append(M_EYE)
    smooth(eye)

# ---------- 6. GD EMBLEM (plate + extruded letters, pressed into the chest) ----------
loc, nor = hit_front(0.0, EMBLEM["z"])
if loc is None:
    loc, nor = Vector((0.0, -0.475, EMBLEM["z"])), Vector((0.0, -1.0, 0.0))
q = nor.to_track_quat('Z', 'Y'); facing = q.to_euler()  # local +Z = outward, text stays upright
# The chest is curved, so a flat disc touching it at the centre floats off it at the rim.
# Measure how far the surface falls away under the rim and bury the back of the plate that deep.
u, v, sag = q @ Vector((1, 0, 0)), q @ Vector((0, 1, 0)), 0.0
for k in range(16):
    a = 2 * math.pi * k / 16
    rim = loc + (u * math.cos(a) + v * math.sin(a)) * EMBLEM["r"]
    ok, hit, _, _ = body.ray_cast(rim + nor * 0.5, -nor)
    if ok:
        sag = max(sag, min((rim - hit).dot(nor), 0.25))
front = loc + nor * EMBLEM["proud"]
back = loc - nor * (sag + 0.01)
plate_d = (front - back).dot(nor)
bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=EMBLEM["r"], depth=plate_d,
                                    location=(front + back) * 0.5, rotation=facing,
                                    enter_editmode=False)
plate = active(); plate.name = "GD_EmblemPlate"; plate.data.materials.append(M_PLATE)
smooth(plate, sharp_deg=40)
tc = bpy.data.curves.new("GDText", type='FONT')
tc.body = "GD"; tc.size = EMBLEM["r"]; tc.extrude = 0.02
tc.align_x = 'CENTER'; tc.align_y = 'CENTER'
txt = bpy.data.objects.new("GD_EmblemText", tc); coll.objects.link(txt)
txt.location = front + nor * (tc.extrude - 0.002); txt.rotation_euler = facing
txt = to_mesh_object(txt, "GD_EmblemText")
txt.data.materials.append(M_GD)

# ---------- 7. ORBITAL RING (tilted, emissive) ----------
bpy.ops.mesh.primitive_torus_add(major_radius=RING["major"], minor_radius=RING["minor"],
                                 major_segments=128, minor_segments=16,
                                 location=(0, 0, RING["z"]))
ring = active(); ring.name = "GD_Orbit"
ring.rotation_euler = (math.radians(RING["tilt"]), 0, math.radians(RING["yaw"]))
ring.scale = (1.0, 0.92, 1.0); ring.data.materials.append(M_RING)
smooth(ring)

# ---------- 8. BASE ----------
bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=BASE["r"], depth=BASE["h"],
                                    location=(0, 0, BASE["z"]), enter_editmode=False)
base = active(); base.name = "GD_Base"
bv = base.modifiers.new("bevel", 'BEVEL'); bv.width = 0.012; bv.segments = 3
apply_modifiers(base)
smooth(base, sharp_deg=60)
base.data.materials.append(M_BASE)

# ---------- 9. GLOW NETWORK (tubes + nodes that follow the glass surface) ----------
def rand_in_box():
    return Vector((random.uniform(-1.1, 1.1), random.uniform(-0.7, 0.7), random.uniform(0.0, 2.3)))

cu = bpy.data.curves.new("GD_NetLines", 'CURVE'); cu.dimensions = '3D'
cu.bevel_depth = 0.008; cu.bevel_resolution = 1; cu.use_fill_caps = True
for i in range(NET["lines"]):
    loc, nor = snap(rand_in_box())
    heading = Vector((random.uniform(-1, 1), random.uniform(-1, 1), random.uniform(-1, 1)))
    pts = []
    for j in range(NET["steps"]):        # random walk ON the surface, one snap per step
        pts.append(loc + nor * NET["offset"])
        heading += Vector((random.uniform(-0.8, 0.8), random.uniform(-0.8, 0.8),
                           random.uniform(-0.8, 0.8)))
        heading -= nor * heading.dot(nor)  # keep it tangent to the surface
        if heading.length < 1e-6:
            heading = nor.orthogonal()
        heading.normalize()
        loc, nor = snap(loc + heading * NET["step_len"])
    sp = cu.splines.new('POLY'); sp.points.add(len(pts) - 1)
    for j, p in enumerate(pts):
        sp.points[j].co = (*p, 1.0)
net_obj = bpy.data.objects.new("GD_NetLines", cu); coll.objects.link(net_obj)
net_lines = to_mesh_object(net_obj, "GD_NetLines")
smooth(net_lines)
net_lines.data.materials.append(M_LINE)

bm = bmesh.new()
for i in range(NET["nodes"]):
    loc, nor = snap(rand_in_box())
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=random.uniform(0.018, 0.035),
                               matrix=Matrix.Translation(loc + nor * NET["offset"]))
me = bpy.data.meshes.new("GD_NetNodes"); bm.to_mesh(me); bm.free()
net_nodes = bpy.data.objects.new("GD_NetNodes", me); coll.objects.link(net_nodes)
smooth(net_nodes)
net_nodes.data.materials.append(M_NODE)

# ---------- 10. LIGHTS (cyan / violet / warm-gold rim) + world ----------
world = bpy.data.worlds.new("W"); C.scene.world = world
if hasattr(world, "use_nodes"):
    world.use_nodes = True
node_of_type(world.node_tree, 'BACKGROUND').inputs[0].default_value = (0.005, 0.005, 0.01, 1)

for nm, loc, col, e in [("L_Cyan", (-3, -3, 3), (0.2, 0.8, 1.0), 900),
                        ("L_Violet", (3, -2, 2), (0.6, 0.3, 1.0), 700),
                        ("L_Gold", (0, 3, 4), (1.0, 0.65, 0.3), 500)]:
    ld = bpy.data.lights.new(nm, 'AREA'); ld.energy = e; ld.color = col; ld.size = 4
    lo = bpy.data.objects.new(nm, ld); coll.objects.link(lo)
    lo.location = loc
    lo.rotation_euler = (Vector((0, 0, 1.2)) - lo.location).to_track_quat('-Z', 'Y').to_euler()

# ---------- 11. CHECKS + EXPORT ----------
bm = bmesh.new(); bm.from_mesh(body.data)
non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
bm.verts.ensure_lookup_table()
seen, islands = set(), 0
for v in bm.verts:                       # 1 island = one fused body, >1 = loose pieces
    if v.index in seen:
        continue
    islands += 1; stack = [v]; seen.add(v.index)
    while stack:
        for ed in stack.pop().link_edges:
            for w in ed.verts:
                if w.index not in seen:
                    seen.add(w.index); stack.append(w)
n_verts = len(bm.verts); bm.free()
stats = f"body: {n_verts} verts | islands: {islands} | non-manifold edges: {non_manifold}"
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

if not bpy.app.background:  # print() goes to the system console, so also show it in the UI
    def _draw(self, context):
        self.layout.label(text=stats)
        self.layout.label(text="Exported: " + out)
    C.window_manager.popup_menu(_draw, title="GD mascot", icon='INFO')
