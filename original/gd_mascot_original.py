"""
GD mascot -> real 3D mesh (Blender 4.x)
Scripting workspace > paste > Run. Exports //gd_mascot.glb
Geometry is parametric: tune the numbers in section 1 only.
"""
import bpy, bmesh, math, random
from mathutils import Vector

random.seed(7)
bpy.ops.wm.read_factory_settings(use_empty=True)
C, coll = bpy.context, bpy.context.collection

# ---------- 1. PROPORTIONS (the only section you need to tune) ----------
BODY = [  # ((x, y, z), radius) -> fused 5-point star silhouette
    ((0.00,  0.00, 1.05), 0.56), ((0.00,  0.00, 1.78), 0.50),
    ((0.00, -0.05, 1.10), 0.34),
    ((-0.48, 0.00, 1.32), 0.28), ((-0.80, 0.02, 1.58), 0.22), ((-1.06, 0.05, 1.80), 0.16),  # left arm up
    (( 0.48, 0.00, 0.90), 0.26), (( 0.82, 0.02, 0.68), 0.20), (( 1.06, 0.04, 0.52), 0.15),  # right arm down
    ((-0.30, 0.00, 0.62), 0.28), ((-0.52, 0.00, 0.28), 0.22), ((-0.66, 0.00, 0.02), 0.16),  # left leg
    (( 0.32, 0.00, 0.62), 0.28), (( 0.60, 0.00, 0.30), 0.22), (( 0.84, 0.00, 0.04), 0.16),  # right leg
]
CAP   = dict(pos=(0.0, -0.02, 1.98), r=0.53)
EYES  = dict(pos=[(-0.17, -0.46, 1.66), (0.17, -0.46, 1.66)], r=0.095)
RING  = dict(z=0.92, major=1.22, minor=0.038, tilt=18.0, yaw=-14.0)
BASE  = dict(r=0.78, h=0.09, z=-0.10)
NET   = dict(lines=30, nodes=60)

# ---------- 2. MATERIALS ----------
def pbr(name, base, metallic=0.0, rough=0.4, transmission=0.0, ior=1.45,
        emission=None, em_strength=0.0, alpha=1.0, coat=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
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
    if alpha < 1.0: m.blend_method = 'BLEND'
    return m

M_GLASS = pbr("GD_Glass", (0.40, 0.82, 1.00), rough=0.06, transmission=1.0,
              ior=1.45, coat=1.0, emission=(0.05, 0.35, 0.55), em_strength=0.6)
M_EYE   = pbr("GD_Eye", (1, 1, 1), rough=0.1, emission=(0.65, 0.95, 1.0), em_strength=14)
M_GD    = pbr("GD_Emblem", (1.0, 0.72, 0.30), metallic=0.4, rough=0.15,
              emission=(0.95, 0.78, 0.35), em_strength=7)
M_RING  = pbr("GD_Orbit", (0.55, 0.35, 1.0), metallic=0.3, rough=0.2,
              emission=(0.45, 0.25, 0.95), em_strength=8)
M_BASE  = pbr("GD_Base", (0.03, 0.03, 0.04), metallic=0.5, rough=0.22)
M_LINE  = pbr("GD_NetLine", (1, 1, 1), emission=(0.55, 0.25, 1.0), em_strength=11)
M_NODE  = pbr("GD_NetNode", (1, 1, 1), emission=(1.0, 0.55, 0.15), em_strength=13)

# ---------- 3. BODY (metaballs -> fused, watertight remesh) ----------
mb_data = bpy.data.metaballs.new("BodyMB")
mb_data.resolution = mb_data.render_resolution = 0.02
mb_obj = bpy.data.objects.new("BodyMB", mb_data); coll.objects.link(mb_obj)
for (x, y, z), r in BODY:
    e = mb_data.elements.new(); e.co = (x, y, z); e.radius = r; e.stiffness = 2.0
C.view_layer.objects.active = mb_obj; mb_obj.select_set(True)
bpy.ops.object.convert(target='MESH')
body = C.view_layer.objects.active; body.name = "GD_Body"
rm = body.modifiers.new("Remesh", 'REMESH'); rm.mode = 'VOXEL'
rm.voxel_size = 0.015; rm.use_smooth_shade = True
bpy.ops.object.modifier_apply(modifier=rm.name)
bpy.ops.object.shade_smooth()
body.data.materials.append(M_GLASS)

# ---------- 4. CAP + VISOR (real 3D depth) ----------
bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=CAP["r"], location=CAP["pos"])
crown = C.active_object; crown.name = "GD_Cap"; crown.scale = (1.0, 1.02, 0.82)
bpy.ops.mesh.primitive_cube_add(size=2, location=(CAP["pos"][0], CAP["pos"][1], CAP["pos"][2] - 1.0))
cut = C.active_object
bo = crown.modifiers.new("cut", 'BOOLEAN'); bo.object = cut; bo.operation = 'DIFFERENCE'
C.view_layer.objects.active = crown; bpy.ops.object.modifier_apply(modifier=bo.name)
bpy.data.objects.remove(cut, do_unlink=True)
crown.data.materials.append(M_GLASS)

bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=CAP["r"] * 0.95, depth=0.035,
                                    location=(0, -CAP["r"] * 0.75, CAP["pos"][2] - 0.12))
visor = C.active_object; visor.name = "GD_Visor"
visor.scale = (1.0, 1.25, 1.0); visor.rotation_euler = (math.radians(6), 0, 0)
visor.data.materials.append(M_GLASS)

# ---------- 5. EYES (aligned, emissive) ----------
for i, p in enumerate(EYES["pos"]):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=EYES["r"], location=p)
    eye = C.active_object; eye.name = f"GD_Eye_{i}"; eye.data.materials.append(M_EYE)
    bpy.ops.object.shade_smooth()

# ---------- 6. GD EMBLEM (plate + extruded letters) ----------
bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.30, depth=0.05,
                                    location=(0, -0.50, 0.95), rotation=(math.radians(90), 0, 0))
plate = C.active_object; plate.name = "GD_EmblemPlate"; plate.data.materials.append(M_GD)
tc = bpy.data.curves.new("GDText", type='FONT')
tc.body = "GD"; tc.size = 0.30; tc.extrude = 0.02
tc.align_x = 'CENTER'; tc.align_y = 'CENTER'
txt = bpy.data.objects.new("GD_EmblemText", tc); coll.objects.link(txt)
txt.location = (0, -0.545, 0.95); txt.rotation_euler = (math.radians(90), 0, 0)
C.view_layer.objects.active = txt; txt.select_set(True)
bpy.ops.object.convert(target='MESH'); txt.data.materials.append(M_GD)

# ---------- 7. ORBITAL RING (tilted, emissive) ----------
bpy.ops.mesh.primitive_torus_add(major_radius=RING["major"], minor_radius=RING["minor"],
                                 major_segments=128, minor_segments=16, location=(0, 0, RING["z"]))
ring = C.active_object; ring.name = "GD_Orbit"
ring.rotation_euler = (math.radians(RING["tilt"]), 0, math.radians(RING["yaw"]))
ring.scale = (1.0, 0.92, 1.0); ring.data.materials.append(M_RING)
bpy.ops.object.shade_smooth()

# ---------- 8. BASE ----------
bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=BASE["r"], depth=BASE["h"], location=(0, 0, BASE["z"]))
base = C.active_object; base.name = "GD_Base"
bv = base.modifiers.new("bevel", 'BEVEL'); bv.width = 0.012; bv.segments = 3
bpy.ops.object.modifier_apply(modifier=bv.name)
base.data.materials.append(M_BASE); bpy.ops.object.shade_smooth()

# ---------- 9. INTERNAL GLOW NETWORK (lines + nodes on the surface) ----------
def snap(v):
    ok, loc, nor, idx = body.closest_point_on_mesh(v)
    return loc, nor

for i in range(NET["lines"]):
    cu = bpy.data.curves.new(f"net{i}", 'CURVE'); cu.dimensions = '3D'
    sp = cu.splines.new('POLY'); sp.points.add(5)
    p = Vector((random.uniform(-0.9, 0.9), random.uniform(-0.5, 0.5), random.uniform(0.1, 2.1)))
    for j in range(6):
        sp.points[j].co = (*p, 1.0)
        p += Vector((random.uniform(-0.18, 0.18), random.uniform(-0.18, 0.18), random.uniform(-0.18, 0.18)))
    cu.bevel_depth = 0.008; cu.bevel_resolution = 1
    o = bpy.data.objects.new(f"net{i}", cu); coll.objects.link(o)
    sw = o.modifiers.new("sw", 'SHRINKWRAP'); sw.target = body; sw.offset = 0.012
    sw.wrap_method = 'NEAREST_SURFACEPOINT'
    C.view_layer.objects.active = o; bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True); bpy.ops.object.convert(target='MESH')
    C.view_layer.objects.active.data.materials.append(M_LINE)

for i in range(NET["nodes"]):
    loc, nor = snap(Vector((random.uniform(-1.1, 1.1), random.uniform(-0.7, 0.7),
                            random.uniform(0.0, 2.2))))
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=random.uniform(0.018, 0.035),
                                          location=loc + nor * 0.012)
    C.active_object.data.materials.append(M_NODE)

# ---------- 10. LIGHTS (cyan / violet / warm-gold rim) + world ----------
world = bpy.data.worlds.new("W"); C.scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.005, 0.005, 0.01, 1)

for nm, loc, col, e in [("L_Cyan", (-3, -3, 3), (0.2, 0.8, 1.0), 900),
                        ("L_Violet", (3, -2, 2), (0.6, 0.3, 1.0), 700),
                        ("L_Gold", (0, 3, 4), (1.0, 0.65, 0.3), 500)]:
    ld = bpy.data.lights.new(nm, 'AREA'); ld.energy = e; ld.color = col; ld.size = 4
    lo = bpy.data.objects.new(nm, ld); coll.objects.link(lo)
    lo.location = loc
    lo.rotation_euler = (Vector((0, 0, 1.2)) - lo.location).to_track_quat('-Z', 'Y').to_euler()

# ---------- 11. WATERTIGHT CHECK + EXPORT ----------
bm = bmesh.new(); bm.from_mesh(body.data)
non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
print(f"[GD] body: {len(bm.verts)} verts | non-manifold edges: {non_manifold}")
bm.free()

out = bpy.path.abspath("//gd_mascot.glb")
try:
    bpy.ops.export_scene.gltf(filepath=out, export_format='GLB', export_apply=True,
                              export_lights=True)
except TypeError:
    bpy.ops.export_scene.gltf(filepath=out, export_format='GLB', export_apply=True)
print("[GD] exported:", out)
