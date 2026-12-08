"""Run by Blender (not by the server):  blender -b --factory-startup [Character.blend] --python blender_export.py -- <data.npz> <out.blend>

With a base file (somax-char's jobs/<id>/export/Character.blend, opened first) its textured LOD0, eyes, hair, skeleton and
clip actions are kept (LOD1/2 dropped unless asked), the garments are skinned to its skeleton and the textures packed.
Without one, the body and rig are rebuilt from the package as below.

Builds the dressed character from the arrays gathered by `toile.export.gather` and saves it:
- one mesh object per garment (quads or triangles), seams welded (one vertex per seam pair, UVs split along the
  seams), pattern UVs (1 UV unit = 1 m of fabric), a material per page material (its colour and fabric tile repeated
  over the pattern UVs); with a Material tab bake, an "Atlas" UV map (active) and one baked material instead;
- the body (minus the triangles hidden under the clothes, when asked);
- an armature from the bind matrices, vertex groups from the skin weights, Armature modifiers;
- an action from the clip's skinning matrices; the recorded cloth as absolute shape keys (eval_time follows the frames).
Toile is Y-up (+Z forward); Blender is Z-up (-Y forward): (x, y, z) -> (x, -z, y)."""
import json
import sys

import bpy
import numpy as np
from mathutils import Matrix

C3 = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], np.float64)
C4 = np.eye(4)
C4[:3, :3] = C3


def conv(p):
    return np.asarray(p, np.float64) @ C3.T


def srgb_to_linear(c):
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def make_material(name, srgb, roughness=0.8):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    lin = list(srgb_to_linear(srgb)) + [1.0]
    bsdf = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = lin
        bsdf.inputs["Roughness"].default_value = roughness
    m.diffuse_color = lin                               # viewport (solid mode) colour
    return m


def packed_image(path, non_color):
    img = bpy.data.images.load(path, check_existing=True)
    if non_color:
        img.colorspace_settings.name = "Non-Color"
    if not img.packed_file:
        img.pack()                                      # inside the .blend: no link back to Documents/Toile
    return img


def fabric_material(m):
    """A page material: its colour, and with a fabric its tile (shade x colour x gain) repeated over UVMap (pattern
    metres, tile_m per repeat) with the fabric's normal map (same nodes as blender_bake.py)."""
    mat = make_material(m["name"], m["color"], m.get("roughness", 0.8))
    if not m.get("fabric"):
        return mat
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    uvn = nt.nodes.new("ShaderNodeUVMap")
    uvn.uv_map = "UVMap"
    mp = nt.nodes.new("ShaderNodeMapping")
    s = 1.0 / m["tile_m"]
    mp.inputs["Scale"].default_value = (s, s, 1.0)
    nt.links.new(uvn.outputs["UV"], mp.inputs["Vector"])
    tc = nt.nodes.new("ShaderNodeTexImage")
    tc.image = packed_image(m["color_tile"], False)
    nt.links.new(mp.outputs["Vector"], tc.inputs["Vector"])
    mul = nt.nodes.new("ShaderNodeVectorMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = [c * m["gain"] for c in srgb_to_linear(m["color"])]
    nt.links.new(tc.outputs["Color"], mul.inputs[0])
    nt.links.new(mul.outputs["Vector"], bsdf.inputs["Base Color"])
    tn = nt.nodes.new("ShaderNodeTexImage")
    tn.image = packed_image(m["normal_tile"], True)
    nt.links.new(mp.outputs["Vector"], tn.inputs["Vector"])
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.uv_map = "UVMap"
    nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def baked_material(files):
    """The Material tab bake: colour, normal and roughness atlases on the "Atlas" UV map (one material, all garments)."""
    mat = bpy.data.materials.new("Cloth (baked)")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    uvn = nt.nodes.new("ShaderNodeUVMap")
    uvn.uv_map = "Atlas"
    tex = {}
    for kind in ("color", "normal", "rough"):
        t = tex[kind] = nt.nodes.new("ShaderNodeTexImage")
        t.image = packed_image(files[kind], kind != "color")
        nt.links.new(uvn.outputs["UV"], t.inputs["Vector"])
    nt.links.new(tex["color"].outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex["rough"].outputs["Color"], bsdf.inputs["Roughness"])
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.uv_map = "Atlas"
    nt.links.new(tex["normal"].outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_mesh(name, verts, faces, coll):
    me = bpy.data.meshes.new(name)
    me.from_pydata(conv(verts).tolist(), [], faces.tolist())
    me.update()
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    return ob


def add_groups(ob, names, jidx, jw):
    """Vertex groups from top-k (jidx, jw) or dense (V, J) weights."""
    groups = {}
    if jidx is None:                                     # dense
        for j, n in enumerate(names):
            col = jw[:, j]
            nz = np.nonzero(col > 1e-4)[0]
            if not len(nz):
                continue
            g = groups.setdefault(j, ob.vertex_groups.new(name=n))
            for v in nz:
                g.add([int(v)], float(col[v]), "REPLACE")
        return
    for v in range(len(jidx)):
        for j, w in zip(jidx[v], jw[v]):
            if w <= 1e-4:
                continue
            j = int(j)
            g = groups.get(j)
            if g is None:
                g = groups[j] = ob.vertex_groups.new(name=names[j])
            g.add([v], float(w), "ADD")


def fcurve(idblock, path, index=0, group=""):
    """An F-Curve of the action assigned to idblock (layered actions in Blender 4.4+, legacy fcurves before)."""
    act = idblock.animation_data.action
    if hasattr(act, "fcurve_ensure_for_datablock"):
        return act.fcurve_ensure_for_datablock(idblock, path, index=index, group_name=group)
    fc = act.fcurves.find(path, index=index)
    return fc or act.fcurves.new(path, index=index, action_group=group)


def set_keys(fc, values, start=1):
    n = len(values)
    co = np.empty(2 * n, np.float32)
    co[0::2] = np.arange(start, start + n)
    co[1::2] = values
    fc.keyframe_points.add(n)
    fc.keyframe_points.foreach_set("co", co)
    fc.update()


def assign_action(idblock, name):
    idblock.animation_data_create()
    act = bpy.data.actions.new(name)
    idblock.animation_data.action = act
    if hasattr(act, "slots") and getattr(idblock.animation_data, "action_slot", None) is None and len(act.slots) == 0:
        slot = act.slots.new(id_type=idblock.id_type, name=idblock.name)
        idblock.animation_data.action_slot = slot
    return act


def build_armature(names, parents, bind, coll):
    arm = bpy.data.armatures.new("Rig")
    ob = bpy.data.objects.new("Rig", arm)
    coll.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.mode_set(mode="EDIT")
    heads = conv(bind[:, :3, 3])
    J = len(names)
    children = [[] for _ in range(J)]
    for j, p in enumerate(parents):
        if p >= 0:
            children[p].append(j)
    ebs = []
    for j in range(J):
        eb = arm.edit_bones.new(names[j])
        h = heads[j]
        far = [heads[c] for c in children[j] if np.linalg.norm(heads[c] - h) > 0.01]
        if far:
            d = np.mean(far, axis=0) - h
        elif parents[j] >= 0:
            d = h - heads[parents[j]]
            d = d / max(np.linalg.norm(d), 1e-6) * max(0.03, 0.4 * np.linalg.norm(h - heads[parents[j]]))
        else:
            d = np.array([0, 0, 0.1])
        if np.linalg.norm(d) < 0.01:
            d = d / max(np.linalg.norm(d), 1e-6) * 0.03 if np.linalg.norm(d) > 1e-6 else np.array([0, 0, 0.03])
        eb.head = h.tolist()
        eb.tail = (h + d).tolist()
        z = C3 @ bind[j, :3, 2]
        try:
            eb.align_roll(z.tolist())
        except Exception:
            pass
        ebs.append(eb)
    for j, p in enumerate(parents):
        if p >= 0:
            ebs[j].parent = ebs[p]
            ebs[j].use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")
    rest = np.array([np.array(arm.bones[n].matrix_local) for n in names])
    return ob, rest


def animate(rig, names, parents, rest, skin):
    """Pose bone keys so that pose @ inverse(rest) = the clip's skinning matrix (Blender axes) of every joint."""
    F, J = len(skin), len(names)
    S = np.einsum("ab,fjbc,cd->fjad", C4, skin.astype(np.float64), C4.T)          # C4 inverse = transpose
    Rinv = np.linalg.inv(rest)
    basis = np.empty((F, J, 4, 4))
    for j in range(J):
        p = parents[j]
        if p >= 0:
            basis[:, j] = Rinv[j] @ np.linalg.inv(S[:, p]) @ S[:, j] @ rest[j]
        else:
            basis[:, j] = Rinv[j] @ S[:, j] @ rest[j]
    assign_action(rig, "Clip")
    for j, n in enumerate(names):
        pb = rig.pose.bones[n]
        pb.rotation_mode = "QUATERNION"
        path = f'pose.bones["{n}"]'
        q = np.empty((F, 4))
        prev = None
        for f in range(F):
            m = Matrix(basis[f, j].tolist())
            qq = np.array(m.to_quaternion())
            if prev is not None and np.dot(qq, prev) < 0:
                qq = -qq
            q[f] = prev = qq
        for k in range(3):
            set_keys(fcurve(rig, path + ".location", k, n), basis[:, j, k, 3])
        for k in range(4):
            set_keys(fcurve(rig, path + ".rotation_quaternion", k, n), q[:, k])


def bake_shape_keys(ob, frames):
    """Recorded cloth: absolute shape keys, one per frame, eval_time keyed so that Blender frame f+1 shows frame f."""
    ob.shape_key_add(name="Basis", from_mix=False)
    for f in range(len(frames)):
        kb = ob.shape_key_add(name=f"frame_{f:04d}", from_mix=False)
        kb.data.foreach_set("co", conv(frames[f]).astype(np.float32).ravel())
    key = ob.data.shape_keys
    key.use_relative = False
    assign_action(key, ob.name + "_cloth")
    # absolute keys sit at eval_time 0, 10, 20, ... (Basis = 0): frame f is key f+1
    set_keys(fcurve(key, "eval_time"), 10.0 * (np.arange(len(frames)) + 1))


def use_base(meta, hide, names):
    """somax-char's Character.blend is the open file: keep its LOD0 (cut under the clothes when asked), eyes, hair,
    textures and skeleton; drop LOD1/LOD2 unless kept, and every character mesh when the body is off. Returns the
    skeleton object. LOD0 = the package's mid mesh, same vertex order, so `hide` indexes its vertices."""
    import bmesh
    rig = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if rig is None:
        raise RuntimeError("the base .blend has no armature")
    if names:
        missing = [n for n in names if n not in rig.data.bones]
        if missing:
            raise RuntimeError(f"base skeleton lacks joints {missing[:5]}")
    lods = {o.name.rsplit("_", 1)[-1]: o for o in bpy.data.objects if o.type == "MESH" and "_LOD" in o.name}
    lod0 = lods.get("LOD0")
    for key, ob in list(lods.items()):
        if key != "LOD0" and (not meta.get("keep_lods") or not meta.get("body", True)):
            bpy.data.objects.remove(ob, do_unlink=True)
    if not meta.get("body", True):
        for ob in [o for o in bpy.data.objects if o.type == "MESH" and o.parent == rig]:
            bpy.data.objects.remove(ob, do_unlink=True)
        return rig
    if lod0 is not None and hide is not None and len(hide) == len(lod0.data.vertices):
        bm = bmesh.new()
        bm.from_mesh(lod0.data)
        bm.verts.ensure_lookup_table()
        hidden = hide.astype(bool)
        dead = [f for f in bm.faces if all(hidden[v.index] for v in f.verts)]
        bmesh.ops.delete(bm, geom=dead, context="FACES")
        bm.to_mesh(lod0.data)
        bm.free()
        lod0.data.update()
    elif hide is not None:
        print("TOILE_WARN LOD0 does not match the package mesh: body kept whole")
    return rig


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    src, out = argv[0], argv[1]
    d = np.load(src, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    get = lambda k: d[k] if k in d.files else None

    base = bool(meta.get("base_blend"))
    if not base:
        for ob in list(bpy.data.objects):                # factory scene: cube, light, camera
            if ob.type == "MESH":
                bpy.data.objects.remove(ob, do_unlink=True)
    scene = bpy.context.scene
    coll = bpy.data.collections.new("Toile")
    scene.collection.children.link(coll)

    names = meta.get("joints")
    rig = rest = None
    if base:
        rig = use_base(meta, get("b_hide"), names)
        if names:
            rest = np.array([np.array(rig.data.bones[n].matrix_local) for n in names])
        else:
            rig = None                                   # no rig asked: the garments stay unparented
    elif names:
        parents = get("j_parents")
        rig, rest = build_armature(names, parents, get("j_bind"), coll)

    def rig_it(ob):
        if rig is None:
            return
        ob.parent = rig
        mod = ob.modifiers.new("Armature", "ARMATURE")
        mod.object = rig

    # ---- body (rebuilt from the package when there is no base file)
    if not base and get("b_pos") is not None:
        tris = get("b_tris")
        hide = get("b_hide")
        if hide is not None and len(hide) == len(get("b_pos")):
            tris = tris[~hide[tris].astype(bool).all(1)]
        body = make_mesh("Body", get("b_pos"), tris, coll)
        body.data.materials.append(make_material("Skin", meta["skin_rgb"], 0.6))
        if names and get("b_w") is not None:
            add_groups(body, names, None, get("b_w"))
            rig_it(body)

    # ---- garments: one object per garment
    pos, faces = get("g_pos"), get("g_faces")
    cuv = get("g_cuv").reshape(len(faces), faces.shape[1], 2)      # per face corner: split along the welded seams
    fmat, fgid = get("g_fmat"), get("g_gid")
    jidx, jw = get("g_jidx"), get("g_jw")
    frames = get("g_frames")
    auv = get("g_cuv_atlas")
    baked = meta.get("bake") and auv is not None
    if baked:
        auv = auv.reshape(len(faces), faces.shape[1], 2)
        mats = [baked_material(meta["bake"])]
        fmat = np.zeros_like(fmat)
    else:
        mats = [fabric_material(m) for m in meta["materials"]]
    for gi, g in enumerate(meta["garments"]):
        sel = np.nonzero(fgid == gi)[0]
        if not len(sel):
            continue
        gf = faces[sel]
        used = np.unique(gf)
        remap = np.full(len(pos), -1, np.int64)
        remap[used] = np.arange(len(used))
        ob = make_mesh(g["name"] or g["id"], pos[used], remap[gf], coll)
        me = ob.data
        layer = me.uv_layers.new(name="UVMap")
        layer.data.foreach_set("uv", cuv[sel].astype(np.float32).ravel())
        if baked:                                        # the atlas: the UV map a game engine uses
            al = me.uv_layers.new(name="Atlas")
            al.data.foreach_set("uv", auv[sel].astype(np.float32).ravel())
            me.uv_layers.active = al
            al.active_render = True
        gm = np.unique(fmat[sel])
        for mi in gm:
            me.materials.append(mats[int(mi)])
        local = np.searchsorted(gm, fmat[sel])
        me.polygons.foreach_set("material_index", local.astype(np.int32))
        if frames is not None:
            bake_shape_keys(ob, frames[:, used])
            if rig is not None:
                ob.parent = rig                          # world positions: no Armature modifier
        elif jidx is not None and names:
            add_groups(ob, names, jidx[used], jw[used])
            rig_it(ob)

    # ---- animation
    skin = get("a_skin")
    if rig is not None and skin is not None:
        animate(rig, names, get("j_parents"), rest, skin)
        scene.render.fps = int(round(meta.get("fps", 30)))
        scene.frame_start, scene.frame_end = 1, len(skin)
        scene.frame_set(1)

    if base:
        try:                                             # textures inside the .blend: no link back to the job folder
            bpy.ops.file.pack_all()
        except RuntimeError as e:
            print("TOILE_WARN textures not packed:", e)
    bpy.ops.wm.save_as_mainfile(filepath=out)
    print("TOILE_EXPORT_OK", out)


main()
