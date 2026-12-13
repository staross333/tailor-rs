"""Run by Blender (not by the server):  blender -b --factory-startup --python blender_bake.py -- <in.npz> <out dir>

Material tab "Bake": the pattern pieces' fabric (tiled fabric texture x material colour) baked into one texture atlas.
- a flat mesh of the pieces (the cloth mesh laid out at its pattern coordinates), UV "Fabric" = pattern metres;
- UV "Atlas": a copy packed into 0..1 by Blender (uv.pack_islands, one island per piece, quarter turns);
- one material per page material (+ "Fabric" for the blank pieces): Principled with the fabric shade x colour as base
  colour and emission, the fabric normal map, its roughness;
- the fabric tiles prefiltered to the atlas texel size (`prefiltered`: what a GPU mip level does);
- decals: images printed over the colour at their place on the pattern (a piece with decals has its own material);
- Cycles bakes EMIT (= the colour, no lighting), NORMAL (tangent space of the atlas) and ROUGHNESS into the atlas;
- per piece, the affine map pattern cm -> atlas uv (exact: the packing moves / turns / scales whole islands), so any
  mesh of the same pieces (the game mesh of the export) gets its atlas UVs without baking again.
Writes color.png, normal.png, rough.png and bake.json ({size, transforms[piece] = [a, b, c, d, e, f] with
u = a x + b y + c, v = d x + e y + f, or null, fit_err})."""
import json
import os
import sys
import time

import bpy
import numpy as np


def srgb_to_linear(c):
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def inp(node, *names):
    for n in names:
        if n in node.inputs:
            return node.inputs[n]
    raise KeyError(f"{node.bl_idname}: none of {names}")


def load_image(path, non_color):
    img = bpy.data.images.load(path, check_existing=True)
    if non_color:
        img.colorspace_settings.name = "Non-Color"
    return img


def make_material(m):
    """Principled: base colour = emission = fabric shade x gain x colour (or the colour), fabric normal map, roughness."""
    mat = bpy.data.materials.new(m["name"])
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    rgb = list(srgb_to_linear(m["color"]))
    inp(bsdf, "Roughness").default_value = float(m.get("roughness", 0.8))
    inp(bsdf, "Emission Strength").default_value = 1.0
    base = shade = None                               # sockets: the cloth's colour, the weave's shade (mean 1)
    if m.get("fabric"):
        uvn = nt.nodes.new("ShaderNodeUVMap")
        uvn.uv_map = "Fabric"
        mp = nt.nodes.new("ShaderNodeMapping")
        s = 1.0 / m["tile_m"]
        mp.inputs["Scale"].default_value = (s, s, 1.0)
        nt.links.new(uvn.outputs["UV"], mp.inputs["Vector"])
        tc = nt.nodes.new("ShaderNodeTexImage")
        tc.image = load_image(m["color_tile"], False)
        nt.links.new(mp.outputs["Vector"], tc.inputs["Vector"])
        mul = nt.nodes.new("ShaderNodeVectorMath")
        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = [c * m["gain"] for c in rgb]
        nt.links.new(tc.outputs["Color"], mul.inputs[0])
        base = mul.outputs["Vector"]
        if m.get("decals"):
            sh = nt.nodes.new("ShaderNodeVectorMath")
            sh.operation = "MULTIPLY"
            sh.inputs[1].default_value = [m["gain"]] * 3
            nt.links.new(tc.outputs["Color"], sh.inputs[0])
            shade = sh.outputs["Vector"]
        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = load_image(m["normal_tile"], True)
        nt.links.new(mp.outputs["Vector"], tn.inputs["Vector"])
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.uv_map = "Fabric"
        nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], inp(bsdf, "Normal"))
    else:
        inp(bsdf, "Base Color").default_value = rgb + [1.0]
        inp(bsdf, "Emission Color", "Emission").default_value = rgb + [1.0]
    decals = []
    for d in m.get("decals") or []:
        if base is None:
            c = nt.nodes.new("ShaderNodeRGB")
            c.outputs[0].default_value = rgb + [1.0]
            base = c.outputs[0]
        base, mapping, tex = add_decal(nt, d, base, shade)
        decals.append((d, mapping, tex))
    if base is not None:
        nt.links.new(base, inp(bsdf, "Base Color"))
        nt.links.new(base, inp(bsdf, "Emission Color", "Emission"))
    target = nt.nodes.new("ShaderNodeTexImage")       # the bake target: the active, unlinked image node
    target.name = "toile_bake_target"
    return mat, target, ([tc, tn] if m.get("fabric") else []), decals


def add_decal(nt, d, base, shade):
    """Decal `d` printed over the colour socket `base`: base + (image x weave shade - base) x alpha x opacity. Returns
    the new colour socket and the mapping / image nodes, filled in by `place_decal` once the atlas scale is known."""
    uvn = nt.nodes.new("ShaderNodeUVMap")
    uvn.uv_map = "Fabric"
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.vector_type = "TEXTURE"                        # inverse transform: pattern -> image
    nt.links.new(uvn.outputs["UV"], mp.inputs["Vector"])
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.extension = "CLIP"                            # transparent outside the image
    nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])

    def vmath(op, a, b):
        n = nt.nodes.new("ShaderNodeVectorMath")
        n.operation = op
        nt.links.new(a, n.inputs[0])
        nt.links.new(b, n.inputs["Scale"] if op == "SCALE" else n.inputs[1])
        return n.outputs["Vector"]

    ink = vmath("MULTIPLY", tex.outputs["Color"], shade) if shade is not None else tex.outputs["Color"]
    al = nt.nodes.new("ShaderNodeMath")
    al.operation = "MULTIPLY"
    al.inputs[1].default_value = d["opacity"]
    nt.links.new(tex.outputs["Alpha"], al.inputs[0])
    return vmath("ADD", base, vmath("SCALE", vmath("SUBTRACT", ink, base), al.outputs["Value"])), mp, tex


def place_decal(d, mapping, tex, texels_per_cm, cache):
    """The decal's image prefiltered to the atlas texel size, with a transparent border (soft edges, nothing wraps
    round), and its placement: centre (x, y), size w x h (pattern cm), turned by rot degrees, flip = mirrored."""
    src = bpy.data.images.load(d["path"], check_existing=True)
    W, H = src.size
    if not W or not H:
        raise RuntimeError(f"cannot read the decal image {d['path']}")
    sigma = [round(0.5 * n / cm / texels_per_cm, 1) for n, cm in ((W, d["w"]), (H, d["h"]))]
    sigma = [s if s >= 0.5 else 0.0 for s in sigma]
    pad = int(np.ceil(3 * max(sigma))) + 2
    key = (d["path"], *sigma)
    if key not in cache:
        px = np.empty(W * H * 4, np.float32)
        src.pixels.foreach_get(px)
        px = px.reshape(H, W, 4)
        a = px[..., 3:]
        out = np.pad(np.concatenate([px[..., :3] * a, a], -1), ((pad, pad), (pad, pad), (0, 0)))   # premultiplied
        if max(sigma) > 0:
            h, w = out.shape[:2]
            fy, fx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :]
            g = np.exp(-2 * np.pi ** 2 * ((sigma[0] * fx) ** 2 + (sigma[1] * fy) ** 2))
            for c in range(4):
                out[..., c] = np.fft.irfft2(np.fft.rfft2(out[..., c]) * g, s=(h, w))
        a = out[..., 3:]
        out[..., :3] = np.where(a > 1e-3, out[..., :3] / np.maximum(a, 1e-3), 0)
        img = bpy.data.images.new("decal", out.shape[1], out.shape[0], alpha=True)
        img.pixels.foreach_set(np.clip(out, 0, 1).astype(np.float32).ravel())
        cache[key] = img
    tex.image = cache[key]
    sx = d["w"] / 100.0 * (W + 2 * pad) / W * (-1 if d["flip"] else 1)
    sy = d["h"] / 100.0 * (H + 2 * pad) / H
    r = np.radians(d["rot"])
    c, s = np.cos(r), np.sin(r)
    mapping.inputs["Location"].default_value = (d["x"] / 100.0 - (c * sx - s * sy) / 2, d["y"] / 100.0 - (s * sx + c * sy) / 2, 0)
    mapping.inputs["Rotation"].default_value = (0, 0, r)
    mapping.inputs["Scale"].default_value = (sx, sy, 1)


def prefiltered(img, sigma):
    """A copy of the tile blurred by a periodic gaussian (sigma in tile pixels): the mip level a GPU would sample at the
    atlas texel size. Cycles bakes at fixed texel positions, so without it a weave finer than ~2 texels beats with the
    texel grid (moire) instead of fading to its mean colour."""
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :]
    g = np.exp(-2 * np.pi ** 2 * sigma ** 2 * (fx ** 2 + fy ** 2))
    out = np.empty_like(px)
    for c in range(4):
        out[..., c] = np.fft.irfft2(np.fft.rfft2(px[..., c]) * g, s=(h, w))
    blur = bpy.data.images.new(img.name + f"_s{sigma:.1f}", w, h, alpha=True)
    blur.colorspace_settings.name = img.colorspace_settings.name
    blur.pixels.foreach_set(np.clip(out, 0, 1).ravel())
    return blur


def pack_atlas(ob, margin):
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.context.scene.tool_settings.use_uv_select_sync = True
    bpy.ops.mesh.select_all(action="SELECT")
    # bounding boxes, quarter turns: instant (the exact shapes take 5-20 s on a shirt + skirt for ~10 % more texels),
    # and the grain stays along an atlas axis
    try:
        bpy.ops.uv.pack_islands(udim_source="CLOSEST_UDIM", rotate=True, rotate_method="CARDINAL", scale=True,
                                merge_overlap=False, margin_method="FRACTION", margin=margin, shape_method="AABB")
    except TypeError:                                    # older keyword set
        bpy.ops.uv.pack_islands(rotate=True, margin=margin)
    bpy.ops.object.mode_set(mode="OBJECT")


def fit_transforms(src_cm, atlas, lp, n_pieces):
    """Per piece: least-squares affine map pattern cm -> atlas uv, and the worst residual (uv units)."""
    out, worst = [None] * n_pieces, 0.0
    for p in np.unique(lp):
        sel = lp == p
        A = np.c_[src_cm[sel], np.ones(int(sel.sum()))]
        X = np.linalg.lstsq(A, atlas[sel], rcond=None)[0]             # (3, 2)
        worst = max(worst, float(np.abs(A @ X - atlas[sel]).max()))
        out[int(p)] = [float(X[0, 0]), float(X[1, 0]), float(X[2, 0]), float(X[0, 1]), float(X[1, 1]), float(X[2, 1])]
    return out, worst


def main():
    t_main = time.perf_counter()
    argv = sys.argv[sys.argv.index("--") + 1:]
    src, out = argv[0], argv[1]
    d = np.load(src, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    uv_cm = d["uv"].astype(np.float64)
    tris, pid, piece_mat = d["tris"].astype(np.int64), d["pid"].astype(np.int64), d["piece_mat"].astype(np.int64)
    size = int(meta["size"])

    for ob in list(bpy.data.objects):                    # factory scene: cube, light, camera
        bpy.data.objects.remove(ob, do_unlink=True)
    scene = bpy.context.scene

    # flat mesh at the pattern coordinates (metres): one island per piece
    verts = np.zeros((len(uv_cm), 3))
    verts[:, :2] = uv_cm / 100.0
    me = bpy.data.meshes.new("Pieces")
    me.from_pydata(verts.tolist(), [], tris.tolist())
    me.update()
    ob = bpy.data.objects.new("Pieces", me)
    scene.collection.objects.link(ob)
    lv = np.empty(len(me.loops), np.int64)
    me.loops.foreach_get("vertex_index", lv)
    fabric_uv = (uv_cm[lv] / 100.0).astype(np.float32).ravel()
    me.uv_layers.new(name="Fabric").data.foreach_set("uv", fabric_uv)
    atlas = me.uv_layers.new(name="Atlas")
    atlas.data.foreach_set("uv", fabric_uv)
    me.uv_layers.active = atlas
    atlas.active_render = True

    targets, tiles, decals = [], [], []
    for m in meta["materials"]:
        mat, target, tile_nodes, decal_nodes = make_material(m)
        decals += decal_nodes
        me.materials.append(mat)
        targets.append((mat, target))
        tiles.append(tile_nodes)
    fp = np.empty(len(me.polygons) * 3, np.int64)
    me.polygons.foreach_get("vertices", fp)
    me.polygons.foreach_set("material_index", piece_mat[pid[fp.reshape(-1, 3)[:, 0]]].astype(np.int32))

    timing = {}
    t_pack = time.perf_counter()
    pack_atlas(ob, float(meta.get("margin", 0.004)))
    timing["pack"] = round(time.perf_counter() - t_pack, 2)
    a = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers["Atlas"].data.foreach_get("uv", a)
    transforms, err = fit_transforms(uv_cm[lv], a.reshape(-1, 2).astype(np.float64), pid[lv], int(meta["pieces"]))

    # prefilter the fabric tiles to the atlas texel size (the packing scales every island alike)
    t_pre = time.perf_counter()
    t0 = next(t for t in transforms if t is not None)
    texels_per_cm = float(np.hypot(t0[0], t0[3])) * size
    blurred = {}
    for m, nodes in zip(meta["materials"], tiles):
        for node in nodes:
            tile_px_per_cm = node.image.size[0] / (m["tile_m"] * 100.0)
            sigma = round(0.5 * tile_px_per_cm / texels_per_cm, 1)      # half a texel footprint
            if sigma >= 0.5:
                key = (node.image.name, sigma)
                if key not in blurred:
                    blurred[key] = prefiltered(node.image, sigma)
                node.image = blurred[key]
    cache = {}
    for dec in decals:
        place_decal(*dec, texels_per_cm, cache)
    timing["prefilter"] = round(time.perf_counter() - t_pre, 2)

    # bake
    try:
        scene.render.engine = "CYCLES"
    except TypeError as e:
        raise RuntimeError(f"Cycles is needed to bake: {e}")
    scene.cycles.device = "CPU"
    scene.render.bake.margin = int(meta.get("margin_px", 16))
    try:
        scene.cycles.use_denoising = False
    except AttributeError:
        pass
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    os.makedirs(out, exist_ok=True)
    aa = int(meta.get("samples", 4))
    for kind, btype, fill, non_color, samples in (("color", "EMIT", (0.5, 0.5, 0.5, 1), False, aa),
                                                  ("normal", "NORMAL", (0.5, 0.5, 1.0, 1), True, aa),
                                                  ("rough", "ROUGHNESS", (0.8, 0.8, 0.8, 1), True, 1)):
        t0 = time.perf_counter()
        scene.cycles.samples = samples
        img = bpy.data.images.new(f"toile_{kind}", size, size, alpha=False)
        img.generated_color = fill
        if non_color:
            img.colorspace_settings.name = "Non-Color"
        for mat, target in targets:
            target.image = img
            mat.node_tree.nodes.active = target
        bpy.ops.object.bake(type=btype, normal_space="TANGENT", margin=scene.render.bake.margin, use_clear=False)
        img.filepath_raw = os.path.join(out, kind + ".png")
        img.file_format = "PNG"
        img.save()
        timing[kind] = round(time.perf_counter() - t0, 2)

    timing["script"] = round(time.perf_counter() - t_main, 2)
    with open(os.path.join(out, "bake.json"), "w", encoding="utf-8") as f:
        json.dump({"size": size, "transforms": transforms, "fit_err": err, "seconds": timing}, f)
    print("TOILE_BAKE_OK", out, "fit_err", err, "seconds", timing)


main()
