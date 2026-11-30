# Bakes a scene file into the flat blob kgp_real and vk_real load
# (tests/real_scene.h describes the layout). Runs inside Blender:
#
#   blender -b --python scripts/bake_scene.py -- in.fbx out.kscene [max_tex]
#
# One draw per object and material; objects sharing a mesh share its
# vertices and indices. Each material contributes its base-colour texture,
# scaled to at most max_tex (default 512) on a side, as RGBA8 with a full
# mip chain.
#
# ponytail: base colour only, box-filtered mips on the stored (sRGB)
# values, textures scaled down so that uncompressed RGBA8 fits the card.
# Block-compressed formats in kgp.h would lift the last one.
import struct
import sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
src, dst = argv[0], argv[1]
MAX_TEX = int(argv[2]) if len(argv) > 2 else 512

bpy.ops.wm.read_factory_settings(use_empty=True)
if src.lower().endswith(".fbx"):
    try:
        bpy.ops.wm.fbx_import(filepath=src)
    except AttributeError:
        bpy.ops.import_scene.fbx(filepath=src)
else:
    bpy.ops.import_scene.gltf(filepath=src)


def base_color(mat):
    """(image or None, rgba) of a material's base colour."""
    if mat is None or not mat.node_tree:
        return None, (0.8, 0.8, 0.8, 1.0)
    for n in mat.node_tree.nodes:
        if n.type == "BSDF_PRINCIPLED":
            sock = n.inputs["Base Color"]
            node = sock.links[0].from_node if sock.links else None
            # Through a mix or a normal-map style passthrough to the image.
            seen = 0
            while node is not None and node.type != "TEX_IMAGE" and seen < 4:
                nxt = None
                for i in node.inputs:
                    if i.links:
                        nxt = i.links[0].from_node
                        break
                node, seen = nxt, seen + 1
            if node is not None and node.type == "TEX_IMAGE" and node.image:
                return node.image, tuple(sock.default_value)
            return None, tuple(sock.default_value)
    return None, (0.8, 0.8, 0.8, 1.0)


def pow2_at_most(n, cap):
    p = 1
    while p * 2 <= min(n, cap):
        p *= 2
    return p


textures = []      # (w, h, [mip bytes]), alpha_tested
texture_of = {}    # image name or colour -> index


def bake_texture(image, color):
    key = image.name if image else tuple(round(c, 3) for c in color)
    if key in texture_of:
        return texture_of[key]
    if image and image.size[0] > 0 and image.size[1] > 0:
        w = pow2_at_most(image.size[0], MAX_TEX)
        h = pow2_at_most(image.size[1], MAX_TEX)
        image.scale(w, h)
        px = np.empty(w * h * 4, dtype=np.float32)
        image.pixels.foreach_get(px)
        px = px.reshape(h, w, 4)
        image.buffers_free()
    else:
        w = h = 1
        px = np.array(color, dtype=np.float32).reshape(1, 1, 4)
    alpha = bool((px[..., 3] < 0.5).mean() > 0.001)
    mips = []
    while True:
        mips.append((np.clip(px, 0, 1) * 255 + 0.5).astype(np.uint8).tobytes())
        if px.shape[0] == 1 and px.shape[1] == 1:
            break
        hh, ww = max(px.shape[0] // 2, 1), max(px.shape[1] // 2, 1)
        px = px[:hh * 2 if px.shape[0] > 1 else 1,
                :ww * 2 if px.shape[1] > 1 else 1]
        px = px.reshape(hh, px.shape[0] // hh, ww, px.shape[1] // ww, 4)
        px = px.mean(axis=(1, 3))
    texture_of[key] = len(textures)
    textures.append(((w, h, mips), alpha))
    return texture_of[key]


vertices = []      # arrays of (n, 8) float32
indices = []       # arrays of uint32
nvert = nindex = 0
mesh_parts = {}    # mesh name -> (first_vertex, [(slot, first_index, count)])
draws = []
lo = np.full(3, np.inf)
hi = np.full(3, -np.inf)

for ob in bpy.context.scene.objects:
    if ob.type != "MESH" or ob.hide_render:
        continue
    me = ob.data
    if me.name not in mesh_parts:
        me.calc_loop_triangles()
        nl, nt = len(me.loops), len(me.loop_triangles)
        if nt == 0:
            continue
        vi = np.empty(nl, dtype=np.int32)
        me.loops.foreach_get("vertex_index", vi)
        co = np.empty(len(me.vertices) * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        nrm = np.empty(nl * 3, dtype=np.float32)
        me.corner_normals.foreach_get("vector", nrm)
        uv = np.zeros(nl * 2, dtype=np.float32)
        if me.uv_layers.active:
            me.uv_layers.active.uv.foreach_get("vector", uv)
        corner = np.hstack([co.reshape(-1, 3)[vi], nrm.reshape(-1, 3),
                            uv.reshape(-1, 2)])
        tri = np.empty(nt * 3, dtype=np.int32)
        me.loop_triangles.foreach_get("loops", tri)
        slot = np.empty(nt, dtype=np.int32)
        me.loop_triangles.foreach_get("material_index", slot)
        uniq, inverse = np.unique(corner, axis=0, return_inverse=True)
        tri = inverse.reshape(-1)[tri].astype(np.uint32).reshape(-1, 3)
        parts = []
        for s in np.unique(slot):
            idx = tri[slot == s].reshape(-1)
            parts.append((int(s), nindex, len(idx)))
            indices.append(idx)
            nindex += len(idx)
        mesh_parts[me.name] = (nvert, parts, uniq[:, :3].min(0), uniq[:, :3].max(0))
        vertices.append(uniq.astype(np.float32))
        nvert += len(uniq)
    first_vertex, parts, mlo, mhi = mesh_parts[me.name]
    m = np.array(ob.matrix_world, dtype=np.float32)
    box = np.array([[x, y, z, 1] for x in (mlo[0], mhi[0])
                    for y in (mlo[1], mhi[1]) for z in (mlo[2], mhi[2])])
    world = box @ m.T
    lo, hi = np.minimum(lo, world[:, :3].min(0)), np.maximum(hi, world[:, :3].max(0))
    for s, first_index, count in parts:
        mat = ob.material_slots[s].material if s < len(ob.material_slots) else None
        image, color = base_color(mat)
        t = bake_texture(image, color)
        flags = (1 if textures[t][1] else 0) | \
                (0 if mat is not None and mat.use_backface_culling else 2)
        draws.append((flags, t, m[:3].reshape(-1), first_vertex, first_index, count))

# What a renderer does before recording: by pipeline, then by texture.
draws.sort(key=lambda d: (d[0], d[1]))

HEADER = 8 + 6 * 4 + 5 * 8 + 6 * 4
tex_table = b""
pixels = b""
for (w, h, mips), _ in textures:
    tex_table += struct.pack("<IIIIQ", w, h, len(mips), 0, len(pixels))
    pixels += b"".join(mips)
draw_table = b"".join(
    struct.pack("<12f5I4x", *d[2], d[3], d[4], d[5], d[1], d[0]) for d in draws)
vb = np.concatenate(vertices).tobytes()
ib = np.concatenate(indices).tobytes()

off = HEADER
offs = []
for blob in (vb, ib, draw_table, tex_table, pixels):
    offs.append(off)
    off += len(blob) + (-len(blob) % 8)
with open(dst, "wb") as f:
    f.write(struct.pack("<8s6I5Q6f", b"KGPSCN01", nvert, nindex, len(draws),
                        len(textures), 0, 0, *offs, *lo, *hi))
    for blob in (vb, ib, draw_table, tex_table, pixels):
        f.write(blob + b"\0" * (-len(blob) % 8))

assert HEADER % 8 == 0 and len(draw_table) == 72 * len(draws)
print("baked: %d vertices, %d triangles, %d draws (%d meshes), %d textures, "
      "%.0f MB; bounds %s .. %s" % (
          nvert, nindex // 3, len(draws), len(mesh_parts), len(textures),
          off / 1e6, lo.round(2), hi.round(2)))
print("draws by flags:", {f: sum(1 for d in draws if d[0] == f)
                          for f in sorted({d[0] for d in draws})})
