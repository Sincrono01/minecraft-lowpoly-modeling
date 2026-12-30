#!/usr/bin/env python3
"""Dual-mode headless Blender render studio for Blockbench (.bbmodel) files.

When invoked with normal Python (no `bpy`):
  - Auto-detects Blender executable on PATH or under `C:\\Program Files\\Blender Foundation\\Blender *`.
  - Runs this same script inside Blender headless to render raw panel PNGs + manifest.json.
  - Composites 3 labeled output sheets using Pillow (NEAREST for atlas, crisp labels/grids).

Output sheets (in --out-dir):
  - With --prefix <p>: <p>_turnaround.png, <p>_closeup.png, <p>_atlas.png
  - Without --prefix:  turnaround_sheet.png, closeup_sheet.png, atlas_debug.png

CLI usage:
    python render_studio.py <model.bbmodel> --out-dir <dir> [--prefix <name>] [--panel-size 512]
"""

from __future__ import annotations

import argparse
import base64
import colorsys
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

# Detect whether we are running inside Blender's bundled Python
try:
    import bpy  # type: ignore
    import bmesh  # type: ignore
    from mathutils import Matrix, Vector  # type: ignore

    IN_BLENDER = True
except ImportError:
    IN_BLENDER = False

CUBE_FACE_NAMES = ("north", "east", "south", "west", "up", "down")


# ---------------------------------------------------------------------------
# Pure-Python math helpers (shared by inner Blender mode)
# ---------------------------------------------------------------------------

def _euler_zyx_3x3(rot_deg: list[float] | tuple[float, float, float]) -> list[list[float]]:
    """Return 3x3 rotation matrix R = Rz(rz) @ Ry(ry) @ Rx(rx) in degrees."""
    rx, ry, rz = (math.radians(float(v)) for v in rot_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    def matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
        return [
            [sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
            for i in range(3)
        ]

    r_x = [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]]
    r_y = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]]
    r_z = [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]]
    return matmul(matmul(r_z, r_y), r_x)


def _apply_rot(m: list[list[float]], v: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def _apply_chain_pt(
    pt: tuple[float, float, float],
    chain: list[tuple[tuple[float, float, float], list[list[float]]]],
) -> tuple[float, float, float]:
    x, y, z = pt
    for orig, rot in chain:
        dx, dy, dz = x - orig[0], y - orig[1], z - orig[2]
        rx, ry, rz = _apply_rot(rot, (dx, dy, dz))
        x, y, z = orig[0] + rx, orig[1] + ry, orig[2] + rz
    return (x, y, z)


def _bb_to_bl(pt: tuple[float, float, float]) -> tuple[float, float, float]:
    """Map Blockbench right-handed Y-up coords to Blender right-handed Z-up coords (det=+1)."""
    return (pt[0] / 16.0, -pt[2] / 16.0, pt[1] / 16.0)


def _cube_face_corners_local(
    p_from: list[float], p_to: list[float], inflate: float, face_name: str
) -> list[tuple[float, float, float]]:
    """Return [TL, BL, BR, TR] corners (outward CCW) in local BB coords."""
    x0 = float(p_from[0]) - inflate
    y0 = float(p_from[1]) - inflate
    z0 = float(p_from[2]) - inflate
    x1 = float(p_to[0]) + inflate
    y1 = float(p_to[1]) + inflate
    z1 = float(p_to[2]) + inflate

    if face_name == "north":  # -Z
        tl, tr, br, bl = (x1, y1, z0), (x0, y1, z0), (x0, y0, z0), (x1, y0, z0)
    elif face_name == "south":  # +Z
        tl, tr, br, bl = (x0, y1, z1), (x1, y1, z1), (x1, y0, z1), (x0, y0, z1)
    elif face_name == "east":  # +X
        tl, tr, br, bl = (x1, y1, z1), (x1, y1, z0), (x1, y0, z0), (x1, y0, z1)
    elif face_name == "west":  # -X
        tl, tr, br, bl = (x0, y1, z0), (x0, y1, z1), (x0, y0, z1), (x0, y0, z0)
    elif face_name == "up":  # +Y
        tl, tr, br, bl = (x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)
    elif face_name == "down":  # -Y
        tl, tr, br, bl = (x0, y0, z1), (x1, y0, z1), (x1, y0, z0), (x0, y0, z0)
    else:
        raise ValueError(f"Unknown face: {face_name}")
    return [tl, bl, br, tr]


def _rotated_face_uvs(
    uv_rect: list[float], rot_deg: int, res_w: float, res_h: float
) -> list[tuple[float, float]]:
    """Return Blender UVs ordered for CCW loop [TL, BL, BR, TR], applying BB rotation."""
    u1, v1, u2, v2 = (float(x) for x in uv_rect)
    # Ordered [TL, TR, BR, BL]
    uvs_trbl = [(u1, v1), (u2, v1), (u2, v2), (u1, v2)]
    k = (int(rot_deg) // 90) % 4
    if k:
        uvs_trbl = uvs_trbl[-k:] + uvs_trbl[:-k]
    uv_tl, uv_tr, uv_br, uv_bl = uvs_trbl
    ordered_bb = [uv_tl, uv_bl, uv_br, uv_tr]
    return [(u / res_w, 1.0 - v / res_h) for u, v in ordered_bb]


def _vec_area_3d(pts: list[tuple[float, float, float]]) -> float:
    if len(pts) < 3:
        return 0.0
    x0, y0, z0 = pts[0]
    sx = sy = sz = 0.0
    for i in range(1, len(pts) - 1):
        ax, ay, az = pts[i][0] - x0, pts[i][1] - y0, pts[i][2] - z0
        bx, by, bz = pts[i + 1][0] - x0, pts[i + 1][1] - y0, pts[i + 1][2] - z0
        sx += ay * bz - az * by
        sy += az * bx - ax * bz
        sz += ax * by - ay * bx
    return 0.5 * math.sqrt(sx * sx + sy * sy + sz * sz)


def _extract_hierarchy(data: dict[str, Any]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, bool]]:
    """Return (parent_groups_inner_to_outer, effective_visibility) keyed by element UUID."""
    elems_by_uuid: dict[str, dict[str, Any]] = {}
    for el in data.get("elements", []):
        if isinstance(el, dict) and isinstance(el.get("uuid"), str):
            elems_by_uuid[el["uuid"]] = el

    groups_lookup: dict[str, dict[str, Any]] = {}
    raw_groups = data.get("groups")
    if isinstance(raw_groups, list):
        for g in raw_groups:
            if isinstance(g, dict) and isinstance(g.get("uuid"), str):
                groups_lookup[g["uuid"]] = g
    elif isinstance(raw_groups, dict):
        for k, g in raw_groups.items():
            if isinstance(g, dict):
                uid = g.get("uuid") if isinstance(g.get("uuid"), str) else k
                groups_lookup[uid] = g

    parent_groups: dict[str, list[dict[str, Any]]] = {}
    vis_map: dict[str, bool] = {}
    visited_refs: set[str] = set()

    def walk(nodes: Any, ancestors: list[dict[str, Any]], parent_vis: bool) -> None:
        if not isinstance(nodes, list):
            return
        for node in nodes:
            if isinstance(node, str):
                if node in elems_by_uuid:
                    parent_groups[node] = list(reversed(ancestors))
                    vis_map[node] = parent_vis and bool(elems_by_uuid[node].get("visibility", True))
                elif node in groups_lookup and node not in visited_refs:
                    visited_refs.add(node)
                    grp = groups_lookup[node]
                    grp_vis = parent_vis and bool(grp.get("visibility", True))
                    walk(grp.get("children", []), ancestors + [grp], grp_vis)
            elif isinstance(node, dict):
                grp_vis = parent_vis and bool(node.get("visibility", True))
                walk(node.get("children", []), ancestors + [node], grp_vis)

    walk(data.get("outliner", []), [], True)

    for uid, el in elems_by_uuid.items():
        if uid not in parent_groups:
            parent_groups[uid] = []
            vis_map[uid] = bool(el.get("visibility", True))

    return parent_groups, vis_map


def _decode_texture_bytes(tex: dict[str, Any]) -> bytes | None:
    src = tex.get("source", "")
    if not isinstance(src, str) or not src:
        return None
    if "," in src and src.startswith("data:"):
        _, b64_part = src.split(",", 1)
    else:
        b64_part = src
    try:
        return base64.b64decode(b64_part)
    except Exception:
        return None


def _distinct_color(index: int) -> tuple[float, float, float, float]:
    """Generate vivid distinct RGB colors for P8 diagnostic grouping."""
    golden_ratio = 0.618033988749895
    hue = (index * golden_ratio + 0.08) % 1.0
    sat = 0.78 if index % 2 == 0 else 0.62
    val = 0.92 if index % 3 != 2 else 0.76
    r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
    return (r, g, b, 1.0)


# ---------------------------------------------------------------------------
# Inner mode: Blender scene build & headless rendering
# ---------------------------------------------------------------------------

def _set_surface_render_method(mat: Any, method: str) -> None:
    if hasattr(mat, "surface_render_method"):
        try:
            mat.surface_render_method = method
        except Exception:
            pass


def _make_textured_material(name: str, image: Any) -> Any:
    mat = bpy.data.materials.new(name=name)
    # In Blender 5.3, Material.node_tree exists automatically (avoid deprecated use_nodes = True)
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (620, 0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (120, 80)
    if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = 0.85
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.15

    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.location = (120, -140)

    mix_shader = nt.nodes.new("ShaderNodeMixShader")
    mix_shader.location = (400, 0)

    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.location = (-360, 0)
    tex_node.image = image
    tex_node.interpolation = "Closest"
    tex_node.extension = "EXTEND"

    alpha_clip = nt.nodes.new("ShaderNodeMath")
    alpha_clip.location = (-80, -180)
    alpha_clip.operation = "GREATER_THAN"
    alpha_clip.inputs[1].default_value = 0.5

    nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex_node.outputs["Alpha"], alpha_clip.inputs[0])
    nt.links.new(alpha_clip.outputs["Value"], mix_shader.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix_shader.inputs[1])
    nt.links.new(bsdf.outputs["BSDF"], mix_shader.inputs[2])
    nt.links.new(mix_shader.outputs["Shader"], out.inputs["Surface"])

    # Keep DITHERED for exact hardware Z-buffer depth sorting across opaque and
    # overlapping cutout planes; zero-thickness duplicate faces are deduplicated
    # during mesh construction so opposite-normal quads never Z-fight to black.
    _set_surface_render_method(mat, "DITHERED")
    mat.use_backface_culling = False
    return mat


def _make_solid_material(
    name: str,
    color: tuple[float, float, float, float],
    roughness: float = 0.88,
    specular: float = 0.1,
    alpha: float = 1.0,
    emission_strength: float = 0.0,
) -> Any:
    mat = bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (350, 0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (50, 0)
    bsdf.inputs["Base Color"].default_value = color
    if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = roughness
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = specular
    if "Alpha" in bsdf.inputs:
        bsdf.inputs["Alpha"].default_value = alpha
    if emission_strength > 0.0 and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = color
        bsdf.inputs["Emission Strength"].default_value = emission_strength

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    if alpha < 1.0:
        _set_surface_render_method(mat, "BLENDED")
    else:
        _set_surface_render_method(mat, "DITHERED")
    mat.use_backface_culling = False
    return mat


def _create_box_obj(
    name: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    mat: Any,
    collection: Any,
) -> Any:
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x = v.co.x * size[0] + center[0]
        v.co.y = v.co.y * size[1] + center[1]
        v.co.z = v.co.z * size[2] + center[2]
    for f in bm.faces:
        f.smooth = False
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(mat)
    collection.objects.link(obj)
    return obj


def _build_steve_silhouette(
    base_pos_bl: tuple[float, float, float], collection: Any
) -> tuple[list[Any], tuple[tuple[float, float, float], tuple[float, float, float]]]:
    """Create translucent Minecraft Steve silhouette (1.8m = 28.8u tall).

    Standing upright with feet at base_pos_bl.z, facing -Y_bl (+Z_bb / South).
    Returns (objects, (min_bl, max_bl)).
    """
    cx, cy, cz = base_pos_bl
    s = 1.8 / 32.0  # 0.05625 Blender units per MC pixel (total height 32*s = 1.8m = 28.8u)
    mat = _make_solid_material(
        "Steve_Silhouette",
        (0.16, 0.58, 0.96, 1.0),
        roughness=0.65,
        specular=0.1,
        alpha=0.52,
        emission_strength=0.15,
    )
    parts = [
        # (name, offset_x, offset_y, bottom_z, sx, sy, sz)
        ("Steve_Leg_L", -2.0 * s, 0.0, 0.0, 4.0 * s, 4.0 * s, 12.0 * s),
        ("Steve_Leg_R", 2.0 * s, 0.0, 0.0, 4.0 * s, 4.0 * s, 12.0 * s),
        ("Steve_Torso", 0.0, 0.0, 12.0 * s, 8.0 * s, 4.0 * s, 12.0 * s),
        ("Steve_Arm_L", -6.0 * s, 0.0, 12.0 * s, 4.0 * s, 4.0 * s, 12.0 * s),
        ("Steve_Arm_R", 6.0 * s, 0.0, 12.0 * s, 4.0 * s, 4.0 * s, 12.0 * s),
        ("Steve_Head", 0.0, 0.0, 24.0 * s, 8.0 * s, 8.0 * s, 8.0 * s),
    ]
    objs = []
    for pname, ox, oy, bz, sx, sy, sz in parts:
        objs.append(
            _create_box_obj(pname, (cx + ox, cy + oy, cz + bz + 0.5 * sz), (sx, sy, sz), mat, collection)
        )
    smin = (cx - 8.0 * s, cy - 4.0 * s, cz)
    smax = (cx + 8.0 * s, cy + 4.0 * s, cz + 32.0 * s)
    return objs, (smin, smax)


def _look_at(cam_obj: Any, eye: tuple[float, float, float], target: tuple[float, float, float]) -> None:
    cam_obj.location = Vector(eye)
    direction = Vector(target) - Vector(eye)
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _create_sun(name: str, direction_from: tuple[float, float, float], energy: float, color: tuple[float, float, float], collection: Any) -> Any:
    ldata = bpy.data.lights.new(name=name, type="SUN")
    ldata.energy = energy
    ldata.color = color
    if hasattr(ldata, "angle"):
        ldata.angle = math.radians(2.5)
    lobj = bpy.data.objects.new(name=name, object_data=ldata)
    lobj.location = Vector(direction_from) * 10.0
    direction = Vector((0.0, 0.0, 0.0)) - Vector(direction_from)
    lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    collection.objects.link(lobj)
    return lobj


def _set_world_color(scene: Any, color: tuple[float, float, float], strength: float) -> None:
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("StudioWorld")
        scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (color[0], color[1], color[2], 1.0)
    bg.inputs["Strength"].default_value = strength
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def _run_inside_blender(args: argparse.Namespace) -> int:
    model_path = Path(args.model)
    work_dir = Path(args.work_dir)
    panel_size = int(args.panel_size)
    work_dir.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    if hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = 8
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.resolution_x = panel_size
    scene.render.resolution_y = panel_size
    scene.render.resolution_percentage = 100

    data = json.loads(model_path.read_text(encoding="utf-8"))
    res = data.get("resolution", {})
    res_w = float(res.get("width", 16) or 16)
    res_h = float(res.get("height", 16) or 16)

    # Decode & load textures
    tex_files: list[str | None] = []
    tex_mats: list[Any] = []
    tex_dims: list[tuple[int, int] | None] = []
    for idx, tex in enumerate(data.get("textures", [])):
        raw = _decode_texture_bytes(tex) if isinstance(tex, dict) else None
        if raw is None:
            tex_files.append(None)
            tex_mats.append(None)
            tex_dims.append(None)
            continue
        tpath = work_dir / f"atlas_{idx}.png"
        tpath.write_bytes(raw)
        img = bpy.data.images.load(str(tpath))
        img.pack()
        tex_files.append(str(tpath))
        tex_dims.append((int(img.size[0]), int(img.size[1])))
        tex_mats.append(_make_textured_material(f"TexMat_{idx}", img))

    fallback_mat = _make_solid_material("FallbackMat", (0.75, 0.75, 0.78, 1.0))

    model_col = bpy.data.collections.new("Model")
    studio_col = bpy.data.collections.new("Studio")
    diag_col = bpy.data.collections.new("DiagnosticWire")
    scene.collection.children.link(model_col)
    scene.collection.children.link(studio_col)
    scene.collection.children.link(diag_col)

    parent_groups, vis_map = _extract_hierarchy(data)
    model_objs: list[dict[str, Any]] = []
    group_color_map: dict[str, Any] = {}
    all_pts_bl: list[tuple[float, float, float]] = []

    for idx, el in enumerate(data.get("elements", [])):
        if not isinstance(el, dict):
            continue
        uid = el.get("uuid") if isinstance(el.get("uuid"), str) else f"__elem_{idx}"
        if not vis_map.get(uid, bool(el.get("visibility", True))):
            continue

        ancestors = parent_groups.get(uid, [])
        grp_label = str(ancestors[0].get("name", "root")) if ancestors else str(el.get("name", uid))

        parent_chain = [
            (
                tuple(float(v) for v in g.get("origin", [0.0, 0.0, 0.0])),
                _euler_zyx_3x3(g.get("rotation", [0.0, 0.0, 0.0])),
            )
            for g in ancestors
        ]
        el_orig = tuple(float(v) for v in el.get("origin", [0.0, 0.0, 0.0]))
        el_rot = _euler_zyx_3x3(el.get("rotation", [0.0, 0.0, 0.0]))
        full_chain = [(el_orig, el_rot)] + parent_chain

        el_type = el.get("type", "cube")
        verts_bl: list[tuple[float, float, float]] = []
        faces_idx: list[list[int]] = []
        face_uvs: list[list[tuple[float, float]]] = []
        face_tex_indices: list[int | None] = []

        if el_type == "cube":
            p_from = el.get("from", [0.0, 0.0, 0.0])
            p_to = el.get("to", [0.0, 0.0, 0.0])
            inflate = float(el.get("inflate", 0.0) or 0.0)
            dx_c = abs((float(p_to[0]) - float(p_from[0])) + 2.0 * inflate)
            dy_c = abs((float(p_to[1]) - float(p_from[1])) + 2.0 * inflate)
            dz_c = abs((float(p_to[2]) - float(p_from[2])) + 2.0 * inflate)
            collapsed_pairs: list[tuple[str, str]] = []
            if dx_c < 1e-4:
                collapsed_pairs.append(("east", "west"))
            if dy_c < 1e-4:
                collapsed_pairs.append(("up", "down"))
            if dz_c < 1e-4:
                collapsed_pairs.append(("south", "north"))
            faces_dict = el.get("faces", {})
            skip_faces: set[str] = set()
            if isinstance(faces_dict, dict):
                # On zero-thickness cutout planes, emit only ONE face of each opposing
                # pair: use_backface_culling=False renders both sides cleanly, whereas
                # emitting both opposite-normal coplanar quads causes exact Z-fighting
                # black pixels in both EEVEE (DITHERED) and Cycles.
                for primary_fn, secondary_fn in collapsed_pairs:
                    pf = faces_dict.get(primary_fn)
                    sf = faces_dict.get(secondary_fn)
                    if (
                        isinstance(pf, dict)
                        and pf.get("texture") is not None
                        and isinstance(sf, dict)
                        and sf.get("texture") is not None
                    ):
                        skip_faces.add(secondary_fn)
                for fname in CUBE_FACE_NAMES:
                    if fname in skip_faces:
                        continue
                    f = faces_dict.get(fname)
                    if not isinstance(f, dict) or f.get("texture") is None:
                        continue
                    local_corners = _cube_face_corners_local(p_from, p_to, inflate, fname)
                    world_bb = [_apply_chain_pt(c, full_chain) for c in local_corners]
                    if _vec_area_3d(world_bb) < 1e-6:
                        # Skip degenerate zero-area edge faces on 0-thickness cutout cubes
                        continue
                    bl_corners = [_bb_to_bl(p) for p in world_bb]
                    base_i = len(verts_bl)
                    verts_bl.extend(bl_corners)
                    all_pts_bl.extend(bl_corners)
                    faces_idx.append([base_i, base_i + 1, base_i + 2, base_i + 3])
                    uv_rect = f.get("uv", [0, 0, res_w, res_h])
                    rot_deg = int(f.get("rotation", 0) or 0)
                    face_uvs.append(_rotated_face_uvs(uv_rect, rot_deg, res_w, res_h))
                    tidx = f.get("texture")
                    face_tex_indices.append(tidx if isinstance(tidx, int) else None)

        elif el_type == "mesh":
            verts_dict = el.get("vertices", {})
            faces_dict = el.get("faces", {})
            if isinstance(verts_dict, dict) and isinstance(faces_dict, dict):
                world_map: dict[str, tuple[float, float, float]] = {}
                for vid, vrel in verts_dict.items():
                    rx, ry, rz = _apply_rot(
                        el_rot, (float(vrel[0]), float(vrel[1]), float(vrel[2]))
                    )
                    pt_after_mesh = (el_orig[0] + rx, el_orig[1] + ry, el_orig[2] + rz)
                    pt_world = _apply_chain_pt(pt_after_mesh, parent_chain)
                    world_map[vid] = pt_world

                for fid, f in faces_dict.items():
                    if not isinstance(f, dict) or f.get("texture") is None:
                        continue
                    fvids = f.get("vertices", [])
                    if not isinstance(fvids, list) or len(fvids) < 3:
                        continue
                    if any(v not in world_map for v in fvids):
                        continue
                    world_bb = [world_map[v] for v in fvids]
                    if _vec_area_3d(world_bb) < 1e-6:
                        continue
                    bl_corners = [_bb_to_bl(p) for p in world_bb]
                    base_i = len(verts_bl)
                    verts_bl.extend(bl_corners)
                    all_pts_bl.extend(bl_corners)
                    faces_idx.append([base_i + k for k in range(len(bl_corners))])
                    uv_map = f.get("uv", {})
                    uvs = []
                    for v in fvids:
                        uv_pair = uv_map.get(v, [0.0, 0.0]) if isinstance(uv_map, dict) else [0.0, 0.0]
                        uvs.append((float(uv_pair[0]) / res_w, 1.0 - float(uv_pair[1]) / res_h))
                    face_uvs.append(uvs)
                    tidx = f.get("texture")
                    face_tex_indices.append(tidx if isinstance(tidx, int) else None)

        if not faces_idx:
            continue

        obj_name = str(el.get("name", uid))
        mesh = bpy.data.meshes.new(obj_name)
        mesh.from_pydata(verts_bl, [], faces_idx)

        # Assign materials per face
        used_mat_slots: dict[int | None, int] = {}
        for fi, tidx in enumerate(face_tex_indices):
            valid_idx = tidx if (tidx is not None and 0 <= tidx < len(tex_mats) and tex_mats[tidx] is not None) else None
            if valid_idx not in used_mat_slots:
                mat_to_add = tex_mats[valid_idx] if valid_idx is not None else fallback_mat
                used_mat_slots[valid_idx] = len(mesh.materials)
                mesh.materials.append(mat_to_add)
            mesh.polygons[fi].material_index = used_mat_slots[valid_idx]
            mesh.polygons[fi].use_smooth = False

        # Assign exact UVs
        uv_layer = mesh.uv_layers.new(name="UVMap")
        for fi, poly in enumerate(mesh.polygons):
            uvs = face_uvs[fi]
            for li_offset, loop_idx in enumerate(poly.loop_indices):
                uv_layer.data[loop_idx].uv = uvs[li_offset]

        mesh.update()
        obj = bpy.data.objects.new(obj_name, mesh)
        model_col.objects.link(obj)

        if grp_label not in group_color_map:
            group_color_map[grp_label] = _make_solid_material(
                f"Diag_{len(group_color_map)}_{grp_label}",
                _distinct_color(len(group_color_map)),
                roughness=0.65,
                specular=0.1,
                emission_strength=0.18,
            )

        model_objs.append(
            {
                "obj": obj,
                "orig_mats": list(mesh.materials),
                "orig_mat_indices": [p.material_index for p in mesh.polygons],
                "diag_mat": group_color_map[grp_label],
            }
        )

    # Bounding box in Blender coordinates
    if all_pts_bl:
        bmin = Vector((min(p[0] for p in all_pts_bl), min(p[1] for p in all_pts_bl), min(p[2] for p in all_pts_bl)))
        bmax = Vector((max(p[0] for p in all_pts_bl), max(p[1] for p in all_pts_bl), max(p[2] for p in all_pts_bl)))
    else:
        bmin = Vector((-0.5, -0.5, 0.0))
        bmax = Vector((0.5, 0.5, 1.0))

    bsize = bmax - bmin
    bcenter = 0.5 * (bmin + bmax)
    max_dim = max(bsize.x, bsize.y, bsize.z, 0.5)
    radius = max(0.35, 0.5 * bsize.length)

    # Camera setup
    cam_data = bpy.data.cameras.new("StudioCam")
    cam_data.clip_start = 0.01
    cam_data.clip_end = max(100.0, max_dim * 40.0)
    cam_obj = bpy.data.objects.new("StudioCam", cam_data)
    studio_col.objects.link(cam_obj)
    scene.camera = cam_obj

    # Lights
    sun_warm = _create_sun("SunWarm", (-0.65, -0.75, 1.1), 2.1, (1.0, 0.96, 0.88), studio_col)
    sun_fill = _create_sun("SunFill", (0.8, 0.7, 0.55), 0.55, (0.82, 0.9, 1.0), studio_col)
    sun_back = _create_sun("SunBack", (0.0, 0.9, -0.2), 0.25, (0.95, 0.96, 1.0), studio_col)

    # Sand ground plane for P1 & P2 (at model min_z)
    ground_size = max(14.0, max_dim * 8.0)
    sand_mat = _make_solid_material("SandGround", (0.46, 0.36, 0.19, 1.0), roughness=0.95, specular=0.04)
    ground_obj = _create_box_obj(
        "SandGround",
        (bcenter.x, bcenter.y, bmin.z - 0.025),
        (ground_size, ground_size, 0.05),
        sand_mat,
        studio_col,
    )

    # Steve silhouette placed cleanly beside the model in P4 (along -Y_bl / +Z_bb Front side)
    steve_gap = max(0.42, bsize.y * 0.25)
    steve_pos = (bcenter.x, bmin.y - steve_gap - 0.25, bmin.z)
    steve_objs, (smin, smax) = _build_steve_silhouette(steve_pos, studio_col)
    for so in steve_objs:
        so.hide_render = True

    # Diagnostic wireframe copies (hidden until P8)
    wire_mat = _make_solid_material("WireDark", (0.04, 0.05, 0.07, 1.0), roughness=1.0, specular=0.0)
    wire_thickness = max(0.0035, max_dim * 0.004)
    for item in model_objs:
        src = item["obj"]
        wobj = bpy.data.objects.new(f"Wire_{src.name}", src.data.copy())
        wobj.data.materials.clear()
        wobj.data.materials.append(wire_mat)
        mod = wobj.modifiers.new("Wireframe", type="WIREFRAME")
        mod.thickness = wire_thickness
        mod.use_replace = True
        mod.use_even_offset = False
        mod.use_boundary = True
        diag_col.objects.link(wobj)
    diag_col.hide_render = True

    def set_studio_mode(mode: str) -> None:
        if mode == "sun":
            scene.render.film_transparent = False
            ground_obj.hide_render = False
            for so in steve_objs:
                so.hide_render = True
            diag_col.hide_render = True
            sun_warm.data.energy = 2.1
            sun_warm.data.color = (1.0, 0.96, 0.88)
            sun_fill.data.energy = 0.55
            sun_back.data.energy = 0.25
            _set_world_color(scene, (0.42, 0.62, 0.88), 0.65)
        elif mode == "ortho":
            scene.render.film_transparent = True
            ground_obj.hide_render = True
            diag_col.hide_render = True
            sun_warm.data.energy = 1.9
            sun_warm.data.color = (1.0, 1.0, 1.0)
            sun_fill.data.energy = 1.5
            sun_back.data.energy = 0.9
            _set_world_color(scene, (0.92, 0.93, 0.95), 0.75)
        elif mode == "bb":
            scene.render.film_transparent = True
            ground_obj.hide_render = True
            for so in steve_objs:
                so.hide_render = True
            diag_col.hide_render = True
            sun_warm.data.energy = 1.65
            sun_warm.data.color = (1.0, 1.0, 1.0)
            sun_fill.data.energy = 1.35
            sun_back.data.energy = 1.05
            _set_world_color(scene, (0.85, 0.87, 0.90), 0.85)
        elif mode == "diag":
            scene.render.film_transparent = False
            ground_obj.hide_render = True
            for so in steve_objs:
                so.hide_render = True
            diag_col.hide_render = False
            sun_warm.data.energy = 1.5
            sun_warm.data.color = (1.0, 1.0, 1.0)
            sun_fill.data.energy = 1.3
            sun_back.data.energy = 0.9
            _set_world_color(scene, (0.12, 0.14, 0.18), 1.0)

    def render_to(filename: str) -> str:
        out_path = str(work_dir / filename)
        scene.render.filepath = out_path
        bpy.ops.render.render(write_still=True)
        return filename

    persp_dist = max(2.2, radius * 3.15)
    cam_data.type = "PERSP"
    cam_data.lens = 45.0

    # P1 — 3/4 Front-Left (-X_bl, -Y_bl, +Z_bl)
    set_studio_mode("sun")
    p1_dir = Vector((-1.0, -1.05, 0.62)).normalized()
    _look_at(cam_obj, tuple(bcenter + p1_dir * persp_dist), tuple(bcenter))
    p1_file = render_to("p1_front_left.png")

    # P2 — 3/4 Rear-Right (+X_bl, +Y_bl, +Z_bl)
    p2_dir = Vector((1.0, 1.05, 0.62)).normalized()
    _look_at(cam_obj, tuple(bcenter + p2_dir * persp_dist), tuple(bcenter))
    p2_file = render_to("p2_rear_right.png")

    # Orthographic panels P3–P6
    set_studio_mode("ortho")
    cam_data.type = "ORTHO"
    ortho_dist = max(10.0, max_dim * 5.0)
    margin = 1.32

    def ortho_info(center_pt: tuple[float, float, float], right: tuple[float, float, float], up: tuple[float, float, float], scale: float, axis_h: str, axis_v: str) -> dict[str, Any]:
        u0 = center_pt[0] * right[0] + center_pt[1] * right[1] + center_pt[2] * right[2]
        v0 = center_pt[0] * up[0] + center_pt[1] * up[1] + center_pt[2] * up[2]
        return {
            "u0": u0,
            "v0": v0,
            "ortho_scale": scale,
            "axis_h": axis_h,
            "axis_v": axis_v,
        }

    # P3 — Ortho Front (from +Z_bb = -Y_bl looking toward +Y_bl)
    for so in steve_objs:
        so.hide_render = True
    p3_scale = max(bsize.x, bsize.z, 0.5) * margin
    cam_data.ortho_scale = p3_scale
    _look_at(cam_obj, (bcenter.x, bcenter.y - ortho_dist, bcenter.z), (bcenter.x, bcenter.y, bcenter.z))
    p3_file = render_to("p3_ortho_front.png")
    p3_meta = ortho_info((bcenter.x, bcenter.y, bcenter.z), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), p3_scale, "X", "Y")

    # P4 — Ortho Left (from -X_bl looking toward +X_bl) WITH Steve silhouette!
    for so in steve_objs:
        so.hide_render = False
    u_min_y = min(bmin.y, smin[1])
    u_max_y = max(bmax.y, smax[1])
    u_min_z = min(bmin.z, smin[2])
    u_max_z = max(bmax.z, smax[2])
    p4_cy = 0.5 * (u_min_y + u_max_y)
    p4_cz = 0.5 * (u_min_z + u_max_z)
    p4_scale = max(u_max_y - u_min_y, u_max_z - u_min_z, 0.5) * 1.24
    cam_data.ortho_scale = p4_scale
    _look_at(cam_obj, (bcenter.x - ortho_dist, p4_cy, p4_cz), (bcenter.x, p4_cy, p4_cz))
    p4_file = render_to("p4_ortho_left.png")
    p4_meta = ortho_info((bcenter.x, p4_cy, p4_cz), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), p4_scale, "+Z", "Y")
    for so in steve_objs:
        so.hide_render = True

    # P5 — Ortho Back (from -Z_bb = +Y_bl looking toward -Y_bl)
    p5_scale = max(bsize.x, bsize.z, 0.5) * margin
    cam_data.ortho_scale = p5_scale
    _look_at(cam_obj, (bcenter.x, bcenter.y + ortho_dist, bcenter.z), (bcenter.x, bcenter.y, bcenter.z))
    p5_file = render_to("p5_ortho_back.png")
    p5_meta = ortho_info((bcenter.x, bcenter.y, bcenter.z), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), p5_scale, "-X", "Y")

    # P6 — Ortho Top (from +Y_bb = +Z_bl looking down; North -Z_bb = +Y_bl at TOP, East +X at RIGHT)
    p6_scale = max(bsize.x, bsize.y, 0.5) * margin
    cam_data.ortho_scale = p6_scale
    cam_obj.location = Vector((bcenter.x, bcenter.y, bcenter.z + ortho_dist))
    cam_obj.rotation_euler = (0.0, 0.0, 0.0)
    p6_file = render_to("p6_ortho_top.png")
    p6_meta = ortho_info((bcenter.x, bcenter.y, bcenter.z), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), p6_scale, "E(+X)", "N(-Z)")

    # Optional Ortho Right (+X_bl looking toward -X_bl; right = forward x up = (0, 1, 0) = -Z_bb North)
    ortho_right_entry: dict[str, Any] | None = None
    if getattr(args, "ortho_right", False):
        r_scale = max(bsize.y, bsize.z, 0.5) * margin
        cam_data.ortho_scale = r_scale
        _look_at(cam_obj, (bcenter.x + ortho_dist, bcenter.y, bcenter.z), (bcenter.x, bcenter.y, bcenter.z))
        ortho_right_file = render_to("ortho_right.png")
        ortho_right_entry = {
            "file": ortho_right_file,
            "label": "Ortho Right (+X, 16u grid)",
            "kind": "ortho",
            "ortho": ortho_info((bcenter.x, bcenter.y, bcenter.z), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), r_scale, "-Z", "Y"),
        }

    # P7 — Blockbench Viewport (3/4 front-right, dark gray checkerboard composited by Pillow)
    set_studio_mode("bb")
    cam_data.type = "PERSP"
    cam_data.lens = 45.0
    p7_dir = Vector((0.95, -1.05, 0.58)).normalized()
    _look_at(cam_obj, tuple(bcenter + p7_dir * (persp_dist * 0.96)), tuple(bcenter))
    p7_file = render_to("p7_blockbench.png")

    # P8 — Diagnostic Wireframe (elevated 3/4 Rear-Right, distinct from P1 front-left)
    set_studio_mode("diag")
    for item in model_objs:
        mesh = item["obj"].data
        mesh.materials.clear()
        mesh.materials.append(item["diag_mat"])
        for poly in mesh.polygons:
            poly.material_index = 0
    p8_dir = Vector((1.0, 1.05, 0.78)).normalized()
    _look_at(cam_obj, tuple(bcenter + p8_dir * (persp_dist * 0.96)), tuple(bcenter))
    p8_file = render_to("p8_diag_wireframe.png")

    # Restore original materials for Closeup Sheet
    for item in model_objs:
        mesh = item["obj"].data
        mesh.materials.clear()
        for m in item["orig_mats"]:
            mesh.materials.append(m)
        for poly, midx in zip(mesh.polygons, item["orig_mat_indices"]):
            poly.material_index = midx
    set_studio_mode("bb")
    scene.render.film_transparent = False
    _set_world_color(scene, (0.20, 0.23, 0.28), 1.0)
    sun_warm.data.energy = 2.2
    sun_fill.data.energy = 1.35
    sun_back.data.energy = 0.85

    cam_data.type = "PERSP"
    cam_data.lens = 50.0
    crop_dist = max(0.85, radius * 1.95)
    crops = [
        (
            "c1_upper_front.png",
            "C1 — Upper Front",
            bcenter + Vector((0.0, -0.10 * bsize.y, 0.26 * bsize.z)),
            Vector((-0.45, -1.0, 0.28)).normalized(),
        ),
        (
            "c2_lower_front.png",
            "C2 — Lower Front / Base",
            bcenter + Vector((0.0, -0.10 * bsize.y, -0.26 * bsize.z)),
            Vector((0.45, -1.0, 0.22)).normalized(),
        ),
        (
            "c3_side_detail.png",
            "C3 — Side Profile Detail",
            bcenter + Vector((-0.12 * bsize.x, 0.0, 0.08 * bsize.z)),
            Vector((-1.0, -0.35, 0.26)).normalized(),
        ),
        (
            "c4_rear_detail.png",
            "C4 — Rear Detail",
            bcenter + Vector((0.0, 0.12 * bsize.y, 0.08 * bsize.z)),
            Vector((0.35, 1.0, 0.30)).normalized(),
        ),
    ]
    closeup_entries = []
    for fname, label, target, cdir in crops:
        _look_at(cam_obj, tuple(target + cdir * crop_dist), tuple(target))
        render_to(fname)
        closeup_entries.append({"file": fname, "label": label})

    manifest = {
        "panel_size": panel_size,
        "resolution": {"width": int(res_w), "height": int(res_h)},
        "bbox_bl": {
            "min": [round(float(x), 4) for x in bmin],
            "max": [round(float(x), 4) for x in bmax],
            "size_bb": [round(float(x * 16.0), 2) for x in bsize],
        },
        "turnaround": [
            {"file": p1_file, "label": "P1 — 3/4 Front-Left", "kind": "sun"},
            {"file": p2_file, "label": "P2 — 3/4 Rear-Right", "kind": "sun"},
            {"file": p3_file, "label": "P3 — Ortho Front (16u grid)", "kind": "ortho", "ortho": p3_meta},
            {"file": p4_file, "label": "P4 — Ortho Left + Steve (1.8m)", "kind": "ortho", "ortho": p4_meta},
            {"file": p5_file, "label": "P5 — Ortho Back (16u grid)", "kind": "ortho", "ortho": p5_meta},
            {"file": p6_file, "label": "P6 — Ortho Top (N up, E right)", "kind": "ortho", "ortho": p6_meta},
            {"file": p7_file, "label": "P7 — Blockbench Viewport", "kind": "checker"},
            {"file": p8_file, "label": "P8 — Diagnostic Wireframe (Rear-R)", "kind": "diag"},
        ],
        "closeups": closeup_entries,
        "atlases": [
            {"file": Path(fp).name, "width": dim[0], "height": dim[1]}
            for fp, dim in zip(tex_files, tex_dims)
            if fp is not None and dim is not None
        ],
    }
    if ortho_right_entry is not None:
        manifest["ortho_right"] = ortho_right_entry
    (work_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return 0


# ---------------------------------------------------------------------------
# Outer mode: Blender discovery & Pillow sheet compositing
# ---------------------------------------------------------------------------

def _parse_blender_version(path_str: str) -> tuple[int, ...]:
    match = re.search(r"Blender\s+(\d+(?:\.\d+)*)", path_str, re.IGNORECASE)
    if not match:
        return (0,)
    return tuple(int(p) for p in match.group(1).split("."))


def _find_blender_executable() -> str | None:
    on_path = shutil.which("blender")
    if on_path:
        return on_path
    candidates = glob.glob(r"C:\Program Files\Blender Foundation\Blender *\blender.exe")
    if not candidates:
        return None
    candidates.sort(key=_parse_blender_version, reverse=True)
    return candidates[0]


def _load_font(size: int) -> Any:
    from PIL import ImageFont

    for name in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "arial.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _draw_checkerboard(width: int, height: int, tile: int, c1: tuple[int, int, int], c2: tuple[int, int, int]) -> Any:
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (width, height), (*c1, 255))
    draw = ImageDraw.Draw(img)
    for y in range(0, height, tile):
        row = y // tile
        for x in range(0, width, tile):
            if ((x // tile) + row) % 2 == 1:
                draw.rectangle([x, y, x + tile - 1, y + tile - 1], fill=(*c2, 255))
    return img


def _draw_ortho_grid_bg(size: int, ortho: dict[str, Any]) -> Any:
    from PIL import Image, ImageDraw

    bg = Image.new("RGBA", (size, size), (206, 214, 224, 255))
    draw = ImageDraw.Draw(bg)

    scale = float(ortho["ortho_scale"])
    u0 = float(ortho["u0"])
    v0 = float(ortho["v0"])

    # Minor 8u (0.5m) lines when zoomed in closely
    if scale <= 4.5:
        u_start = math.floor((u0 - 0.5 * scale) * 2.0) / 2.0
        u_end = math.ceil((u0 + 0.5 * scale) * 2.0) / 2.0
        u = u_start
        while u <= u_end + 1e-6:
            if abs(u - round(u)) > 1e-4:
                px = int(round(((u - u0) / scale + 0.5) * size))
                if 0 <= px < size:
                    draw.line([(px, 0), (px, size)], fill=(192, 200, 212, 255), width=1)
            u += 0.5

        v_start = math.floor((v0 - 0.5 * scale) * 2.0) / 2.0
        v_end = math.ceil((v0 + 0.5 * scale) * 2.0) / 2.0
        v = v_start
        while v <= v_end + 1e-6:
            if abs(v - round(v)) > 1e-4:
                py = int(round((0.5 - (v - v0) / scale) * size))
                if 0 <= py < size:
                    draw.line([(0, py), (size, py)], fill=(192, 200, 212, 255), width=1)
            v += 0.5

    # Major 16u (1 block) grid lines
    ku_min = math.floor(u0 - 0.5 * scale)
    ku_max = math.ceil(u0 + 0.5 * scale)
    for k in range(ku_min, ku_max + 1):
        px = int(round(((k - u0) / scale + 0.5) * size))
        if 0 <= px < size:
            is_origin = k == 0
            draw.line(
                [(px, 0), (px, size)],
                fill=(108, 120, 136, 255) if is_origin else (164, 174, 188, 255),
                width=2 if is_origin else 1,
            )

    kv_min = math.floor(v0 - 0.5 * scale)
    kv_max = math.ceil(v0 + 0.5 * scale)
    for k in range(kv_min, kv_max + 1):
        py = int(round((0.5 - (k - v0) / scale) * size))
        if 0 <= py < size:
            is_origin = k == 0
            draw.line(
                [(0, py), (size, py)],
                fill=(108, 120, 136, 255) if is_origin else (164, 174, 188, 255),
                width=2 if is_origin else 1,
            )

    # Small scale badge in bottom-right showing 16u (1 block)
    px_per_block = size / scale
    if 18 <= px_per_block <= size * 0.6:
        x1 = size - 16
        x0 = max(16, int(round(x1 - px_per_block)))
        y_bar = size - 14
        draw.line([(x0, y_bar), (x1, y_bar)], fill=(45, 52, 64, 255), width=2)
        draw.line([(x0, y_bar - 4), (x0, y_bar + 4)], fill=(45, 52, 64, 255), width=2)
        draw.line([(x1, y_bar - 4), (x1, y_bar + 4)], fill=(45, 52, 64, 255), width=2)
        font_sm = _load_font(max(11, size // 38))
        draw.text((x0 + 4, y_bar - max(15, size // 32)), "16u (1m)", fill=(40, 48, 60, 255), font=font_sm)

    return bg


def _add_label_bar(panel: Any, label: str, bar_h: int) -> Any:
    from PIL import Image, ImageDraw

    w, h = panel.size
    canvas = Image.new("RGBA", (w, h + bar_h), (24, 28, 34, 255))
    canvas.paste(panel, (0, bar_h))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(max(13, int(bar_h * 0.48)))
    draw.text((12, max(4, (bar_h - int(bar_h * 0.54)) // 2)), label, fill=(238, 242, 248, 255), font=font)
    draw.rectangle([0, 0, w - 1, h + bar_h - 1], outline=(58, 64, 76, 255), width=1)
    return canvas


def _composite_sheets(work_dir: Path, out_dir: Path, prefix: str | None) -> list[Path]:
    from PIL import Image

    manifest = json.loads((work_dir / "manifest.json").read_text(encoding="utf-8"))
    panel_size = int(manifest["panel_size"])
    bar_h = max(28, panel_size // 14)
    gap = 6

    if prefix:
        turnaround_name = f"{prefix}_turnaround.png"
        closeup_name = f"{prefix}_closeup.png"
        atlas_name = f"{prefix}_atlas.png"
    else:
        turnaround_name = "turnaround_sheet.png"
        closeup_name = "closeup_sheet.png"
        atlas_name = "atlas_debug.png"

    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    # 1. Turnaround sheet (4 cols x 2 rows = 8 panels)
    labeled_turnaround = []
    for entry in manifest["turnaround"]:
        raw = Image.open(work_dir / entry["file"]).convert("RGBA")
        kind = entry.get("kind", "sun")
        if kind == "ortho":
            bg = _draw_ortho_grid_bg(panel_size, entry["ortho"])
            bg.alpha_composite(raw)
            comp = bg
        elif kind == "checker":
            bg = _draw_checkerboard(panel_size, panel_size, max(16, panel_size // 16), (45, 49, 56), (37, 40, 46))
            bg.alpha_composite(raw)
            comp = bg
        else:
            comp = raw
        labeled_turnaround.append(_add_label_bar(comp, entry["label"], bar_h))

    cell_w, cell_h = labeled_turnaround[0].size
    cols, rows = 4, 2
    t_sheet = Image.new(
        "RGBA",
        (cols * cell_w + (cols + 1) * gap, rows * cell_h + (rows + 1) * gap),
        (16, 18, 22, 255),
    )
    for idx, tile in enumerate(labeled_turnaround):
        c = idx % cols
        r = idx // cols
        t_sheet.paste(tile, (gap + c * (cell_w + gap), gap + r * (cell_h + gap)))

    t_path = out_dir / turnaround_name
    t_sheet.convert("RGB").save(t_path, format="PNG")
    outputs.append(t_path)

    # 2. Closeup sheet (2 cols x 2 rows = 4 panels)
    labeled_closeups = []
    for entry in manifest["closeups"]:
        raw = Image.open(work_dir / entry["file"]).convert("RGBA")
        labeled_closeups.append(_add_label_bar(raw, entry["label"], bar_h))

    c_cols, c_rows = 2, 2
    c_sheet = Image.new(
        "RGBA",
        (c_cols * cell_w + (c_cols + 1) * gap, c_rows * cell_h + (c_rows + 1) * gap),
        (16, 18, 22, 255),
    )
    for idx, tile in enumerate(labeled_closeups):
        c = idx % c_cols
        r = idx // c_cols
        c_sheet.paste(tile, (gap + c * (cell_w + gap), gap + r * (cell_h + gap)))

    c_path = out_dir / closeup_name
    c_sheet.convert("RGB").save(c_path, format="PNG")
    outputs.append(c_path)

    # 3. Atlas debug sheet (4x NEAREST upscale, bumped up if tiny)
    atlases = manifest.get("atlases", [])
    if atlases:
        tiles = []
        for entry in atlases:
            atlas = Image.open(work_dir / entry["file"]).convert("RGBA")
            w, h = atlas.size
            scale = 4
            if max(w, h) * scale < 256:
                scale = min(16, max(4, math.ceil(256 / max(w, h))))
            up_w, up_h = w * scale, h * scale
            checker = _draw_checkerboard(up_w, up_h, max(8, scale * 2), (52, 56, 64), (36, 40, 46))
            upscaled = atlas.resize((up_w, up_h), resample=Image.Resampling.NEAREST)
            checker.alpha_composite(upscaled)
            tiles.append(_add_label_bar(checker, f"Atlas {w}x{h} ({scale}x nearest)", max(28, bar_h)))

        total_w = sum(t.size[0] for t in tiles) + gap * (len(tiles) + 1)
        total_h = max(t.size[1] for t in tiles) + gap * 2
        a_sheet = Image.new("RGBA", (total_w, total_h), (16, 18, 22, 255))
        x_cursor = gap
        for t in tiles:
            a_sheet.paste(t, (x_cursor, gap))
            x_cursor += t.size[0] + gap
    else:
        a_sheet = _add_label_bar(Image.new("RGBA", (256, 256), (36, 40, 46, 255)), "No embedded atlas", 32)

    a_path = out_dir / atlas_name
    a_sheet.convert("RGB").save(a_path, format="PNG")
    outputs.append(a_path)

    # 4. Optional ortho right (+X) panel
    ortho_right_entry = manifest.get("ortho_right")
    if ortho_right_entry:
        raw = Image.open(work_dir / ortho_right_entry["file"]).convert("RGBA")
        bg = _draw_ortho_grid_bg(panel_size, ortho_right_entry["ortho"])
        bg.alpha_composite(raw)
        comp = _add_label_bar(bg, ortho_right_entry["label"], bar_h)
        r_path = out_dir / (f"{prefix}_ortho_right.png" if prefix else "ortho_right.png")
        comp.convert("RGB").save(r_path, format="PNG")
        outputs.append(r_path)

    return outputs


def _run_outer(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Render diagnostic sheets for a .bbmodel file.")
    parser.add_argument("model", help="Path to .bbmodel file")
    parser.add_argument("--out-dir", required=True, help="Directory to write output PNG sheets")
    parser.add_argument("--prefix", default=None, help="Optional output filename prefix")
    parser.add_argument("--panel-size", type=int, default=512, help="Square panel size in pixels (default: 512)")
    parser.add_argument(
        "--ortho-right",
        action="store_true",
        default=False,
        help="Also save an orthographic +X right-side view (ortho_right.png)",
    )
    args = parser.parse_args(argv)

    model_path = Path(args.model).resolve()
    if not model_path.is_file():
        print(f"Error: model file not found: {model_path}", file=sys.stderr)
        return 1

    blender_exe = _find_blender_executable()
    if not blender_exe:
        print(
            "Error: Blender executable not found on PATH or under "
            r"'C:\Program Files\Blender Foundation\Blender *\blender.exe'.",
            file=sys.stderr,
        )
        return 1

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="mc_render_studio_") as tmp_dir:
        cmd = [
            blender_exe,
            "--background",
            "--factory-startup",
            "--python",
            str(Path(__file__).resolve()),
            "--",
            "--model",
            str(model_path),
            "--work-dir",
            tmp_dir,
            "--panel-size",
            str(args.panel_size),
        ]
        if args.ortho_right:
            cmd.append("--ortho-right")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"Blender failed with exit code {proc.returncode}", file=sys.stderr)
            if proc.stdout:
                print("--- Blender stdout ---", file=sys.stderr)
                print(proc.stdout[-4000:], file=sys.stderr)
            if proc.stderr:
                print("--- Blender stderr ---", file=sys.stderr)
                print(proc.stderr[-4000:], file=sys.stderr)
            return proc.returncode or 1

        manifest_file = Path(tmp_dir) / "manifest.json"
        if not manifest_file.is_file():
            print("Error: Blender exited cleanly but did not produce manifest.json", file=sys.stderr)
            if proc.stderr:
                print(proc.stderr[-2000:], file=sys.stderr)
            return 1

        outputs = _composite_sheets(Path(tmp_dir), out_dir, args.prefix)

    missing = [p for p in outputs if not p.is_file() or p.stat().st_size == 0]
    if missing:
        print(f"Error: expected output PNG(s) missing or empty: {missing}", file=sys.stderr)
        return 1

    for p in outputs:
        print(str(p))
    return 0


def main() -> int:
    if IN_BLENDER:
        argv = sys.argv
        if "--" in argv:
            inner_argv = argv[argv.index("--") + 1 :]
        else:
            inner_argv = []
        parser = argparse.ArgumentParser()
        parser.add_argument("--model", required=True)
        parser.add_argument("--work-dir", required=True)
        parser.add_argument("--panel-size", type=int, default=512)
        parser.add_argument(
            "--ortho-right",
            action="store_true",
            default=False,
            help="Also save an orthographic +X right-side view (ortho_right.png)",
        )
        args = parser.parse_args(inner_argv)
        return _run_inside_blender(args)
    return _run_outer(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
