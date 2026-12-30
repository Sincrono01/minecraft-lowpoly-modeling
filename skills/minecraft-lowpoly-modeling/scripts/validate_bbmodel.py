#!/usr/bin/env python3
"""Validate Blockbench (.bbmodel) files for geometry, UVs, textures, and hierarchy integrity.

Pure Python + NumPy + Pillow (no Blender dependency).

CLI usage:
    python validate_bbmodel.py <model.bbmodel> [--summary] [--profile free|cube_only]
        [--expected-density FLOAT] [--expected-size X,Y,Z] [--json-out PATH]
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

# Keywords indicating an intentionally zero-thickness alpha-cutout plane
CUTOUT_KEYWORDS = (
    "alpha",
    "cutout",
    "leaf",
    "leaves",
    "foliage",
    "curtain",
    "drape",
    "plane",
    "wire",
    "billboard",
    "petal",
    "feather",
    "banner",
    "cloth",
    "canopy",
    "frond",
    "vine",
    "fern",
    "grass",
)

CUBE_FACE_NAMES = ("north", "east", "south", "west", "up", "down")


def euler_zyx_matrix(rot_deg: list[float] | tuple[float, float, float] | np.ndarray) -> np.ndarray:
    """Return 3x3 rotation matrix for Euler ZYX degrees: R = Rz(rz) @ Ry(ry) @ Rx(rx)."""
    rx, ry, rz = (math.radians(float(v)) for v in rot_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    r_x = np.array(
        [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64
    )
    r_y = np.array(
        [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64
    )
    r_z = np.array(
        [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    return r_z @ r_y @ r_x


def _cube_face_corners_local(
    p_from: np.ndarray, p_to: np.ndarray, inflate: float, face_name: str
) -> list[np.ndarray]:
    """Return [TL, BL, BR, TR] corners (outward CCW) for a cube face in local BB coords."""
    x0, y0, z0 = float(p_from[0] - inflate), float(p_from[1] - inflate), float(p_from[2] - inflate)
    x1, y1, z1 = float(p_to[0] + inflate), float(p_to[1] + inflate), float(p_to[2] + inflate)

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
        raise ValueError(f"Unknown cube face name: {face_name}")

    return [np.array(c, dtype=np.float64) for c in (tl, bl, br, tr)]


def _apply_transform_chain(
    points: np.ndarray, chain: list[tuple[np.ndarray, np.ndarray]]
) -> np.ndarray:
    """Apply list of (origin, R) transforms innermost-to-outermost to Nx3 points."""
    pts = np.array(points, dtype=np.float64, copy=True)
    for origin, rot_m in chain:
        pts = origin + (pts - origin) @ rot_m.T
    return pts


def _build_groups_lookup(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Build UUID -> group dict lookup from top-level `groups` (Blockbench v5.0)."""
    lookup: dict[str, dict[str, Any]] = {}
    groups = data.get("groups")
    if isinstance(groups, list):
        for g in groups:
            if isinstance(g, dict) and isinstance(g.get("uuid"), str):
                lookup[g["uuid"]] = g
    elif isinstance(groups, dict):
        for k, g in groups.items():
            if isinstance(g, dict):
                uid = g.get("uuid") if isinstance(g.get("uuid"), str) else k
                lookup[uid] = g
    return lookup


def _extract_hierarchy(
    data: dict[str, Any],
) -> tuple[
    dict[str, list[dict[str, Any]]],
    dict[str, bool],
    list[dict[str, Any]],
    list[str],
]:
    """Walk outliner and return:
    - parent_groups_by_elem_uuid: innermost-to-outermost list of group dicts
    - visible_by_elem_uuid: effective visibility considering ancestor groups
    - outliner_errors: list of structured error dicts
    - group_uuids_seen: list of encountered group UUIDs (for uniqueness checks)
    """
    elements_by_uuid: dict[str, dict[str, Any]] = {}
    for el in data.get("elements", []):
        if isinstance(el, dict) and isinstance(el.get("uuid"), str):
            elements_by_uuid[el["uuid"]] = el

    groups_lookup = _build_groups_lookup(data)
    parent_groups_by_elem: dict[str, list[dict[str, Any]]] = {}
    visible_by_elem: dict[str, bool] = {}
    errors: list[dict[str, Any]] = []
    seen_group_uuids: list[str] = []
    visited_group_refs: set[str] = set()

    def walk(nodes: Any, ancestors_outer_to_inner: list[dict[str, Any]], parent_vis: bool) -> None:
        if not isinstance(nodes, list):
            return
        for node in nodes:
            if isinstance(node, str):
                if node in elements_by_uuid:
                    el = elements_by_uuid[node]
                    el_vis = bool(el.get("visibility", True))
                    parent_groups_by_elem[node] = list(reversed(ancestors_outer_to_inner))
                    visible_by_elem[node] = parent_vis and el_vis
                elif node in groups_lookup:
                    if node in visited_group_refs:
                        continue
                    visited_group_refs.add(node)
                    grp = groups_lookup[node]
                    seen_group_uuids.append(node)
                    grp_vis = parent_vis and bool(grp.get("visibility", True))
                    children = grp.get("children", [])
                    walk(children, ancestors_outer_to_inner + [grp], grp_vis)
                else:
                    errors.append(
                        {
                            "check": "outliner",
                            "severity": "error",
                            "message": f"Dangling outliner UUID: {node}",
                            "uuid": node,
                        }
                    )
            elif isinstance(node, dict):
                uid = node.get("uuid")
                if isinstance(uid, str):
                    seen_group_uuids.append(uid)
                grp_vis = parent_vis and bool(node.get("visibility", True))
                children = node.get("children", [])
                walk(children, ancestors_outer_to_inner + [node], grp_vis)
            else:
                errors.append(
                    {
                        "check": "outliner",
                        "severity": "error",
                        "message": f"Invalid outliner node type: {type(node).__name__}",
                    }
                )

    walk(data.get("outliner", []), [], True)

    # Also ensure top-level elements absent from outliner keep their own visibility
    for uid, el in elements_by_uuid.items():
        if uid not in parent_groups_by_elem:
            parent_groups_by_elem[uid] = []
            visible_by_elem[uid] = bool(el.get("visibility", True))

    return parent_groups_by_elem, visible_by_elem, errors, seen_group_uuids


def _polygon_area_3d(pts: np.ndarray) -> float:
    """Return area of planar 3D polygon (Nx3) using triangle fan."""
    if len(pts) < 3:
        return 0.0
    p0 = pts[0]
    total = np.zeros(3, dtype=np.float64)
    for i in range(1, len(pts) - 1):
        total += np.cross(pts[i] - p0, pts[i + 1] - p0)
    return 0.5 * float(np.linalg.norm(total))


def _polygon_normal_3d(pts: np.ndarray) -> np.ndarray | None:
    """Return unit outward normal using Newell's method, or None if degenerate."""
    n = len(pts)
    if n < 3:
        return None
    normal = np.zeros(3, dtype=np.float64)
    for i in range(n):
        p0 = pts[i]
        p1 = pts[(i + 1) % n]
        normal[0] += (p0[1] - p1[1]) * (p0[2] + p1[2])
        normal[1] += (p0[2] - p1[2]) * (p0[0] + p1[0])
        normal[2] += (p0[0] - p1[0]) * (p0[1] + p1[1])
    norm = float(np.linalg.norm(normal))
    if norm < 1e-10:
        return None
    return normal / norm


def _make_plane_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build orthonormal (u, v) axes perpendicular to unit normal."""
    ref = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(normal, ref)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    v /= np.linalg.norm(v)
    return u, v


def _polygon_area_2d_signed(poly: list[tuple[float, float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return 0.5 * s


def _ensure_ccw_2d(poly: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if _polygon_area_2d_signed(poly) < 0.0:
        return list(reversed(poly))
    return list(poly)


def _sutherland_hodgman_clip(
    subject: list[tuple[float, float]], clip: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Clip 2D convex polygon `subject` against CCW convex polygon `clip`."""
    output = _ensure_ccw_2d(subject)
    clip_ccw = _ensure_ccw_2d(clip)
    if len(output) < 3 or len(clip_ccw) < 3:
        return []

    def is_inside(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> bool:
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-9

    def intersect(
        s: tuple[float, float],
        e: tuple[float, float],
        a: tuple[float, float],
        b: tuple[float, float],
    ) -> tuple[float, float]:
        dcx, dcy = a[0] - b[0], a[1] - b[1]
        dpx, dpy = s[0] - e[0], s[1] - e[1]
        n1 = a[0] * b[1] - a[1] * b[0]
        n2 = s[0] * e[1] - s[1] * e[0]
        denom = dcx * dpy - dcy * dpx
        if abs(denom) < 1e-12:
            return e
        x = (n1 * dpx - n2 * dcx) / denom
        y = (n1 * dpy - n2 * dcy) / denom
        return (x, y)

    for i in range(len(clip_ccw)):
        a = clip_ccw[i]
        b = clip_ccw[(i + 1) % len(clip_ccw)]
        input_list = output
        output = []
        if not input_list:
            break
        s = input_list[-1]
        for e in input_list:
            if is_inside(e, a, b):
                if not is_inside(s, a, b):
                    output.append(intersect(s, e, a, b))
                output.append(e)
            elif is_inside(s, a, b):
                output.append(intersect(s, e, a, b))
            s = e
    return output


def _triangulate_face_2d(poly: list[tuple[float, float]]) -> list[list[tuple[float, float]]]:
    """Fan-triangulate a polygon into triangles (good for quads and convex faces)."""
    if len(poly) < 3:
        return []
    if len(poly) == 3:
        return [poly]
    return [[poly[0], poly[i], poly[i + 1]] for i in range(1, len(poly) - 1)]


def _polygon_overlap_area_2d(
    poly_a: list[tuple[float, float]], poly_b: list[tuple[float, float]]
) -> float:
    """Return total overlap area between two 2D polygons."""
    tris_a = _triangulate_face_2d(poly_a)
    tris_b = _triangulate_face_2d(poly_b)
    total = 0.0
    for ta in tris_a:
        if abs(_polygon_area_2d_signed(ta)) < 1e-9:
            continue
        for tb in tris_b:
            if abs(_polygon_area_2d_signed(tb)) < 1e-9:
                continue
            clipped = _sutherland_hodgman_clip(ta, tb)
            if len(clipped) >= 3:
                total += abs(_polygon_area_2d_signed(clipped))
    return total


def _decode_textures(data: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Decode embedded base64 PNG textures. Returns (decoded_list, errors)."""
    textures = data.get("textures", [])
    decoded: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    if not isinstance(textures, list):
        errors.append(
            {
                "check": "textures",
                "severity": "error",
                "message": "`textures` must be a list",
            }
        )
        return decoded, errors

    for idx, tex in enumerate(textures):
        if not isinstance(tex, dict):
            errors.append(
                {
                    "check": "textures",
                    "severity": "error",
                    "message": f"Texture at index {idx} is not an object",
                }
            )
            decoded.append({"index": idx, "image": None, "rgba": None})
            continue

        src = tex.get("source", "")
        if not isinstance(src, str) or not src:
            errors.append(
                {
                    "check": "textures",
                    "severity": "error",
                    "message": f"Texture {idx} ({tex.get('name', 'unnamed')}) missing `source`",
                }
            )
            decoded.append({"index": idx, "image": None, "rgba": None})
            continue

        b64_part = src
        if src.startswith("data:"):
            if "," not in src:
                errors.append(
                    {
                        "check": "textures",
                        "severity": "error",
                        "message": f"Texture {idx} has malformed data URI",
                    }
                )
                decoded.append({"index": idx, "image": None, "rgba": None})
                continue
            header, b64_part = src.split(",", 1)
            if "image/png" not in header.lower():
                errors.append(
                    {
                        "check": "textures",
                        "severity": "error",
                        "message": f"Texture {idx} is not PNG data URI ({header})",
                    }
                )

        try:
            raw = base64.b64decode(b64_part, validate=False)
            img = Image.open(io.BytesIO(raw))
            img.load()
            rgba = np.array(img.convert("RGBA"), dtype=np.uint8)
            decoded.append(
                {
                    "index": idx,
                    "name": tex.get("name", f"texture_{idx}"),
                    "width": rgba.shape[1],
                    "height": rgba.shape[0],
                    "image": img.convert("RGBA"),
                    "rgba": rgba,
                }
            )
        except Exception as exc:
            errors.append(
                {
                    "check": "textures",
                    "severity": "error",
                    "message": f"Texture {idx} ({tex.get('name', 'unnamed')}) failed PNG decode: {exc}",
                }
            )
            decoded.append({"index": idx, "image": None, "rgba": None})

    return decoded, errors


def _cube_face_has_alpha_zero(
    face: dict[str, Any],
    textures: list[dict[str, Any]],
    res_w: float,
    res_h: float,
) -> bool:
    tex_idx = face.get("texture")
    if not isinstance(tex_idx, int) or tex_idx < 0 or tex_idx >= len(textures):
        return False
    rgba = textures[tex_idx].get("rgba")
    if rgba is None:
        return False
    uv = face.get("uv")
    if not (isinstance(uv, list) and len(uv) == 4):
        return False
    h, w, _ = rgba.shape
    sx, sy = w / res_w, h / res_h
    x0 = max(0, min(w, int(math.floor(min(uv[0], uv[2]) * sx))))
    x1 = max(0, min(w, int(math.ceil(max(uv[0], uv[2]) * sx))))
    y0 = max(0, min(h, int(math.floor(min(uv[1], uv[3]) * sy))))
    y1 = max(0, min(h, int(math.ceil(max(uv[1], uv[3]) * sy))))
    if x1 <= x0 or y1 <= y0:
        return False
    patch = rgba[y0:y1, x0:x1, 3]
    return bool(np.any(patch == 0))


def collect_elements_with_transforms(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect elements enriched with world transform chains, ancestor names, and faces.

    Also usable by external scripts and pytest tests.
    """
    parent_groups, visible_map, _, _ = _extract_hierarchy(data)
    records: list[dict[str, Any]] = []

    for idx, el in enumerate(data.get("elements", [])):
        if not isinstance(el, dict):
            continue
        uid = el.get("uuid") if isinstance(el.get("uuid"), str) else f"__elem_{idx}"
        name = el.get("name", uid)
        el_type = el.get("type", "cube")
        is_vis = visible_map.get(uid, bool(el.get("visibility", True)))
        ancestors = parent_groups.get(uid, [])
        ancestor_names = [str(g.get("name", "")) for g in ancestors]

        # Build chain of (origin, R) transforms for parent groups (innermost -> outermost)
        parent_chain: list[tuple[np.ndarray, np.ndarray]] = []
        for g in ancestors:
            g_orig = np.array(g.get("origin", [0.0, 0.0, 0.0]), dtype=np.float64)
            g_rot = euler_zyx_matrix(g.get("rotation", [0.0, 0.0, 0.0]))
            parent_chain.append((g_orig, g_rot))

        el_orig = np.array(el.get("origin", [0.0, 0.0, 0.0]), dtype=np.float64)
        el_rot = euler_zyx_matrix(el.get("rotation", [0.0, 0.0, 0.0]))
        full_chain = [(el_orig, el_rot)] + parent_chain

        rec: dict[str, Any] = {
            "uuid": uid,
            "name": name,
            "type": el_type,
            "visible": is_vis,
            "raw": el,
            "ancestor_names": ancestor_names,
            "parent_chain": parent_chain,
            "full_chain": full_chain,
            "world_vertices": np.zeros((0, 3), dtype=np.float64),
            "faces": [],
            "obb": None,  # For cubes: (center, axes_3x3_cols, half_extents)
        }

        if el_type == "cube":
            p_from = np.array(el.get("from", [0.0, 0.0, 0.0]), dtype=np.float64)
            p_to = np.array(el.get("to", [0.0, 0.0, 0.0]), dtype=np.float64)
            inflate = float(el.get("inflate", 0.0) or 0.0)
            x0, y0, z0 = p_from - inflate
            x1, y1, z1 = p_to + inflate

            local_corners = np.array(
                [
                    [x0, y0, z0],
                    [x1, y0, z0],
                    [x0, y1, z0],
                    [x1, y1, z0],
                    [x0, y0, z1],
                    [x1, y0, z1],
                    [x0, y1, z1],
                    [x1, y1, z1],
                ],
                dtype=np.float64,
            )
            world_corners = _apply_transform_chain(local_corners, full_chain)
            rec["world_vertices"] = world_corners

            # OBB representation (exact for any rotation chain)
            local_center = 0.5 * (np.array([x0, y0, z0]) + np.array([x1, y1, z1]))
            half_ext = 0.5 * np.abs(np.array([x1 - x0, y1 - y0, z1 - z0]))
            world_center = _apply_transform_chain(local_center[None, :], full_chain)[0]
            rot_total = np.eye(3, dtype=np.float64)
            for _, r_m in full_chain:
                rot_total = r_m @ rot_total
            rec["obb"] = (world_center, rot_total, half_ext)

            faces_dict = el.get("faces", {})
            if isinstance(faces_dict, dict):
                for fname in CUBE_FACE_NAMES:
                    f = faces_dict.get(fname)
                    if not isinstance(f, dict) or f.get("texture") is None:
                        continue
                    local_pts = np.stack(
                        _cube_face_corners_local(p_from, p_to, inflate, fname), axis=0
                    )
                    world_pts = _apply_transform_chain(local_pts, full_chain)
                    area = _polygon_area_3d(world_pts)
                    rec["faces"].append(
                        {
                            "face_key": fname,
                            "elem_uuid": uid,
                            "elem_name": name,
                            "elem_type": "cube",
                            "points": world_pts,
                            "area": area,
                            "normal": _polygon_normal_3d(world_pts),
                            "raw_face": f,
                        }
                    )

        elif el_type == "mesh":
            verts_dict = el.get("vertices", {})
            if isinstance(verts_dict, dict) and verts_dict:
                vids = list(verts_dict.keys())
                local_rel = np.array([verts_dict[v] for v in vids], dtype=np.float64)
                # Mesh vertices are relative to mesh.origin
                after_mesh = el_orig + local_rel @ el_rot.T
                world_verts = _apply_transform_chain(after_mesh, parent_chain)
                world_map = {vid: world_verts[i] for i, vid in enumerate(vids)}
                rec["world_vertices"] = world_verts

                faces_dict = el.get("faces", {})
                if isinstance(faces_dict, dict):
                    for fid, f in faces_dict.items():
                        if not isinstance(f, dict) or f.get("texture") is None:
                            continue
                        fvids = f.get("vertices", [])
                        if not isinstance(fvids, list) or len(fvids) < 3:
                            continue
                        if any(v not in world_map for v in fvids):
                            continue
                        world_pts = np.stack([world_map[v] for v in fvids], axis=0)
                        area = _polygon_area_3d(world_pts)
                        rec["faces"].append(
                            {
                                "face_key": str(fid),
                                "elem_uuid": uid,
                                "elem_name": name,
                                "elem_type": "mesh",
                                "points": world_pts,
                                "area": area,
                                "normal": _polygon_normal_3d(world_pts),
                                "raw_face": f,
                            }
                        )

        records.append(rec)

    return records


def detect_z_fighting(
    elements: list[dict[str, Any]],
    dist_tol: float = 0.004,
    min_overlap_area: float = 0.01,
    normal_dot_tol: float = 0.995,
) -> list[dict[str, Any]]:
    """Detect coplanar overlapping textured faces from different elements.

    Accepts either enriched element records from `collect_elements_with_transforms`
    or raw `.bbmodel` element dicts (which will be transformed assuming no parent groups).
    """
    if elements and "world_vertices" not in elements[0]:
        elements = collect_elements_with_transforms(
            {"elements": elements, "outliner": [], "groups": []}
        )

    face_entries: list[dict[str, Any]] = []
    for rec in elements:
        if not rec.get("visible", True):
            continue
        for f in rec.get("faces", []):
            if f["area"] < 1e-5 or f["normal"] is None:
                continue
            pts = f["points"]
            aabb_min = pts.min(axis=0)
            aabb_max = pts.max(axis=0)
            centroid = pts.mean(axis=0)
            face_entries.append(
                {
                    "elem_uuid": f["elem_uuid"],
                    "elem_name": f["elem_name"],
                    "face_key": f["face_key"],
                    "points": pts,
                    "normal": f["normal"],
                    "centroid": centroid,
                    "aabb_min": aabb_min - dist_tol,
                    "aabb_max": aabb_max + dist_tol,
                }
            )

    issues: list[dict[str, Any]] = []
    n = len(face_entries)
    for i in range(n):
        fa = face_entries[i]
        a_min = fa["aabb_min"]
        a_max = fa["aabb_max"]
        na = fa["normal"]
        ca = fa["centroid"]
        for j in range(i + 1, n):
            fb = face_entries[j]
            if fa["elem_uuid"] == fb["elem_uuid"]:
                continue
            b_min = fb["aabb_min"]
            b_max = fb["aabb_max"]
            # Fast AABB overlap check
            if (
                a_max[0] < b_min[0]
                or b_max[0] < a_min[0]
                or a_max[1] < b_min[1]
                or b_max[1] < a_min[1]
                or a_max[2] < b_min[2]
                or b_max[2] < a_min[2]
            ):
                continue

            ndot = float(abs(np.dot(na, fb["normal"])))
            if ndot <= normal_dot_tol:
                continue

            dist = float(abs(np.dot(na, fb["centroid"] - ca)))
            if dist >= dist_tol:
                continue

            u, v = _make_plane_basis(na)
            rel_a = fa["points"] - ca
            rel_b = fb["points"] - ca
            poly_a = [(float(np.dot(p, u)), float(np.dot(p, v))) for p in rel_a]
            poly_b = [(float(np.dot(p, u)), float(np.dot(p, v))) for p in rel_b]

            overlap = _polygon_overlap_area_2d(poly_a, poly_b)
            if overlap > min_overlap_area:
                issues.append(
                    {
                        "check": "z_fighting",
                        "severity": "error",
                        "element_a": fa["elem_name"],
                        "element_b": fb["elem_name"],
                        "uuid_a": fa["elem_uuid"],
                        "uuid_b": fb["elem_uuid"],
                        "face_a": fa["face_key"],
                        "face_b": fb["face_key"],
                        "distance": round(dist, 6),
                        "overlap_area": round(overlap, 4),
                        "normal_dot": round(ndot, 6),
                        "message": (
                            f"Z-fighting between {fa['elem_name']}.{fa['face_key']} and "
                            f"{fb['elem_name']}.{fb['face_key']} "
                            f"(dist={dist:.5f}u, overlap={overlap:.3f}u^2)"
                        ),
                    }
                )
    return issues


def _sample_element_points(rec: dict[str, Any]) -> np.ndarray:
    """Generate surface sample points for accurate proximity checks on rotated/thin parts."""
    if rec["type"] == "cube" and rec["obb"] is not None:
        center, rot, half = rec["obb"]
        # 8 corners + 12 edge midpoints + 6 face centers + center = 27 points
        vals = (-1.0, 0.0, 1.0)
        grid = np.array([[x, y, z] for x in vals for y in vals for z in vals], dtype=np.float64)
        local_pts = grid * half
        return center + local_pts @ rot.T
    pts = rec.get("world_vertices", np.zeros((0, 3)))
    if len(pts) == 0:
        return pts
    extras = [pts]
    for f in rec.get("faces", []):
        if len(f["points"]) >= 3:
            extras.append(f["points"].mean(axis=0, keepdims=True))
    return np.vstack(extras)


def _point_to_obb_distance(
    pts: np.ndarray, center: np.ndarray, rot: np.ndarray, half: np.ndarray
) -> float:
    """Minimum Euclidean distance from any point in Nx3 array to oriented bounding box."""
    if len(pts) == 0:
        return float("inf")
    local = (pts - center) @ rot  # inverse rotation since rot is orthonormal
    delta = np.maximum(np.abs(local) - half, 0.0)
    dists = np.linalg.norm(delta, axis=1)
    return float(dists.min())


def _segment_to_segment_distance(
    p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray
) -> float:
    """Closest distance between two 3D line segments [p1,q1] and [p2,q2]."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = float(np.dot(d1, d1))
    e = float(np.dot(d2, d2))
    f = float(np.dot(d2, r))
    eps = 1e-12

    if a <= eps and e <= eps:
        return float(np.linalg.norm(r))
    if a <= eps:
        s = 0.0
        t = max(0.0, min(1.0, f / e))
    else:
        c = float(np.dot(d1, r))
        if e <= eps:
            t = 0.0
            s = max(0.0, min(1.0, -c / a))
        else:
            b = float(np.dot(d1, d2))
            denom = a * e - b * b
            if denom > eps:
                s = max(0.0, min(1.0, (b * f - c * e) / denom))
            else:
                s = 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = max(0.0, min(1.0, -c / a))
            elif t > 1.0:
                t = 1.0
                s = max(0.0, min(1.0, (b - c) / a))

    cp1 = p1 + d1 * s
    cp2 = p2 + d2 * t
    return float(np.linalg.norm(cp1 - cp2))


def _obb_edges(center: np.ndarray, rot: np.ndarray, half: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    signs = [
        (-1, -1, -1), (1, -1, -1), (-1, 1, -1), (1, 1, -1),
        (-1, -1, 1),  (1, -1, 1),  (-1, 1, 1),  (1, 1, 1),
    ]
    c = [center + (np.array(s, dtype=np.float64) * half) @ rot.T for s in signs]
    idx_pairs = [
        (0, 1), (2, 3), (4, 5), (6, 7),
        (0, 2), (1, 3), (4, 6), (5, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    return [(c[a], c[b]) for a, b in idx_pairs]


def _point_to_triangle_distance(
    p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> float:
    """Return minimum Euclidean distance from 3D point p to triangle (a, b, c) (Ericson)."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return float(np.linalg.norm(p - a))

    bp = p - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return float(np.linalg.norm(p - b))

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        return float(np.linalg.norm(p - (a + v * ab)))

    cp = p - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return float(np.linalg.norm(p - c))

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        return float(np.linalg.norm(p - (a + w * ac)))

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return float(np.linalg.norm(p - (b + w * (c - b))))

    denom = va + vb + vc
    if abs(denom) < 1e-20:
        return min(
            _segment_to_segment_distance(p, p, a, b),
            _segment_to_segment_distance(p, p, b, c),
            _segment_to_segment_distance(p, p, c, a),
        )
    inv = 1.0 / denom
    v = vb * inv
    w = vc * inv
    return float(np.linalg.norm(p - (a + ab * v + ac * w)))


def _segment_intersects_aabb(
    p0: np.ndarray, p1: np.ndarray, half_ext: np.ndarray
) -> bool:
    """Slab test for segment [p0, p1] intersecting centered AABB [-half_ext, +half_ext]."""
    d = p1 - p0
    tmin = 0.0
    tmax = 1.0
    for axis in range(3):
        lo = -float(half_ext[axis])
        hi = float(half_ext[axis])
        o = float(p0[axis])
        da = float(d[axis])
        if abs(da) < 1e-12:
            if o < lo or o > hi:
                return False
        else:
            inv_d = 1.0 / da
            t1 = (lo - o) * inv_d
            t2 = (hi - o) * inv_d
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > tmin:
                tmin = t1
            if t2 < tmax:
                tmax = t2
            if tmin > tmax:
                return False
    return True


def _segment_intersects_triangle(
    p0: np.ndarray,
    p1: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    tol: float = 1e-9,
) -> bool:
    """Moller-Trumbore intersection test for segment [p0, p1] against triangle (a, b, c)."""
    d = p1 - p0
    e1 = b - a
    e2 = c - a
    h = np.cross(d, e2)
    det = float(np.dot(e1, h))
    if abs(det) < tol:
        return False
    inv_det = 1.0 / det
    s = p0 - a
    u = inv_det * float(np.dot(s, h))
    if u < -tol or u > 1.0 + tol:
        return False
    q = np.cross(s, e1)
    v = inv_det * float(np.dot(d, q))
    if v < -tol or u + v > 1.0 + tol:
        return False
    t = inv_det * float(np.dot(e2, q))
    return -tol <= t <= 1.0 + tol


def _cube_mesh_connected(
    cube_rec: dict[str, Any],
    cube_pts: np.ndarray,
    mesh_rec: dict[str, Any],
    tol: float,
) -> bool:
    """Return True if a cube OBB touches or intersects any face triangle of a mesh."""
    center, rot, half = cube_rec["obb"]
    half_exp = half + tol
    cube_edges: list[tuple[np.ndarray, np.ndarray]] | None = None

    for f in mesh_rec.get("faces", []):
        pts = f["points"]
        if len(pts) < 3:
            continue
        for i in range(1, len(pts) - 1):
            a, b, c = pts[0], pts[i], pts[i + 1]
            tri = np.stack((a, b, c), axis=0)
            local_tri = (tri - center) @ rot

            # Fast AABB cull in cube local space
            if np.any(local_tri.max(axis=0) < -half_exp) or np.any(local_tri.min(axis=0) > half_exp):
                continue

            # (a) Any sampled cube point within tol of world-space triangle
            for cp in cube_pts:
                if _point_to_triangle_distance(cp, a, b, c) <= tol:
                    return True

            # (b) Any triangle edge in cube local space intersects expanded cube AABB
            for k in range(3):
                if _segment_intersects_aabb(local_tri[k], local_tri[(k + 1) % 3], half_exp):
                    return True

            # (c) Any cube OBB edge intersects world-space triangle or lies within tol of its edges
            if cube_edges is None:
                cube_edges = _obb_edges(center, rot, half)
            for p0, p1 in cube_edges:
                if _segment_intersects_triangle(p0, p1, a, b, c):
                    return True
                for k in range(3):
                    if _segment_to_segment_distance(p0, p1, tri[k], tri[(k + 1) % 3]) <= tol:
                        return True

    return False


def _elements_connected(
    rec_a: dict[str, Any],
    pts_a: np.ndarray,
    rec_b: dict[str, Any],
    pts_b: np.ndarray,
    tol: float,
) -> bool:
    """Return True if two visible elements are within `tol` BB units."""
    # Exact point-to-OBB distance when either element is a cube
    if rec_b["obb"] is not None:
        if _point_to_obb_distance(pts_a, *rec_b["obb"]) <= tol:
            return True
    if rec_a["obb"] is not None:
        if _point_to_obb_distance(pts_b, *rec_a["obb"]) <= tol:
            return True

    # Point-cloud pairwise min distance (handles mesh-to-mesh and close corners)
    if len(pts_a) > 0 and len(pts_b) > 0:
        diff = pts_a[:, None, :] - pts_b[None, :, :]
        min_d = float(np.sqrt(np.min(np.sum(diff * diff, axis=-1))))
        if min_d <= tol:
            return True

    # Exact cube <-> mesh proximity / intersection (handles interiors of wide faces)
    if rec_a["obb"] is not None and rec_b["type"] == "mesh":
        if _cube_mesh_connected(rec_a, pts_a, rec_b, tol):
            return True
    if rec_b["obb"] is not None and rec_a["type"] == "mesh":
        if _cube_mesh_connected(rec_b, pts_b, rec_a, tol):
            return True

    # Edge-to-edge fallback for crossing thin diagonal bars/wires
    if rec_a["obb"] is not None and rec_b["obb"] is not None:
        edges_a = _obb_edges(*rec_a["obb"])
        edges_b = _obb_edges(*rec_b["obb"])
        for p1, q1 in edges_a:
            for p2, q2 in edges_b:
                if _segment_to_segment_distance(p1, q1, p2, q2) <= tol:
                    return True

    return False


def _detect_islands(
    visible_records: list[dict[str, Any]], tol: float = 0.35
) -> list[list[dict[str, Any]]]:
    """Return connected component islands of visible elements."""
    n = len(visible_records)
    if n == 0:
        return []

    aabbs = []
    samples = []
    for rec in visible_records:
        wv = rec["world_vertices"]
        if len(wv) == 0:
            aabbs.append((np.zeros(3), np.zeros(3), False))
            samples.append(np.zeros((0, 3)))
        else:
            aabbs.append((wv.min(axis=0) - tol, wv.max(axis=0) + tol, True))
            samples.append(_sample_element_points(rec))

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        min_a, max_a, ok_a = aabbs[i]
        if not ok_a:
            continue
        for j in range(i + 1, n):
            if find(i) == find(j):
                continue
            min_b, max_b, ok_b = aabbs[j]
            if not ok_b:
                continue
            if (
                max_a[0] < min_b[0]
                or max_b[0] < min_a[0]
                or max_a[1] < min_b[1]
                or max_b[1] < min_a[1]
                or max_a[2] < min_b[2]
                or max_b[2] < min_a[2]
            ):
                continue
            if _elements_connected(
                visible_records[i], samples[i], visible_records[j], samples[j], tol
            ):
                union(i, j)

    comps: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for i in range(n):
        comps[find(i)].append(visible_records[i])
    islands = sorted(comps.values(), key=lambda c: -len(c))
    return islands


def _rasterize_triangle_mask(
    uv_pts: list[tuple[float, float]], w: int, h: int
) -> tuple[np.ndarray, int, int, int, int]:
    """Return boolean mask inside pixel bbox (x0, y0, x1, y1) for UV triangle."""
    xs = [p[0] for p in uv_pts]
    ys = [p[1] for p in uv_pts]
    x0 = max(0, min(w - 1, int(math.floor(min(xs)))))
    x1 = max(0, min(w, int(math.ceil(max(xs)))))
    y0 = max(0, min(h - 1, int(math.floor(min(ys)))))
    y1 = max(0, min(h, int(math.ceil(max(ys)))))
    if x1 <= x0 or y1 <= y0:
        return np.zeros((0, 0), dtype=bool), x0, y0, x1, y1

    gx, gy = np.meshgrid(
        np.arange(x0, x1, dtype=np.float64) + 0.5,
        np.arange(y0, y1, dtype=np.float64) + 0.5,
    )
    (ax, ay), (bx, by), (cx, cy) = uv_pts
    v0x, v0y = bx - ax, by - ay
    v1x, v1y = cx - ax, cy - ay
    denom = v0x * v1y - v1x * v0y
    if abs(denom) < 1e-10:
        # Fallback: sample the whole tiny bounding box
        return np.ones((y1 - y0, x1 - x0), dtype=bool), x0, y0, x1, y1

    px = gx - ax
    py = gy - ay
    u = (px * v1y - v1x * py) / denom
    v = (v0x * py - px * v0y) / denom
    mask = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1.0 + 1e-6)
    return mask, x0, y0, x1, y1


def load_bbmodel(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def validate_model(
    path: str | Path,
    profile: str = "free",
    expected_density: float | None = None,
    expected_size: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """Run all validation checks on a `.bbmodel` file and return structured report dict."""
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    model_path = Path(path)
    try:
        data = load_bbmodel(model_path)
    except Exception as exc:
        return {
            "file": str(model_path),
            "valid": False,
            "error_count": 1,
            "warning_count": 0,
            "errors": [{"check": "schema", "severity": "error", "message": f"Invalid JSON: {exc}"}],
            "warnings": [],
            "stats": {},
        }

    if not isinstance(data, dict):
        return {
            "file": str(model_path),
            "valid": False,
            "error_count": 1,
            "warning_count": 0,
            "errors": [{"check": "schema", "severity": "error", "message": "Root JSON must be an object"}],
            "warnings": [],
            "stats": {},
        }

    # 1. Schema / UUID / Outliner / Texture integrity
    for key in ("meta", "resolution", "elements", "outliner", "textures"):
        if key not in data:
            errors.append(
                {
                    "check": "schema",
                    "severity": "error",
                    "message": f"Missing required top-level key `{key}`",
                }
            )

    res = data.get("resolution", {}) if isinstance(data.get("resolution"), dict) else {}
    res_w = float(res.get("width", 0) or 0)
    res_h = float(res.get("height", 0) or 0)
    if res_w <= 0 or res_h <= 0:
        errors.append(
            {
                "check": "schema",
                "severity": "error",
                "message": f"Invalid resolution dimensions: {res}",
            }
        )
        res_w = res_w if res_w > 0 else 16.0
        res_h = res_h if res_h > 0 else 16.0

    meta = data.get("meta", {}) if isinstance(data.get("meta"), dict) else {}
    if not meta.get("format_version"):
        warnings.append(
            {
                "check": "schema",
                "severity": "warning",
                "message": "Missing `meta.format_version`",
            }
        )

    raw_elements = data.get("elements", [])
    if not isinstance(raw_elements, list):
        errors.append(
            {"check": "schema", "severity": "error", "message": "`elements` must be a list"}
        )
        raw_elements = []

    seen_elem_uuids: set[str] = set()
    cube_count = 0
    mesh_count = 0
    for idx, el in enumerate(raw_elements):
        if not isinstance(el, dict):
            errors.append(
                {"check": "schema", "severity": "error", "message": f"Element {idx} is not an object"}
            )
            continue
        uid = el.get("uuid")
        if not isinstance(uid, str) or not uid:
            errors.append(
                {
                    "check": "uuid",
                    "severity": "error",
                    "message": f"Element {idx} ({el.get('name', 'unnamed')}) missing UUID",
                }
            )
        elif uid in seen_elem_uuids:
            errors.append(
                {
                    "check": "uuid",
                    "severity": "error",
                    "message": f"Duplicate element UUID: {uid}",
                }
            )
        else:
            seen_elem_uuids.add(uid)

        el_type = el.get("type", "cube")
        if el_type == "cube":
            cube_count += 1
        elif el_type == "mesh":
            mesh_count += 1
            if profile == "cube_only":
                errors.append(
                    {
                        "check": "format_compliance",
                        "severity": "error",
                        "message": f"Mesh element `{el.get('name', uid)}` disallowed under profile `cube_only`",
                    }
                )
        else:
            warnings.append(
                {
                    "check": "schema",
                    "severity": "warning",
                    "message": f"Unknown element type `{el_type}` on `{el.get('name', uid)}`",
                }
            )

    _, _, outliner_errs, group_uuids = _extract_hierarchy(data)
    errors.extend(outliner_errs)
    seen_grp_uuids: set[str] = set()
    for guid in group_uuids:
        if guid in seen_grp_uuids:
            errors.append(
                {"check": "uuid", "severity": "error", "message": f"Duplicate group UUID: {guid}"}
            )
        seen_grp_uuids.add(guid)

    textures, tex_errs = _decode_textures(data)
    errors.extend(tex_errs)
    atlas_metrics: list[dict[str, Any]] = []
    for t in textures:
        if t.get("rgba") is None:
            continue
        tw, th = t["width"], t["height"]
        if tw != int(res_w) or th != int(res_h):
            clean_scale = (tw % int(res_w) == 0 and th % int(res_h) == 0) or (
                int(res_w) % tw == 0 and int(res_h) % th == 0
            )
            if not clean_scale:
                warnings.append(
                    {
                        "check": "textures",
                        "severity": "warning",
                        "message": (
                            f"Texture {t['index']} ({t['name']}) size {tw}x{th} does not "
                            f"match or cleanly scale with resolution {int(res_w)}x{int(res_h)}"
                        ),
                    }
                )

        # Non-blocking atlas utilization & palette bloat warnings
        rgba = t["rgba"]

        # Strict raw-pixel binary alpha check across the entire texture buffer
        raw_alphas = rgba[..., 3]
        raw_semi_mask = (raw_alphas > 0) & (raw_alphas < 255)
        if np.any(raw_semi_mask):
            raw_semi_count = int(np.sum(raw_semi_mask))
            errors.append(
                {
                    "check": "alpha_binary",
                    "severity": "error",
                    "texture": t["name"],
                    "semi_transparent_pixels": raw_semi_count,
                    "message": (
                        f"Texture {t['index']} ({t['name']}) has {raw_semi_count} raw "
                        f"semi-transparent pixels (0 < alpha < 255); alpha must be strictly 0 or 255"
                    ),
                }
            )

        alpha_mask = raw_alphas > 0
        opaque_coverage = float(np.mean(alpha_mask)) if rgba.size > 0 else 0.0
        if np.any(alpha_mask):
            ys, xs = np.nonzero(alpha_mask)
            blank_right = float(tw - 1 - int(xs.max())) / max(1, tw)
            blank_bottom = float(th - 1 - int(ys.max())) / max(1, th)
        else:
            blank_right = 1.0
            blank_bottom = 1.0

        opaque_px = rgba[alpha_mask, :3]
        if len(opaque_px) > 0:
            packed = (
                (opaque_px[:, 0].astype(np.uint32) << 16)
                | (opaque_px[:, 1].astype(np.uint32) << 8)
                | opaque_px[:, 2].astype(np.uint32)
            )
            unique_rgb_count = int(len(np.unique(packed)))
        else:
            unique_rgb_count = 0

        atlas_metrics.append(
            {
                "index": t["index"],
                "name": t["name"],
                "width": tw,
                "height": th,
                "opaque_coverage": round(opaque_coverage, 3),
                "blank_right": round(blank_right, 3),
                "blank_bottom": round(blank_bottom, 3),
                "unique_rgb_count": unique_rgb_count,
            }
        )

        if max(tw, th) >= 128 and (opaque_coverage < 0.45 or max(blank_right, blank_bottom) > 0.35):
            warnings.append(
                {
                    "check": "atlas_utilization",
                    "severity": "warning",
                    "texture": t["name"],
                    "opaque_coverage": round(opaque_coverage, 3),
                    "blank_right": round(blank_right, 3),
                    "blank_bottom": round(blank_bottom, 3),
                    "message": (
                        f"Texture {t['index']} ({t['name']}) low atlas utilization "
                        f"(opaque={opaque_coverage * 100:.1f}%, blank_right={blank_right * 100:.1f}%, "
                        f"blank_bottom={blank_bottom * 100:.1f}%)"
                    ),
                }
            )

        if tw * th >= 1024 and unique_rgb_count > 160:
            warnings.append(
                {
                    "check": "palette_bloat",
                    "severity": "warning",
                    "texture": t["name"],
                    "unique_rgb_count": unique_rgb_count,
                    "message": (
                        f"Texture {t['index']} ({t['name']}) has {unique_rgb_count} unique opaque "
                        f"RGB colors (>160); dial back procedural noise/speckling"
                    ),
                }
            )

    # Enrich elements with exact world transforms
    records = collect_elements_with_transforms(data)
    visible_records = [r for r in records if r["visible"]]

    # 2. Scale & Bounding Box
    all_pts = [r["world_vertices"] for r in visible_records if len(r["world_vertices"]) > 0]
    bbox_info: dict[str, Any] = {}
    if all_pts:
        merged = np.vstack(all_pts)
        b_min = merged.min(axis=0)
        b_max = merged.max(axis=0)
        b_size = b_max - b_min
        bbox_info = {
            "min_bb": [round(float(x), 3) for x in b_min],
            "max_bb": [round(float(x), 3) for x in b_max],
            "size_bb": [round(float(x), 3) for x in b_size],
            "size_blocks": [round(float(x / 16.0), 3) for x in b_size],
            "center_bb": [round(float(x), 3) for x in 0.5 * (b_min + b_max)],
        }
        min_y = float(b_min[1])
        if min_y < -0.02:
            warnings.append(
                {
                    "check": "floor_penetration",
                    "severity": "warning",
                    "min_y": round(min_y, 4),
                    "message": (
                        f"Model penetrates below floor plane Y=0 "
                        f"(rotated world-space min_y={min_y:.3f}u < -0.02u)"
                    ),
                }
            )
        if expected_size is not None:
            axis_names = ("X", "Y", "Z")
            for k in range(3):
                exp = float(expected_size[k])
                act = float(b_size[k])
                if exp > 0 and abs(act - exp) / exp > 0.15:
                    pct = (act - exp) / exp * 100.0
                    warnings.append(
                        {
                            "check": "scale",
                            "severity": "warning",
                            "message": (
                                f"Bounding box {axis_names[k]} size {act:.2f}u deviates "
                                f"{pct:+.1f}% from expected {exp:.2f}u"
                            ),
                        }
                    )
    else:
        warnings.append(
            {"check": "scale", "severity": "warning", "message": "No visible geometry found"}
        )

    # 3. Degenerate Cubes & Inverted Rotation Hygiene
    cutout_plane_count = 0
    for rec in visible_records:
        if rec["type"] != "cube":
            continue
        el = rec["raw"]
        rot = el.get("rotation", [0.0, 0.0, 0.0])
        if isinstance(rot, (list, tuple)) and len(rot) == 3:
            rx, rz = float(rot[0] or 0.0), float(rot[2] or 0.0)
            if abs(rx) > 90.0 + 1e-4 or abs(rz) > 90.0 + 1e-4:
                warnings.append(
                    {
                        "check": "inverted_rotation",
                        "severity": "warning",
                        "element": rec["name"],
                        "rotation": [round(rx, 3), round(float(rot[1] or 0.0), 3), round(rz, 3)],
                        "message": (
                            f"Cube `{rec['name']}` has inverted pitch/roll "
                            f"(rot_x={rx:.2f}°, rot_z={rz:.2f}°; keep |rot_x|,|rot_z| <= 90° so +Y stays upright)"
                        ),
                    }
                )
        p_from = np.array(el.get("from", [0.0, 0.0, 0.0]), dtype=np.float64)
        p_to = np.array(el.get("to", [0.0, 0.0, 0.0]), dtype=np.float64)
        inflate = float(el.get("inflate", 0.0) or 0.0)
        dims = (p_to + inflate) - (p_from - inflate)

        neg_axes = [axis for axis, d in zip(("X", "Y", "Z"), dims) if d < -1e-6]
        zero_axes = [axis for axis, d in zip(("X", "Y", "Z"), dims) if abs(d) <= 1e-6]

        if neg_axes:
            errors.append(
                {
                    "check": "degenerate_cube",
                    "severity": "error",
                    "element": rec["name"],
                    "message": f"Cube `{rec['name']}` has negative thickness on axis {','.join(neg_axes)}",
                }
            )
            continue

        if len(zero_axes) >= 2:
            errors.append(
                {
                    "check": "degenerate_cube",
                    "severity": "error",
                    "element": rec["name"],
                    "message": (
                        f"Cube `{rec['name']}` collapses to line/point "
                        f"(zero thickness on {','.join(zero_axes)})"
                    ),
                }
            )
        elif len(zero_axes) == 1:
            combined_name = " ".join([rec["name"]] + rec["ancestor_names"]).lower()
            is_cutout = bool(el.get("alpha_cutout", False)) or any(
                kw in combined_name for kw in CUTOUT_KEYWORDS
            )
            if not is_cutout:
                # Inspect visible faces for actual alpha == 0 pixels
                for f in rec["faces"]:
                    if f["area"] > 1e-5 and _cube_face_has_alpha_zero(
                        f["raw_face"], textures, res_w, res_h
                    ):
                        is_cutout = True
                        break
            if is_cutout:
                cutout_plane_count += 1
            else:
                errors.append(
                    {
                        "check": "degenerate_cube",
                        "severity": "error",
                        "element": rec["name"],
                        "message": (
                            f"Cube `{rec['name']}` has zero thickness on {zero_axes[0]} "
                            f"and is not marked/detected as alpha cutout"
                        ),
                    }
                )

    # 4. Z-Fighting Detector
    z_issues = detect_z_fighting(visible_records)
    errors.extend(z_issues)

    # 5. Disconnectivity / Floating Detector
    islands = _detect_islands(visible_records, tol=0.35)
    island_summary = [
        {"size": len(comp), "sample_names": [r["name"] for r in comp[:5]]}
        for comp in islands
    ]
    if len(islands) > 1:
        desc = ", ".join(
            f"{len(comp)} parts ({', '.join(r['name'] for r in comp[:3])})"
            for comp in islands[:6]
        )
        warnings.append(
            {
                "check": "connectivity",
                "severity": "warning",
                "island_count": len(islands),
                "message": f"Model has {len(islands)} disconnected islands: {desc}",
            }
        )

    # 5b. Floating grounded element detector (non-blocking warning)
    # Only flags:
    #   (a) disconnected islands (or an entire model) whose lowest vertex is > 0.05u above Y=0
    #   (b) wheel/tire/caster groups inside a grounded island whose group min_y > 0.05u
    # Attached roofs, canopies, trim, and props on top of grounded geometry do NOT fire.
    GROUND_FLOAT_TOL = 0.05
    _GROUNDED_GROUP_KEYWORDS = ("wheel", "tire", "caster")
    flagged_floating_uuids: set[str] = set()
    for comp in islands:
        comp_pts = [r["world_vertices"] for r in comp if len(r["world_vertices"]) > 0]
        if not comp_pts:
            continue
        comp_min_y = min(float(pts[:, 1].min()) for pts in comp_pts)
        if comp_min_y > GROUND_FLOAT_TOL:
            lowest_rec = min(
                (r for r in comp if len(r["world_vertices"]) > 0),
                key=lambda r: float(r["world_vertices"][:, 1].min()),
            )
            flagged_floating_uuids.add(lowest_rec["uuid"])
            warnings.append(
                {
                    "check": "floating_grounded_element",
                    "severity": "warning",
                    "element": lowest_rec["name"],
                    "min_y": round(comp_min_y, 4),
                    "island_size": len(comp),
                    "message": (
                        f"Floating island/element `{lowest_rec['name']}` "
                        f"(min_y={comp_min_y:.3f}u > {GROUND_FLOAT_TOL:.2f}u, "
                        f"island_size={len(comp)})"
                    ),
                }
            )
        else:
            # Check wheel/tire/caster groups inside a grounded island for hovering corners
            grp_members: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in comp:
                if len(r["world_vertices"]) == 0:
                    continue
                for gname in r.get("ancestor_names", []):
                    gl = gname.lower()
                    if any(kw in gl for kw in _GROUNDED_GROUP_KEYWORDS):
                        grp_members[gname].append(r)
                        break
            for gname, members in grp_members.items():
                g_min_y = min(float(m["world_vertices"][:, 1].min()) for m in members)
                if g_min_y > GROUND_FLOAT_TOL:
                    lowest_m = min(members, key=lambda m: float(m["world_vertices"][:, 1].min()))
                    if lowest_m["uuid"] not in flagged_floating_uuids:
                        flagged_floating_uuids.add(lowest_m["uuid"])
                        warnings.append(
                            {
                                "check": "floating_grounded_element",
                                "severity": "warning",
                                "element": gname,
                                "min_y": round(g_min_y, 4),
                                "island_size": len(members),
                                "message": (
                                    f"Grounded group `{gname}` floats above Y=0 "
                                    f"(min_y={g_min_y:.3f}u > {GROUND_FLOAT_TOL:.2f}u)"
                                ),
                            }
                        )

    # 5c. Fully occluded opaque cube detector (non-blocking warning)
    opaque_cube_records: list[dict[str, Any]] = []
    for rec in visible_records:
        if rec["type"] != "cube" or rec["obb"] is None:
            continue
        el = rec["raw"]
        combined_name = " ".join([rec["name"]] + rec["ancestor_names"]).lower()
        is_cutout = bool(el.get("alpha_cutout", False)) or any(
            kw in combined_name for kw in CUTOUT_KEYWORDS
        )
        if is_cutout:
            continue
        _, _, half = rec["obb"]
        if float(half.min()) <= 1e-4:
            continue  # Skip zero-thickness planes
        opaque_cube_records.append(rec)

    def _is_fully_opaque_container(rec: dict[str, Any]) -> bool:
        faces = rec.get("faces", [])
        if len(faces) < 6:
            return False
        for f in faces:
            if f["area"] <= 1e-5:
                return False
            if _cube_face_has_alpha_zero(f["raw_face"], textures, res_w, res_h):
                return False
        return True

    container_flags = [_is_fully_opaque_container(r) for r in opaque_cube_records]
    volumes = [
        float(8.0 * r["obb"][2][0] * r["obb"][2][1] * r["obb"][2][2])
        for r in opaque_cube_records
    ]
    occluded_count = 0
    for i, inner in enumerate(opaque_cube_records):
        if not inner.get("faces"):
            continue
        in_pts = inner["world_vertices"]
        if len(in_pts) == 0:
            continue
        in_vol = volumes[i]
        for j, outer in enumerate(opaque_cube_records):
            if i == j or not container_flags[j]:
                continue
            if volumes[j] <= in_vol * 1.001:
                continue
            o_center, o_rot, o_half = outer["obb"]
            local = np.abs((in_pts - o_center) @ o_rot)
            if bool(np.all(local <= (o_half - 1e-4)[None, :])):
                occluded_count += 1
                warnings.append(
                    {
                        "check": "occluded_element",
                        "severity": "warning",
                        "element": inner["name"],
                        "occluded_by": outer["name"],
                        "message": (
                            f"Opaque cube `{inner['name']}` is 100% enclosed inside "
                            f"opaque cube `{outer['name']}`"
                        ),
                    }
                )
                break

    # 6. Texel Density Auditor
    density_records: list[dict[str, Any]] = []
    for rec in visible_records:
        for f in rec["faces"]:
            if f["area"] < 1e-4:
                continue
            rf = f["raw_face"]
            tex_idx = rf.get("texture")
            if not isinstance(tex_idx, int) or tex_idx < 0 or tex_idx >= len(textures):
                continue
            tex = textures[tex_idx]
            if tex.get("rgba") is None:
                continue
            sx = tex["width"] / res_w
            sy = tex["height"] / res_h

            if f["elem_type"] == "cube":
                uv = rf.get("uv")
                if not (isinstance(uv, list) and len(uv) == 4):
                    continue
                pts = f["points"]  # [TL, BL, BR, TR]
                w_3d = float(np.linalg.norm(pts[3] - pts[0]))
                h_3d = float(np.linalg.norm(pts[1] - pts[0]))
                if w_3d < 0.1 or h_3d < 0.1:
                    continue
                du_px = abs(float(uv[2]) - float(uv[0])) * sx
                dv_px = abs(float(uv[3]) - float(uv[1])) * sy
                rot = int(rf.get("rotation", 0) or 0) % 360
                if rot in (90, 270):
                    d_u = dv_px / w_3d
                    d_v = du_px / h_3d
                else:
                    d_u = du_px / w_3d
                    d_v = dv_px / h_3d
                density_records.append(
                    {
                        "element": rec["name"],
                        "face": f["face_key"],
                        "density_u": d_u,
                        "density_v": d_v,
                        "density": 0.5 * (d_u + d_v),
                    }
                )
            elif f["elem_type"] == "mesh":
                fvids = rf.get("vertices", [])
                uv_map = rf.get("uv", {})
                if not isinstance(uv_map, dict) or len(fvids) < 3:
                    continue
                if any(v not in uv_map for v in fvids):
                    continue
                pts = f["points"]
                uv_pts = [(float(uv_map[v][0]) * sx, float(uv_map[v][1]) * sy) for v in fvids]
                # Aggregate triangle area ratios across face
                area_3d_sum = 0.0
                area_uv_sum = 0.0
                for k in range(1, len(fvids) - 1):
                    p0, p1, p2 = pts[0], pts[k], pts[k + 1]
                    a3 = 0.5 * float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
                    if a3 < 0.01:
                        continue
                    (u0, v0), (u1, v1), (u2, v2) = uv_pts[0], uv_pts[k], uv_pts[k + 1]
                    auv = 0.5 * abs((u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0))
                    area_3d_sum += a3
                    area_uv_sum += auv
                if area_3d_sum >= 0.01 and area_uv_sum > 0.0:
                    d_lin = math.sqrt(area_uv_sum / area_3d_sum)
                    density_records.append(
                        {
                            "element": rec["name"],
                            "face": f["face_key"],
                            "density_u": d_lin,
                            "density_v": d_lin,
                            "density": d_lin,
                        }
                    )

    density_stats: dict[str, Any] = {}
    if density_records:
        all_d = []
        for dr in density_records:
            all_d.append(dr["density_u"])
            all_d.append(dr["density_v"])
        median_d = float(np.median(np.array(all_d, dtype=np.float64)))
        ref_d = float(expected_density) if expected_density is not None else median_d
        offenders = []
        if ref_d > 1e-6:
            for dr in density_records:
                dev_u = abs(dr["density_u"] - ref_d) / ref_d
                dev_v = abs(dr["density_v"] - ref_d) / ref_d
                worst_dev = max(dev_u, dev_v)
                if worst_dev > 0.15:
                    offenders.append(
                        {
                            "element": dr["element"],
                            "face": dr["face"],
                            "density_u": round(dr["density_u"], 3),
                            "density_v": round(dr["density_v"], 3),
                            "deviation_pct": round(worst_dev * 100.0, 1),
                        }
                    )
            offenders.sort(key=lambda x: -x["deviation_pct"])
            if offenders:
                top_str = ", ".join(
                    f"{o['element']}.{o['face']} ({o['density_u']:.2f}/{o['density_v']:.2f} px/u)"
                    for o in offenders[:5]
                )
                warnings.append(
                    {
                        "check": "texel_density",
                        "severity": "warning",
                        "reference_density": round(ref_d, 3),
                        "offender_count": len(offenders),
                        "top_offenders": offenders[:10],
                        "message": (
                            f"{len(offenders)} faces deviate >15% from reference texel density "
                            f"{ref_d:.2f} px/u. Top: {top_str}"
                        ),
                    }
                )
        density_stats = {
            "median_px_per_unit": round(median_d, 3),
            "reference_px_per_unit": round(ref_d, 3),
            "min_px_per_unit": round(float(min(all_d)), 3),
            "max_px_per_unit": round(float(max(all_d)), 3),
            "face_count": len(density_records),
            "offender_count": len(offenders),
        }

    # 7. Alpha & Shading Auditor
    semi_transparent_faces = 0
    flat_mono_faces: list[str] = []
    for rec in visible_records:
        for f in rec["faces"]:
            if f["area"] < 1e-4:
                continue
            rf = f["raw_face"]
            tex_idx = rf.get("texture")
            if not isinstance(tex_idx, int) or tex_idx < 0 or tex_idx >= len(textures):
                continue
            tex = textures[tex_idx]
            rgba = tex.get("rgba")
            if rgba is None:
                continue
            h, w, _ = rgba.shape
            sx, sy = w / res_w, h / res_h

            pixels: np.ndarray | None = None
            if f["elem_type"] == "cube":
                uv = rf.get("uv")
                if not (isinstance(uv, list) and len(uv) == 4):
                    continue
                x0 = max(0, min(w, int(math.floor(min(uv[0], uv[2]) * sx))))
                x1 = max(0, min(w, int(math.ceil(max(uv[0], uv[2]) * sx))))
                y0 = max(0, min(h, int(math.floor(min(uv[1], uv[3]) * sy))))
                y1 = max(0, min(h, int(math.ceil(max(uv[1], uv[3]) * sy))))
                if x1 <= x0 or y1 <= y0:
                    continue
                pixels = rgba[y0:y1, x0:x1].reshape(-1, 4)
            elif f["elem_type"] == "mesh":
                fvids = rf.get("vertices", [])
                uv_map = rf.get("uv", {})
                if not isinstance(uv_map, dict) or len(fvids) < 3:
                    continue
                if any(v not in uv_map for v in fvids):
                    continue
                uv_pts = [(float(uv_map[v][0]) * sx, float(uv_map[v][1]) * sy) for v in fvids]
                collected = []
                for k in range(1, len(fvids) - 1):
                    mask, x0, y0, x1, y1 = _rasterize_triangle_mask(
                        [uv_pts[0], uv_pts[k], uv_pts[k + 1]], w, h
                    )
                    if mask.size > 0 and np.any(mask):
                        collected.append(rgba[y0:y1, x0:x1][mask])
                if collected:
                    pixels = np.vstack(collected)

            if pixels is None or len(pixels) == 0:
                continue

            # Warn if alpha_cutout element has opaque pixels directly on UV patch / canvas border
            if bool(rec["raw"].get("alpha_cutout", False)):
                patch_x0 = patch_x1 = patch_y0 = patch_y1 = None
                if f["elem_type"] == "cube":
                    uv = rf.get("uv")
                    if isinstance(uv, list) and len(uv) == 4:
                        patch_x0 = max(0, min(w, int(math.floor(min(uv[0], uv[2]) * sx))))
                        patch_x1 = max(0, min(w, int(math.ceil(max(uv[0], uv[2]) * sx))))
                        patch_y0 = max(0, min(h, int(math.floor(min(uv[1], uv[3]) * sy))))
                        patch_y1 = max(0, min(h, int(math.ceil(max(uv[1], uv[3]) * sy))))
                elif f["elem_type"] == "mesh":
                    fvids = rf.get("vertices", [])
                    uv_map = rf.get("uv", {})
                    if isinstance(uv_map, dict) and fvids and all(v in uv_map for v in fvids):
                        us = [float(uv_map[v][0]) * sx for v in fvids]
                        vs = [float(uv_map[v][1]) * sy for v in fvids]
                        patch_x0 = max(0, min(w, int(math.floor(min(us)))))
                        patch_x1 = max(0, min(w, int(math.ceil(max(us)))))
                        patch_y0 = max(0, min(h, int(math.floor(min(vs)))))
                        patch_y1 = max(0, min(h, int(math.ceil(max(vs)))))

                if (
                    patch_x0 is not None
                    and patch_x1 is not None
                    and patch_y0 is not None
                    and patch_y1 is not None
                    and patch_x1 > patch_x0
                    and patch_y1 > patch_y0
                ):
                    patch = rgba[patch_y0:patch_y1, patch_x0:patch_x1, 3]
                    bleed_edges: list[str] = []
                    if np.any(patch[0, :] > 0):
                        bleed_edges.append("top")
                    if np.any(patch[-1, :] > 0):
                        bleed_edges.append("bottom")
                    if np.any(patch[:, 0] > 0):
                        bleed_edges.append("left")
                    if np.any(patch[:, -1] > 0):
                        bleed_edges.append("right")
                    if bleed_edges:
                        warnings.append(
                            {
                                "check": "cutout_border_bleed",
                                "severity": "warning",
                                "element": rec["name"],
                                "face": f["face_key"],
                                "texture": tex["name"],
                                "edges": bleed_edges,
                                "message": (
                                    f"Alpha-cutout element `{rec['name']}.{f['face_key']}` has opaque "
                                    f"pixels on texture border ({', '.join(bleed_edges)}) risking bleed/clip"
                                ),
                            }
                        )

            alphas = pixels[:, 3]
            semi_mask = (alphas > 0) & (alphas < 255)
            if np.any(semi_mask):
                semi_count = int(np.sum(semi_mask))
                semi_transparent_faces += 1
                errors.append(
                    {
                        "check": "alpha_binary",
                        "severity": "error",
                        "element": rec["name"],
                        "face": f["face_key"],
                        "semi_transparent_pixels": semi_count,
                        "message": (
                            f"Semi-transparent pixels ({semi_count}) on "
                            f"{rec['name']}.{f['face_key']}; alpha must be strictly 0 or 255"
                        ),
                    }
                )

            opaque_rgb = pixels[alphas == 255, :3]
            if len(opaque_rgb) >= 16:
                unique_colors = np.unique(opaque_rgb, axis=0)
                if len(unique_colors) == 1:
                    flat_mono_faces.append(f"{rec['name']}.{f['face_key']}")

    if flat_mono_faces:
        sample = ", ".join(flat_mono_faces[:8])
        warnings.append(
            {
                "check": "shading_flat",
                "severity": "warning",
                "count": len(flat_mono_faces),
                "faces": flat_mono_faces[:25],
                "message": (
                    f"{len(flat_mono_faces)} faces (>=16 opaque px) are flat monochromatic: {sample}"
                ),
            }
        )

    stats = {
        "format_version": meta.get("format_version"),
        "model_format": meta.get("model_format"),
        "resolution": {"width": int(res_w), "height": int(res_h)},
        "element_count": len(raw_elements),
        "visible_element_count": len(visible_records),
        "cube_count": cube_count,
        "mesh_count": mesh_count,
        "cutout_plane_count": cutout_plane_count,
        "texture_count": len(textures),
        "bbox": bbox_info,
        "island_count": len(islands),
        "islands": island_summary,
        "occluded_element_count": occluded_count,
        "texel_density": density_stats,
        "semi_transparent_face_count": semi_transparent_faces,
        "flat_monochromatic_face_count": len(flat_mono_faces),
        "atlas_metrics": atlas_metrics,
    }

    return {
        "file": str(model_path),
        "profile": profile,
        "valid": len(errors) == 0,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors,
        "warnings": warnings,
        "stats": stats,
    }


def format_summary(report: dict[str, Any]) -> str:
    """Format validation report as concise human-readable text."""
    stats = report.get("stats", {})
    lines = [
        f"Validation: {'PASS' if report['valid'] else 'FAIL'}  "
        f"(errors={report['error_count']}, warnings={report['warning_count']})",
        f"File: {report['file']}  [profile={report.get('profile', 'free')}]",
    ]
    if stats:
        lines.append(
            f"Elements: {stats.get('element_count', 0)} total "
            f"({stats.get('cube_count', 0)} cubes, {stats.get('mesh_count', 0)} meshes, "
            f"{stats.get('cutout_plane_count', 0)} cutout planes)"
        )
        bbox = stats.get("bbox")
        if bbox:
            s_bb = bbox["size_bb"]
            s_bl = bbox["size_blocks"]
            lines.append(
                f"BBox size: {s_bb[0]:.2f} x {s_bb[1]:.2f} x {s_bb[2]:.2f} u "
                f"({s_bl[0]:.2f} x {s_bl[1]:.2f} x {s_bl[2]:.2f} blocks)"
            )
        td = stats.get("texel_density")
        if td:
            lines.append(
                f"Texel density: median={td['median_px_per_unit']:.2f} px/u "
                f"(range {td['min_px_per_unit']:.2f}–{td['max_px_per_unit']:.2f}, "
                f"offenders={td['offender_count']})"
            )
        lines.append(f"Islands: {stats.get('island_count', 0)}")

    if report["errors"]:
        lines.append("Errors:")
        for e in report["errors"][:20]:
            lines.append(f"  [ERROR:{e['check']}] {e['message']}")
        if len(report["errors"]) > 20:
            lines.append(f"  ... ({len(report['errors']) - 20} more errors)")

    if report["warnings"]:
        lines.append("Warnings:")
        for w in report["warnings"][:15]:
            lines.append(f"  [WARN:{w['check']}] {w['message']}")
        if len(report["warnings"]) > 15:
            lines.append(f"  ... ({len(report['warnings']) - 15} more warnings)")

    return "\n".join(lines)


def _parse_expected_size(raw: str | None) -> tuple[float, float, float] | None:
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 3:
        raise ValueError("--expected-size must be X,Y,Z (3 comma-separated numbers)")
    return (float(parts[0]), float(parts[1]), float(parts[2]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a .bbmodel file.")
    parser.add_argument("model", help="Path to .bbmodel file")
    parser.add_argument("--summary", action="store_true", help="Print human-readable summary")
    parser.add_argument(
        "--profile",
        choices=("free", "cube_only"),
        default="free",
        help="Validation profile (default: free)",
    )
    parser.add_argument(
        "--expected-density",
        type=float,
        default=None,
        help="Expected texel density in px/unit",
    )
    parser.add_argument(
        "--expected-size",
        type=str,
        default=None,
        help="Expected bbox size in BB units as X,Y,Z",
    )
    parser.add_argument("--json-out", type=str, default=None, help="Write full JSON report to path")
    args = parser.parse_args(argv)

    try:
        exp_size = _parse_expected_size(args.expected_size)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    report = validate_model(
        args.model,
        profile=args.profile,
        expected_density=args.expected_density,
        expected_size=exp_size,
    )

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.summary:
        print(format_summary(report))
    else:
        print(json.dumps(report, separators=(",", ":")))

    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
