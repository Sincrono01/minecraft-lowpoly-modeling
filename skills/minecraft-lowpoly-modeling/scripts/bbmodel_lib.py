"""Core Blockbench (.bbmodel) v4.10 authoring, math, mirroring, and export library.

Implements exact Euler ZYX transforms matching Blockbench and the
minecraft-lowpoly-modeling linter/renderer contract.
"""

from __future__ import annotations

import base64
import copy
import io
import json
import math
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

FACE_NAMES: Tuple[str, ...] = ("north", "east", "south", "west", "up", "down")

CUBE_FACE_NORMALS: Dict[str, np.ndarray] = {
    "north": np.array([0.0, 0.0, -1.0], dtype=np.float64),
    "south": np.array([0.0, 0.0, 1.0], dtype=np.float64),
    "east": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "west": np.array([-1.0, 0.0, 0.0], dtype=np.float64),
    "up": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "down": np.array([0.0, -1.0, 0.0], dtype=np.float64),
}


def _new_uuid() -> str:
    return str(uuid.uuid4())


def _vec3(v: Sequence[float]) -> List[float]:
    return [float(v[0]), float(v[1]), float(v[2])]


def _round_vec(v: Sequence[float], ndigits: int = 5) -> List[float]:
    return [round(float(v[0]), ndigits), round(float(v[1]), ndigits), round(float(v[2]), ndigits)]


def snap_dim(v: float, step: float = 0.5, min_val: Optional[float] = None) -> float:
    """Snap a positive dimension to exact multiples of `step` (default 0.5u)."""
    st = max(1e-6, float(step))
    floor_v = st if min_val is None else float(min_val)
    return max(floor_v, round(float(v) / st) * st)


def normalize_upright_angle(deg: float) -> float:
    """Normalize a single-axis angle into [-90.0, +90.0] for symmetric boxes."""
    a = ((float(deg) + 180.0) % 360.0) - 180.0
    if a > 90.0:
        a -= 180.0
    elif a < -90.0:
        a += 180.0
    return round(a, 3)


_LR_TOKEN_RE = re.compile(r"_(L|R)(?=_|$)")


def _swap_lr_name(name: str, fallback_suffix: str) -> str:
    """Swap `_L_`/`_R_` and trailing `_L`/`_R` tokens, or append `fallback_suffix`."""
    if _LR_TOKEN_RE.search(name):
        return _LR_TOKEN_RE.sub(lambda m: "_R" if m.group(1) == "L" else "_L", name)
    return f"{name}{fallback_suffix}"


# ---------------------------------------------------------------------------
# Transform & Geometry Math (Euler ZYX)
# ---------------------------------------------------------------------------


def euler_zyx_matrix(rot_deg: Sequence[float]) -> np.ndarray:
    """Return 3x3 rotation matrix R = Rz(rz) @ Ry(ry) @ Rx(rx) for degrees (rx, ry, rz)."""
    rx, ry, rz = np.radians([float(rot_deg[0]), float(rot_deg[1]), float(rot_deg[2])])
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    rx_m = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    ry_m = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rz_m = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz_m @ ry_m @ rx_m


def matrix_to_euler_zyx(matrix: np.ndarray) -> List[float]:
    """Extract Euler angles (rx, ry, rz) in degrees from a 3x3 rotation matrix (Rz @ Ry @ Rx)."""
    r = np.asarray(matrix, dtype=np.float64)
    sy = -float(np.clip(r[2, 0], -1.0, 1.0))
    ry = math.asin(sy)
    if abs(sy) < 1.0 - 1e-6:
        rx = math.atan2(float(r[2, 1]), float(r[2, 2]))
        rz = math.atan2(float(r[1, 0]), float(r[0, 0]))
    else:
        # Gimbal lock fallback
        rx = math.atan2(-float(r[1, 2]), float(r[1, 1]))
        rz = 0.0
    return [math.degrees(rx), math.degrees(ry), math.degrees(rz)]


def align_z_axis_to_vec(vec: Sequence[float]) -> List[float]:
    """Return Euler ZYX degrees that rotates local +Z to align with `vec`."""
    d = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(d))
    if norm < 1e-9:
        return [0.0, 0.0, 0.0]
    fwd = d / norm
    ref_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(fwd, ref_up))) > 0.99:
        ref_up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    side = np.cross(ref_up, fwd)
    side /= np.linalg.norm(side)
    up = np.cross(fwd, side)
    up /= np.linalg.norm(up)
    rot_m = np.column_stack([side, up, fwd])
    return _round_vec(matrix_to_euler_zyx(rot_m), 4)


def transform_point(
    pt: Sequence[float],
    origin: Sequence[float],
    rot_deg: Sequence[float],
) -> np.ndarray:
    """Rotate `pt` around `origin` using Euler ZYX angles in degrees."""
    p = np.asarray(pt, dtype=np.float64)
    o = np.asarray(origin, dtype=np.float64)
    if abs(float(rot_deg[0])) < 1e-12 and abs(float(rot_deg[1])) < 1e-12 and abs(float(rot_deg[2])) < 1e-12:
        return p.copy()
    return o + euler_zyx_matrix(rot_deg) @ (p - o)


def _node_origin_rot(node: Any) -> Tuple[np.ndarray, List[float]]:
    if isinstance(node, dict):
        origin = np.asarray(node.get("origin", (0.0, 0.0, 0.0)), dtype=np.float64)
        rot = [float(x) for x in node.get("rotation", (0.0, 0.0, 0.0))]
    else:
        origin = np.asarray(node.origin, dtype=np.float64)
        rot = [float(x) for x in node.rotation]
    return origin, rot


def apply_parent_chain(pt: Sequence[float], parent_chain: Sequence[Any] = ()) -> np.ndarray:
    """Apply parent group transforms from innermost to outermost."""
    out = np.asarray(pt, dtype=np.float64).copy()
    for parent in parent_chain:
        o, r = _node_origin_rot(parent)
        out = transform_point(out, o, r)
    return out


def mirror_rotation_x(rot_deg: Sequence[float]) -> List[float]:
    """Mirror Euler ZYX rotation across the X=0 plane: preserve rx, negate ry & rz."""
    return [float(rot_deg[0]), -float(rot_deg[1]), -float(rot_deg[2])]


def get_cube_face_corners(
    from_pt: Sequence[float],
    to_pt: Sequence[float],
    inflate: float = 0.0,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Return unrotated cube face corners (TL, TR, BR, BL) where TL->BL->BR->TR is outward CCW."""
    inf = float(inflate)
    x0, y0, z0 = float(from_pt[0]) - inf, float(from_pt[1]) - inf, float(from_pt[2]) - inf
    x1, y1, z1 = float(to_pt[0]) + inf, float(to_pt[1]) + inf, float(to_pt[2]) + inf

    def p(x: float, y: float, z: float) -> np.ndarray:
        return np.array([x, y, z], dtype=np.float64)

    return {
        "north": (p(x1, y1, z0), p(x0, y1, z0), p(x0, y0, z0), p(x1, y0, z0)),
        "south": (p(x0, y1, z1), p(x1, y1, z1), p(x1, y0, z1), p(x0, y0, z1)),
        "east": (p(x1, y1, z1), p(x1, y1, z0), p(x1, y0, z0), p(x1, y0, z1)),
        "west": (p(x0, y1, z0), p(x0, y1, z1), p(x0, y0, z1), p(x0, y0, z0)),
        "up": (p(x0, y1, z0), p(x1, y1, z0), p(x1, y1, z1), p(x0, y1, z1)),
        "down": (p(x0, y0, z1), p(x1, y0, z1), p(x1, y0, z0), p(x0, y0, z0)),
    }


def get_cube_corners_world(cube: Any, parent_chain: Sequence[Any] = ()) -> np.ndarray:
    """Return the 8 world-space corners of a cube (shape (8, 3)) with inflate & parent chain.

    Corner order:
    0:(x0,y0,z0), 1:(x1,y0,z0), 2:(x1,y1,z0), 3:(x0,y1,z0),
    4:(x0,y0,z1), 5:(x1,y0,z1), 6:(x1,y1,z1), 7:(x0,y1,z1)
    """
    if isinstance(cube, dict):
        f = cube["from"]
        t = cube["to"]
        inf = float(cube.get("inflate", 0.0))
        origin = cube.get("origin", (0.0, 0.0, 0.0))
        rot = cube.get("rotation", (0.0, 0.0, 0.0))
    else:
        f = cube.from_pt
        t = cube.to_pt
        inf = float(cube.inflate)
        origin = cube.origin
        rot = cube.rotation

    x0, y0, z0 = float(f[0]) - inf, float(f[1]) - inf, float(f[2]) - inf
    x1, y1, z1 = float(t[0]) + inf, float(t[1]) + inf, float(t[2]) + inf
    local_corners = [
        (x0, y0, z0),
        (x1, y0, z0),
        (x1, y1, z0),
        (x0, y1, z0),
        (x0, y0, z1),
        (x1, y0, z1),
        (x1, y1, z1),
        (x0, y1, z1),
    ]
    out = np.empty((8, 3), dtype=np.float64)
    for i, c in enumerate(local_corners):
        pt = transform_point(c, origin, rot)
        out[i] = apply_parent_chain(pt, parent_chain)
    return out


def get_cube_face_corners_world(
    cube: Any,
    face_name: str,
    parent_chain: Sequence[Any] = (),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return world-space (TL, TR, BR, BL) corners for one face of a cube."""
    if isinstance(cube, dict):
        f, t = cube["from"], cube["to"]
        inf = float(cube.get("inflate", 0.0))
        origin = cube.get("origin", (0.0, 0.0, 0.0))
        rot = cube.get("rotation", (0.0, 0.0, 0.0))
    else:
        f, t = cube.from_pt, cube.to_pt
        inf = float(cube.inflate)
        origin = cube.origin
        rot = cube.rotation

    corners = get_cube_face_corners(f, t, inf)[face_name]
    transformed = []
    for c in corners:
        pt = transform_point(c, origin, rot)
        transformed.append(apply_parent_chain(pt, parent_chain))
    return (transformed[0], transformed[1], transformed[2], transformed[3])


def get_mesh_vertices_world(mesh: Any, parent_chain: Sequence[Any] = ()) -> Dict[str, np.ndarray]:
    """Return {vid: world_xyz_array} for a mesh element with its own and parent transforms."""
    if isinstance(mesh, dict):
        origin = np.asarray(mesh.get("origin", (0.0, 0.0, 0.0)), dtype=np.float64)
        rot = [float(x) for x in mesh.get("rotation", (0.0, 0.0, 0.0))]
        verts = mesh.get("vertices", {})
    else:
        origin = np.asarray(mesh.origin, dtype=np.float64)
        rot = [float(x) for x in mesh.rotation]
        verts = mesh.vertices

    rot_m = euler_zyx_matrix(rot)
    out: Dict[str, np.ndarray] = {}
    for vid, v_rel in verts.items():
        pt = origin + rot_m @ np.asarray(v_rel, dtype=np.float64)
        out[vid] = apply_parent_chain(pt, parent_chain)
    return out


def _face_normal(verts: Dict[str, np.ndarray], v_ids: Sequence[str]) -> np.ndarray:
    if len(v_ids) < 3:
        return np.zeros(3, dtype=np.float64)
    p0 = verts[v_ids[0]]
    normal = np.zeros(3, dtype=np.float64)
    for i in range(1, len(v_ids) - 1):
        normal += np.cross(verts[v_ids[i]] - p0, verts[v_ids[i + 1]] - p0)
    return normal


def _ensure_closed_outward_winding(
    vertices: Dict[str, List[float]],
    faces: List[List[str]],
) -> List[List[str]]:
    """Orient each face of a closed convex/star-shaped mesh CCW outward from centroid."""
    pts = {vid: np.asarray(v, dtype=np.float64) for vid, v in vertices.items()}
    if not pts:
        return faces
    centroid = np.mean(list(pts.values()), axis=0)
    fixed: List[List[str]] = []
    for f in faces:
        f_list = list(f)
        if len(f_list) >= 3:
            n = _face_normal(pts, f_list)
            center = np.mean([pts[vid] for vid in f_list], axis=0)
            if float(np.dot(n, center - centroid)) < 0.0:
                f_list.reverse()
        fixed.append(f_list)
    return fixed


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------


def _default_cube_faces(texture: Optional[int] = 0, uv: Sequence[float] = (0, 0, 16, 16)) -> Dict[str, Dict[str, Any]]:
    return {
        name: {"uv": [float(uv[0]), float(uv[1]), float(uv[2]), float(uv[3])], "texture": texture}
        for name in FACE_NAMES
    }


@dataclass
class BBGroup:
    name: str
    origin: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    rotation: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    color: int = 0
    uuid: str = field(default_factory=_new_uuid)
    export: bool = True
    mirror_uv: bool = False
    isOpen: bool = True
    locked: bool = False
    visibility: bool = True
    autouv: int = 0
    children: List[Union[str, "BBGroup"]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "origin": _vec3(self.origin),
            "rotation": _vec3(self.rotation),
            "color": int(self.color),
            "uuid": self.uuid,
            "export": bool(self.export),
            "mirror_uv": bool(self.mirror_uv),
            "isOpen": bool(self.isOpen),
            "locked": bool(self.locked),
            "visibility": bool(self.visibility),
            "autouv": int(self.autouv),
            "children": [c.to_dict() if isinstance(c, BBGroup) else str(c) for c in self.children],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BBGroup":
        children: List[Union[str, BBGroup]] = []
        for c in data.get("children", []):
            if isinstance(c, dict):
                children.append(cls.from_dict(c))
            else:
                children.append(str(c))
        return cls(
            name=str(data.get("name", "group")),
            origin=_vec3(data.get("origin", (0.0, 0.0, 0.0))),
            rotation=_vec3(data.get("rotation", (0.0, 0.0, 0.0))),
            color=int(data.get("color", 0)),
            uuid=str(data.get("uuid", _new_uuid())),
            export=bool(data.get("export", True)),
            mirror_uv=bool(data.get("mirror_uv", False)),
            isOpen=bool(data.get("isOpen", True)),
            locked=bool(data.get("locked", False)),
            visibility=bool(data.get("visibility", True)),
            autouv=int(data.get("autouv", 0)),
            children=children,
        )


@dataclass
class BBCube:
    name: str
    from_pt: List[float]
    to_pt: List[float]
    origin: List[float]
    rotation: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    inflate: float = 0.0
    shade: bool = True
    mirror_uv: bool = False
    faces: Dict[str, Dict[str, Any]] = field(default_factory=_default_cube_faces)
    uuid: str = field(default_factory=_new_uuid)
    export: bool = True
    visibility: bool = True
    locked: bool = False
    autouv: int = 0
    color: int = 0
    alpha_cutout: bool = False
    type: str = "cube"

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "name": self.name,
            "type": "cube",
            "from": _vec3(self.from_pt),
            "to": _vec3(self.to_pt),
            "origin": _vec3(self.origin),
            "rotation": _vec3(self.rotation),
            "inflate": float(self.inflate),
            "shade": bool(self.shade),
            "mirror_uv": bool(self.mirror_uv),
            "export": bool(self.export),
            "visibility": bool(self.visibility),
            "locked": bool(self.locked),
            "autouv": int(self.autouv),
            "color": int(self.color),
            "uuid": self.uuid,
            "faces": copy.deepcopy(self.faces),
        }
        if self.alpha_cutout:
            d["alpha_cutout"] = True
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BBCube":
        f = _vec3(data["from"])
        t = _vec3(data["to"])
        default_o = [(f[i] + t[i]) * 0.5 for i in range(3)]
        return cls(
            name=str(data.get("name", "cube")),
            from_pt=f,
            to_pt=t,
            origin=_vec3(data.get("origin", default_o)),
            rotation=_vec3(data.get("rotation", (0.0, 0.0, 0.0))),
            inflate=float(data.get("inflate", 0.0)),
            shade=bool(data.get("shade", True)),
            mirror_uv=bool(data.get("mirror_uv", False)),
            faces=copy.deepcopy(data.get("faces", _default_cube_faces())),
            uuid=str(data.get("uuid", _new_uuid())),
            export=bool(data.get("export", True)),
            visibility=bool(data.get("visibility", True)),
            locked=bool(data.get("locked", False)),
            autouv=int(data.get("autouv", 0)),
            color=int(data.get("color", 0)),
            alpha_cutout=bool(data.get("alpha_cutout", False)),
        )


@dataclass
class BBMesh:
    name: str
    vertices: Dict[str, List[float]]
    faces: Dict[str, Dict[str, Any]]
    origin: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    rotation: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    uuid: str = field(default_factory=_new_uuid)
    export: bool = True
    visibility: bool = True
    locked: bool = False
    autouv: int = 0
    color: int = 0
    alpha_cutout: bool = False
    type: str = "mesh"

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "name": self.name,
            "type": "mesh",
            "origin": _vec3(self.origin),
            "rotation": _vec3(self.rotation),
            "export": bool(self.export),
            "visibility": bool(self.visibility),
            "locked": bool(self.locked),
            "autouv": int(self.autouv),
            "color": int(self.color),
            "uuid": self.uuid,
            "vertices": {vid: _vec3(v) for vid, v in self.vertices.items()},
            "faces": copy.deepcopy(self.faces),
        }
        if self.alpha_cutout:
            d["alpha_cutout"] = True
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BBMesh":
        return cls(
            name=str(data.get("name", "mesh")),
            vertices={str(k): _vec3(v) for k, v in data.get("vertices", {}).items()},
            faces=copy.deepcopy(data.get("faces", {})),
            origin=_vec3(data.get("origin", (0.0, 0.0, 0.0))),
            rotation=_vec3(data.get("rotation", (0.0, 0.0, 0.0))),
            uuid=str(data.get("uuid", _new_uuid())),
            export=bool(data.get("export", True)),
            visibility=bool(data.get("visibility", True)),
            locked=bool(data.get("locked", False)),
            autouv=int(data.get("autouv", 0)),
            color=int(data.get("color", 0)),
            alpha_cutout=bool(data.get("alpha_cutout", False)),
        )


BBElement = Union[BBCube, BBMesh]


# ---------------------------------------------------------------------------
# Project Class
# ---------------------------------------------------------------------------


class BBModelProject:
    """High-level builder for Blockbench `.bbmodel` v4.10 free-format models."""

    def __init__(
        self,
        name: str = "model",
        model_identifier: Optional[str] = None,
        resolution: Tuple[int, int] = (64, 64),
    ) -> None:
        self.name = str(name)
        self.model_identifier = str(model_identifier if model_identifier is not None else name)
        self.resolution: Tuple[int, int] = (int(resolution[0]), int(resolution[1]))
        self.visible_box: List[int] = [1, 1, 0]
        self.variable_placeholders: str = ""
        self.elements: List[BBElement] = []
        self.outliner: List[Union[str, BBGroup]] = []
        self.textures: List[Dict[str, Any]] = []

    # -- Lookup & Tree helpers ----------------------------------------------

    def _element_map(self) -> Dict[str, BBElement]:
        return {e.uuid: e for e in self.elements}

    def get_element(self, ref: Union[BBElement, str]) -> BBElement:
        if isinstance(ref, (BBCube, BBMesh)):
            return ref
        for e in self.elements:
            if e.uuid == ref:
                return e
        for e in self.elements:
            if e.name == ref:
                return e
        raise KeyError(f"Element not found: {ref!r}")

    def _iter_groups(
        self,
        nodes: Optional[Sequence[Union[str, BBGroup]]] = None,
    ) -> Iterable[BBGroup]:
        if nodes is None:
            nodes = self.outliner
        for n in nodes:
            if isinstance(n, BBGroup):
                yield n
                yield from self._iter_groups(n.children)

    def get_group(self, ref: Union[BBGroup, str]) -> BBGroup:
        if isinstance(ref, BBGroup):
            return ref
        for g in self._iter_groups():
            if g.uuid == ref:
                return g
        for g in self._iter_groups():
            if g.name == ref:
                return g
        raise KeyError(f"Group not found: {ref!r}")

    def _resolve_parent_children(self, parent: Optional[Union[BBGroup, str]]) -> List[Union[str, BBGroup]]:
        if parent is None:
            return self.outliner
        return self.get_group(parent).children

    def _find_parent_list_of(
        self,
        target_uuid: str,
        nodes: Optional[List[Union[str, BBGroup]]] = None,
    ) -> Optional[List[Union[str, BBGroup]]]:
        if nodes is None:
            nodes = self.outliner
        for n in nodes:
            if isinstance(n, BBGroup):
                if n.uuid == target_uuid:
                    return nodes
                found = self._find_parent_list_of(target_uuid, n.children)
                if found is not None:
                    return found
            elif n == target_uuid:
                return nodes
        return None

    def iter_elements_with_parents(self) -> Iterable[Tuple[BBElement, List[BBGroup]]]:
        """Yield `(element, parent_chain)` where `parent_chain` is innermost -> outermost."""
        emap = self._element_map()
        visited: set[str] = set()

        def walk(nodes: Sequence[Union[str, BBGroup]], stack: List[BBGroup]) -> Iterable[Tuple[BBElement, List[BBGroup]]]:
            for n in nodes:
                if isinstance(n, BBGroup):
                    stack.append(n)
                    yield from walk(n.children, stack)
                    stack.pop()
                elif n in emap:
                    visited.add(n)
                    yield (emap[n], list(reversed(stack)))

        yield from walk(self.outliner, [])
        for e in self.elements:
            if e.uuid not in visited:
                yield (e, [])

    # -- Core Element Builders ----------------------------------------------

    def add_group(
        self,
        name: str,
        origin: Sequence[float] = (0.0, 0.0, 0.0),
        rotation: Sequence[float] = (0.0, 0.0, 0.0),
        parent: Optional[Union[BBGroup, str]] = None,
        color: int = 0,
    ) -> BBGroup:
        grp = BBGroup(
            name=name,
            origin=_vec3(origin),
            rotation=_vec3(rotation),
            color=int(color),
        )
        self._resolve_parent_children(parent).append(grp)
        return grp

    def add_cube(
        self,
        name: str,
        from_pt: Sequence[float],
        to_pt: Sequence[float],
        origin: Optional[Sequence[float]] = None,
        rotation: Sequence[float] = (0.0, 0.0, 0.0),
        inflate: float = 0.0,
        parent: Optional[Union[BBGroup, str]] = None,
        faces: Optional[Dict[str, Dict[str, Any]]] = None,
        shade: bool = True,
        color: int = 0,
        alpha_cutout: bool = False,
        texture: Optional[int] = 0,
    ) -> BBCube:
        f = [min(float(from_pt[i]), float(to_pt[i])) for i in range(3)]
        t = [max(float(from_pt[i]), float(to_pt[i])) for i in range(3)]
        o = _vec3([(f[i] + t[i]) * 0.5 for i in range(3)]) if origin is None else _vec3(origin)

        if faces is None:
            face_dict = _default_cube_faces(texture=texture)
            # Cull degenerate edge faces on zero-thickness planes
            eps = 1e-7
            dx, dy, dz = t[0] - f[0], t[1] - f[1], t[2] - f[2]
            if dx < eps and dy >= eps and dz >= eps:
                for fn in ("north", "south", "up", "down"):
                    face_dict[fn] = {"uv": [0.0, 0.0, 0.0, 0.0], "texture": None}
            elif dy < eps and dx >= eps and dz >= eps:
                for fn in ("north", "south", "east", "west"):
                    face_dict[fn] = {"uv": [0.0, 0.0, 0.0, 0.0], "texture": None}
            elif dz < eps and dx >= eps and dy >= eps:
                for fn in ("east", "west", "up", "down"):
                    face_dict[fn] = {"uv": [0.0, 0.0, 0.0, 0.0], "texture": None}
        else:
            face_dict = copy.deepcopy(faces)
            for fn in FACE_NAMES:
                if fn not in face_dict:
                    face_dict[fn] = {"uv": [0.0, 0.0, 0.0, 0.0], "texture": None}

        cube = BBCube(
            name=name,
            from_pt=f,
            to_pt=t,
            origin=o,
            rotation=_vec3(rotation),
            inflate=float(inflate),
            shade=bool(shade),
            faces=face_dict,
            color=int(color),
            alpha_cutout=bool(alpha_cutout),
        )
        self.elements.append(cube)
        self._resolve_parent_children(parent).append(cube.uuid)
        return cube

    def add_mesh(
        self,
        name: str,
        vertices: Union[Dict[str, Sequence[float]], Sequence[Sequence[float]]],
        faces: Union[Dict[str, Dict[str, Any]], Sequence[Union[Sequence[Union[str, int]], Dict[str, Any]]]],
        origin: Sequence[float] = (0.0, 0.0, 0.0),
        rotation: Sequence[float] = (0.0, 0.0, 0.0),
        parent: Optional[Union[BBGroup, str]] = None,
        color: int = 0,
        texture: Optional[int] = 0,
        ensure_outward: bool = False,
        alpha_cutout: bool = False,
    ) -> BBMesh:
        if isinstance(vertices, dict):
            vert_map: Dict[str, List[float]] = {str(k): _vec3(v) for k, v in vertices.items()}
            idx_to_vid: List[str] = list(vert_map.keys())
        else:
            vert_map = {}
            idx_to_vid = []
            for i, v in enumerate(vertices):
                vid = f"v{i}"
                vert_map[vid] = _vec3(v)
                idx_to_vid.append(vid)

        def _resolve_vid(vref: Union[str, int]) -> str:
            if isinstance(vref, int) and not isinstance(vref, bool):
                return idx_to_vid[vref]
            s = str(vref)
            if s in vert_map:
                return s
            if s.isdigit() and int(s) < len(idx_to_vid):
                return idx_to_vid[int(s)]
            raise KeyError(f"Unknown vertex reference {vref!r} in mesh {name!r}")

        face_map: Dict[str, Dict[str, Any]] = {}
        if isinstance(faces, dict):
            for fid, fdata in faces.items():
                vids = [_resolve_vid(v) for v in fdata["vertices"]]
                uv_raw = fdata.get("uv", {})
                uv_map = {str(k): [float(val[0]), float(val[1])] for k, val in uv_raw.items()}
                for vid in vids:
                    uv_map.setdefault(vid, [0.0, 0.0])
                face_map[str(fid)] = {
                    "uv": uv_map,
                    "vertices": vids,
                    "texture": fdata.get("texture", texture),
                }
        else:
            raw_vlists: List[List[str]] = []
            raw_dicts: List[Optional[Dict[str, Any]]] = []
            for fitem in faces:
                if isinstance(fitem, dict):
                    vids = [_resolve_vid(v) for v in fitem["vertices"]]
                    raw_vlists.append(vids)
                    raw_dicts.append(fitem)
                else:
                    raw_vlists.append([_resolve_vid(v) for v in fitem])
                    raw_dicts.append(None)

            if ensure_outward:
                raw_vlists = _ensure_closed_outward_winding(vert_map, raw_vlists)

            for i, (vids, fmeta) in enumerate(zip(raw_vlists, raw_dicts)):
                fid = f"f{i}"
                if fmeta is not None:
                    uv_raw = fmeta.get("uv", {})
                    uv_map = {str(k): [float(val[0]), float(val[1])] for k, val in uv_raw.items()}
                    tex = fmeta.get("texture", texture)
                else:
                    uv_map = {}
                    tex = texture
                for vid in vids:
                    uv_map.setdefault(vid, [0.0, 0.0])
                face_map[fid] = {
                    "uv": uv_map,
                    "vertices": vids,
                    "texture": tex,
                }

        if isinstance(faces, dict) and ensure_outward:
            fids = list(face_map.keys())
            fixed = _ensure_closed_outward_winding(vert_map, [face_map[fid]["vertices"] for fid in fids])
            for fid, vlist in zip(fids, fixed):
                face_map[fid]["vertices"] = vlist

        mesh = BBMesh(
            name=name,
            vertices=vert_map,
            faces=face_map,
            origin=_vec3(origin),
            rotation=_vec3(rotation),
            color=int(color),
            alpha_cutout=bool(alpha_cutout),
        )
        self.elements.append(mesh)
        self._resolve_parent_children(parent).append(mesh.uuid)
        return mesh

    # -- Cloning & Mirroring ------------------------------------------------

    def _clone_cube_data(self, src: BBCube, name_suffix: str) -> BBCube:
        return BBCube(
            name=f"{src.name}{name_suffix}",
            from_pt=_vec3(src.from_pt),
            to_pt=_vec3(src.to_pt),
            origin=_vec3(src.origin),
            rotation=_vec3(src.rotation),
            inflate=src.inflate,
            shade=src.shade,
            mirror_uv=src.mirror_uv,
            faces=copy.deepcopy(src.faces),
            uuid=_new_uuid(),
            export=src.export,
            visibility=src.visibility,
            locked=src.locked,
            autouv=src.autouv,
            color=src.color,
            alpha_cutout=src.alpha_cutout,
        )

    def _clone_mesh_data(self, src: BBMesh, name_suffix: str) -> BBMesh:
        return BBMesh(
            name=f"{src.name}{name_suffix}",
            vertices={k: _vec3(v) for k, v in src.vertices.items()},
            faces=copy.deepcopy(src.faces),
            origin=_vec3(src.origin),
            rotation=_vec3(src.rotation),
            uuid=_new_uuid(),
            export=src.export,
            visibility=src.visibility,
            locked=src.locked,
            autouv=src.autouv,
            color=src.color,
            alpha_cutout=src.alpha_cutout,
        )

    def clone(
        self,
        target: Union[BBGroup, BBElement, str],
        name_suffix: str = "_copy",
        parent: Optional[Union[BBGroup, str]] = None,
    ) -> Union[BBGroup, BBElement]:
        """Clone an element or group hierarchy with fresh UUIDs."""
        node = self._resolve_any(target)
        dst_list = (
            self._resolve_parent_children(parent)
            if parent is not None
            else (self._find_parent_list_of(node.uuid) or self.outliner)
        )
        cloned = self._clone_recursive(node, name_suffix)
        dst_list.append(cloned.uuid if isinstance(cloned, (BBCube, BBMesh)) else cloned)
        return cloned

    def _clone_recursive(
        self,
        node: Union[BBGroup, BBElement],
        name_suffix: str,
    ) -> Union[BBGroup, BBElement]:
        if isinstance(node, BBCube):
            c = self._clone_cube_data(node, name_suffix)
            self.elements.append(c)
            return c
        if isinstance(node, BBMesh):
            m = self._clone_mesh_data(node, name_suffix)
            self.elements.append(m)
            return m
        emap = self._element_map()
        new_grp = BBGroup(
            name=f"{node.name}{name_suffix}",
            origin=_vec3(node.origin),
            rotation=_vec3(node.rotation),
            color=node.color,
            uuid=_new_uuid(),
            export=node.export,
            mirror_uv=node.mirror_uv,
            isOpen=node.isOpen,
            locked=node.locked,
            visibility=node.visibility,
            autouv=node.autouv,
        )
        for ch in node.children:
            if isinstance(ch, BBGroup):
                new_grp.children.append(self._clone_recursive(ch, name_suffix))  # type: ignore[arg-type]
            elif ch in emap:
                el = self._clone_recursive(emap[ch], name_suffix)
                new_grp.children.append(el.uuid)
        return new_grp

    def _resolve_any(self, target: Union[BBGroup, BBElement, str]) -> Union[BBGroup, BBElement]:
        if isinstance(target, (BBGroup, BBCube, BBMesh)):
            return target
        for g in self._iter_groups():
            if g.uuid == target:
                return g
        for e in self.elements:
            if e.uuid == target:
                return e
        for g in self._iter_groups():
            if g.name == target:
                return g
        for e in self.elements:
            if e.name == target:
                return e
        raise KeyError(f"Target not found: {target!r}")

    def _mirror_cube_inplace(self, cube: BBCube) -> None:
        old_fx, old_tx = cube.from_pt[0], cube.to_pt[0]
        cube.from_pt[0] = -old_tx
        cube.to_pt[0] = -old_fx
        cube.origin[0] = -cube.origin[0]
        cube.rotation = mirror_rotation_x(cube.rotation)

        new_faces: Dict[str, Dict[str, Any]] = {}
        for fn in FACE_NAMES:
            src_fn = "west" if fn == "east" else ("east" if fn == "west" else fn)
            fdata = copy.deepcopy(cube.faces.get(src_fn, {"uv": [0.0, 0.0, 0.0, 0.0], "texture": None}))
            uv = fdata.get("uv")
            if uv is not None and len(uv) == 4:
                fdata["uv"] = [float(uv[2]), float(uv[1]), float(uv[0]), float(uv[3])]
            new_faces[fn] = fdata
        cube.faces = new_faces

    def _mirror_mesh_inplace(self, mesh: BBMesh) -> None:
        mesh.origin[0] = -mesh.origin[0]
        mesh.rotation = mirror_rotation_x(mesh.rotation)
        for vid, v in mesh.vertices.items():
            mesh.vertices[vid] = [-float(v[0]), float(v[1]), float(v[2])]
        for fid, fdata in mesh.faces.items():
            fdata["vertices"] = list(reversed(fdata["vertices"]))

    def mirror_x(
        self,
        target: Union[BBGroup, BBElement, str],
        new_name_suffix: str = "_mirrored",
        parent: Optional[Union[BBGroup, str]] = None,
        duplicate: bool = True,
    ) -> Union[BBGroup, BBElement]:
        """Mirror a cube, mesh, or group hierarchy across the X=0 plane.

        Preserves exact Euler ZYX handedness (`[rx, -ry, -rz]`), flips cube
        east<->west faces and horizontal UVs on all 6 faces, negates mesh vertex
        X coordinates and reverses face winding so outward normals stay outward.
        Smartly swaps `_L_` <-> `_R_` and trailing `_L` <-> `_R` tokens in
        element and group names, falling back to `new_name_suffix` when no
        `_L`/`_R` token is present.
        """
        src = self._resolve_any(target)

        if duplicate:
            node = self.clone(src, name_suffix="", parent=parent)
        else:
            node = src
            if parent is not None:
                old_list = self._find_parent_list_of(node.uuid)
                if old_list is not None:
                    token = node.uuid if isinstance(node, (BBCube, BBMesh)) else node
                    if token in old_list:
                        old_list.remove(token)
                dst_list = self._resolve_parent_children(parent)
                dst_list.append(node.uuid if isinstance(node, (BBCube, BBMesh)) else node)

        emap = self._element_map()

        def _apply(cur: Union[BBGroup, BBElement]) -> None:
            cur.name = _swap_lr_name(cur.name, new_name_suffix)
            if isinstance(cur, BBCube):
                self._mirror_cube_inplace(cur)
            elif isinstance(cur, BBMesh):
                self._mirror_mesh_inplace(cur)
            else:
                cur.origin[0] = -cur.origin[0]
                cur.rotation = mirror_rotation_x(cur.rotation)
                for ch in cur.children:
                    if isinstance(ch, BBGroup):
                        _apply(ch)
                    elif ch in emap:
                        _apply(emap[ch])

        _apply(node)
        return node

    # -- Mesh Geometry Helpers ----------------------------------------------

    def add_pitched_roof(
        self,
        name: str,
        width: float,
        depth: float,
        height: float,
        origin: Sequence[float] = (0.0, 0.0, 0.0),
        overhang: float = 0.0,
        axis: str = "z",
        thickness: float = 0.0,
        parent: Optional[Union[BBGroup, str]] = None,
        color: int = 0,
        texture: Optional[int] = 0,
        rotation: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> BBMesh:
        """Create a closed gable/pitched roof mesh with base at local y=0 and apex at y=height."""
        w = float(width) + 2.0 * float(overhang)
        d = float(depth) + 2.0 * float(overhang)
        h = float(height)
        t = float(thickness)
        hw, hd = w * 0.5, d * 0.5

        if axis.lower() == "x":
            # Ridge along X (slope along Z)
            def pt(s: float, y: float, r: float) -> List[float]:
                return [r, y, s]
            span, run = hd, hw
        else:
            # Ridge along Z (slope along X)
            def pt(s: float, y: float, r: float) -> List[float]:
                return [s, y, r]
            span, run = hw, hd

        if t <= 1e-6:
            verts = [
                pt(-span, 0.0, -run),  # 0
                pt(span, 0.0, -run),   # 1
                pt(0.0, h, -run),      # 2
                pt(-span, 0.0, run),   # 3
                pt(span, 0.0, run),    # 4
                pt(0.0, h, run),       # 5
            ]
            faces = [
                [0, 1, 2],       # back gable
                [3, 5, 4],       # front gable
                [0, 2, 5, 3],    # left slope
                [2, 1, 4, 5],    # right slope
                [0, 3, 4, 1],    # underside
            ]
            return self.add_mesh(
                name, verts, faces, origin=origin, rotation=rotation,
                parent=parent, color=color, texture=texture, ensure_outward=True,
            )

        # Thickened pitched slab (closed manifold)
        slope_len = math.hypot(span, h)
        dy_inner = t * (slope_len / max(span, 1e-6))
        y_apex_in = h - dy_inner
        verts = [
            # Outer roof shell (0..5)
            pt(-span, 0.0, -run),
            pt(span, 0.0, -run),
            pt(0.0, h, -run),
            pt(-span, 0.0, run),
            pt(span, 0.0, run),
            pt(0.0, h, run),
            # Inner soffit shifted down by t vertically along eaves & ridge (6..11)
            pt(-span, -t, -run),
            pt(span, -t, -run),
            pt(0.0, y_apex_in, -run),
            pt(-span, -t, run),
            pt(span, -t, run),
            pt(0.0, y_apex_in, run),
        ]
        # Build explicit outward faces for concave V-underside
        faces_raw = [
            # Outer top slopes
            [0, 2, 5, 3],
            [2, 1, 4, 5],
            # Inner bottom soffit slopes
            [6, 9, 11, 8],
            [8, 11, 10, 7],
            # Eaves fascias
            [0, 3, 9, 6],
            [1, 7, 10, 4],
            # Back gable cap (2 quads)
            [0, 6, 8, 2],
            [2, 8, 7, 1],
            # Front gable cap (2 quads)
            [3, 5, 11, 9],
            [5, 4, 10, 11],
        ]
        # Verify face orientation for axis="z" vs "x" (handedness swaps when axis == "x")
        if axis.lower() != "x":
            faces_raw = [list(reversed(f)) for f in faces_raw]

        return self.add_mesh(
            name, verts, faces_raw, origin=origin, rotation=rotation,
            parent=parent, color=color, texture=texture, ensure_outward=False,
        )

    def add_hip_roof(
        self,
        name: str,
        width: float,
        depth: float,
        height: float,
        ridge_len: float = 0.0,
        origin: Sequence[float] = (0.0, 0.0, 0.0),
        overhang: float = 0.0,
        axis: str = "z",
        thickness: float = 0.0,
        open_bottom: bool = True,
        parent: Optional[Union[BBGroup, str]] = None,
        color: int = 0,
        texture: Optional[int] = 0,
        rotation: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> BBMesh:
        """Create a square/rectangular hip roof mesh with outward CCW winding.

        Supports pyramid hips (`ridge_len=0.0`), elongated rectangular ridges
        (`ridge_len > 0.0`), thickened shells (`thickness > 0.0`) with soffit
        and eave rim fascias, and open or capped undersides (`open_bottom`).
        Base eaves lie at local `y=0` and the ridge/apex at `y=height`.
        """
        w = float(width) + 2.0 * float(overhang)
        d = float(depth) + 2.0 * float(overhang)
        h = float(height)
        t = max(0.0, float(thickness))
        hw, hd = w * 0.5, d * 0.5

        is_x = axis.lower() == "x"
        if is_x:
            def pt(s: float, y: float, r: float) -> List[float]:
                return [r, y, s]
            span, run = hd, hw
        else:
            def pt(s: float, y: float, r: float) -> List[float]:
                return [s, y, r]
            span, run = hw, hd

        rl = max(0.0, min(float(ridge_len), 2.0 * run))
        has_ridge = rl > 1e-6
        hr = rl * 0.5

        # Outer base corners: 0(-,-), 1(+,-), 2(+,+), 3(-,+)
        verts: List[List[float]] = [
            pt(-span, 0.0, -run),
            pt(span, 0.0, -run),
            pt(span, 0.0, run),
            pt(-span, 0.0, run),
        ]
        if has_ridge:
            r0, r1 = len(verts), len(verts) + 1
            verts.append(pt(0.0, h, -hr))
            verts.append(pt(0.0, h, hr))
        else:
            r0 = r1 = len(verts)
            verts.append(pt(0.0, h, 0.0))

        # Outward CCW winding verified for axis="z"; reversed below for axis="x"
        faces: List[List[int]] = [
            [0, r0, 1],  # back hip (-run)
            [2, r1, 3],  # front hip (+run)
        ]
        if has_ridge:
            faces.append([1, r0, r1, 2])  # +span slope
            faces.append([3, r1, r0, 0])  # -span slope
        else:
            faces.append([1, r0, 2])
            faces.append([3, r0, 0])

        if t <= 1e-6:
            if not open_bottom:
                faces.append([0, 1, 2, 3])
        else:
            slope_len = math.hypot(span, h)
            dy_inner = t * (slope_len / max(span, 1e-6))
            y_ridge_in = max(-t + 0.05, h - dy_inner)

            i0 = len(verts)
            verts.extend([
                pt(-span, -t, -run),
                pt(span, -t, -run),
                pt(span, -t, run),
                pt(-span, -t, run),
            ])
            i1, i2, i3 = i0 + 1, i0 + 2, i0 + 3
            if has_ridge:
                ir0, ir1 = len(verts), len(verts) + 1
                verts.append(pt(0.0, y_ridge_in, -hr))
                verts.append(pt(0.0, y_ridge_in, hr))
            else:
                ir0 = ir1 = len(verts)
                verts.append(pt(0.0, y_ridge_in, 0.0))

            # Vertical outer eave rim fascias
            faces.extend([
                [0, 1, i1, i0],
                [1, 2, i2, i1],
                [2, 3, i3, i2],
                [3, 0, i0, i3],
            ])
            # Inner soffit slopes (reversed winding from outer)
            faces.extend([
                [i0, i1, ir0],
                [i2, i3, ir1],
            ])
            if has_ridge:
                faces.append([i1, i2, ir1, ir0])
                faces.append([i3, i0, ir0, ir1])
            else:
                faces.append([i1, i2, ir0])
                faces.append([i3, i0, ir0])

            if not open_bottom:
                faces.append([i0, i1, i2, i3])

        if is_x:
            faces = [list(reversed(f)) for f in faces]

        return self.add_mesh(
            name, verts, faces, origin=origin, rotation=rotation,
            parent=parent, color=color, texture=texture, ensure_outward=False,
        )

    def add_octagonal_canopy(
        self,
        name: str,
        radius: float,
        height: float,
        origin: Sequence[float] = (0.0, 0.0, 0.0),
        top_radius: float = 0.0,
        sides: int = 8,
        parent: Optional[Union[BBGroup, str]] = None,
        color: int = 0,
        texture: Optional[int] = 0,
        rotation: Sequence[float] = (0.0, 0.0, 0.0),
        open_bottom: bool = False,
        thickness: float = 0.0,
    ) -> BBMesh:
        """Create a polygonal pyramid/frustum canopy (default 8-sided) with outward CCW winding.

        Supports optional `open_bottom=True` (no underside floor cap) and
        `thickness > 0.0` (outer slopes, vertical eave fascia rim, and inner soffit).
        """
        n = max(3, int(sides))
        r0 = float(radius)
        r1 = max(0.0, float(top_radius))
        h = float(height)
        t = max(0.0, float(thickness))

        verts: List[List[float]] = []
        # Outer bottom ring 0..n-1
        for i in range(n):
            ang = 2.0 * math.pi * i / n + math.pi / n
            verts.append([r0 * math.cos(ang), 0.0, r0 * math.sin(ang)])

        faces: List[List[int]] = []
        is_frustum = r1 > 1e-6
        if not is_frustum:
            apex = len(verts)
            verts.append([0.0, h, 0.0])
            for i in range(n):
                j = (i + 1) % n
                faces.append([i, apex, j])
        else:
            top_start = len(verts)
            for i in range(n):
                ang = 2.0 * math.pi * i / n + math.pi / n
                verts.append([r1 * math.cos(ang), h, r1 * math.sin(ang)])
            top_center = len(verts)
            verts.append([0.0, h, 0.0])
            for i in range(n):
                j = (i + 1) % n
                ti, tj = top_start + i, top_start + j
                faces.append([i, ti, tj, j])
                faces.append([top_center, tj, ti])

        if t <= 1e-6:
            if not open_bottom:
                bottom_center = len(verts)
                verts.append([0.0, 0.0, 0.0])
                for i in range(n):
                    j = (i + 1) % n
                    faces.append([bottom_center, i, j])
        else:
            radial_run = max(r0 - r1, 1e-6)
            slope_len = math.hypot(radial_run, h)
            dy_inner = t * (slope_len / radial_run) if is_frustum else t * (math.hypot(r0, h) / max(r0, 1e-6))
            y_top_in = max(-t + 0.05, h - dy_inner)

            in_bot_start = len(verts)
            for i in range(n):
                ang = 2.0 * math.pi * i / n + math.pi / n
                verts.append([r0 * math.cos(ang), -t, r0 * math.sin(ang)])

            # Vertical outer eave fascia rim
            for i in range(n):
                j = (i + 1) % n
                ii, ij = in_bot_start + i, in_bot_start + j
                faces.append([i, j, ij, ii])

            # Inner soffit shell (reversed winding so normals face inward/down)
            if not is_frustum:
                in_apex = len(verts)
                verts.append([0.0, y_top_in, 0.0])
                for i in range(n):
                    j = (i + 1) % n
                    ii, ij = in_bot_start + i, in_bot_start + j
                    faces.append([ii, ij, in_apex])
            else:
                in_top_start = len(verts)
                for i in range(n):
                    ang = 2.0 * math.pi * i / n + math.pi / n
                    verts.append([r1 * math.cos(ang), y_top_in, r1 * math.sin(ang)])
                in_top_center = len(verts)
                verts.append([0.0, y_top_in, 0.0])
                for i in range(n):
                    j = (i + 1) % n
                    ii, ij = in_bot_start + i, in_bot_start + j
                    iti, itj = in_top_start + i, in_top_start + j
                    faces.append([ii, ij, itj, iti])
                    faces.append([in_top_center, iti, itj])

            if not open_bottom:
                in_bot_center = len(verts)
                verts.append([0.0, -t, 0.0])
                for i in range(n):
                    j = (i + 1) % n
                    ii, ij = in_bot_start + i, in_bot_start + j
                    faces.append([in_bot_center, ii, ij])

        return self.add_mesh(
            name, verts, faces, origin=origin, rotation=rotation,
            parent=parent, color=color, texture=texture, ensure_outward=False,
        )

    def add_parabolic_dish(
        self,
        name: str,
        radius: float,
        depth: float,
        segments: int = 8,
        rings: int = 3,
        origin: Sequence[float] = (0.0, 0.0, 0.0),
        rotation: Sequence[float] = (0.0, 0.0, 0.0),
        thickness: float = 0.5,
        parent: Optional[Union[BBGroup, str]] = None,
        color: int = 0,
        texture: Optional[int] = 0,
    ) -> BBMesh:
        """Create a closed parabolic reflector dish mesh opening along local +Z."""
        seg = max(6, int(segments))
        rng = max(1, int(rings))
        r_max = float(radius)
        d_max = float(depth)
        t = max(0.0, float(thickness))

        verts: List[List[float]] = []

        # Inner concave surface: center (0) + rng rings
        verts.append([0.0, 0.0, 0.0])
        inner_rings: List[List[int]] = []
        for ri in range(1, rng + 1):
            frac = ri / rng
            rr = r_max * frac
            zz = d_max * (frac * frac)
            ring_ids: List[int] = []
            for si in range(seg):
                ang = 2.0 * math.pi * si / seg
                ring_ids.append(len(verts))
                verts.append([rr * math.cos(ang), rr * math.sin(ang), zz])
            inner_rings.append(ring_ids)

        faces: List[List[int]] = []
        # Inner surface normals face +Z / inward toward axis
        first = inner_rings[0]
        for si in range(seg):
            sj = (si + 1) % seg
            faces.append([0, first[si], first[sj]])
        for ri in range(rng - 1):
            r_a, r_b = inner_rings[ri], inner_rings[ri + 1]
            for si in range(seg):
                sj = (si + 1) % seg
                faces.append([r_a[si], r_b[si], r_b[sj], r_a[sj]])

        if t > 1e-6:
            # Outer convex surface offset along -Z
            outer_center = len(verts)
            verts.append([0.0, 0.0, -t])
            outer_rings: List[List[int]] = []
            for ri in range(1, rng + 1):
                frac = ri / rng
                rr = r_max * frac
                zz = d_max * (frac * frac) - t
                ring_ids = []
                for si in range(seg):
                    ang = 2.0 * math.pi * si / seg
                    ring_ids.append(len(verts))
                    verts.append([rr * math.cos(ang), rr * math.sin(ang), zz])
                outer_rings.append(ring_ids)

            ofirst = outer_rings[0]
            for si in range(seg):
                sj = (si + 1) % seg
                faces.append([outer_center, ofirst[sj], ofirst[si]])
            for ri in range(rng - 1):
                r_a, r_b = outer_rings[ri], outer_rings[ri + 1]
                for si in range(seg):
                    sj = (si + 1) % seg
                    faces.append([r_a[si], r_a[sj], r_b[sj], r_b[si]])

            # Rim strip closing inner and outer outer-most rings
            in_rim, out_rim = inner_rings[-1], outer_rings[-1]
            for si in range(seg):
                sj = (si + 1) % seg
                faces.append([in_rim[si], out_rim[si], out_rim[sj], in_rim[sj]])

        return self.add_mesh(
            name, verts, faces, origin=origin, rotation=rotation,
            parent=parent, color=color, texture=texture, ensure_outward=False,
        )

    def add_beveled_box(
        self,
        name: str,
        size: Sequence[float],
        bevel: float = 0.5,
        origin: Sequence[float] = (0.0, 0.0, 0.0),
        rotation: Sequence[float] = (0.0, 0.0, 0.0),
        parent: Optional[Union[BBGroup, str]] = None,
        color: int = 0,
        texture: Optional[int] = 0,
    ) -> BBMesh:
        """Create a closed chamfered/beveled box mesh centered at `origin`."""
        hx, hy, hz = float(size[0]) * 0.5, float(size[1]) * 0.5, float(size[2]) * 0.5
        b = max(0.0, min(float(bevel), min(hx, hy, hz) * 0.98))

        if b <= 1e-6:
            verts = [
                [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
                [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
            ]
            faces = [
                [3, 2, 1, 0], [4, 5, 6, 7], [1, 2, 6, 5],
                [0, 4, 7, 3], [3, 7, 6, 2], [0, 1, 5, 4],
            ]
            return self.add_mesh(
                name, verts, faces, origin=origin, rotation=rotation,
                parent=parent, color=color, texture=texture, ensure_outward=True,
            )

        verts = []
        idx: Dict[Tuple[int, int, int, int], int] = {}
        # For each corner sign (sx, sy, sz) and Inset Axis k in {0:x, 1:y, 2:z}
        # where axis k stays at outer face and the other two axes pull inward by b.
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    idx[(sx, sy, sz, 0)] = len(verts)
                    verts.append([sx * hx, sy * (hy - b), sz * (hz - b)])
                    idx[(sx, sy, sz, 1)] = len(verts)
                    verts.append([sx * (hx - b), sy * hy, sz * (hz - b)])
                    idx[(sx, sy, sz, 2)] = len(verts)
                    verts.append([sx * (hx - b), sy * (hy - b), sz * hz])

        faces = [
            # 6 main flat faces
            [idx[(-1, -1, 1, 2)], idx[(1, -1, 1, 2)], idx[(1, 1, 1, 2)], idx[(-1, 1, 1, 2)]],      # +Z
            [idx[(1, -1, -1, 2)], idx[(-1, -1, -1, 2)], idx[(-1, 1, -1, 2)], idx[(1, 1, -1, 2)]],  # -Z
            [idx[(1, -1, 1, 0)], idx[(1, -1, -1, 0)], idx[(1, 1, -1, 0)], idx[(1, 1, 1, 0)]],      # +X
            [idx[(-1, -1, -1, 0)], idx[(-1, -1, 1, 0)], idx[(-1, 1, 1, 0)], idx[(-1, 1, -1, 0)]],  # -X
            [idx[(-1, 1, 1, 1)], idx[(1, 1, 1, 1)], idx[(1, 1, -1, 1)], idx[(-1, 1, -1, 1)]],      # +Y
            [idx[(-1, -1, -1, 1)], idx[(1, -1, -1, 1)], idx[(1, -1, 1, 1)], idx[(-1, -1, 1, 1)]],  # -Y
        ]

        # 12 chamfered edge strips
        for sy in (-1, 1):
            for sz in (-1, 1):
                faces.append([idx[(-1, sy, sz, 1)], idx[(1, sy, sz, 1)], idx[(1, sy, sz, 2)], idx[(-1, sy, sz, 2)]])
        for sx in (-1, 1):
            for sz in (-1, 1):
                faces.append([idx[(sx, -1, sz, 0)], idx[(sx, 1, sz, 0)], idx[(sx, 1, sz, 2)], idx[(sx, -1, sz, 2)]])
        for sx in (-1, 1):
            for sy in (-1, 1):
                faces.append([idx[(sx, sy, -1, 0)], idx[(sx, sy, 1, 0)], idx[(sx, sy, 1, 1)], idx[(sx, sy, -1, 1)]])

        # 8 corner triangles
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    faces.append([idx[(sx, sy, sz, 0)], idx[(sx, sy, sz, 1)], idx[(sx, sy, sz, 2)]])

        return self.add_mesh(
            name, verts, faces, origin=origin, rotation=rotation,
            parent=parent, color=color, texture=texture, ensure_outward=True,
        )

    # -- Parametric Macros --------------------------------------------------

    def add_segmented_wheel(
        self,
        name: str,
        radius: float,
        width: float,
        segments: int = 12,
        origin: Sequence[float] = (0.0, 0.0, 0.0),
        axis: str = "x",
        tire_thickness: Optional[float] = None,
        spokes: int = 5,
        include_brake: bool = True,
        parent: Optional[Union[BBGroup, str]] = None,
        color: int = 0,
        texture: Optional[int] = 0,
    ) -> BBGroup:
        """Create a detailed segmented wheel group (tread, rim, hub, spokes, brake)."""
        grp = self.add_group(name, origin=origin, parent=parent, color=color)
        ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
        r = float(radius)
        w = float(width)
        seg = max(6, int(segments))
        t_thick = max(0.4, r * 0.28) if tire_thickness is None else float(tire_thickness)
        r_mid = r - t_thick * 0.5
        r_inner = max(0.3, r - t_thick)
        seg_len = 2.0 * r * math.tan(math.pi / seg) * 1.03
        ax = axis.lower()

        def _placed_box(
            part_name: str,
            radial_dist: float,
            theta_rad: float,
            dim_axial: float,
            dim_radial: float,
            dim_tangent: float,
            axial_offset: float = 0.0,
        ) -> BBCube:
            deg = math.degrees(theta_rad)
            c_t, s_t = math.cos(theta_rad), math.sin(theta_rad)
            if ax == "y":
                cx = ox + radial_dist * s_t
                cy = oy + axial_offset
                cz = oz + radial_dist * c_t
                dims = (dim_tangent, dim_axial, dim_radial)
                rot = (0.0, deg, 0.0)
            elif ax == "z":
                cx = ox + radial_dist * c_t
                cy = oy + radial_dist * s_t
                cz = oz + axial_offset
                dims = (dim_radial, dim_tangent, dim_axial)
                rot = (0.0, 0.0, deg)
            else:  # "x"
                cx = ox + axial_offset
                cy = oy + radial_dist * c_t
                cz = oz + radial_dist * s_t
                dims = (dim_axial, dim_radial, dim_tangent)
                rot = (deg, 0.0, 0.0)
            hx, hy, hz = dims[0] * 0.5, dims[1] * 0.5, dims[2] * 0.5
            return self.add_cube(
                part_name,
                [cx - hx, cy - hy, cz - hz],
                [cx + hx, cy + hy, cz + hz],
                origin=[cx, cy, cz],
                rotation=rot,
                parent=grp,
                color=color,
                texture=texture,
            )

        # Tire segments
        for i in range(seg):
            theta = 2.0 * math.pi * i / seg
            _placed_box(f"{name}_tire_{i}", r_mid, theta, w, t_thick, seg_len)

        # Inner rim lip ring
        rim_thick = max(0.25, r_inner * 0.16)
        rim_mid = r_inner - rim_thick * 0.5
        rim_len = 2.0 * r_inner * math.tan(math.pi / seg) * 1.03
        for i in range(seg):
            theta = 2.0 * math.pi * i / seg
            _placed_box(f"{name}_rim_{i}", rim_mid, theta, w * 0.84, rim_thick, rim_len)

        # Hub
        hub_r = max(0.35, r_inner * 0.28)
        hub_w = w * 0.92
        _placed_box(f"{name}_hub", 0.0, 0.0, hub_w, hub_r * 2.0, hub_r * 2.0)

        # Spokes
        n_spokes = max(0, int(spokes))
        spoke_len = max(0.2, r_inner - hub_r * 0.6)
        spoke_thick = max(0.2, r_inner * 0.18)
        for i in range(n_spokes):
            theta = 2.0 * math.pi * i / n_spokes
            _placed_box(
                f"{name}_spoke_{i}",
                hub_r * 0.5 + spoke_len * 0.5,
                theta,
                w * 0.42,
                spoke_len,
                spoke_thick,
                axial_offset=w * 0.12,
            )

        # Brake disc + caliper
        if include_brake and r_inner > 0.8:
            disc_r = r_inner * 0.72
            disc_segs = 8
            disc_seg_len = 2.0 * disc_r * math.tan(math.pi / disc_segs) * 1.03
            disc_radial = disc_r * 0.52
            for i in range(disc_segs):
                theta = 2.0 * math.pi * i / disc_segs
                _placed_box(
                    f"{name}_brake_disc_{i}",
                    disc_r - disc_radial * 0.5,
                    theta,
                    max(0.2, w * 0.10),
                    disc_radial,
                    disc_seg_len,
                    axial_offset=-w * 0.18,
                )
            _placed_box(
                f"{name}_brake_caliper",
                disc_r * 0.85,
                math.pi * 0.25,
                max(0.35, w * 0.26),
                disc_r * 0.36,
                disc_r * 0.42,
                axial_offset=-w * 0.18,
            )

        return grp

    def add_wheel_arch(
        self,
        name: str,
        center: Sequence[float],
        wheel_r: float,
        x_inner: float,
        x_outer: float,
        y_floor_cut: Optional[float] = None,
        parent: Optional[Union[BBGroup, str]] = None,
        flare_thick: float = 0.5,
        liner_thick: float = 0.5,
        arch_gap: float = 0.7,
        segments: int = 11,
        angle_step_deg: float = 18.5,
        include_legs: bool = True,
        include_backwall: bool = False,
        flare_color: int = 0,
        liner_color: int = 1,
        texture: Optional[int] = 0,
    ) -> Dict[str, Any]:
        """Create an N-segment chord-matched wheel arch flare and dark inner liner.

        All segment rotations are normalized strictly within `[-90, +90]` degrees
        via `normalize_upright_angle()`, and odd segments shift laterally by
        `0.025u` inward to eliminate adjacent Z-fighting. Works on both `+X`
        (`x_outer > x_inner`) and `-X` (`x_outer < x_inner`) sides.
        """
        cx_orig, cy, cz = float(center[0]), float(center[1]), float(center[2])
        n_seg = max(3, int(segments))
        f_thick = max(0.25, float(flare_thick))
        l_thick = max(0.25, float(liner_thick))
        step_deg = float(angle_step_deg)

        liner_inner_r = float(wheel_r) + float(arch_gap)
        liner_r_mid = liner_inner_r + l_thick * 0.5
        arch_r_in = liner_inner_r + 0.10
        arch_r_out = arch_r_in + f_thick
        r_mid = 0.5 * (arch_r_in + arch_r_out)

        half_rad = math.radians(step_deg * 0.5)
        raw_in_chord = 2.0 * arch_r_in * math.tan(half_rad)
        seg_len = max(0.5, math.ceil((raw_in_chord + 0.06) * 2.0) / 2.0)
        liner_len = max(0.25, seg_len - 0.08)
        corner_overshoot = math.hypot(arch_r_out, seg_len * 0.5) - arch_r_out

        is_plus_x = float(x_outer) >= float(x_inner)
        x_lo = min(float(x_inner), float(x_outer))
        x_hi = max(float(x_inner), float(x_outer))
        inward_dir = -1.0 if is_plus_x else 1.0
        cull_face = "west" if is_plus_x else "east"

        base_w = snap_dim(x_hi - x_lo, step=0.5, min_val=0.5)
        base_cx = 0.5 * (x_lo + x_hi)

        grp = self.add_group(name, origin=[base_cx, cy, cz], parent=parent, color=flare_color)
        flares: List[BBCube] = []
        liners: List[BBCube] = []
        legs: List[BBCube] = []
        backwall: Optional[BBCube] = None

        half_idx = (n_seg - 1) * 0.5
        for i in range(n_seg):
            raw_deg = round((i - half_idx) * step_deg, 2)
            theta = math.radians(raw_deg)
            deg = normalize_upright_angle(raw_deg)
            py = cy + r_mid * math.cos(theta)
            pz = cz + r_mid * math.sin(theta)
            x_shift = inward_dir * (0.025 if (i % 2 == 1) else 0.0)
            xi = base_cx - base_w * 0.5 + x_shift
            xo = base_cx + base_w * 0.5 + x_shift

            flare = self.add_cube(
                f"{name}_flare_{i}",
                [xi, py - f_thick * 0.5, pz - seg_len * 0.5],
                [xo, py + f_thick * 0.5, pz + seg_len * 0.5],
                origin=[base_cx + x_shift, py, pz],
                rotation=[deg, 0.0, 0.0],
                parent=grp,
                color=flare_color,
                texture=texture,
            )
            flare.faces[cull_face] = {"uv": [0.0, 0.0, 0.0, 0.0], "texture": None}
            flares.append(flare)

            ly = cy + liner_r_mid * math.cos(theta)
            lz = cz + liner_r_mid * math.sin(theta)
            if is_plus_x:
                l_xo = x_hi - 0.50 + x_shift
                l_xi = x_lo - 0.55 + x_shift
            else:
                l_xi = x_lo + 0.50 + x_shift
                l_xo = x_hi + 0.55 + x_shift
            l_lo, l_hi = min(l_xi, l_xo), max(l_xi, l_xo)
            l_w = snap_dim(l_hi - l_lo, step=0.5, min_val=0.5)
            l_cx = 0.5 * (l_lo + l_hi)
            liner = self.add_cube(
                f"{name}_liner_{i}",
                [l_cx - l_w * 0.5, ly - l_thick * 0.5, lz - liner_len * 0.5],
                [l_cx + l_w * 0.5, ly + l_thick * 0.5, lz + liner_len * 0.5],
                origin=[l_cx, ly, lz],
                rotation=[deg, 0.0, 0.0],
                parent=grp,
                color=liner_color,
                texture=texture,
            )
            liner.faces[cull_face] = {"uv": [0.0, 0.0, 0.0, 0.0], "texture": None}
            liners.append(liner)

        leg_y_cut = float(y_floor_cut) if y_floor_cut is not None else max(0.0, cy - float(wheel_r) * 0.6)
        leg_y_top = cy - 0.15
        if include_legs and leg_y_top > leg_y_cut + 0.1:
            leg_x_shift = inward_dir * 0.05
            for tag, lz in (("rear", cz - r_mid), ("front", cz + r_mid)):
                leg = self.add_cube(
                    f"{name}_leg_{tag}",
                    [base_cx - base_w * 0.5 + leg_x_shift, leg_y_cut, lz - 0.75],
                    [base_cx + base_w * 0.5 + leg_x_shift, leg_y_top, lz + 0.75],
                    origin=[base_cx + leg_x_shift, 0.5 * (leg_y_cut + leg_y_top), lz],
                    parent=grp,
                    color=flare_color,
                    texture=texture,
                )
                leg.faces[cull_face] = {"uv": [0.0, 0.0, 0.0, 0.0], "texture": None}
                legs.append(leg)

                if is_plus_x:
                    ll_x0 = x_lo - 0.55 + leg_x_shift
                    ll_x1 = x_hi - 0.55 + leg_x_shift
                else:
                    ll_x0 = x_lo + 0.55 + leg_x_shift
                    ll_x1 = x_hi + 0.55 + leg_x_shift
                ll_w = snap_dim(max(0.5, ll_x1 - ll_x0), step=0.5, min_val=0.5)
                ll_cx = 0.5 * (ll_x0 + ll_x1)
                leg_liner = self.add_cube(
                    f"{name}_leg_liner_{tag}",
                    [ll_cx - ll_w * 0.5, leg_y_cut + 0.03, lz - 0.55],
                    [ll_cx + ll_w * 0.5, leg_y_top + 0.25, lz + 0.55],
                    origin=[ll_cx, 0.5 * (leg_y_cut + 0.03 + leg_y_top + 0.25), lz],
                    parent=grp,
                    color=liner_color,
                    texture=texture,
                )
                leg_liner.faces[cull_face] = {"uv": [0.0, 0.0, 0.0, 0.0], "texture": None}
                legs.append(leg_liner)

        if include_backwall:
            well_z0 = cz - (float(wheel_r) + 1.0)
            well_z1 = cz + (float(wheel_r) + 1.0)
            well_y1 = cy + float(wheel_r) + 0.5
            bw_x = float(x_inner)
            if is_plus_x:
                bw_x0, bw_x1 = bw_x - 0.50, bw_x
            else:
                bw_x0, bw_x1 = bw_x, bw_x + 0.50
            backwall = self.add_cube(
                f"{name}_backwall",
                [bw_x0, leg_y_cut + 0.06, well_z0],
                [bw_x1, well_y1, well_z1],
                origin=[0.5 * (bw_x0 + bw_x1), 0.5 * (leg_y_cut + 0.06 + well_y1), cz],
                parent=grp,
                color=liner_color,
                texture=texture,
            )
            backwall.faces[cull_face] = {"uv": [0.0, 0.0, 0.0, 0.0], "texture": None}

        _ = cx_orig
        return {
            "group": grp,
            "flares": flares,
            "liners": liners,
            "legs": legs,
            "backwall": backwall,
            "arch_gap": float(liner_inner_r - float(wheel_r)),
            "crown_y": float(cy + arch_r_out),
            "corner_overshoot": float(corner_overshoot),
        }

    def add_catenary_wire(
        self,
        name: str,
        p0: Sequence[float],
        p1: Sequence[float],
        sag: float = 2.0,
        segments: int = 6,
        thickness: float = 0.35,
        parent: Optional[Union[BBGroup, str]] = None,
        color: int = 0,
        texture: Optional[int] = 0,
    ) -> BBGroup:
        """Create a sagging catenary cable connecting `p0` and `p1`."""
        a = np.asarray(p0, dtype=np.float64)
        b = np.asarray(p1, dtype=np.float64)
        mid = (a + b) * 0.5
        grp = self.add_group(name, origin=mid.tolist(), parent=parent, color=color)

        n = max(1, int(segments))
        t_val = max(0.1, float(thickness))
        half_t = t_val * 0.5
        denom = 1.0 - math.cosh(1.2)

        pts: List[np.ndarray] = []
        for i in range(n + 1):
            u = i / n
            p = a * (1.0 - u) + b * u
            # Normalized catenary curve: 0 at ends, 1 at u=0.5
            sag_factor = (math.cosh(1.2 * (2.0 * u - 1.0)) - math.cosh(1.2)) / denom
            p[1] -= float(sag) * sag_factor
            pts.append(p)

        for i in range(n):
            qa, qb = pts[i], pts[i + 1]
            diff = qb - qa
            seg_len = float(np.linalg.norm(diff))
            if seg_len < 1e-6:
                continue
            center = (qa + qb) * 0.5
            half_len = seg_len * 0.5 + t_val * 0.15
            rot = align_z_axis_to_vec(diff)
            self.add_cube(
                f"{name}_seg_{i}",
                [center[0] - half_t, center[1] - half_t, center[2] - half_len],
                [center[0] + half_t, center[1] + half_t, center[2] + half_len],
                origin=center.tolist(),
                rotation=rot,
                parent=grp,
                color=color,
                texture=texture,
            )
        return grp

    def add_caster_wheel(
        self,
        name: str,
        radius: float = 1.6,
        wheel_width: float = 1.1,
        y_base: float = 0.0,
        center_x: float = 0.0,
        center_z: float = 0.0,
        axis: str = "x",
        fork_height: float = 1.4,
        fork_thickness: float = 0.35,
        plate_thickness: float = 0.35,
        plate_size: Optional[float] = None,
        parent: Optional[Union[BBGroup, str]] = None,
        wheel_color: int = 0,
        metal_color: int = 1,
        texture: Optional[int] = 0,
    ) -> BBGroup:
        """Create a compact cube-only caster wheel grounded flush at `y_base`.

        Builds an inscribed regular-octagon wheel from 4 staggered-width slabs
        (eliminating 45° star corners and sidewall Z-fighting), a steel fork yoke,
        axle pin, and top mounting plate.
        """
        r = max(0.4, float(radius))
        w = max(0.3, float(wheel_width))
        y0 = float(y_base)
        cx, cz = float(center_x), float(center_z)
        ax = axis.lower()

        # Regular octagon inscribed in radius r: flat edge midpoint at r * cos(pi/8)
        flat_r = r * math.cos(math.pi / 8.0)
        half_side = r * math.sin(math.pi / 8.0)
        wy = y0 + flat_r

        ft = max(0.15, float(fork_thickness))
        pt = max(0.15, float(plate_thickness))
        fh = max(0.4, float(fork_height))
        fork_clearance = 0.14
        plate_y0 = wy + max(flat_r, r * 0.92) + fh * 0.25
        plate_y1 = plate_y0 + pt
        p_sz = float(plate_size) if plate_size is not None else max(w + 2.0 * (fork_clearance + ft) + 0.3, r * 1.45)

        grp = self.add_group(name, origin=[cx, wy, cz], parent=parent, color=metal_color)

        # 4 staggered-width slabs forming an exact regular octagon (zero star spikes, zero Z-fighting)
        width_step = min(0.04, w * 0.08)
        for i, deg in enumerate((0.0, 45.0, 90.0, 135.0)):
            deg_norm = normalize_upright_angle(deg)
            slab_w = max(0.12, w - width_step * i)
            hw = slab_w * 0.5
            if ax == "z":
                f_pt = [cx - half_side, wy - flat_r, cz - hw]
                t_pt = [cx + half_side, wy + flat_r, cz + hw]
                rot = [0.0, 0.0, deg_norm]
            else:  # "x"
                f_pt = [cx - hw, wy - flat_r, cz - half_side]
                t_pt = [cx + hw, wy + flat_r, cz + half_side]
                rot = [deg_norm, 0.0, 0.0]
            self.add_cube(
                f"{name}_wheel_{i}",
                f_pt,
                t_pt,
                origin=[cx, wy, cz],
                rotation=rot,
                parent=grp,
                color=wheel_color,
                texture=texture,
            )

        # Axle pin running through wheel and both fork cheeks
        axle_r = max(0.14, min(0.32, r * 0.18))
        axle_hw = w * 0.5 + fork_clearance + ft + 0.12
        if ax == "z":
            self.add_cube(
                f"{name}_axle",
                [cx - axle_r, wy - axle_r, cz - axle_hw],
                [cx + axle_r, wy + axle_r, cz + axle_hw],
                origin=[cx, wy, cz],
                parent=grp,
                color=metal_color,
                texture=texture,
            )
            # Fork yoke cheeks on -Z and +Z sides
            arm_span = max(0.55, axle_r * 2.8)
            for sgn, tag in ((-1.0, "a"), (1.0, "b")):
                az0 = cz + sgn * (w * 0.5 + fork_clearance)
                az1 = cz + sgn * (w * 0.5 + fork_clearance + ft)
                self.add_cube(
                    f"{name}_fork_{tag}",
                    [cx - arm_span * 0.5, wy - axle_r - 0.12, min(az0, az1)],
                    [cx + arm_span * 0.5, plate_y0 + 0.04, max(az0, az1)],
                    origin=[cx, wy, (az0 + az1) * 0.5],
                    parent=grp,
                    color=metal_color,
                    texture=texture,
                )
        else:
            self.add_cube(
                f"{name}_axle",
                [cx - axle_hw, wy - axle_r, cz - axle_r],
                [cx + axle_hw, wy + axle_r, cz + axle_r],
                origin=[cx, wy, cz],
                parent=grp,
                color=metal_color,
                texture=texture,
            )
            # Fork yoke cheeks on -X and +X sides
            arm_span = max(0.55, axle_r * 2.8)
            for sgn, tag in ((-1.0, "L"), (1.0, "R")):
                ax0 = cx + sgn * (w * 0.5 + fork_clearance)
                ax1 = cx + sgn * (w * 0.5 + fork_clearance + ft)
                self.add_cube(
                    f"{name}_fork_{tag}",
                    [min(ax0, ax1), wy - axle_r - 0.12, cz - arm_span * 0.5],
                    [max(ax0, ax1), plate_y0 + 0.04, cz + arm_span * 0.5],
                    origin=[(ax0 + ax1) * 0.5, wy, cz],
                    parent=grp,
                    color=metal_color,
                    texture=texture,
                )

        # Steel mounting top plate
        hp = p_sz * 0.5
        self.add_cube(
            f"{name}_plate",
            [cx - hp, plate_y0, cz - hp],
            [cx + hp, plate_y1, cz + hp],
            origin=[cx, (plate_y0 + plate_y1) * 0.5, cz],
            parent=grp,
            color=metal_color,
            texture=texture,
        )
        return grp

    def add_sloped_enclosure_top(
        self,
        name: str,
        width: float,
        depth: float,
        y_front: float,
        pitch_deg: float = 12.0,
        center_x: float = 0.0,
        center_z: float = 0.0,
        wall_thickness: float = 1.0,
        lid_thickness: float = 1.0,
        lid_overhang: float = 0.6,
        lid_split: int = 1,
        lid_gap: float = 0.3,
        lid_open_deg: float = 0.0,
        parent: Optional[Union[BBGroup, str]] = None,
        color: int = 0,
        lid_color: Optional[int] = None,
        texture: Optional[int] = 0,
    ) -> Dict[str, Any]:
        """Build a cube-only sloped enclosure rim and hinged lid(s) from one shared `pitch_deg`.

        Derives the rear riser height, angled side cheek overlaps (filling the wedge
        gap between unrotated vertical walls and the sloped lid), and hinge pivot
        directly from `pitch_deg` with built-in clearances to prevent Z-fighting.
        """
        w = float(width)
        d = float(depth)
        yf = float(y_front)
        cx, cz = float(center_x), float(center_z)
        wt = max(0.35, float(wall_thickness))
        lt = max(0.25, float(lid_thickness))
        ov = max(0.0, float(lid_overhang))
        pitch = float(np.clip(pitch_deg, 0.0, 45.0))
        pitch_rad = math.radians(pitch)
        cos_p = math.cos(pitch_rad)
        sin_p = math.sin(pitch_rad)
        tan_p = math.tan(pitch_rad)

        hw, hd = w * 0.5, d * 0.5
        z_back = cz - hd
        z_front = cz + hd
        drop = d * tan_p
        y_back = yf + drop
        slope_run = d / max(cos_p, 1e-6)
        l_col = color if lid_color is None else int(lid_color)

        grp = self.add_group(name, origin=[cx, yf, cz], parent=parent, color=color)
        cheeks: List[BBCube] = []

        if pitch > 0.25:
            # Back wall riser between left & right cheeks (strictly above y_front)
            back_riser = self.add_cube(
                f"{name}_back_riser",
                [cx - hw + wt, yf, z_back],
                [cx + hw - wt, y_back, z_back + wt],
                parent=grp,
                color=color,
                texture=texture,
            )
            back_riser.faces["down"] = {"uv": [0.0, 0.0, 0.0, 0.0], "texture": None}

            # Angled side cheeks rotated by +pitch around rear-top pivot + recessed gussets
            # so there is zero wedge gap, zero poke-out behind z_back, and zero Z-fighting.
            cheek_thick = max(drop * cos_p * 0.62, min(wt, max(0.35, drop * 0.5)))
            s_back = cheek_thick * tan_p
            gusset_z_end = min(z_front - 0.15, z_back + d * 0.55)
            gusset_top = max(yf + 0.05, y_back - (gusset_z_end - z_back) * tan_p - 0.05)

            cheek_w = max(0.2, wt - 0.08)
            gusset_w = max(0.14, cheek_w - 0.12)
            rear_w = max(0.10, gusset_w - 0.06)
            for sgn, tag in ((-1.0, "L"), (1.0, "R")):
                xc = cx + sgn * (hw - wt * 0.5)
                if gusset_z_end > z_back + 0.1 and gusset_top > yf + 0.04:
                    # Unrotated rear gusset sits strictly inside cheek X-width and below slope line
                    gusset = self.add_cube(
                        f"{name}_cheek_gusset_{tag}",
                        [xc - gusset_w * 0.5, yf - 0.15, z_back + 0.02],
                        [xc + gusset_w * 0.5, gusset_top, gusset_z_end],
                        parent=grp,
                        color=color,
                        texture=texture,
                    )
                    gusset.faces["up"] = {"uv": [0.0, 0.0, 0.0, 0.0], "texture": None}
                if gusset_z_end > z_back + 0.1:
                    # Monotone Z-stepped rear upper filler(s) tucked inside gusset X-width
                    # above gusset_top so each step's top-front corner hugs the slope line
                    # right behind z_back + s_back without a stair-step notch in side views.
                    z_cut = s_back * cos_p
                    z_outer = min(z_front - 0.15, z_back + max(wt, s_back + 0.12))
                    h_diff = (y_back - 0.04) - gusset_top
                    if h_diff > 2.5:
                        n_steps = 3
                    elif h_diff > 1.5:
                        n_steps = 2
                    else:
                        n_steps = 1
                    z_widths: List[float] = []
                    for sk in range(n_steps):
                        if sk == 0:
                            z_widths.append(max(0.08, z_outer - z_back))
                        else:
                            z_widths.append(max(0.08, z_cut * (1.0 - sk / n_steps)))

                    built_steps: List[Tuple[str, float, float, float]] = []
                    prev_y = gusset_top + 0.015
                    for sk, zw in enumerate(z_widths):
                        top_y = y_back - zw * tan_p - 0.03
                        if top_y <= prev_y + 0.02:
                            continue
                        step_name = (
                            f"{name}_cheek_rear_{tag}"
                            if not built_steps
                            else f"{name}_cheek_rear_{tag}_{len(built_steps)}"
                        )
                        built_steps.append((step_name, prev_y, top_y, z_back + zw))
                        prev_y = top_y + 0.015

                    for idx, (step_name, sy0, sy1, sz1) in enumerate(built_steps):
                        rear_fill = self.add_cube(
                            step_name,
                            [xc - rear_w * 0.5, sy0, z_back + 0.02],
                            [xc + rear_w * 0.5, sy1, sz1],
                            parent=grp,
                            color=color,
                            texture=texture,
                        )
                        rear_fill.faces["down"] = {"uv": [0.0, 0.0, 0.0, 0.0], "texture": None}
                        if idx < len(built_steps) - 1:
                            rear_fill.faces["up"] = {"uv": [0.0, 0.0, 0.0, 0.0], "texture": None}
                cheek = self.add_cube(
                    f"{name}_cheek_{tag}",
                    [xc - cheek_w * 0.5, y_back - cheek_thick, z_back + s_back],
                    [xc + cheek_w * 0.5, y_back, z_back + slope_run],
                    origin=[xc, y_back, z_back],
                    rotation=[pitch, 0.0, 0.0],
                    parent=grp,
                    color=color,
                    texture=texture,
                )
                cheeks.append(cheek)

            # Front landing lip tucked cleanly just inside the front wall (zero overlap with wall_front)
            self.add_cube(
                f"{name}_front_lip",
                [cx - hw + wt + 0.04, yf - 0.45, z_front - wt - 0.45],
                [cx + hw - wt - 0.04, yf - 0.02, z_front - wt - 0.02],
                parent=grp,
                color=color,
                texture=texture,
            )
        else:
            # Flat cap rim
            self.add_cube(
                f"{name}_rim_frame",
                [cx - hw, yf - 0.4, z_back],
                [cx + hw, yf, z_front],
                parent=grp,
                color=color,
                texture=texture,
            )

        # Hinged lid group(s) sharing the exact same pitch_deg & rear hinge line
        n_lids = max(1, int(lid_split))
        total_lid_w = w + 2.0 * ov
        gap = max(0.0, float(lid_gap)) if n_lids > 1 else 0.0
        panel_w = (total_lid_w - gap * (n_lids - 1)) / n_lids
        lid_len = slope_run + ov
        lid_rot_x = pitch - float(lid_open_deg)

        hinge_groups: List[BBGroup] = []
        lid_cubes: List[BBCube] = []
        x_cursor = cx - total_lid_w * 0.5

        for i in range(n_lids):
            px0 = x_cursor
            px1 = px0 + panel_w
            pcx = (px0 + px1) * 0.5
            x_cursor = px1 + gap

            h_grp = self.add_group(
                f"{name}_lid_hinge_{i}",
                origin=[pcx, y_back, z_back],
                rotation=[lid_rot_x, 0.0, 0.0],
                parent=grp,
                color=l_col,
            )
            hinge_groups.append(h_grp)

            # +0.04u vertical clearance off the rim prevents lid-to-cheek Z-fighting
            lid = self.add_cube(
                f"{name}_lid_{i}",
                [px0, y_back + 0.04, z_back - 0.15],
                [px1, y_back + 0.04 + lt, z_back + lid_len],
                origin=[pcx, y_back, z_back],
                parent=h_grp,
                color=l_col,
                texture=texture,
            )
            lid_cubes.append(lid)

            # Small hinge barrel knuckle mounted flush on back seam
            khw = max(0.35, min(0.9, panel_w * 0.1))
            self.add_cube(
                f"{name}_hinge_pin_{i}",
                [pcx - khw, y_back - 0.25, z_back - 0.35],
                [pcx + khw, y_back + 0.28, z_back + 0.15],
                origin=[pcx, y_back, z_back],
                parent=grp,
                color=l_col,
                texture=texture,
            )

        return {
            "group": grp,
            "hinge_groups": hinge_groups,
            "lids": lid_cubes,
            "cheeks": cheeks,
            "y_back": y_back,
            "y_front": yf,
            "pitch_deg": pitch,
        }

    def add_sloped_rim_cap(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Alias for `add_sloped_enclosure_top()`."""
        return self.add_sloped_enclosure_top(*args, **kwargs)

    def add_foliage_cluster(
        self,
        name: str,
        center: Sequence[float],
        radius: float = 6.0,
        planes: int = 5,
        parent: Optional[Union[BBGroup, str]] = None,
        color: int = 0,
        texture: Optional[int] = 0,
        seed: int = 0,
    ) -> BBGroup:
        """Create crossed zero-thickness alpha-cutout planes for low-poly foliage."""
        c = [float(center[0]), float(center[1]), float(center[2])]
        r = float(radius)
        n = max(2, int(planes))
        grp = self.add_group(name, origin=c, parent=parent, color=color)

        for i in range(n):
            yaw = (180.0 * i / n)
            tilt_x = (((i * 37 + seed * 17) % 31) - 15) * 1.4
            tilt_z = (((i * 23 + seed * 13) % 25) - 12) * 1.0
            plane_faces = {
                fn: {"uv": [0.0, 0.0, 0.0, 0.0], "texture": None}
                for fn in FACE_NAMES
            }
            plane_faces["north"] = {"uv": [0.0, 0.0, 16.0, 16.0], "texture": texture}
            plane_faces["south"] = {"uv": [0.0, 0.0, 16.0, 16.0], "texture": texture}
            self.add_cube(
                f"{name}_leaf_plane_{i}",
                [c[0] - r, c[1] - r, c[2]],
                [c[0] + r, c[1] + r, c[2]],
                origin=c,
                rotation=[round(tilt_x, 2), round(yaw, 2), round(tilt_z, 2)],
                parent=grp,
                faces=plane_faces,
                shade=False,
                color=color,
                alpha_cutout=True,
                texture=texture,
            )
        return grp

    # -- Texture Atlas ------------------------------------------------------

    def set_texture_atlas(self, pil_image: Any, name: str = "atlas.png") -> Dict[str, Any]:
        """Embed a PIL RGBA image as the project's base64 PNG texture atlas."""
        img = pil_image.convert("RGBA")
        w, h = img.size
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        data_uri = f"data:image/png;base64,{b64}"

        self.resolution = (int(w), int(h))
        tex_dict: Dict[str, Any] = {
            "path": "",
            "name": str(name),
            "folder": "",
            "namespace": "",
            "id": "0",
            "width": int(w),
            "height": int(h),
            "uv_width": int(w),
            "uv_height": int(h),
            "particle": True,
            "layers_enabled": False,
            "sync_to_project": "",
            "render_mode": "default",
            "render_sides": "auto",
            "frame_time": 1,
            "frame_order_type": "loop",
            "frame_order": "",
            "frame_interpolate": False,
            "visible": True,
            "internal": True,
            "saved": True,
            "uuid": self.textures[0]["uuid"] if self.textures else _new_uuid(),
            "relative_path": "",
            "source": data_uri,
        }
        if self.textures:
            self.textures[0] = tex_dict
        else:
            self.textures.append(tex_dict)
        return tex_dict

    # -- Serialization ------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "meta": {
                "format_version": "4.10",
                "model_format": "free",
                "box_uv": False,
            },
            "name": self.name,
            "model_identifier": self.model_identifier,
            "visible_box": list(self.visible_box),
            "variable_placeholders": self.variable_placeholders,
            "resolution": {"width": int(self.resolution[0]), "height": int(self.resolution[1])},
            "elements": [e.to_dict() for e in self.elements],
            "outliner": [n.to_dict() if isinstance(n, BBGroup) else str(n) for n in self.outliner],
            "textures": copy.deepcopy(self.textures),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BBModelProject":
        res = data.get("resolution", {"width": 64, "height": 64})
        proj = cls(
            name=str(data.get("name", "model")),
            model_identifier=str(data.get("model_identifier", data.get("name", "model"))),
            resolution=(int(res.get("width", 64)), int(res.get("height", 64))),
        )
        proj.visible_box = [int(x) for x in data.get("visible_box", [1, 1, 0])]
        proj.variable_placeholders = str(data.get("variable_placeholders", ""))
        for el in data.get("elements", []):
            if el.get("type", "cube") == "mesh":
                proj.elements.append(BBMesh.from_dict(el))
            else:
                proj.elements.append(BBCube.from_dict(el))
        for node in data.get("outliner", []):
            if isinstance(node, dict):
                proj.outliner.append(BBGroup.from_dict(node))
            else:
                proj.outliner.append(str(node))
        proj.textures = copy.deepcopy(data.get("textures", []))
        return proj

    def save(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: Union[str, Path]) -> "BBModelProject":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    # -- Minecraft Java 1.21.11+ Export -------------------------------------

    def export_java_1_21_11(
        self,
        path: Union[str, Path],
        texture_ref: str = "minecraft:block/model",
    ) -> Path:
        """Export a cube-only model to Minecraft Java Edition 1.21.11+ JSON format.

        Supports arbitrary multi-axis `{origin, x, y, z}` element rotation and
        normalizes pixel-space UVs into Java's 0..16 UV coordinate space.
        Raises ValueError if any mesh element exists.
        """
        for el in self.elements:
            if isinstance(el, BBMesh):
                raise ValueError(
                    f"Cannot export mesh element {el.name!r} to Java Edition JSON format (cube-only)."
                )

        res_w, res_h = float(max(1, self.resolution[0])), float(max(1, self.resolution[1]))
        uv_sx, uv_sy = 16.0 / res_w, 16.0 / res_h

        java_elements: List[Dict[str, Any]] = []
        for el, parent_chain in self.iter_elements_with_parents():
            assert isinstance(el, BBCube)
            inf = float(el.inflate)
            f_loc = [float(el.from_pt[i]) - inf for i in range(3)]
            t_loc = [float(el.to_pt[i]) + inf for i in range(3)]
            o_loc = np.asarray(el.origin, dtype=np.float64)

            # Compose element + parent chain rotation matrices & origin
            r_total = euler_zyx_matrix(el.rotation)
            o_world = o_loc.copy()
            for grp in parent_chain:
                r_total = euler_zyx_matrix(grp.rotation) @ r_total
                o_world = transform_point(o_world, grp.origin, grp.rotation)

            shift = o_world - o_loc
            f_world = [f_loc[i] + float(shift[i]) for i in range(3)]
            t_world = [t_loc[i] + float(shift[i]) for i in range(3)]
            euler_world = matrix_to_euler_zyx(r_total)

            faces_out: Dict[str, Dict[str, Any]] = {}
            for fn in FACE_NAMES:
                fdata = el.faces.get(fn)
                if not fdata or fdata.get("texture") is None:
                    continue
                uv = fdata.get("uv", [0.0, 0.0, res_w, res_h])
                j_face: Dict[str, Any] = {
                    "uv": [
                        round(float(uv[0]) * uv_sx, 5),
                        round(float(uv[1]) * uv_sy, 5),
                        round(float(uv[2]) * uv_sx, 5),
                        round(float(uv[3]) * uv_sy, 5),
                    ],
                    "texture": "#0",
                }
                if fdata.get("rotation"):
                    j_face["rotation"] = int(fdata["rotation"])
                faces_out[fn] = j_face

            elem_dict: Dict[str, Any] = {
                "name": el.name,
                "from": _round_vec(f_world, 4),
                "to": _round_vec(t_world, 4),
                "faces": faces_out,
            }
            if not el.shade:
                elem_dict["shade"] = False
            if any(abs(a) > 1e-4 for a in euler_world):
                elem_dict["rotation"] = {
                    "origin": _round_vec(o_world.tolist(), 4),
                    "x": round(euler_world[0], 4),
                    "y": round(euler_world[1], 4),
                    "z": round(euler_world[2], 4),
                    "rescale": False,
                }
            java_elements.append(elem_dict)

        out = {
            "format_version": "1.21.11",
            "credit": "Generated with minecraft-lowpoly-modeling",
            "texture_size": [int(self.resolution[0]), int(self.resolution[1])],
            "textures": {
                "0": texture_ref,
                "particle": texture_ref,
            },
            "elements": java_elements,
        }
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2), encoding="utf-8")
        return p


__all__ = [
    "FACE_NAMES",
    "CUBE_FACE_NORMALS",
    "BBGroup",
    "BBCube",
    "BBMesh",
    "BBModelProject",
    "euler_zyx_matrix",
    "matrix_to_euler_zyx",
    "align_z_axis_to_vec",
    "transform_point",
    "apply_parent_chain",
    "mirror_rotation_x",
    "snap_dim",
    "normalize_upright_angle",
    "get_cube_face_corners",
    "get_cube_corners_world",
    "get_cube_face_corners_world",
    "get_mesh_vertices_world",
]
