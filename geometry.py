"""World-frame CrazyRun geometry and independent triangle distance queries."""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import json
import numpy as np


@dataclass
class Gate:
    id: int
    c: np.ndarray
    R: np.ndarray
    w: float
    h: float
    thickness: float
    time: Optional[float] = None
    crossing_point: Optional[np.ndarray] = None

    def __post_init__(self):
        self.c = np.asarray(self.c, dtype=float)
        self.R = np.asarray(self.R, dtype=float)
        if self.c.shape != (3,) or self.R.shape != (3, 3):
            raise ValueError("Gate centre and rotation must have shapes (3,) and (3,3)")
        if not np.allclose(self.R.T @ self.R, np.eye(3), atol=1e-10) or not np.isclose(np.linalg.det(self.R), 1):
            raise ValueError("Gate rotation must be right-handed and orthonormal")

    @property
    def normal(self):
        return self.R[:, 0]

    def to_world(self, local):
        return np.asarray(local) @ self.R.T + self.c

    def to_local(self, world):
        return (np.asarray(world) - self.c) @ self.R


@dataclass
class Box:
    name: str
    c: np.ndarray
    R: np.ndarray
    half: np.ndarray

    def local(self, points):
        return (np.asarray(points) - self.c) @ self.R

    def distance(self, points):
        """Exact signed distance to a solid oriented box."""
        q = np.abs(self.local(points)) - self.half
        return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(np.max(q, axis=-1), 0)

    def corners(self):
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        return signs * self.half @ self.R.T + self.c


@dataclass
class Environment:
    gates: list
    boxes: list
    triangles: np.ndarray
    visual_triangles: np.ndarray
    provenance: dict


def rotation_yaw(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def load_environment(config):
    e = config["environment"]
    by_id = {g["id"]: g for g in e["gates"]}
    gates = []
    for gate_id in e["gate_order"]:
        g = by_id[gate_id]
        gates.append(Gate(g["id"], g["centre"], rotation_yaw(g["normal_yaw_rad"]),
                          g["width"], g["height"], g["thickness"]))
    path = Path(config["project_root"]) / e["geometry_file"]
    data = np.load(path)
    manifest_path = path.with_name("provenance.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    boxes = [Box(name, c, R, half) for name, c, R, half in
             zip(data["box_names"].tolist(), data["box_centres"], data["box_rotations"], data["box_half_extents"])]
    return Environment(gates, boxes, data["collision_triangles"], data["visual_triangles"], manifest)


def box_clearance(points, environment, radius):
    if not environment.boxes:
        return np.full(len(np.atleast_2d(points)), np.inf)
    return np.min(np.stack([box.distance(points) for box in environment.boxes]), axis=0) - radius


def point_triangle_distance(points, triangles, chunk_size=64, signed=True):
    """Triangle surface distance; ray parity also detects points inside closed solids.

    Uses original triangles, not the optimizer's boxes. No SciPy or rtree required.
    Meshes must be closed, consistently exported solids; edge hits are avoided by
    a non-axis-aligned ray. Optimization-box clearance is checked separately.
    """
    points = np.atleast_2d(points).astype(float)
    triangles = np.asarray(triangles, dtype=float)
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac = b - a, c - a
    normals = np.cross(ab, ac)
    nn = np.sum(normals * normals, axis=1)
    valid = nn > 1e-24
    a, b, c, ab, ac, normals, nn = [v[valid] for v in (a, b, c, ab, ac, normals, nn)]
    d00, d01, d11 = np.sum(ab*ab, axis=1), np.sum(ab*ac, axis=1), np.sum(ac*ac, axis=1)
    denominator = d00*d11-d01*d01
    direction = np.array([1., .371390676354, .173205080757])
    ray_h = np.cross(direction, ac)
    ray_det = np.sum(ab*ray_h, axis=1)
    ray_good = np.abs(ray_det) > 1e-12
    ray_inv = np.divide(1., ray_det, out=np.zeros_like(ray_det), where=ray_good)
    output = []
    for start in range(0, len(points), chunk_size):
        p = points[start:start+chunk_size, None, :]
        ap = p-a
        normal_distance = np.sum(ap*normals, axis=2)
        projection = ap - (normal_distance/nn)[..., None]*normals
        d20 = np.sum(projection*ab, axis=2)
        d21 = np.sum(projection*ac, axis=2)
        u = (d11*d20-d01*d21)/denominator
        v = (d00*d21-d01*d20)/denominator
        inside_face = (u >= 0) & (v >= 0) & (u+v <= 1)
        squared = np.where(inside_face, normal_distance**2/nn, np.inf)
        for x, y in ((a, b), (b, c), (c, a)):
            edge = y-x
            t = np.clip(np.sum((p-x)*edge, axis=2)/np.sum(edge*edge, axis=1), 0, 1)
            squared = np.minimum(squared, np.sum((p-x-t[..., None]*edge)**2, axis=2))
        distance = np.sqrt(np.min(squared, axis=1))
        if signed:
            ray_u = np.sum(ap*ray_h, axis=2)*ray_inv
            ray_q = np.cross(ap, ab)
            ray_v = np.sum(ray_q*direction, axis=2)*ray_inv
            ray_t = np.sum(ray_q*ac, axis=2)*ray_inv
            hits = ray_good & (ray_u > 1e-10) & (ray_v > 1e-10) & (ray_u+ray_v < 1-1e-10) & (ray_t > 1e-10)
            distance *= np.where(np.sum(hits, axis=1) % 2, -1., 1.)
        output.append(distance)
    return np.concatenate(output)
