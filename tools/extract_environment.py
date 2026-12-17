"""Rebuild cached CrazyRun geometry from an already downloaded, pinned checkout.

Usage: python tools/extract_environment.py PATH_TO_LASER_CRAZYFLIE
This is an offline extraction utility; experiments never access the network.
"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import shutil
import numpy as np
import trimesh
import yaml

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "0944388bd22c32618f12130811fe55f32c90a2c0"
OBJECTS = ["Cube", "Cube.001", "Cube.002", "Cube.003", "Cube.004", "Cube.005", "Cube.006"]
YAW_SIGNS = np.deg2rad([-90., -125.3, 180., 129.9, 90., 13., 0.])


def read_obj(path):
    vertices, objects, faces = [], {}, {}
    name = None
    for line in path.read_text(encoding="utf-8").splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "o":
            name = words[1]
            objects[name], faces[name] = [], []
        elif words[0] == "v":
            objects[name].append(len(vertices))
            vertices.append([float(x) for x in words[1:4]])
        elif words[0] == "f":
            face = [int(x.split("/")[0])-1 for x in words[1:]]
            faces[name].extend([[face[0], face[k], face[k+1]] for k in range(1, len(face)-1)])
    return np.array(vertices), objects, faces


def extract(checkout):
    checkout = Path(checkout).resolve()
    commit = subprocess.check_output(["git", "-c", "safe.directory=*", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if commit != COMMIT:
        raise ValueError(f"Expected audited commit {COMMIT}; got {commit}")
    # Preserve the original course cache and all historical experiment hashes.
    asset_dir = ROOT / "assets" / "crazyrun" / "course_v2"
    asset_dir.mkdir(parents=True, exist_ok=True)
    source_dir = ROOT / "assets" / "crazyrun" / "source"
    source_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "config").mkdir(exist_ok=True)
    model_dir = checkout / "laser_gazebo_resources" / "models"
    names, centres, rotations, halves, gates, mesh_triangles, copied = [], [], [], [], [], [], []
    original_collision = []
    reference_files = ["README.md", "laser_gazebo_resources/worlds/crazyflie_map.world",
                       "laser_uav_simulation/models/laser_uavs_description/sdf/crazyflie.sdf.jinja",
                       "laser_uav_simulation/ROMFS/etc/init.d-posix/airframes/22002_crazyflie",
                       "laser_uav_simulation/tmux/one_drone_px4/configs/spawn.yaml",
                       "laser_uav_simulation/scripts/jinja_gen.py",
                       "laser_uav_managers/params/laser_uavs/crazyflie.yaml",
                       "laser_uav_controllers/params/nmpc_controller/crazyflie.yaml",
                       "laser_uav_planners/ros_packages/pmm_planner/params/crazyflie.yaml"]
    for relative in reference_files:
        path = checkout/relative
        destination = source_dir/"reference_files"/relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        copied.append({"path": str(destination.relative_to(ROOT)).replace("\\", "/"),
                       "upstream_path": relative, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    for model in ("obstacles_crazyrun", "base_crazyrun"):
        for path in (model_dir / model).rglob("*"):
            if path.is_file():
                destination = source_dir / model / path.relative_to(model_dir/model)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination)
                copied.append({"path": str(destination.relative_to(ROOT)).replace("\\", "/"),
                               "upstream_path": str(path.relative_to(checkout)).replace("\\", "/"),
                               "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        V, O, F = read_obj(model_dir/model/"meshes"/f"{model}.obj")
        mesh_triangles.append(V[np.vstack(list(F.values()))])
        stl = trimesh.load_mesh(model_dir/model/"meshes"/f"{model}.stl", process=False)
        original_collision.append(np.asarray(stl.triangles))
        if model == "base_crazyrun":
            for name, lo, hi in [("base_slab", [-4.5, -4.5, -.15], [.5, .5, 0]),
                                 ("starting_platform", [-.282104, -.282104, 0], [.282104, .282104, .058415])]:
                names.append(name); centres.append((np.array(lo)+hi)/2)
                rotations.append(np.eye(3)); halves.append((np.array(hi)-lo)/2+1e-6)
            continue
        missing_gate_triangles = V[F["Cube.006"]]
        for i, name in enumerate(OBJECTS):
            points = V[O[name]]
            frame = points[:32]
            centre = frame.mean(axis=0)
            _, _, vt = np.linalg.svd(frame[:, :2]-centre[:2])
            normal = np.r_[vt[-1], 0.]
            desired = np.array([np.cos(YAW_SIGNS[i]), np.sin(YAW_SIGNS[i]), 0.])
            if normal@desired < 0:
                normal = -normal
            R = np.column_stack((normal, [-normal[1], normal[0], 0.], [0, 0, 1.]))
            local = (points-centre)@R
            # OBJ vertices of the two supports are interleaved. Use connectivity,
            # never contiguous vertex slices, to keep the gap between posts open.
            if len(points) != 112:
                raise ValueError("Unexpected object topology; extraction needs review")
            parent = {index: index for index in O[name]}
            def find(index):
                while parent[index] != index:
                    index = parent[index]
                return index
            for face in F[name]:
                for vertex in face[1:]:
                    parent[find(vertex)] = find(face[0])
            groups = {}
            for index in O[name]:
                groups.setdefault(find(index), []).append(index)
            supports = [(V[indices]-centre)@R for indices in groups.values() if len(indices) == 40]
            if len(supports) != 2:
                raise ValueError("Expected exactly two connected support meshes")
            supports.sort(key=lambda support: float(support[:, 1].mean()))
            gates.append({"id": i+1, "legacy_id": 7 if i == 0 else i, "mesh_object": name, "centre": centre.tolist(),
                          "normal_yaw_rad": float(np.arctan2(normal[1], normal[0])),
                          "width": .5, "height": .5, "thickness": .05})
            # Padded enclosing bars preserve the 0.5 m opening up to export rounding.
            depth = np.max(np.abs(local[:32, 0]))+1e-6
            extent = np.max(np.abs(local[:32, 1:]), axis=0)+1e-6
            opening = np.min(np.abs(local[:8, 1:]), axis=0)-1e-6
            bounds = [([-depth, -extent[0], -extent[1]], [depth, -opening[0], extent[1]]),
                      ([-depth, opening[0], -extent[1]], [depth, extent[0], extent[1]]),
                      ([-depth, -extent[0], -extent[1]], [depth, extent[0], -opening[1]]),
                      ([-depth, -extent[0], opening[1]], [depth, extent[0], extent[1]])]
            for support in supports:
                bounds.append((support.min(axis=0)-1e-6, support.max(axis=0)+1e-6))
            gate_boxes = []
            for k, (lo, hi) in enumerate(bounds):
                lo, hi = np.array(lo), np.array(hi)
                names.append(f"G{i+1}_{'frame' if k < 4 else 'support'}_{k+1}")
                centres.append(centre+R@((lo+hi)/2)); rotations.append(R); halves.append((hi-lo)/2)
                gate_boxes.append((lo, hi))
            # Every original triangle is enclosed by at least one entire bar/support box.
            local_triangles = (V[F[name]]-centre)@R
            covered = np.zeros(len(local_triangles), dtype=bool)
            for lo, hi in gate_boxes:
                covered |= np.all((local_triangles >= lo-1e-9) & (local_triangles <= hi+1e-9), axis=(1, 2))
            if not covered.all():
                raise ValueError(f"{name}: boxes fail to enclose {sum(~covered)} triangles")
    original_collision = np.concatenate(original_collision)
    collision = np.concatenate((original_collision, missing_gate_triangles))
    np.savez_compressed(asset_dir/"geometry.npz", box_names=names, box_centres=centres,
                        box_rotations=rotations, box_half_extents=halves,
                        collision_triangles=collision, visual_triangles=np.concatenate(mesh_triangles))
    manifest = {"repository": "https://github.com/laser-robotics-research/laser_crazyflie", "commit": commit,
                "lus_commit": "07ea9d73c6c6a30462ca311e71caccaca22529b6",
                "component_definitions_commit": "d9f1be869a32104d0cfd855b468d2c10c0116771",
                "motor_source_audit_commit": "dc0d250317d9b69bf25eab40b1f74656b2615579",
                "correction": "Original STL omits Cube.006 (new G7, formerly G6). Add its 216 OBJ triangles for local collision validation.",
                "course_version": 2,
                "old_to_new_gate_ids": {"7": 1, "1": 2, "2": 3, "3": 4, "4": 5, "5": 6, "6": 7},
                "gate_order_source": "User correction: start at former G7, then former G1 through G6",
                "original_collision_triangles": len(original_collision), "corrected_collision_triangles": len(collision),
                "boxes": len(names), "all_obstacle_triangles_enclosed_by_boxes": True,
                "coordinates": "Gazebo world, Z up; identity model poses and mesh scales", "source_files": copied}
    (asset_dir/"provenance.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    environment = {"course_version": 2, "ground_plane_z": 0.0, "initial_position": [0., 0., .2], "initial_velocity": [0., 0., 0.],
                   "initial_acceleration": [0., 0., 0.], "initial_yaw": 0.,
                   "gate_order": list(range(1, 8)), "geometry_file": "assets/crazyrun/course_v2/geometry.npz", "gates": gates}
    (ROOT/"config"/"environment.yaml").write_text(yaml.safe_dump(environment, sort_keys=False), encoding="utf-8")
    print(f"Extracted {len(gates)} gates, {len(names)} boxes, {len(collision)} collision triangles")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout")
    extract(parser.parse_args().checkout)
