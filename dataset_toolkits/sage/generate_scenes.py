#!/usr/bin/env python3
"""SAGE data generation: process -> simulate -> render.

Every SAGE scene is processed once (textured GLB per object, a Blender scene holding all cameras, a PyBullet scene).
A scene has A "floor objects" (tables, shelves, ... with at least 3 objects on top). For each floor object and each
of the 10 groups we sample a camera and simulate 49 frames with random velocity kicks on the objects on top of it
(simulation task ``task_idx = group * A + floor_idx``). Rendering a task produces the clip ``gi`` (global clip id):

    video/{gi:06d}.mkv        RGB video (Blender Cycles + OIDN)
    video_acc1/{gi:06d}.mkv   velocity-increment map: at every kick frame the camera-space velocity change of each
                              kicked object is painted on its frame-0 mask (gray elsewhere)
    video_traj/{gi:06d}.mkv   tracking map: every kept object painted with its palette color on its current mask
    video_position/{gi:06d}.mkv  positional map: the rendered positions in the camera frame, normalized like the
                              Depth Anything 3 estimate at inference (pipelines/utils/position.py)

Clips in which no kicked object is visible get no video_acc1 / video_traj / video_position and are not used.

    python dataset_toolkits/sage/generate_scenes.py --config configs/sage.yaml --index           # scene table, once
    python dataset_toolkits/sage/generate_scenes.py --config configs/sage.yaml --simulate 0 100   # scenes [0, 100)
    python dataset_toolkits/sage/generate_scenes.py --config configs/sage.yaml --render 0 1000    # clips [0, 1000)

Scene indices refer to the rows of the scene table ``<processed_dir>/scenes.csv`` written by ``--index`` (all SAGE
scenes in sorted order; the row index seeds the simulation). Global clip ids are ordered by group, then processed
scene folder, then floor object.
"""
import argparse
import contextlib
import csv
import gc
import glob
import json
import math
import os
import subprocess
import sys

import bpy
import numpy as np
import pybullet as p
import pybullet_data
import trimesh
from mathutils import Matrix, Quaternion, Vector
from omegaconf import OmegaConf
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repository root
from pipelines.utils.position import normalization, to_positional_map
from pipelines.utils.tracking import TRAJ_PALETTE

LIGHT_CEILING_GAP = 0.15
# Kick nodes of the 49-frame simulation.
KICK_FRAMES = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44]
# At most this many objects are kept on the target floor object (the smallest extras are moved out of the scene).
MAX_OBJECTS_ON_TARGET_FLOOR = 10
# pass_index 1..255 -> mask PNG values 1..255 (0 = background).
MASK_SCALE = 1.0 / 256.0


# ============================================================================
#  Process: GLBs, cameras, Blender scene, PyBullet scene
# ============================================================================

def _safe_filename(name):
    return name.replace("/", "_").replace("\\", "_").replace(" ", "_")


def _pbr_factors(tex_info):
    metallic, roughness = 0.0, 1.0
    if tex_info is None:
        return metallic, roughness
    if "metallic_factor" in tex_info:
        metallic = tex_info["metallic_factor"]
    if "roughness_factor" in tex_info:
        roughness = tex_info["roughness_factor"]
    pbr = tex_info.get("pbr_parameters")
    if isinstance(pbr, dict):
        metallic = pbr.get("metallic", metallic)
        roughness = pbr.get("roughness", roughness)
    return float(metallic), float(roughness)


def _compute_object_group_bounds(obj_info_map, obj_ids, floor_obj_id=None):
    positions = []
    max_half_dim = 0.0
    for oid in obj_ids:
        if oid not in obj_info_map:
            continue
        o = obj_info_map[oid]
        pos = o["position"]
        dims = o["dimensions"]
        cx = float(pos["x"])
        cy = float(pos["y"])
        cz = float(pos.get("z", 0.0)) + float(dims["height"]) / 2.0
        positions.append([cx, cy, cz])
        max_half_dim = max(
            max_half_dim,
            float(dims["width"]) / 2.0,
            float(dims["length"]) / 2.0,
            float(dims["height"]) / 2.0,
        )
    if not positions:
        return np.array([0.0, 0.0, 0.5]), 1.0, 0.5
    positions = np.array(positions, dtype=np.float64)
    center = positions.mean(axis=0)
    dists = np.linalg.norm(positions - center, axis=1)
    radius = float(dists.max()) + max_half_dim + 0.3

    # Compute floor object's top surface z for camera look-at target
    top_z = float(center[2])
    if floor_obj_id and floor_obj_id in obj_info_map:
        o = obj_info_map[floor_obj_id]
        top_z = float(o["position"].get("z", 0.0)) + float(
            o["dimensions"]["height"])

    return center, max(radius, 0.3), top_z


def _sample_camera_position(center, radius, look_at_z=None, fov_deg=75.0,
                             min_elevation=15.0, max_elevation=45.0,
                             cam_dist_min=0.8, cam_dist_max=1.5,
                             rng=None, room_min=None, room_max=None,
                             max_attempts=400):
    """Sample a camera position looking down at the target.

    center: (x, y, z) center of the object group (used for x,y placement).
    look_at_z: z-coordinate of the look-at target (e.g. tabletop surface).
               If None, uses center[2].
    min_elevation / max_elevation: depression angle range in degrees (angle
        between horizontal and the line from camera to look_at point).
    cam_dist_min / cam_dist_max: scale factors on the minimum distance
        (computed from FOV and object radius) for sampling camera distance.
    """
    if rng is None:
        rng = np.random.default_rng()
    if look_at_z is None:
        look_at_z = float(center[2])
    half_fov = math.radians(fov_deg / 2.0)
    min_dist = radius / math.tan(half_fov)

    for _ in range(max_attempts):
        distance = min_dist * rng.uniform(cam_dist_min, cam_dist_max)
        azimuth = rng.uniform(0.0, 2.0 * math.pi)
        depression = math.radians(
            rng.uniform(min_elevation, max_elevation))
        horiz = distance * math.cos(depression)
        vert = distance * math.sin(depression)
        cam_x = float(center[0]) + horiz * math.cos(azimuth)
        cam_y = float(center[1]) + horiz * math.sin(azimuth)
        cam_z = max(look_at_z + vert, 0.3)
        if room_min is None or room_max is None:
            return np.array([cam_x, cam_y, cam_z], dtype=np.float64)
        if (room_min[0] <= cam_x <= room_max[0]
                and room_min[1] <= cam_y <= room_max[1]
                and room_min[2] <= cam_z <= room_max[2]):
            return np.array([cam_x, cam_y, cam_z], dtype=np.float64)

    # Fallback: clamp to room bounds
    cam_x = float(np.clip(center[0],
                           room_min[0] if room_min is not None else -1e9,
                           room_max[0] if room_max is not None else 1e9))
    cam_y = float(np.clip(center[1],
                           room_min[1] if room_min is not None else -1e9,
                           room_max[1] if room_max is not None else 1e9))
    cam_z = look_at_z + min_dist * 0.5
    if room_max is not None:
        cam_z = min(cam_z, float(room_max[2]))
    cam_z = max(cam_z, 0.3)
    return np.array([cam_x, cam_y, cam_z], dtype=np.float64)


def _compute_room_bounds_from_layout(layout_data,
                                      wall_margin=0.4,
                                      floor_margin=0.3,
                                      ceil_margin=0.3):
    xs, ys, zs = [], [], []
    for room in layout_data.get("rooms", []):
        pos = room.get("position", {})
        dims = room.get("dimensions", {})
        rx = float(pos.get("x", 0.0))
        ry = float(pos.get("y", 0.0))
        rz = float(pos.get("z", 0.0))
        rw = float(dims.get("width", 0.0))
        rl = float(dims.get("length", 0.0))
        rh = float(dims.get("height", 0.0))
        xs.extend([rx, rx + rw])
        ys.extend([ry, ry + rl])
        zs.extend([rz, rz + rh])
    if not xs:
        return None, None
    room_min = np.array([min(xs) + wall_margin,
                          min(ys) + wall_margin,
                          min(zs) + floor_margin], dtype=np.float64)
    room_max = np.array([max(xs) - wall_margin,
                          max(ys) - wall_margin,
                          max(zs) - ceil_margin], dtype=np.float64)
    return room_min, room_max


def _find_layout_json(scene_dir):
    for fn in os.listdir(scene_dir):
        if fn.endswith(".json") and "layout" in fn.lower():
            return os.path.join(scene_dir, fn)
    raise FileNotFoundError(f"No layout JSON found in {scene_dir}")


def _object_aabb(obj_info):
    pos = obj_info["position"]
    dims = obj_info["dimensions"]
    rot_z = math.radians(float(obj_info.get("rotation", {}).get("z", 0.0)))
    hw = float(dims["width"]) / 2.0
    hl = float(dims["length"]) / 2.0
    half_x = hw * abs(math.cos(rot_z)) + hl * abs(math.sin(rot_z))
    half_y = hw * abs(math.sin(rot_z)) + hl * abs(math.cos(rot_z))
    cx = float(pos["x"])
    cy = float(pos["y"])
    cz = float(pos.get("z", 0.0))
    h = float(dims["height"])
    return ((cx - half_x, cy - half_y, cz),
            (cx + half_x, cy + half_y, cz + h))


def _build_filter_sets(layout_data, min_dim_threshold=0.5):
    obj_type_map = {}
    obj_info_map = {}
    for room in layout_data["rooms"]:
        for obj in room.get("objects", []):
            oid = obj["id"]
            obj_type_map[oid] = obj["type"]
            obj_info_map[oid] = obj

    on_top_count = {}
    on_top_map = {}
    for room in layout_data["rooms"]:
        for obj in room.get("objects", []):
            pid = obj.get("place_id", "")
            if pid and pid not in ("floor", "wall"):
                on_top_count[pid] = on_top_count.get(pid, 0) + 1
                on_top_map.setdefault(pid, set()).add(obj["id"])

    qualifying_floor_obj_ids = set()
    wall_obj_ids = set()
    for room in layout_data["rooms"]:
        for obj in room.get("objects", []):
            pid = obj.get("place_id", "")
            if pid == "floor" and on_top_count.get(obj["id"], 0) >= 3:
                qualifying_floor_obj_ids.add(obj["id"])
            elif pid == "wall":
                wall_obj_ids.add(obj["id"])

    on_top_map = {
        qid: on_top_map[qid]
        for qid in qualifying_floor_obj_ids
        if qid in on_top_map
    }

    if min_dim_threshold > 0:
        for qid in list(qualifying_floor_obj_ids):
            on_top_ids = on_top_map.get(qid, set())
            filtered_out = set()
            for oid in on_top_ids:
                if oid not in obj_info_map:
                    filtered_out.add(oid)
                    continue
                dims = obj_info_map[oid]["dimensions"]
                d = [float(dims["width"]),
                     float(dims["length"]),
                     float(dims["height"])]
                if sum(1 for v in d if v < min_dim_threshold) >= 2:
                    filtered_out.add(oid)
            if filtered_out:
                on_top_map[qid] = on_top_ids - filtered_out
            if not on_top_map.get(qid, set()):
                qualifying_floor_obj_ids.discard(qid)
                on_top_map.pop(qid, None)

    BBOX_OVERLAP_EPS = 0.02
    for qid in list(qualifying_floor_obj_ids):
        if qid not in obj_info_map:
            continue
        base_min, base_max = _object_aabb(obj_info_map[qid])
        on_top_ids = on_top_map.get(qid, set())
        overlapping = set()
        for oid in on_top_ids:
            if oid not in obj_info_map:
                overlapping.add(oid)
                continue
            top_min, top_max = _object_aabb(obj_info_map[oid])
            if (base_min[0] + BBOX_OVERLAP_EPS < top_max[0] and
                    top_min[0] + BBOX_OVERLAP_EPS < base_max[0] and
                    base_min[1] + BBOX_OVERLAP_EPS < top_max[1] and
                    top_min[1] + BBOX_OVERLAP_EPS < base_max[1] and
                    base_min[2] + BBOX_OVERLAP_EPS < top_max[2] and
                    top_min[2] + BBOX_OVERLAP_EPS < base_max[2]):
                overlapping.add(oid)
        if overlapping:
            on_top_map[qid] = on_top_ids - overlapping
        if not on_top_map.get(qid, set()):
            qualifying_floor_obj_ids.discard(qid)
            on_top_map.pop(qid, None)

    on_top_obj_ids = set()
    for qid in qualifying_floor_obj_ids:
        on_top_obj_ids.update(on_top_map.get(qid, set()))

    allowed_obj_ids = wall_obj_ids | qualifying_floor_obj_ids | on_top_obj_ids
    return (obj_type_map, obj_info_map, allowed_obj_ids,
            qualifying_floor_obj_ids, on_top_map)


def _compute_group_cameras_multi(qualifying_floor_obj_ids, on_top_map,
                                  obj_info_map, layout_data, scene_id,
                                  num_groups=10, base_seed=233,
                                  min_elevation=15.0, max_elevation=45.0,
                                  cam_dist_min=0.8, cam_dist_max=1.5,
                                  cam_fov_min=75.0, cam_fov_max=75.0,
                                  wall_margin=0.4):
    """
    Compute *num_groups* camera positions per qualifying floor object.

    The camera looks at the top surface of the floor object (e.g. tabletop)
    with a depression angle in [min_elevation, max_elevation] degrees.
    FOV is sampled per-group from [cam_fov_min, cam_fov_max].

    Returns
    -------
    group_cameras : dict
        ``{floor_obj_id: [(cam_pos_g0, look_at, fov_g0), ...]}``
    """
    room_min, room_max = _compute_room_bounds_from_layout(
        layout_data, wall_margin=wall_margin)
    try:
        scene_hash = int(scene_id[:8], 16)
    except ValueError:
        scene_hash = 42

    group_cameras = {}
    for floor_obj_id in sorted(qualifying_floor_obj_ids):
        group_ids = {floor_obj_id}
        if floor_obj_id in on_top_map:
            group_ids.update(on_top_map[floor_obj_id])
        center, radius, top_z = _compute_object_group_bounds(
            obj_info_map, group_ids, floor_obj_id=floor_obj_id)
        look_at = np.array([center[0], center[1], top_z], dtype=np.float64)

        cameras = []
        for g in range(num_groups):
            rng = np.random.default_rng(base_seed + scene_hash + g * 7919)
            fov_g = float(rng.uniform(cam_fov_min, cam_fov_max))
            cam_pos = _sample_camera_position(
                center, radius, look_at_z=top_z, fov_deg=fov_g,
                min_elevation=min_elevation, max_elevation=max_elevation,
                cam_dist_min=cam_dist_min, cam_dist_max=cam_dist_max,
                rng=rng, room_min=room_min, room_max=room_max,
            )
            cameras.append((cam_pos, look_at, fov_g))
            print(f"  [cam g={g}] {floor_obj_id[:32]}  "
                  f"pos=({cam_pos[0]:.2f}, {cam_pos[1]:.2f}, {cam_pos[2]:.2f})"
                  f"  look_at_z={top_z:.2f}  fov={fov_g:.1f}")
        group_cameras[floor_obj_id] = cameras

    return group_cameras


def export_individual_glbs(scene_dir, glb_dir, layout_data,
                           obj_type_map, obj_info_map, allowed_obj_ids):
    from glb_utils import (
        create_glb_scene,
        add_textured_mesh_to_glb_scene,
        save_glb_scene,
    )
    from utils import dict_to_floor_plan
    from tex_utils_local import export_layout_to_mesh_dict_list_v2

    os.makedirs(glb_dir, exist_ok=True)
    floor_plan = dict_to_floor_plan(layout_data)
    mesh_dict_all = export_layout_to_mesh_dict_list_v2(floor_plan, scene_dir)

    glb_map = {}
    mesh_data_map = {}

    for mesh_id, mdata in mesh_dict_all.items():
        is_object = mesh_id in obj_type_map
        if is_object and mesh_id not in allowed_obj_ids:
            continue

        try:
            vertices = np.array(mdata["mesh"].vertices, dtype=np.float64)
            faces = np.array(mdata["mesh"].faces, dtype=np.int32)
            if is_object:
                place_id = obj_info_map[mesh_id].get("place_id", "")
                if place_id in ("wall", "floor"):
                    mass = 0.0
                else:
                    mass = float(obj_info_map[mesh_id].get("mass", 1.0))
            else:
                place_id = ""
                mass = 0.0
            mesh_data_map[mesh_id] = {
                "vertices": vertices, "faces": faces,
                "is_object": is_object, "mass": mass, "place_id": place_id,
            }
        except Exception as exc:
            print(f"  [warn] {mesh_id}: could not extract mesh data: {exc}")

        tex = mdata.get("texture")
        if tex is None:
            continue
        tex_path = tex.get("texture_map_path", "")
        if not os.path.isfile(tex_path):
            continue

        obj_type = obj_type_map.get(mesh_id, "")
        if obj_type:
            fname = f"{_safe_filename(obj_type)}__{mesh_id}.glb"
        else:
            fname = f"{mesh_id}.glb"
        out_path = os.path.join(glb_dir, fname)
        metallic, roughness = _pbr_factors(tex)
        tex_image = np.array(Image.open(tex_path))
        data = {
            "vertices": mdata["mesh"].vertices.copy(),
            "faces": mdata["mesh"].faces.copy(),
            "vts": tex["vts"].copy(),
            "fts": tex["fts"].copy(),
            "texture_image": tex_image,
            "metallic_factor": metallic,
            "roughness_factor": roughness,
        }
        try:
            sc = create_glb_scene()
            add_textured_mesh_to_glb_scene(
                data, sc,
                material_name=f"mat_{mesh_id}",
                mesh_name=f"mesh_{mesh_id}",
                preserve_coordinate_system=True,
            )
            save_glb_scene(out_path, sc)
            glb_map[mesh_id] = os.path.abspath(out_path)
            print(f"  [ok]   {fname}")
        except Exception as exc:
            print(f"  [FAIL] {mesh_id}: {exc}")

    return glb_map, mesh_data_map


def create_blender_scene(glb_map, output_dir, scene_id, group_cameras=None,
                         num_groups=1):
    """
    Import GLBs and add cameras.  Camera naming:
    ``Camera_{group:02d}_{floor_obj_id}`` — sorted lexicographically this
    gives the desired task ordering (outer = group, inner = floor obj).
    """
    import bpy as _bpy
    import mathutils as _mu

    _bpy.ops.wm.read_factory_settings(use_empty=True)

    for mesh_id, glb_path in glb_map.items():
        if not os.path.isfile(glb_path):
            continue
        _bpy.ops.import_scene.gltf(filepath=glb_path)

    if group_cameras:
        for g in range(num_groups):
            for floor_obj_id in sorted(group_cameras.keys()):
                entry = group_cameras[floor_obj_id][g]
                if len(entry) == 3:
                    cam_pos, center, fov_g = entry
                else:
                    cam_pos, center = entry
                    fov_g = 75.0
                cam_name = f"Camera_{g:02d}_{_safe_filename(floor_obj_id)}"
                cam_data = _bpy.data.cameras.new(name=cam_name)
                cam_data.type = 'PERSP'
                cam_data.angle = math.radians(float(fov_g))
                cam_obj = _bpy.data.objects.new(cam_name, cam_data)
                _bpy.context.scene.collection.objects.link(cam_obj)
                cam_obj.location = _mu.Vector(cam_pos.tolist())
                target = _mu.Vector(center.tolist())
                direction = target - cam_obj.location
                rot_quat = direction.to_track_quat('-Z', 'Y')
                cam_obj.rotation_euler = rot_quat.to_euler()

    blend_path = os.path.abspath(
        os.path.join(output_dir, f"scene_{scene_id}.blend"))
    _bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    print(f"  .blend   -> {blend_path}")



def create_pybullet_scene(mesh_data_map, output_dir, scene_id,
                           group_cameras=None):
    cid = p.connect(p.DIRECT)
    try:
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)

        collision_dir = os.path.join(output_dir, "collision_meshes")
        os.makedirs(collision_dir, exist_ok=True)
        body_info_list = []

        for mesh_id, mdata in mesh_data_map.items():
            vertices = mdata["vertices"]
            faces = mdata["faces"]
            is_object = mdata["is_object"]
            mass = mdata["mass"] if is_object else 0.0

            if is_object:
                centroid = vertices.mean(axis=0)
                local_verts = vertices - centroid
                position = centroid.tolist()
            else:
                local_verts = vertices
                position = [0.0, 0.0, 0.0]

            safe_name = _safe_filename(mesh_id)
            obj_path = os.path.join(collision_dir, f"{safe_name}.obj")
            collision_mesh = trimesh.Trimesh(
                vertices=local_verts, faces=faces, process=False)
            collision_mesh.export(obj_path)

            try:
                col_shape = p.createCollisionShape(
                    p.GEOM_MESH, fileName=obj_path)
            except Exception:
                continue

            body_id = p.createMultiBody(
                baseMass=float(mass),
                baseCollisionShapeIndex=col_shape,
                baseVisualShapeIndex=-1,
                basePosition=position,
                baseOrientation=[0.0, 0.0, 0.0, 1.0],
            )
            p.changeDynamics(
                body_id, -1,
                lateralFriction=0.5,
                restitution=0.3 if is_object else 0.5,
            )
            pos, orn = p.getBasePositionAndOrientation(body_id)
            body_info_list.append({
                "body_id": int(body_id),
                "mesh_id": mesh_id,
                "collision_mesh": f"{safe_name}.obj",
                "position": list(pos),
                "orientation_xyzw": list(orn),
                "mass": float(mass),
                "is_structural": not is_object,
                "place_id": mdata.get("place_id", ""),
            })

        # Serialize camera info per floor object (per group)
        cameras_info = None
        if group_cameras is not None:
            cameras_info = {}
            for floor_id, cams in group_cameras.items():
                cameras_info[floor_id] = []
                for entry in cams:
                    if len(entry) == 3:
                        cam_pos, look_at, fov_g = entry
                    else:
                        cam_pos, look_at = entry
                        fov_g = 75.0
                    cp = np.asarray(cam_pos, dtype=np.float64)
                    la = np.asarray(look_at, dtype=np.float64)
                    cameras_info[floor_id].append({
                        "cam_pos": cp.tolist(),
                        "look_at": la.tolist(),
                        "distance": float(np.linalg.norm(cp - la)),
                        "fov": float(fov_g),
                    })

        pybullet_info = {
            "scene_id": scene_id,
            "gravity": [0.0, 0.0, -9.81],
            "num_bodies": len(body_info_list),
            "bodies": body_info_list,
        }
        if cameras_info is not None:
            pybullet_info["cameras"] = cameras_info
        info_path = os.path.join(output_dir, "pybullet_info.json")
        with open(info_path, "w") as fh:
            json.dump(pybullet_info, fh, indent=2, ensure_ascii=False)
        print(f"  pybullet_info -> {info_path}")
    finally:
        p.disconnect(cid)


def process_scene(scene_dir, output_dir, cfg):
    """Export GLBs, sample the cameras of all groups and build the Blender + PyBullet scenes of one SAGE scene."""
    scene_id = os.path.basename(os.path.abspath(scene_dir))
    with open(_find_layout_json(scene_dir)) as fh:
        layout_data = json.load(fh)
    (obj_type_map, obj_info_map, allowed_obj_ids,
     qualifying_floor_obj_ids, on_top_map) = _build_filter_sets(
        layout_data, min_dim_threshold=cfg.min_dim_threshold)
    os.makedirs(output_dir, exist_ok=True)

    group_cameras = _compute_group_cameras_multi(
        qualifying_floor_obj_ids, on_top_map, obj_info_map,
        layout_data, scene_id,
        num_groups=cfg.num_groups, base_seed=cfg.seed,
        min_elevation=cfg.min_elevation, max_elevation=cfg.max_elevation,
        cam_dist_min=cfg.cam_dist_min, cam_dist_max=cfg.cam_dist_max,
        cam_fov_min=cfg.cam_fov, cam_fov_max=cfg.cam_fov,
        wall_margin=cfg.wall_margin,
    )
    glb_map, mesh_data_map = export_individual_glbs(
        scene_dir, os.path.join(output_dir, "glbs"), layout_data,
        obj_type_map, obj_info_map, allowed_obj_ids,
    )
    create_blender_scene(glb_map, output_dir, scene_id,
                         group_cameras=group_cameras, num_groups=cfg.num_groups)
    create_pybullet_scene(mesh_data_map, output_dir, scene_id, group_cameras=group_cameras)


# ============================================================================
#  Simulate
# ============================================================================

def _camera_extrinsic_from_pose(cam_pos, look_at):
    """Return (R_w2c, t_w2c) using OpenCV convention (X=right, Y=down, Z=fwd).

    ``R_w2c @ p_world + t_w2c == p_cam``.
    """
    cam_pos = np.asarray(cam_pos, dtype=np.float64)
    look_at = np.asarray(look_at, dtype=np.float64)
    fwd = look_at - cam_pos
    n = np.linalg.norm(fwd)
    if n < 1e-9:
        fwd = np.array([0.0, 0.0, -1.0])
    else:
        fwd = fwd / n
    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, world_up)
    rn = np.linalg.norm(right)
    if rn < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    else:
        right = right / rn
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], axis=0)
    t = -R @ cam_pos
    return R, t


def _bbox_corners(center, half_extents):
    cx, cy, cz = center
    hx, hy, hz = half_extents
    return np.array([
        [cx - hx, cy - hy, cz - hz],
        [cx + hx, cy - hy, cz - hz],
        [cx - hx, cy + hy, cz - hz],
        [cx + hx, cy + hy, cz - hz],
        [cx - hx, cy - hy, cz + hz],
        [cx + hx, cy - hy, cz + hz],
        [cx - hx, cy + hy, cz + hz],
        [cx + hx, cy + hy, cz + hz],
    ], dtype=np.float64)


def _is_visible_bbox(center, half_extents, R_w2c, t_w2c, fov_h_rad,
                      aspect, z_near=0.05):
    """Check if any corner of a bbox is within the camera frustum."""
    corners = _bbox_corners(center, half_extents)
    p_cam = (R_w2c @ corners.T).T + t_w2c  # (8, 3)
    in_front = p_cam[:, 2] > z_near
    if not np.any(in_front):
        return False
    z = np.maximum(p_cam[:, 2], z_near)
    x_ndc = p_cam[:, 0] / z
    y_ndc = p_cam[:, 1] / z
    half_h = math.tan(fov_h_rad / 2.0)
    half_w = half_h * aspect
    in_x = np.abs(x_ndc) <= half_w
    in_y = np.abs(y_ndc) <= half_h
    return bool(np.any(in_front & in_x & in_y))


def _is_on_floor(obj_bbox_min_z, floor_top_z, tol=0.1):
    return abs(obj_bbox_min_z - floor_top_z) < tol


def _occlusion_ratio(p_module, cam_pos, target_body_id, center,
                      half_extents, n_random=500, rng=None):
    """Estimate the fraction of a target object's bbox that is occluded
    from the camera by other bodies.

    Casts rays from camera to:
      - 8 bbox corners + center (9 deterministic samples)
      - ``n_random`` uniformly-sampled points inside the bbox

    A sample is "occluded" if the ray hits any other body before reaching
    the target. Uses pybullet's ``rayTestBatch`` — fast and does not
    require rendering.

    Returns a value in [0, 1]: 0 = fully visible, 1 = fully occluded.
    """
    if rng is None:
        rng = np.random.default_rng()
    corners = _bbox_corners(center, half_extents)  # (8, 3)
    det = np.vstack([corners, np.asarray(center).reshape(1, 3)])

    if n_random > 0:
        hx, hy, hz = half_extents
        cx, cy, cz = center
        rand = np.stack([
            rng.uniform(cx - hx, cx + hx, n_random),
            rng.uniform(cy - hy, cy + hy, n_random),
            rng.uniform(cz - hz, cz + hz, n_random),
        ], axis=-1)
        samples = np.vstack([det, rand])
    else:
        samples = det

    eps = 1e-3
    cam = np.asarray(cam_pos, dtype=np.float64)
    # Nudge ray end slightly past the target point so we don't miss it
    # due to numerical tolerances.
    rays_from = [cam.tolist()] * len(samples)
    rays_to = []
    for pt in samples:
        d = pt - cam
        n = np.linalg.norm(d)
        if n < 1e-9:
            rays_to.append(pt.tolist())
        else:
            rays_to.append((pt + (d / n) * eps).tolist())

    try:
        results = p_module.rayTestBatch(rays_from, rays_to)
    except Exception:
        return 0.0

    occluded = 0
    for r in results:
        hit_obj = r[0]
        # hit_obj == -1 means no hit (clear line of sight — unexpected if
        # we aim AT the object, so treat as "visible");
        # hit_obj == target_body_id means the first thing hit IS the target
        # (visible); anything else means occluded.
        if hit_obj != -1 and hit_obj != target_body_id:
            occluded += 1
    return occluded / len(samples)


def _save_body_states(p_module, body_ids):
    states = []
    for bid in body_ids:
        pos, orn = p_module.getBasePositionAndOrientation(bid)
        v_lin, v_ang = p_module.getBaseVelocity(bid)
        states.append((list(pos), list(orn), list(v_lin), list(v_ang)))
    return states


def _restore_body_states(p_module, body_ids, states):
    for bid, (pos, orn, v_lin, v_ang) in zip(body_ids, states):
        p_module.resetBasePositionAndOrientation(bid, pos, orn)
        p_module.resetBaseVelocity(bid, v_lin, v_ang)


def simulate_scene(
    scene_dir, num_groups, frames, dt, gravity, substeps,
    kick_a_min_velocity_xy, kick_a_max_velocity_xy,      # kick-A: horizontal only
    kick_b_min_velocity_xy, kick_b_max_velocity_xy,      # kick-B: horizontal + vertical
    kick_b_min_velocity_z, kick_b_max_velocity_z,
    max_kick_per_frame, max_kick_per_object, min_kick_interval_per_object,
    kick_type_prob, kick_count_prob, kick_count_prob_later,
    max_occlusion_ratio, occlusion_n_rays, render_width, render_height,
    base_seed, scene_index,
):
    """
    Run physics simulation on a pre-built scene with *num_groups* independent
    velocity samplings per floor object.

    Task indexing: task_idx = group * A + local_floor_idx
    """
    pybullet_info_path = os.path.join(scene_dir, "pybullet_info.json")
    if not os.path.isfile(pybullet_info_path):
        print(f"  [skip] No pybullet_info.json in {scene_dir}")
        return None

    with open(pybullet_info_path) as f:
        pybullet_info = json.load(f)

    scene_id = pybullet_info["scene_id"]
    bodies_info = pybullet_info["bodies"]
    collision_dir = os.path.join(scene_dir, "collision_meshes")

    cid = p.connect(p.DIRECT)
    sub_dt = dt / max(1, int(substeps))

    try:
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, float(gravity))
        p.setTimeStep(sub_dt)
        p.setPhysicsEngineParameter(
            fixedTimeStep=sub_dt, numSolverIterations=50)

        # Safety ground plane
        ground_col = p.createCollisionShape(
            p.GEOM_PLANE, planeNormal=[0, 0, 1])
        ground_body = p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=ground_col,
            basePosition=[0, 0, -0.01])
        p.changeDynamics(ground_body, -1,
                         lateralFriction=0.5, restitution=0.3)

        body_ids = []
        dynamic_indices = []
        body_bbox_sizes = {}  # body_idx -> (hx, hy, hz) local half-extents
        for i, binfo in enumerate(bodies_info):
            obj_path = os.path.join(collision_dir, binfo["collision_mesh"])
            mass = float(binfo["mass"])
            position = binfo["position"]
            orientation = binfo["orientation_xyzw"]

            try:
                if mass == 0.0:
                    col = p.createCollisionShape(
                        p.GEOM_MESH, fileName=obj_path,
                        flags=p.GEOM_FORCE_CONCAVE_TRIMESH)
                else:
                    col = p.createCollisionShape(
                        p.GEOM_MESH, fileName=obj_path)
            except Exception:
                col = p.createCollisionShape(p.GEOM_SPHERE, radius=0.001)
                mass = 0.0

            body_id = p.createMultiBody(
                baseMass=mass,
                baseCollisionShapeIndex=col,
                baseVisualShapeIndex=-1,
                basePosition=position,
                baseOrientation=orientation,
            )

            # Cache bbox size (used for visibility + on-floor checks later)
            try:
                cm = trimesh.load(obj_path, process=False, force="mesh")
                bbox_size = (cm.vertices.max(axis=0)
                             - cm.vertices.min(axis=0))
                body_bbox_sizes[i] = (
                    float(bbox_size[0]) / 2.0,
                    float(bbox_size[1]) / 2.0,
                    float(bbox_size[2]) / 2.0,
                )
            except Exception:
                body_bbox_sizes[i] = (0.05, 0.05, 0.05)

            if mass > 0.0:
                ccd_r = max(
                    min(body_bbox_sizes[i]) * 0.5, 0.005)
                p.changeDynamics(
                    body_id, -1,
                    lateralFriction=0.5, restitution=0.3,
                    ccdSweptSphereRadius=ccd_r,
                    contactProcessingThreshold=0.0)
            else:
                p.changeDynamics(
                    body_id, -1,
                    lateralFriction=0.5, restitution=0.5)

            body_ids.append(body_id)
            if mass > 0.0:
                dynamic_indices.append(i)

        num_bodies = len(body_ids)
        print(f"  Loaded {num_bodies} bodies "
              f"({len(dynamic_indices)} dynamic)")

        if not dynamic_indices:
            return None

        # Settle
        SETTLE_STEPS = 240
        for _ in range(SETTLE_STEPS):
            p.stepSimulation()
        for bid in body_ids:
            p.resetBaseVelocity(bid, [0, 0, 0], [0, 0, 0])

        settled_states = _save_body_states(p, body_ids)

        # Build floor → on-top mapping
        floor_body_indices = []
        floor_mesh_to_idx = {}
        for i, binfo in enumerate(bodies_info):
            if binfo.get("place_id") == "floor":
                floor_body_indices.append(i)
                floor_mesh_to_idx[binfo["mesh_id"]] = i

        on_top_map = {fi: [] for fi in floor_body_indices}
        for i, binfo in enumerate(bodies_info):
            pid = binfo.get("place_id", "")
            if pid in floor_mesh_to_idx:
                on_top_map[floor_mesh_to_idx[pid]].append(i)

        if not floor_body_indices:
            return None

        # Floor top-z per floor body (position z + half-extent z)
        floor_top_z = {}
        for fi in floor_body_indices:
            pos, _ = p.getBasePositionAndOrientation(body_ids[fi])
            _hx, _hy, hz = body_bbox_sizes.get(fi, (0.1, 0.1, 0.05))
            floor_top_z[fi] = float(pos[2]) + hz

        # Cameras loaded from pybullet_info (per floor mesh_id, per group)
        cam_info_map = pybullet_info.get("cameras", {}) or {}

        body_meta = []
        for i, binfo in enumerate(bodies_info):
            body_meta.append({
                "mesh_id": binfo["mesh_id"],
                "collision_mesh": binfo["collision_mesh"],
                "mass": float(binfo["mass"]),
                "is_structural": binfo.get("is_structural", False),
                "place_id": binfo.get("place_id", ""),
                "initial_position": binfo["position"],
                "initial_orientation_xyzw": binfo["orientation_xyzw"],
            })

        sorted_floor = sorted(
            floor_body_indices,
            key=lambda i: bodies_info[i]["mesh_id"],
        )
        A = len(sorted_floor)

        results = {}

        T = int(frames)
        kick_frames_in_range = [f for f in KICK_FRAMES if f < T]
        aspect = float(render_width) / float(render_height)

        def _sample_kick_velocity(kick_type, rng):
            """Sample a velocity change for a kick.

            kick_type:
              "A"     — XY only (vz = 0)
              "B"     — XYZ, vz > 0 (upward)
              "B_any" — XYZ, vz either direction (off-floor case)
            """
            sx = rng.choice([-1, 1])
            sy = rng.choice([-1, 1])
            if kick_type == "A":
                vx = sx * float(rng.uniform(
                    kick_a_min_velocity_xy, kick_a_max_velocity_xy))
                vy = sy * float(rng.uniform(
                    kick_a_min_velocity_xy, kick_a_max_velocity_xy))
                vz = 0.0
            else:
                vx = sx * float(rng.uniform(
                    kick_b_min_velocity_xy, kick_b_max_velocity_xy))
                vy = sy * float(rng.uniform(
                    kick_b_min_velocity_xy, kick_b_max_velocity_xy))
                vz_mag = float(rng.uniform(
                    kick_b_min_velocity_z, kick_b_max_velocity_z))
                if kick_type == "B_any":
                    sz = rng.choice([-1, 1])
                    vz = sz * vz_mag
                else:  # "B"
                    vz = vz_mag
            return [vx, vy, vz]

        for g in range(num_groups):
            for local_idx, floor_idx in enumerate(sorted_floor):
                task_idx = g * A + local_idx
                on_top_indices = on_top_map[floor_idx]
                if not on_top_indices:
                    continue

                task_rng = np.random.default_rng(
                    base_seed + scene_index * 10007 + task_idx * 31)

                # Camera for this task (for visibility check)
                floor_mesh_id = bodies_info[floor_idx]["mesh_id"]
                cam_entry = None
                cam_list = cam_info_map.get(floor_mesh_id, [])
                if g < len(cam_list):
                    cam_entry = cam_list[g]

                R_w2c = t_w2c = None
                fov_h_rad = camera_distance = None
                if cam_entry is not None:
                    R_w2c, t_w2c = _camera_extrinsic_from_pose(
                        cam_entry["cam_pos"], cam_entry["look_at"])
                    fov_h_rad = math.radians(float(cam_entry.get("fov", 75.0)))
                    camera_distance = float(cam_entry.get("distance", 0.0))

                # Reset to settled state
                _restore_body_states(p, body_ids, settled_states)

                # ---- Keep at most MAX_OBJECTS_ON_TARGET_FLOOR objects ----
                # on the target floor. Extras (smallest volume first) are
                # displaced far below ground so they don't appear in
                # render or affect simulation.
                def _vol(i):
                    hx, hy, hz = body_bbox_sizes.get(i, (0.05, 0.05, 0.05))
                    return (2 * hx) * (2 * hy) * (2 * hz)

                on_top_sorted_by_vol = sorted(
                    on_top_indices, key=_vol, reverse=True)  # largest first
                kept_on_target = on_top_sorted_by_vol[
                    :MAX_OBJECTS_ON_TARGET_FLOOR]
                removed_on_target = on_top_sorted_by_vol[
                    MAX_OBJECTS_ON_TARGET_FLOOR:]

                for rem_i in removed_on_target:
                    pos_rem, orn_rem = p.getBasePositionAndOrientation(
                        body_ids[rem_i])
                    # Displace far below ground; zero velocity
                    p.resetBasePositionAndOrientation(
                        body_ids[rem_i],
                        [float(pos_rem[0]), float(pos_rem[1]), -1000.0],
                        list(orn_rem))
                    p.resetBaseVelocity(
                        body_ids[rem_i], [0, 0, 0], [0, 0, 0])

                # Kick candidates must be on the KEPT set only
                on_top_indices_kept = list(kept_on_target)

                # Assign random palette colors to kept objects on target
                # floor for the traj video.
                palette_perm = task_rng.permutation(len(TRAJ_PALETTE))
                traj_colors = {}
                for slot, body_i in enumerate(kept_on_target):
                    rgb = TRAJ_PALETTE[int(palette_perm[
                        slot % len(TRAJ_PALETTE)])]
                    traj_colors[int(body_i)] = [
                        int(rgb[0]), int(rgb[1]), int(rgb[2])]

                pos_xyz = np.zeros((T, num_bodies, 3), dtype=np.float32)
                orn_xyzw = np.zeros((T, num_bodies, 4), dtype=np.float32)
                lin_vel = np.zeros((T, num_bodies, 3), dtype=np.float32)
                ang_vel = np.zeros((T, num_bodies, 3), dtype=np.float32)

                kick_history = {}  # body_idx -> list of frames kicked
                kick_events = []   # list of {frame, kicks:[...]}
                ever_kicked = []
                initial_kick_velocities = {}

                f_top_z = floor_top_z.get(floor_idx, 0.0)

                for t in range(T):
                    # Maybe apply kicks at this frame
                    if t in kick_frames_in_range:
                        candidates = []
                        for body_i in on_top_indices_kept:
                            # Per-object kick-count limit
                            hist = kick_history.get(body_i, [])
                            if len(hist) >= max_kick_per_object:
                                continue
                            # Min interval since last kick on this object
                            if hist and (t - hist[-1]
                                         < min_kick_interval_per_object):
                                continue
                            pos_cur, _ = p.getBasePositionAndOrientation(
                                body_ids[body_i])
                            center = np.asarray(pos_cur, dtype=np.float64)
                            hx, hy, hz = body_bbox_sizes.get(
                                body_i, (0.05, 0.05, 0.05))
                            
                            # Visibility check (skip if out of view)
                            if R_w2c is not None:
                                visible = _is_visible_bbox(
                                    center, (hx, hy, hz),
                                    R_w2c, t_w2c, fov_h_rad, aspect)
                                if not visible:
                                    continue
                                # Occlusion check: skip if >max_occlusion_ratio
                                # of the object's bbox is blocked by other bodies
                                occ = _occlusion_ratio(
                                    p, cam_entry["cam_pos"],
                                    body_ids[body_i], center, (hx, hy, hz),
                                    n_random=occlusion_n_rays,
                                    rng=task_rng)
                                if occ > max_occlusion_ratio:
                                    continue
                            # On-top check
                            obj_bbox_min_z = float(center[2]) - hz
                            on_top = _is_on_floor(
                                obj_bbox_min_z, f_top_z, tol=0.1)
                            candidates.append((int(body_i), on_top))

                        n_this = 0
                        if candidates:
                            # Sample number of kicks using kick_count_prob.
                            # Frame 0 uses kick_count_prob; later kick
                            # nodes use kick_count_prob_later (or fall
                            # back to the same distribution if not set).
                            # prob[k-1] = P(kick k objects). Remaining
                            # mass (1 - sum(prob)) is P(skip).
                            # When n_max < len(prob) (e.g. only 1
                            # candidate but prob specifies 2-kicks), tail
                            # probabilities (for k > n_max) are merged
                            # into prob[n_max - 1] so the total kick mass
                            # is preserved and we don't silently inflate
                            # P(skip).
                            n_max = min(max_kick_per_frame, len(candidates))
                            if t == 0 or kick_count_prob_later is None:
                                cur_prob = kick_count_prob
                            else:
                                cur_prob = kick_count_prob_later
                            probs = list(cur_prob)
                            if n_max < len(probs):
                                tail = sum(probs[n_max:])
                                probs = probs[:n_max]
                                if probs:
                                    probs[-1] += tail
                            else:
                                probs = probs[:n_max]
                            psum = float(sum(probs))
                            if psum > 0:
                                skip_p = max(0.0, 1.0 - psum)
                                full = [skip_p] + probs
                                full = [p / sum(full) for p in full]
                                n_this = int(task_rng.choice(
                                    len(full),
                                    p=np.asarray(full, dtype=np.float64)))

                        if n_this > 0:
                            idxs = task_rng.choice(
                                len(candidates), size=n_this, replace=False)
                            frame_kicks = []
                            for idx in idxs:
                                body_i, on_top = candidates[int(idx)]
                                if on_top:
                                    kt = task_rng.choice(
                                        ["A", "B"],
                                        p=np.asarray(kick_type_prob,
                                                     dtype=np.float64))
                                    kt = str(kt)
                                else:
                                    # Always B, vz either direction
                                    kt = "B_any"
                                dvel = _sample_kick_velocity(kt, task_rng)
                                # Apply as velocity CHANGE
                                cur_lin, cur_ang = p.getBaseVelocity(
                                    body_ids[body_i])
                                new_lin = [
                                    cur_lin[0] + dvel[0],
                                    cur_lin[1] + dvel[1],
                                    cur_lin[2] + dvel[2],
                                ]
                                p.resetBaseVelocity(
                                    body_ids[body_i],
                                    linearVelocity=new_lin,
                                    angularVelocity=list(cur_ang))
                                kick_history.setdefault(
                                    body_i, []).append(t)
                                if body_i not in initial_kick_velocities:
                                    initial_kick_velocities[body_i] = dvel
                                    ever_kicked.append(body_i)
                                frame_kicks.append({
                                    "body_idx": int(body_i),
                                    "kick_type": kt,
                                    "velocity_change": [
                                        float(dvel[0]),
                                        float(dvel[1]),
                                        float(dvel[2]),
                                    ],
                                })
                            if frame_kicks:
                                kick_events.append({
                                    "frame": int(t),
                                    "kicks": frame_kicks,
                                })

                    # Record pose + velocity (post-kick state)
                    for i in range(num_bodies):
                        pos, orn = p.getBasePositionAndOrientation(body_ids[i])
                        v_lin, v_ang = p.getBaseVelocity(body_ids[i])
                        pos_xyz[t, i, :] = pos
                        orn_xyzw[t, i, :] = orn
                        lin_vel[t, i, :] = v_lin
                        ang_vel[t, i, :] = v_ang

                    if t < T - 1:
                        for _ in range(max(1, int(substeps))):
                            p.stepSimulation()

                print(f"    task {task_idx} (g={g}, floor={local_idx}): "
                      f"{len(kick_events)} kick events, "
                      f"{len(ever_kicked)} unique objects kicked")

                result = {
                    "scene_id": scene_id,
                    "task_idx": task_idx,
                    "group_idx": g,
                    "local_floor_idx": local_idx,
                    "dt": dt,
                    "frames": frames,
                    "gravity": [0.0, 0.0, float(gravity)],
                    "substeps": substeps,
                    "body_meta": body_meta,
                    "moving_body_indices": sorted(ever_kicked),
                    "initial_velocities": {
                        str(k): v for k, v
                        in initial_kick_velocities.items()
                    },
                    "kick_events": kick_events,
                    "kick_frames": kick_frames_in_range,
                    "target_floor_idx": int(floor_idx),
                    "on_target_floor_kept": [int(i) for i in kept_on_target],
                    "removed_body_indices": [
                        int(i) for i in removed_on_target],
                    "traj_colors": traj_colors,
                    "position_xyz": pos_xyz.tolist(),
                    "orientation_xyzw": orn_xyzw.tolist(),
                    "linear_velocity": lin_vel.tolist(),
                    "angular_velocity": ang_vel.tolist(),
                }
                if camera_distance is not None:
                    result["camera_distance"] = camera_distance
                if cam_entry is not None:
                    result["camera"] = {
                        "cam_pos": cam_entry["cam_pos"],
                        "look_at": cam_entry["look_at"],
                        "fov": cam_entry.get("fov", 75.0),
                        "distance": camera_distance,
                    }
                results[task_idx] = result

        return results if results else None

    finally:
        p.disconnect(cid)
        gc.collect()


# ============================================================================
#  Render helpers (lighting / materials)
# ============================================================================

def _get_room_center_xy(layout_data):
    room = layout_data["rooms"][0]
    rp = room["position"]
    rd = room["dimensions"]
    return (rp["x"] + rd["width"] / 2.0,
            rp["y"] + rd["length"] / 2.0)


def _find_ceiling_z():
    max_z = -math.inf
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        name_lower = obj.name.lower()
        data_name_lower = (obj.data.name.lower() if obj.data else "")
        if "ceiling" in name_lower or "ceiling" in data_name_lower:
            bbox_world = [obj.matrix_world @ Vector(c)
                          for c in obj.bound_box]
            for v in bbox_world:
                if v.z > max_z:
                    max_z = v.z
    if max_z == -math.inf:
        for obj in bpy.data.objects:
            if obj.type != "MESH":
                continue
            name_lower = obj.name.lower()
            data_name_lower = (obj.data.name.lower() if obj.data else "")
            if "floor" in name_lower or "floor" in data_name_lower:
                bbox_world = [obj.matrix_world @ Vector(c)
                              for c in obj.bound_box]
                for v in bbox_world:
                    if v.z > max_z:
                        max_z = v.z
    return max_z if max_z > 0 else 2.7


def _build_body_object_map(body_meta):
    mesh_id_to_idx = {bm["mesh_id"]: i for i, bm in enumerate(body_meta)}
    body_obj_map = {}
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        obj_name = obj.name
        data_name = obj.data.name if obj.data else ""
        for mesh_id, body_idx in mesh_id_to_idx.items():
            if mesh_id in obj_name or mesh_id in data_name:
                body_obj_map.setdefault(body_idx, []).append(obj)
                break
    return body_obj_map


def _clear_lights():
    to_remove = [o for o in bpy.data.objects if o.type == "LIGHT"]
    for obj in to_remove:
        bpy.data.objects.remove(obj, do_unlink=True)


def _setup_lighting(position, room_dims, energy=1000.0):
    """Create a two-light setup for natural indoor illumination.

    1. Main ceiling area light — large, soft fill (provides most illumination)
    2. Small point light — offset from center for directional shadows and
       subtle specular highlights
    Total energy ~= 0.85 * energy to avoid overexposure.
    """
    w = float(room_dims["width"])
    l = float(room_dims["length"])
    cx, cy, cz = float(position[0]), float(position[1]), float(position[2])

    # 1) Main ceiling area light — large, soft fill
    light_data = bpy.data.lights.new(name="CeilingArea", type='AREA')
    light_obj = bpy.data.objects.new("CeilingArea", light_data)
    bpy.context.scene.collection.objects.link(light_obj)
    light_obj.location = position
    light_obj.rotation_euler = (0.0, 0.0, 0.0)
    light_data.shape = 'RECTANGLE'
    light_data.size = w * 0.5
    light_data.size_y = l * 0.5
    light_data.energy = float(energy) * 0.7
    light_data.color = (1.0, 0.95, 0.9)

    # 2) Point light — offset, for directional shadows + subtle highlights
    point_data = bpy.data.lights.new(name="SpecularPoint", type='POINT')
    point_obj = bpy.data.objects.new("SpecularPoint", point_data)
    bpy.context.scene.collection.objects.link(point_obj)
    point_obj.location = (cx + w * 0.15, cy - l * 0.15, cz - 0.1)
    point_data.energy = float(energy) * 0.15
    point_data.shadow_soft_size = 0.15  # slightly soft shadows
    point_data.color = (1.0, 0.98, 0.95)

    return light_obj


def _setup_world():
    """Set up world background with moderate ambient fill for indoor GI."""
    world = bpy.context.scene.world
    if world is None:
        world = bpy.data.worlds.new("World")
        bpy.context.scene.world = world
    world.use_nodes = True
    tree = world.node_tree
    tree.nodes.clear()
    bg = tree.nodes.new('ShaderNodeBackground')
    bg.inputs['Color'].default_value = (1.0, 0.98, 0.95, 1.0)
    bg.inputs['Strength'].default_value = 0.2
    output = tree.nodes.new('ShaderNodeOutputWorld')
    tree.links.new(bg.outputs['Background'], output.inputs['Surface'])


def _enhance_materials_for_gi(body_meta, body_obj_map,
                              struct_roughness=0.35, struct_specular=0.3,
                              furniture_roughness=0.25, furniture_specular=0.4,
                              dynamic_roughness=0.35, dynamic_specular=0.3):
    """Add specular component to surfaces for visible GI effects.

    Uses body_obj_map (body_meta index → Blender objects) to reliably
    identify objects. Disconnects any texture links on Roughness/Specular
    inputs so that the override values actually take effect.
    """
    enhanced = 0
    for idx, bm in enumerate(body_meta):
        objs = body_obj_map.get(idx, [])
        if not objs:
            continue

        is_structural = bm.get("is_structural", False)
        place_id = bm.get("place_id", "")
        mass = float(bm.get("mass", 0))

        if is_structural:
            roughness, specular = struct_roughness, struct_specular
        elif place_id == "floor" and mass == 0:
            roughness, specular = furniture_roughness, furniture_specular
        else:
            roughness, specular = dynamic_roughness, dynamic_specular

        for obj in objs:
            for slot in obj.material_slots:
                mat = slot.material
                if mat is None or not mat.use_nodes:
                    continue
                tree = mat.node_tree
                for node in tree.nodes:
                    if node.type != 'BSDF_PRINCIPLED':
                        continue
                    spec_key = ('Specular IOR Level'
                                if 'Specular IOR Level' in node.inputs
                                else 'Specular')
                    # Disconnect any texture links so default_value takes effect
                    for inp_key in ('Roughness', spec_key):
                        inp = node.inputs[inp_key]
                        for link in inp.links:
                            tree.links.remove(link)
                    node.inputs['Roughness'].default_value = roughness
                    node.inputs[spec_key].default_value = specular
                    enhanced += 1

    print(f"  [GI] Enhanced {enhanced} material(s) total")


def _cleanup_blender_memory():
    """Purge all orphan data-blocks and force garbage collection.

    Blender accumulates meshes, images, and materials across scenes.
    Without cleanup, memory grows until OOM on long batch runs.
    """
    for collection in (bpy.data.meshes, bpy.data.materials,
                       bpy.data.textures, bpy.data.images,
                       bpy.data.node_groups):
        for block in list(collection):
            if block.users == 0:
                collection.remove(block)

    # Orphan purge (Blender 3.0+)
    if hasattr(bpy.ops.outliner, 'orphans_purge'):
        for _ in range(3):
            bpy.ops.outliner.orphans_purge(
                do_local_ids=True, do_linked_ids=True, do_recursive=True)

    gc.collect()


# ============================================================================
#  Render
# ============================================================================

def _world_to_cam_rotation(cam_obj):
    """3x3 world -> camera rotation of a Blender camera (camera space: X right, Y up, -Z forward)."""
    return np.array(cam_obj.matrix_world.inverted().to_3x3(), dtype=np.float32)


def compute_velocity_maps(render_dir, cam_idx, num_frames, sim_data, velocity_range, R_w2c, dynamic_indices):
    """Write frame_{cam}_{t}_acc1.png: neutral gray (128) on frames without kicks; on a kick frame, the camera-space
    velocity change of every kicked object (normalized by ``velocity_range``) is painted on its frame-0 mask.
    Returns whether any kicked object is visible (in its frame-0 or current mask)."""
    kicks_by_frame = {}
    for ev in sim_data.get("kick_events", []):
        kicks_by_frame.setdefault(int(ev["frame"]), []).extend(ev["kicks"])
    if not dynamic_indices or not kicks_by_frame:
        return False
    body_idx_to_k = {body_i: k for k, body_i in enumerate(dynamic_indices)}  # mask value = k + 1
    mask0 = np.array(Image.open(os.path.join(render_dir, f"frame_{cam_idx:02d}_00000_mask.png")).convert("L"))
    H, W = mask0.shape
    any_painted = False
    for j in range(num_frames):
        prefix = os.path.join(render_dir, f"frame_{cam_idx:02d}_{j:05d}")
        kicks_here = kicks_by_frame.get(j, [])
        if not kicks_here:
            Image.fromarray(np.full((H, W, 3), 128, dtype=np.uint8)).save(f"{prefix}_acc1.png")
            continue
        mask_cur = np.array(Image.open(f"{prefix}_mask.png").convert("L")) \
            if os.path.isfile(f"{prefix}_mask.png") else mask0
        vel_map = np.zeros((H, W, 3), dtype=np.float64)
        for kick in kicks_here:
            body_i = int(kick["body_idx"])
            if body_i not in body_idx_to_k:
                continue
            k = body_idx_to_k[body_i]
            dvel_cam = R_w2c @ np.array(kick["velocity_change"], dtype=np.float32)
            dvel_norm = np.clip(dvel_cam / velocity_range, -1.0, 1.0)
            cond_init = (mask0 == (k + 1))[..., np.newaxis].astype(np.float64)
            if (mask_cur == (k + 1)).sum() > 0 or cond_init.sum() > 0:
                any_painted = True
            vel_map += cond_init * dvel_norm
        Image.fromarray((np.clip(vel_map * 0.5 + 0.5, 0, 1) * 255).astype(np.uint8)).save(f"{prefix}_acc1.png")
    return any_painted


def compute_traj_maps(render_dir, cam_idx, num_frames, sim_data, dynamic_indices):
    """Write frame_{cam}_{t}_traj.png: black background, every kept object on the target floor object painted with
    its palette color on its current-frame mask."""
    traj_colors = sim_data.get("traj_colors", {})
    body_idx_to_k = {bi: k for k, bi in enumerate(dynamic_indices)}
    mask0 = np.array(Image.open(os.path.join(render_dir, f"frame_{cam_idx:02d}_00000_mask.png")).convert("L"))
    for j in range(num_frames):
        prefix = os.path.join(render_dir, f"frame_{cam_idx:02d}_{j:05d}")
        mask = np.array(Image.open(f"{prefix}_mask.png").convert("L")) if os.path.isfile(f"{prefix}_mask.png") else mask0
        out = np.zeros((*mask0.shape, 3), dtype=np.uint8)
        for body_i in sim_data.get("on_target_floor_kept", []):
            if body_i not in body_idx_to_k:
                continue
            cond = (mask == (body_idx_to_k[body_i] + 1))
            rgb = traj_colors.get(str(body_i)) or traj_colors.get(int(body_i))
            if cond.any() and rgb is not None:
                out[cond] = np.asarray(rgb, dtype=np.uint8)
        Image.fromarray(out).save(f"{prefix}_traj.png")


def read_exr(path):
    """[H, W, 3] float32 image of an EXR file written by the compositor (read with Blender)."""
    image = bpy.data.images.load(path)
    image.colorspace_settings.name = "Non-Color"
    w, h = image.size
    pixels = np.empty(w * h * image.channels, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    bpy.data.images.remove(image)
    return pixels.reshape(h, w, -1)[::-1, :, :3]  # Blender stores the rows bottom-up


def compute_position_maps(render_dir, cam_idx, num_frames, cam_obj):
    """Write frame_{cam}_{t}_position.png: the world positions of the position pass in the OpenCV camera frame
    (x right, y down, z forward), normalized with the center / half range of frame 0 like the Depth Anything 3
    estimate at inference (pipelines/utils/position.py)."""
    world_to_cam = cam_obj.matrix_world.inverted()
    R = np.array(world_to_cam.to_3x3(), dtype=np.float32)
    t = np.array(world_to_cam.translation, dtype=np.float32)
    flip = np.array([1, -1, -1], dtype=np.float32)  # Blender camera (x right, y up, -z forward) -> OpenCV
    center = half_range = None
    for j in range(num_frames):
        prefix = os.path.join(render_dir, f"frame_{cam_idx:02d}_{j:05d}")
        positions = (read_exr(f"{prefix}_position.exr") @ R.T + t) * flip
        if center is None:
            center, half_range = normalization(positions)
        Image.fromarray(to_positional_map(positions, center, half_range)).save(f"{prefix}_position.png")


def encode_video(render_dir, cam_idx, num_frames, suffix, out_path, fps):
    """PNG frames -> lossless FFV1 (rgb24) video."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-framerate", str(fps), "-start_number", "0",
                    "-i", os.path.join(render_dir, f"frame_{cam_idx:02d}_%05d{suffix}.png"),
                    "-vframes", str(num_frames), "-c:v", "ffv1", "-level", "3", "-pix_fmt", "rgb24", out_path],
                   check=True, capture_output=True)


def _setup_rendering(width, height, spp, threads=None):
    """Cycles (CPU) path tracing at ``spp`` samples per pixel with OIDN denoising."""
    scene = bpy.context.scene
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.image_settings.file_format = 'PNG'
    scene.render.film_transparent = False
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = spp
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = 'OPENIMAGEDENOISE'
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 2
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 4
    scene.cycles.caustics_reflective = False
    scene.cycles.caustics_transmissive = False
    scene.cycles.sample_clamp_indirect = 10.0
    scene.cycles.use_light_tree = True
    scene.render.use_persistent_data = True
    if threads is not None:
        scene.render.threads_mode = 'FIXED'
        scene.render.threads = threads
    bpy.context.view_layer.use_pass_object_index = True
    bpy.context.view_layer.use_pass_position = True
    bpy.context.view_layer.use_pass_z = True


def _setup_compositor(output_dir, cam_idx):
    """RGB goes to the render output; the object-index pass is written as frame_{cam}_{t}_mask.png and the position
    pass (world coordinates) as frame_{cam}_{t}_position.exr."""
    scene = bpy.context.scene
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()
    rlayers = tree.nodes.new('CompositorNodeRLayers')
    composite = tree.nodes.new('CompositorNodeComposite')
    tree.links.new(rlayers.outputs['Image'], composite.inputs['Image'])
    multiply = tree.nodes.new('CompositorNodeMath')
    multiply.operation = 'MULTIPLY'
    multiply.inputs[1].default_value = MASK_SCALE
    tree.links.new(rlayers.outputs['IndexOB'], multiply.inputs[0])
    mask_out = tree.nodes.new('CompositorNodeOutputFile')
    mask_out.base_path = output_dir
    mask_out.file_slots[0].path = f'frame_{cam_idx:02d}_#####_mask'
    mask_out.format.file_format = 'PNG'
    mask_out.format.color_depth = '8'
    mask_out.format.color_mode = 'BW'
    tree.links.new(multiply.outputs[0], mask_out.inputs[0])
    pos_out = tree.nodes.new('CompositorNodeOutputFile')
    pos_out.base_path = output_dir
    pos_out.file_slots[0].path = f'frame_{cam_idx:02d}_#####_position'
    pos_out.format.file_format = 'OPEN_EXR'
    pos_out.format.color_depth = '32'
    pos_out.format.color_mode = 'RGB'
    tree.links.new(rlayers.outputs['Position'], pos_out.inputs[0])


def _set_object_poses(t, pos_xyz, orn_xyzw, body_meta, body_obj_map):
    """Move every dynamic object to its simulated pose of frame t."""
    for i, bm in enumerate(body_meta):
        if bm["mass"] <= 0 or i not in body_obj_map:
            continue
        centroid = Vector(bm["initial_position"])
        q = orn_xyzw[t, i]
        quat = Quaternion((float(q[3]), float(q[0]), float(q[1]), float(q[2])))
        mat = Matrix.Translation(Vector(pos_xyz[t, i].tolist())) @ quat.to_matrix().to_4x4() @ Matrix.Translation(-centroid)
        for obj in body_obj_map[i]:
            obj.matrix_world = mat


def render_clips(scene_folder, clips, sims, cfg, velocity_range):
    """Render simulation tasks of one processed scene into ``cfg.data_dir``.
    ``clips``: task index -> global clip id, ``sims``: task index -> simulation result."""
    scene_dir = os.path.join(cfg.processed_dir, scene_folder)
    scene_id = scene_folder.split("_", 1)[1]
    render_dir = os.path.join(cfg.render_dir, scene_folder, "renderings")
    os.makedirs(render_dir, exist_ok=True)
    body_meta = sims[min(sims)]["body_meta"]

    bpy.ops.wm.open_mainfile(filepath=os.path.join(scene_dir, f"scene_{scene_id}.blend"))
    # Camera of task i = i-th camera in name order (Camera_{group}_{floor object}).
    cameras = sorted([o for o in bpy.data.objects if o.type == "CAMERA" and o.name.startswith("Camera_")],
                     key=lambda o: o.name)
    with open(_find_layout_json(os.path.join(cfg.sage_dir, "scenes", scene_id))) as fh:
        layout_data = json.load(fh)
    room_center_xy = _get_room_center_xy(layout_data)
    _clear_lights()
    _setup_lighting(Vector((room_center_xy[0], room_center_xy[1], _find_ceiling_z() - LIGHT_CEILING_GAP)),
                    layout_data["rooms"][0]["dimensions"], energy=cfg.energy)
    _setup_world()
    _setup_rendering(cfg.width, cfg.height, cfg.spp, threads=cfg.threads)
    body_obj_map = _build_body_object_map(body_meta)
    _enhance_materials_for_gi(body_meta, body_obj_map)
    # Object-index pass: dynamic objects get 1..K, everything else 0.
    for obj in bpy.data.objects:
        if obj.type == 'MESH':
            obj.pass_index = 0
    dynamic_indices = []
    for i, bm in enumerate(body_meta):
        if bm["mass"] > 0 and i in body_obj_map:
            dynamic_indices.append(i)
            for obj in body_obj_map[i]:
                obj.pass_index = len(dynamic_indices)

    for task_idx, gi in sorted(clips.items()):
        sim = sims[task_idx]
        T = min(len(sim["position_xyz"]), cfg.num_frames)
        cam_obj = cameras[task_idx]
        bpy.context.scene.camera = cam_obj
        _setup_compositor(render_dir, cam_idx=task_idx)
        pos_xyz = np.array(sim["position_xyz"], dtype=np.float32)
        orn_xyzw = np.array(sim["orientation_xyzw"], dtype=np.float32)
        with open(os.devnull, "w") as devnull:
            for t in tqdm(range(T), desc=f"clip {gi}", unit="frame"):
                _set_object_poses(t, pos_xyz, orn_xyzw, body_meta, body_obj_map)
                bpy.context.view_layer.update()
                bpy.context.scene.frame_set(t)
                bpy.context.scene.render.filepath = os.path.join(render_dir, f"frame_{task_idx:02d}_{t:05d}.png")
                with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
                    bpy.ops.render.render(write_still=True)
        encode_video(render_dir, task_idx, T, "", os.path.join(cfg.data_dir, "video", f"{gi:06d}.mkv"), cfg.fps)
        if compute_velocity_maps(render_dir, task_idx, T, sim, velocity_range, _world_to_cam_rotation(cam_obj),
                                 dynamic_indices):
            compute_traj_maps(render_dir, task_idx, T, sim, dynamic_indices)
            compute_position_maps(render_dir, task_idx, T, cam_obj)
            for suffix, name in (("_acc1", "video_acc1"), ("_traj", "video_traj"), ("_position", "video_position")):
                encode_video(render_dir, task_idx, T, suffix, os.path.join(cfg.data_dir, name, f"{gi:06d}.mkv"), cfg.fps)
        else:
            print(f"clip {gi}: no kicked object visible, skipped")
        for path in glob.glob(os.path.join(render_dir, f"frame_{task_idx:02d}_*_position.exr")):
            os.remove(path)  # 4.8 MB per frame
    _cleanup_blender_memory()


# ============================================================================
#  Main
# ============================================================================

def get_velocity_range(cfg):
    """Normalization of the velocity maps: the largest possible kick speed, rounded up to 0.1 m/s (2.6 for our data)."""
    max_xy = max(cfg.kick_a_velocity_xy[1], cfg.kick_b_velocity_xy[1])
    return math.ceil(math.sqrt(2 * max_xy ** 2 + cfg.kick_b_velocity_z[1] ** 2) * 10) / 10


def load_simulations(cfg, scene_folder, task_indices):
    sims = {}
    for task_idx in task_indices:
        with open(os.path.join(cfg.processed_dir, scene_folder, f"simulation_{task_idx:06d}.json")) as fh:
            sims[task_idx] = json.load(fh)
    return sims


def index_scenes(cfg, path):
    """Scene table: all SAGE scenes in sorted order with their number A of floor objects and their output folder
    {offset:06d}-{offset + A:06d}_{scene_id}, where offset (the sum of A over the previous scenes) fixes the clip ids."""
    scenes_dir = os.path.join(cfg.sage_dir, "scenes")
    rows, offset = [], 0
    for scene_id in sorted(d for d in os.listdir(scenes_dir) if os.path.isdir(os.path.join(scenes_dir, d))):
        try:
            with open(_find_layout_json(os.path.join(scenes_dir, scene_id))) as fh:
                num_floors = len(_build_filter_sets(json.load(fh), min_dim_threshold=cfg.min_dim_threshold)[3])
        except Exception:  # a scene whose layout cannot be read has no floor objects
            num_floors = 0
        rows.append([scene_id, f"{offset:06d}-{offset + num_floors:06d}_{scene_id}" if num_floors else "", num_floors])
        offset += num_floors
    os.makedirs(cfg.processed_dir, exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["scene_id", "folder", "num_floors"])
        writer.writerows(rows)
    print(f"{len(rows)} scenes, {offset} floor objects -> {path}")


def global_clip_list(scenes, num_groups):
    """Global clip id -> (processed scene folder, task index): groups first, then scene folders, then floor objects."""
    folders = sorted((s["folder"], int(s["num_floors"])) for s in scenes if s["folder"])
    return [(folder, g * A + local) for g in range(num_groups) for folder, A in folders for local in range(A)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/sage.yaml")
    parser.add_argument("--index", action="store_true", help="write the scene table <processed_dir>/scenes.csv first")
    parser.add_argument("--simulate", type=int, nargs=2, metavar=("START", "END"),
                        help="process + simulate the scenes [START, END) of the scene table")
    parser.add_argument("--render", type=int, nargs=2, metavar=("START", "END"), help="render the clips [START, END)")
    args, overrides = parser.parse_known_args()
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_cli(overrides))
    for key in ("sage_dir", "processed_dir", "render_dir", "data_dir"):  # Blender gets absolute paths
        cfg[key] = os.path.abspath(cfg[key])
    sys.path.insert(0, os.path.join(cfg.sage_dir, "kits"))  # SAGE's own mesh / texture utilities
    table = os.path.join(cfg.processed_dir, "scenes.csv")
    if args.index:
        index_scenes(cfg, table)
    with open(table) as f:
        scenes = list(csv.DictReader(f))

    if args.simulate:
        sim_args = dict(
            frames=cfg.num_frames, dt=cfg.dt, gravity=cfg.gravity, substeps=cfg.substeps,
            kick_a_min_velocity_xy=cfg.kick_a_velocity_xy[0], kick_a_max_velocity_xy=cfg.kick_a_velocity_xy[1],
            kick_b_min_velocity_xy=cfg.kick_b_velocity_xy[0], kick_b_max_velocity_xy=cfg.kick_b_velocity_xy[1],
            kick_b_min_velocity_z=cfg.kick_b_velocity_z[0], kick_b_max_velocity_z=cfg.kick_b_velocity_z[1],
            max_kick_per_frame=cfg.max_kick_per_frame, max_kick_per_object=cfg.max_kick_per_object,
            min_kick_interval_per_object=cfg.min_kick_interval_per_object,
            kick_type_prob=tuple(cfg.kick_type_prob), kick_count_prob=tuple(cfg.kick_count_prob),
            kick_count_prob_later=tuple(cfg.kick_count_prob_later),
            max_occlusion_ratio=cfg.max_occlusion_ratio, occlusion_n_rays=cfg.occlusion_n_rays,
            render_width=cfg.width, render_height=cfg.height,
        )
        for scene_index in range(*args.simulate):
            scene = scenes[scene_index]
            if not scene["folder"]:  # no usable floor object: this scene produces no clips
                continue
            output_dir = os.path.join(cfg.processed_dir, scene["folder"])
            print(f"\n>>> [{scene_index}] {scene['folder']}")
            process_scene(os.path.join(cfg.sage_dir, "scenes", scene["scene_id"]), output_dir, cfg)
            results = simulate_scene(output_dir, num_groups=cfg.num_groups, base_seed=cfg.seed,
                                     scene_index=scene_index, **sim_args)
            for task_idx, result in sorted((results or {}).items()):
                with open(os.path.join(output_dir, f"simulation_{task_idx:06d}.json"), "w") as f:
                    json.dump(result, f, indent=4, ensure_ascii=False)
            gc.collect()

    if args.render:
        clips = global_clip_list(scenes, cfg.num_groups)
        by_scene = {}
        for gi in range(*args.render):
            folder, task_idx = clips[gi]
            by_scene.setdefault(folder, {})[task_idx] = gi
        for folder, scene_clips in by_scene.items():
            print(f"\n>>> {folder}: clips {sorted(scene_clips.values())}")
            render_clips(folder, scene_clips, load_simulations(cfg, folder, scene_clips), cfg, get_velocity_range(cfg))


if __name__ == "__main__":
    main()
