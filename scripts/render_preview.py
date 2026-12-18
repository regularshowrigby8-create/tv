#!/usr/bin/env python3
"""
Preview stage: render the assembled piece the way it will be looked at.

    ./scripts/run_sculpt_env.sh scripts/render_preview.py
    ./scripts/run_sculpt_env.sh scripts/render_preview.py --samples 128 --size 1100x1400
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "scripts"))

import bpy  # noqa: E402

MODELS = ROOT_DIR / "studio" / "public" / "models"
ANALYSIS = ROOT_DIR / "analysis"
UP = 2

VIEWS = (("front", 0.0), ("three_quarter", 34.0), ("profile", 90.0))


def studio(centre: np.ndarray, radius: float, backdrop: float = 0.18,
           light_scale: float = 1.0) -> None:
    """A seamless cyclorama, so no view angle can put the wall in the way."""
    bpy.ops.mesh.primitive_cylinder_add(radius=radius * 9.0, depth=radius * 22.0,
                                        location=(centre[0], centre[1], centre[2]),
                                        end_fill_type="NOTHING")
    wall = bpy.context.active_object
    wall.name = "backdrop"
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.flip_normals()
    bpy.ops.object.mode_set(mode="OBJECT")
    mat = bpy.data.materials.new("Backdrop")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (backdrop, backdrop * 1.02, backdrop * 1.1, 1)
    bsdf.inputs["Roughness"].default_value = 0.9
    wall.data.materials.append(mat)

    for name, loc, energy, size in (("key", (-1.5, -2.1, 1.7), 150.0, 2.2),
                                    ("fill", (2.0, -1.4, 0.6), 22.0, 3.4),
                                    ("rim", (0.4, 2.2, 1.5), 80.0, 2.0)):
        data = bpy.data.lights.new(name, "AREA")
        data.energy = energy * max(radius, 0.1) ** 2 * 40 * light_scale
        data.size = size * max(radius, 0.1) * 6
        light = bpy.data.objects.new(name, data)
        bpy.context.collection.objects.link(light)
        light.location = (loc[0] * radius * 5 + centre[0],
                          loc[1] * radius * 5 + centre[1],
                          loc[2] * radius * 5 + centre[2])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", default=str(MODELS / "current_sculpt.glb"))
    ap.add_argument("--glob", default=None, help="OBJ instead of the glb")
    ap.add_argument("--out-dir", default=str(ANALYSIS / "preview"))
    ap.add_argument("--size", default="1000x1260")
    ap.add_argument("--samples", type=int, default=96)
    ap.add_argument("--lens", type=float, default=85.0)
    ap.add_argument("--light-scale", type=float, default=0.26)
    ap.add_argument("--frame", choices=("full", "head"), default="full",
                    help="frame the whole piece or just the head")
    ap.add_argument("--yaws", default=None,
                    help="comma separated yaw angles in degrees, for a turntable")
    ap.add_argument("--views", default=None,
                    help="comma separated subset of front,three_quarter,profile")
    args = ap.parse_args()

    bpy.ops.wm.read_factory_settings(use_empty=True)
    if args.mesh.endswith(".glb"):
        bpy.ops.import_scene.gltf(filepath=args.mesh)
    else:
        bpy.ops.wm.obj_import(filepath=args.mesh, forward_axis="NEGATIVE_Z", up_axis="Y")

    objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    big = max(objs, key=lambda o: len(o.data.vertices))
    pts = np.vstack([np.array([o.matrix_world @ v.co for v in o.data.vertices])
                     if o.type == "MESH" else np.zeros((1, 3)) for o in objs])
    lo, hi = pts.min(0), pts.max(0)
    centre = (lo + hi) * 0.5
    radius = float(max(hi - lo)) * 0.5
    if args.frame == "head":
        # frame the head: from the chin to the crown, centred on the face
        head_pts = pts[pts[:, UP] > 0.105]
        if len(head_pts) > 100:
            hlo, hhi = head_pts.min(0), head_pts.max(0)
            centre = np.array([(hlo[0] + hhi[0]) * 0.5,
                               (hlo[1] + hhi[1]) * 0.5,
                               (hlo[UP] + hhi[UP]) * 0.5])
            radius = float(hhi[UP] - hlo[UP]) * 0.5
            centre[UP] = hlo[UP] + radius * 0.96
    print(f"[preview] piece bbox {np.round(lo * 1000, 1)} .. {np.round(hi * 1000, 1)} mm, "
          f"{len(objs)} objects")

    studio(centre, radius, light_scale=args.light_scale)

    cam_data = bpy.data.cameras.new("cam")
    cam_data.lens = args.lens
    cam = bpy.data.objects.new("cam", cam_data)
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    w, h = (int(v) for v in args.size.lower().split("x"))
    scene.render.resolution_x, scene.render.resolution_y = w, h
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = -0.1

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    distance = radius * 5.6
    if args.yaws:
        VIEWS_LOCAL = tuple((f"yaw{float(y):03.0f}", float(y))
                            for y in args.yaws.split(","))
    else:
        VIEWS_LOCAL = VIEWS
    views = VIEWS_LOCAL if not args.views else tuple(
        (n, y) for n, y in VIEWS_LOCAL if n in {v.strip() for v in args.views.split(",")})
    for name, yaw in views:
        a = math.radians(yaw)
        cam.location = (centre[0] + math.sin(a) * distance,
                        centre[1] - math.cos(a) * distance,
                        centre[2] + radius * 0.10)
        # the wall is behind whatever the camera is pointing at: without this it
        # ends up between the lens and the piece once the yaw passes 90 degrees
        cam.rotation_euler = (math.radians(90), 0, a)
        scene.render.filepath = str(out / f"{name}.png")
        bpy.ops.render.render(write_still=True)
        print(f"[preview] {name} -> {out / (name + '.png')}")


if __name__ == "__main__":
    main()
