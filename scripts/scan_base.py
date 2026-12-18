#!/usr/bin/env python3
"""
Scan stage: turn a licensed photogrammetry scan into the anatomical base.

The parametric MakeHuman bust could never hold a likeness — 137 triangles per
cm² of face is a mannequin.  This stage imports a real head scan (Lee
Perry-Smith, CC-BY 3.0 — see assets/scan_lee_perry_smith/LICENSE.txt), keeps
its pore-level relief by baking the 4096² displacement map into subdivided
geometry, seats it in the pipeline frame and then *analyses* it: a neutral
orthographic render is passed through the same 478-point landmark model used on
the photographs, and those landmarks are raycast back onto the surface.  That
gives an exact correspondence between the base's anatomy and the measurement
schema — the thing the fitting stage needs.

Outputs
    studio/public/models/scan_base.obj          dense head, Z-up, -Y forward
    analysis/scan_base.npz                      verts, faces, uvs, 3D landmarks
    studio/public/models/qa/inspect/scan_front.png

Usage
    ./scripts/run_sculpt_env.sh scripts/scan_base.py --subdiv 2 --disp-mm 1.1
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "scripts"))

import bpy  # noqa: E402
import cv2  # noqa: E402

SCAN_DIR = ROOT_DIR / "assets" / "scan_lee_perry_smith"
MODELS = ROOT_DIR / "studio" / "public" / "models"
QA = MODELS / "qa" / "inspect"
ANALYSIS = ROOT_DIR / "analysis"

UP, DEPTH = 2, 1     # world Z is height, -Y points out of the face


# ---------------------------------------------------------------------------
# import + detail
# ---------------------------------------------------------------------------
def load_scan(glb: Path) -> Any:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb))
    meshes = [o for o in bpy.context.selected_objects if o.type == "MESH"]
    if not meshes:
        meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError("no mesh in the scan glb")
    ob = max(meshes, key=lambda o: len(o.data.vertices))
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    for other in [o for o in meshes if o is not ob]:
        bpy.data.objects.remove(other, do_unlink=True)
    print(f"[scan] imported {ob.name}: {len(ob.data.vertices)} verts, "
          f"{len(ob.data.polygons)} polys, uv={bool(ob.data.uv_layers)}")
    return ob


CANDIDATES = {
    "front_-Y": (0.0, -1.0, 0.0), "back_+Y": (0.0, 1.0, 0.0),
    "left_-X": (-1.0, 0.0, 0.0), "right_+X": (1.0, 0.0, 0.0),
    "top_+Z": (0.0, 0.0, 1.0), "bottom_-Z": (0.0, 0.0, -1.0),
}


def _rot_from_to(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-8:
        return np.eye(3) if c > 0 else -np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def _apply(ob: Any, R: np.ndarray) -> None:
    p = np.array([v.co[:] for v in ob.data.vertices], np.float64) @ R.T
    for v, co in zip(ob.data.vertices, p):
        v.co[:] = co
    ob.data.update()


def seat_frame(ob: Any, workdir: Path) -> Dict[str, float]:
    """Find which way the scan faces by asking the landmark model, then seat it.

    The glb has no reliable axis metadata, so we render the head from all six
    axis directions at low resolution, let the 478-point landmark model vote on
    which one is the face, level the eye line, and scale to a 232 mm cranium.
    """
    import subject_accuracy as SA

    workdir.mkdir(parents=True, exist_ok=True)
    probe = _probe_camera(ob, workdir)

    best = None
    for name, d in CANDIDATES.items():
        png = workdir / f"orient_{name}.png"
        _render_dir(ob, d, png, probe)
        ph = SA.analyse(png)
        if not ph.ok:
            print(f"[scan]   {name:10s} no face")
            continue
        ioc = ph.quality["interocular_px"]
        roll = ph.metrics.get("roll_deg", 0.0)
        print(f"[scan]   {name:10s} face found, interocular {ioc:.0f} px, roll {roll:+.1f}°")
        if best is None or ioc > best[1]:
            best = (d, ioc, roll, ph)
    if best is None:
        raise RuntimeError("landmark model found the face from no axis direction")
    d, ioc, roll, ph = best

    R = _rot_from_to(np.array(d, np.float64), np.array([0.0, -1.0, 0.0]))
    _apply(ob, R)
    print(f"[scan] rotated {np.round(d, 2)} -> -Y")

    # level the eye line (rotation about the view axis = Y)
    if abs(roll) > 0.5:
        ang = math.radians(-roll)
        Ry = np.array([[math.cos(ang), 0, math.sin(ang)],
                       [0, 1, 0],
                       [-math.sin(ang), 0, math.cos(ang)]])
        _apply(ob, Ry)
        print(f"[scan] levelled the eye line by {-roll:+.1f}°")

    # verify the head is the right way up: the chin must sit below the eyes
    png = workdir / "orient_verify.png"
    _render_dir(ob, np.array([0.0, -1.0, 0.0]), png, _probe_camera(ob, workdir, refresh=True))
    ph2 = SA.analyse(png)
    if ph2.ok:
        L = SA.L
        eyes_z = 0.5 * (ph2.landmarks[L["eye_top_l"], 1] + ph2.landmarks[L["eye_top_r"], 1])
        chin_z = ph2.landmarks[L["chin"], 1]
        if chin_z <= eyes_z:                    # image y grows downwards
            _apply(ob, np.diag([1.0, 1.0, -1.0]))
            print("[scan] the head was inverted — flipped")
        print(f"[scan] verify: roll {ph2.metrics.get('roll_deg', 0):+.1f}°, "
              f"yaw {ph2.metrics.get('yaw', 0):+.2f}")

    # normalise scale and centre
    p = np.array([v.co[:] for v in ob.data.vertices], np.float64)
    lo, hi = p.min(0), p.max(0)
    scale = 0.232 / float(hi[UP] - lo[UP])
    p *= scale
    p[:, UP] -= p[:, UP].min()
    p[:, 0] -= 0.5 * (p[:, 0].min() + p[:, 0].max())
    for v, co in zip(ob.data.vertices, p):
        v.co[:] = co
    ob.data.update()
    lo, hi = p.min(0), p.max(0)
    print(f"[scan] seated: height {1000*(hi[UP]-lo[UP]):.1f} mm, "
          f"width {1000*(hi[0]-lo[0]):.1f} mm, depth {1000*(hi[DEPTH]-lo[DEPTH]):.1f} mm")
    return {"scale": scale, "height_mm": 1000 * float(hi[UP] - lo[UP]),
            "width_mm": 1000 * float(hi[0] - lo[0]),
            "depth_mm": 1000 * float(hi[DEPTH] - lo[DEPTH])}


def _probe_camera(ob: Any, workdir: Path, refresh: bool = False) -> Dict[str, float]:
    p = np.array([v.co[:] for v in ob.data.vertices], np.float64)
    centre = (p.min(0) + p.max(0)) * 0.5
    size = p.max(0) - p.min(0)
    span = float(max(size))
    return {"cx": float(centre[0]), "cy": float(centre[1]), "cz": float(centre[UP]),
            "ortho": span * 1.35, "span": span, "depth": span * 3.0 + 0.2}


def _render_dir(ob: Any, d: np.ndarray, out_png: Path, probe: Dict[str, float],
                size: Tuple[int, int] = (360, 450)) -> None:
    scene = bpy.context.scene
    cam = bpy.data.objects.get("probe_cam")
    cam_data = bpy.data.cameras.get("probe_cam_data")
    if cam is None:
        cam_data = bpy.data.cameras.new("probe_cam_data")
        cam_data.type = "ORTHO"
        cam = bpy.data.objects.new("probe_cam", cam_data)
        bpy.context.collection.objects.link(cam)
    cam_data.ortho_scale = probe["ortho"]
    centre = np.array([probe["cx"], probe["cy"], probe["cz"]], np.float64)
    dist = probe["depth"] * 4.0
    cam.location = tuple(centre + np.asarray(d, np.float64) * dist)
    direction = centre - np.array(cam.location)
    direction /= max(np.linalg.norm(direction), 1e-9)
    yaw = math.atan2(-direction[0], direction[1])
    pitch = math.asin(np.clip(direction[2], -1.0, 1.0))
    cam.rotation_euler = (math.radians(90) + pitch, 0, yaw)
    scene.camera = cam

    if not scene.world:
        scene.world = bpy.data.worlds.new("probe")
        scene.world.use_nodes = True
    if scene.render.engine != "CYCLES":
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 12
        scene.cycles.use_denoising = False
        span = max(probe.get("span", 1.0), 1e-3)
        for name, loc, e in (("pk", (-1.30, -1.90, 1.10), 3.2),
                             ("fl", (1.60, -1.20, 0.35), 1.1),
                             ("rim", (0.20, 1.70, 0.80), 1.6)):
            ld = bpy.data.lights.new(name, "SUN")
            ld.energy = e
            ld.angle = math.radians(12)
            lo = bpy.data.objects.new(name, ld)
            lo.location = (centre[0] + loc[0] * span, centre[1] + loc[1] * span,
                           centre[2] + loc[2] * span)
            con = lo.constraints.new("TRACK_TO")
            con.target = _aim_empty(centre)
            con.track_axis = "TRACK_NEGATIVE_Z"
            con.up_axis = "UP_Y"
            bpy.context.collection.objects.link(lo)
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.render.filepath = str(out_png)
    bpy.ops.render.render(write_still=True)


def _aim_empty(centre: np.ndarray) -> Any:
    empty = bpy.data.objects.get("aim_probe")
    if empty is None:
        empty = bpy.data.objects.new("aim_probe", None)
        bpy.context.collection.objects.link(empty)
    empty.location = tuple(float(v) for v in centre)
    return empty


def bake_displacement(ob: Any, disp_png: Path, strength_mm: float) -> int:
    """Push the 4096² displacement map into the geometry along the normals."""
    img = cv2.imread(str(disp_png), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(disp_png)
    h, w = img.shape
    disp = img.astype(np.float32) / 255.0
    disp = cv2.GaussianBlur(disp, (0, 0), 1.2)          # kill jpeg speckle
    uv = ob.data.uv_layers.active
    if uv is None:
        print("[scan] no UVs — skipping displacement")
        return 0
    strength = strength_mm / 1000.0
    me = ob.data
    n = len(me.vertices)
    loop_uv = np.zeros(len(me.loops) * 2, np.float32)
    uv.data.foreach_get("uv", loop_uv)
    loop_uv = loop_uv.reshape(-1, 2)
    loop_v = np.zeros(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", loop_v)
    sums = np.zeros((n, 2), np.float64)
    counts = np.bincount(loop_v, minlength=n).astype(np.float64)
    for k in range(2):
        sums[:, k] = np.bincount(loop_v, weights=loop_uv[:, k], minlength=n)
    counts[counts == 0] = 1.0
    uvs = (sums / counts[:, None]).astype(np.float32)
    normals = np.array([v.normal[:] for v in ob.data.vertices], np.float32)
    co = np.array([v.co[:] for v in ob.data.vertices], np.float32)

    xs = np.clip((uvs[:, 0] % 1.0) * (w - 1), 0, w - 1)
    ys = np.clip((1.0 - (uvs[:, 1] % 1.0)) * (h - 1), 0, h - 1)
    x0, y0 = xs.astype(np.int32), ys.astype(np.int32)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    fx, fy = xs - x0, ys - y0
    s = (disp[y0, x0] * (1 - fx) * (1 - fy) + disp[y0, x1] * fx * (1 - fy)
         + disp[y1, x0] * (1 - fx) * fy + disp[y1, x1] * fx * fy)
    offset = (s - 0.5) * 2.0 * strength
    co += normals * offset[:, None]
    for v, c in zip(ob.data.vertices, co):
        v.co[:] = c
    ob.data.update()
    print(f"[scan] displacement baked at ±{strength_mm:.2f} mm over {n} verts")
    return n


def subdivide(ob: Any, levels: int) -> None:
    if levels <= 0:
        return
    bpy.context.view_layer.objects.active = ob
    mod = ob.modifiers.new("Dense", "SUBSURF")
    mod.subdivision_type = "SIMPLE"          # keep UVs and the scanned form
    mod.levels = levels
    mod.render_levels = levels
    bpy.ops.object.modifier_apply(modifier=mod.name)
    for poly in ob.data.polygons:
        poly.use_smooth = True
    print(f"[scan] subdivided x{levels}: {len(ob.data.vertices)} verts, "
          f"{len(ob.data.polygons)} polys")


def crop_neck(ob: Any) -> None:
    """Trim the scan's neck stub so the bust can be grafted onto it."""
    import bmesh
    me = ob.data
    p = np.array([v.co[:] for v in me.vertices], np.float64)
    lo = p[:, UP].min()
    cut = lo + 0.055
    bm = bmesh.new()
    bm.from_mesh(me)
    doomed = [v for v in bm.verts if v.co[UP] < cut]
    if doomed:
        bmesh.ops.delete(bm, geom=doomed, context="VERTS")
    bm.to_mesh(me)
    bm.free()
    me.update()
    print(f"[scan] cropped {len(doomed)} neck verts below z={cut*1000:.0f} mm")


# ---------------------------------------------------------------------------
# analysis: render + landmarks + back-projection
# ---------------------------------------------------------------------------
def render_front(ob: Any, out_png: Path, size: Tuple[int, int] = (1000, 1250)) -> Dict[str, float]:
    mat = bpy.data.materials.new("ScanClay")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.42, 0.39, 0.37, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.62
    ob.data.materials.clear()
    ob.data.materials.append(mat)

    world = bpy.data.worlds.new("ScanWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.05, 0.05, 0.055, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 1.0

    p = np.array([v.co[:] for v in ob.data.vertices])
    centre = (p.min(0) + p.max(0)) * 0.5
    radius = float(p[:, UP].max() - p[:, UP].min()) * 0.5

    aim = bpy.data.objects.new("aim", None)
    bpy.context.collection.objects.link(aim)
    aim.location = tuple(float(v) for v in centre)

    for name, loc, energy in (("key", (-1.7, -2.3, 2.0), 2.1),
                              ("fill", (2.3, -1.7, 0.9), 0.7),
                              ("rim", (0.5, 2.5, 1.7), 1.1)):
        light = bpy.data.lights.new(name, "SUN")
        light.energy = energy
        light.angle = math.radians(14)
        lo = bpy.data.objects.new(name, light)
        lo.location = (loc[0] * radius * 3 + centre[0], loc[1] * radius * 3 + centre[1],
                       loc[2] * radius * 3 + centre[2])
        bpy.context.collection.objects.link(lo)
        c = lo.constraints.new("TRACK_TO")
        c.target = aim
        c.track_axis = "TRACK_NEGATIVE_Z"
        c.up_axis = "UP_Y"

    cam_data = bpy.data.cameras.new("scan_cam")
    cam_data.type = "ORTHO"
    ortho = radius * 2.6
    cam_data.ortho_scale = ortho
    cam = bpy.data.objects.new("scan_cam", cam_data)
    bpy.context.collection.objects.link(cam)
    dist = radius * 8.0
    cam.location = (float(centre[0]), float(centre[1] - dist), float(centre[UP]))
    cam.rotation_euler = (math.radians(90), 0, 0)   # looks along +Y, up is +Z
    bpy.context.scene.camera = cam

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 40
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.view_settings.view_transform = "Standard"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(out_png)
    bpy.ops.render.render(write_still=True)
    print(f"[scan] rendered {out_png.name} (ortho {ortho:.4f})")
    return {"ortho": float(ortho), "cx": float(centre[0]), "cz": float(centre[UP]),
            "width": float(size[0]), "height": float(size[1])}


def landmark_correspondence(png: Path, verts: np.ndarray, tris: np.ndarray,
                            cam: Dict[str, float]) -> np.ndarray:
    import subject_accuracy as SA
    import trimesh

    ph = SA.analyse(png)
    if not ph.ok:
        raise RuntimeError("landmark model found no face in the scan render")
    lms = ph.landmarks
    per_px = cam["ortho"] / max(cam["width"], cam["height"])
    x = cam["cx"] + (lms[:, 0] - cam["width"] * 0.5) * per_px
    z = cam["cz"] + (cam["height"] * 0.5 - lms[:, 1]) * per_px
    origin = np.stack([x, np.full_like(x, verts[:, DEPTH].min() - 0.05), z], axis=1)
    direction = np.tile(np.array([0.0, 1.0, 0.0]), (len(x), 1))
    mesh = trimesh.Trimesh(vertices=verts, faces=tris, process=False)
    loc, index_ray, _ = mesh.ray.intersects_location(origin, direction)
    pts = np.full((len(x), 3), np.nan)
    for ray, hit in zip(index_ray, loc):
        if np.isnan(pts[ray, 0]):
            pts[ray] = hit
    miss = int(np.isnan(pts[:, 0]).sum())
    if miss:
        print(f"[scan] warning: {miss} landmarks missed the surface")
        good = ~np.isnan(pts[:, 0])
        for i in np.where(~good)[0]:
            if good.any():
                d = np.linalg.norm(pts[good] - np.array([x[i], 0, z[i]]), axis=1)
                pts[i] = pts[good][int(np.argmin(d))]
    return pts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb", default=str(SCAN_DIR / "LeePerrySmith.glb"))
    ap.add_argument("--disp", default=str(SCAN_DIR / "displacement_4096.jpg"))
    ap.add_argument("--subdiv", type=int, default=2)
    ap.add_argument("--disp-mm", type=float, default=1.1)
    ap.add_argument("--out", default=str(MODELS / "scan_base.obj"))
    args = ap.parse_args()

    ob = load_scan(Path(args.glb))
    frame = seat_frame(ob, QA / "orient")
    subdivide(ob, args.subdiv)
    bake_displacement(ob, Path(args.disp), args.disp_mm)
    crop_neck(ob)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.wm.obj_export(filepath=str(out), export_selected_objects=True,
                          export_uv=True, export_normals=True, export_materials=False,
                          export_triangulated_mesh=True)
    print(f"[scan] wrote {out.relative_to(ROOT_DIR)}")

    front = QA / "scan_front.png"
    cam = render_front(ob, front)

    verts = np.array([v.co[:] for v in ob.data.vertices], np.float64)
    me = ob.data
    me.calc_loop_triangles()
    tris = np.array([tuple(t.vertices) for t in me.loop_triangles], np.int64)
    uvs = np.zeros(len(me.loops) * 2, np.float32)
    ob.data.uv_layers.active.data.foreach_get("uv", uvs)
    lms = landmark_correspondence(front, verts, tris, cam)

    ANALYSIS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ANALYSIS / "scan_base.npz", verts=verts, tris=tris,
                        uvs=uvs.reshape(-1, 2), landmarks=lms,
                        cam=json.dumps(cam), frame=json.dumps(frame))
    print(f"[scan] wrote analysis/scan_base.npz "
          f"({len(verts)} verts, {len(tris)} tris, {np.isnan(lms).sum()} landmark gaps)")
    print(f"[scan] landmark span: x {lms[:,0].min()*1000:.1f}..{lms[:,0].max()*1000:.1f} mm, "
          f"z {lms[:,2].min()*1000:.1f}..{lms[:,2].max()*1000:.1f} mm")


if __name__ == "__main__":
    main()
