#!/usr/bin/env python3
"""
Quality inspection: score a sculpt against the subject measurements.

Two independent halves, because a sculpt can fail in two different ways:

  geometry   read straight off the mesh — manifoldness, boundary edges,
             mirror symmetry, density on the face, eye aperture, head
             proportions.  No photographs needed.

  likeness   render the head orthographically at the same yaw angles the
             photographs were taken from, run the *same* landmark and ratio
             code used on the photographs (scripts/subject_accuracy.py) and
             compare feature by feature with the consensus in
             references/subject_analysis.json.

Because both sides go through one landmark model, "deviation" here means
"this sculpt does not have the proportions the photographs agree on", not
"different camera".  Absolute anthropometry is not claimed — the reference
set cannot support it.

Usage
    ./scripts/run_sculpt_env.sh scripts/quality_inspection.py
    ./scripts/run_sculpt_env.sh scripts/quality_inspection.py --mesh studio/public/models/current_sculpt.obj
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "scripts"))

import bpy  # noqa: E402  (must precede mediapipe/cv2 heavy imports)
import cv2  # noqa: E402

MODELS = ROOT_DIR / "studio" / "public" / "models"
QA = MODELS / "qa"
REFS = ROOT_DIR / "references"
ANALYSIS = ROOT_DIR / "analysis"

UP, DEPTH = 2, 1     # world Z is height, -Y points out of the face

# feature -> (label, pass %, warn %)
TOLERANCE = {
    "face_index": ("face height / width", 0.06, 0.12),
    "interocular": ("pupil spacing / face width", 0.05, 0.10),
    "eye_width": ("eye width / face width", 0.07, 0.14),
    "eye_aspect": ("eye height / width", 0.10, 0.20),
    "nose_width": ("nose width / face width", 0.07, 0.14),
    "nose_length": ("nose length / face height", 0.08, 0.16),
    "mouth_width": ("mouth width / face width", 0.06, 0.12),
    "lip_fullness": ("lip fullness / mouth width", 0.10, 0.20),
    "upper_lip": ("upper lip / mouth width", 0.12, 0.24),
    "lower_lip": ("lower lip / mouth width", 0.12, 0.24),
    "chin_height": ("chin / face height", 0.10, 0.20),
    "jaw_width": ("jaw width / face width", 0.07, 0.14),
    "brow_eye_gap": ("brow to lid / face height", 0.12, 0.24),
    "lower_face": ("nose base to chin / face height", 0.08, 0.16),
    "midface": ("brow to nose base / face height", 0.08, 0.16),
}


# ---------------------------------------------------------------------------
# mesh reading
# ---------------------------------------------------------------------------
def read_obj(path: Path) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    verts: List[Tuple[float, float, float]] = []
    tris: List[Tuple[int, int, int]] = []
    groups: Dict[str, List[int]] = {}
    current = "default"
    with path.open("r", errors="ignore") as fh:
        for line in fh:
            if line.startswith("v "):
                verts.append(tuple(float(v) for v in line.split()[1:4]))
            elif line.startswith("o ") or line.startswith("g "):
                current = line.split(None, 1)[1].strip()
                groups.setdefault(current, [])
            elif line.startswith("f "):
                idx = []
                for tok in line.split()[1:]:
                    i = int(tok.split("/")[0])
                    idx.append(i - 1 if i > 0 else len(verts) + i)
                for k in range(1, len(idx) - 1):
                    tris.append((idx[0], idx[k], idx[k + 1]))
                    groups.setdefault(current, []).append(len(tris) - 1)
    v = np.array(verts, np.float64)
    if len(v):
        v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1)   # Y-up file -> Z-up frame
    return v, np.array(tris, np.int64), groups


def mesh_checks(verts: np.ndarray, tris: np.ndarray,
                groups: Dict[str, List[int]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    e = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e.sort(axis=1)
    uniq, counts = np.unique(e, axis=0, return_counts=True)
    out["verts"] = int(len(verts))
    out["tris"] = int(len(tris))
    out["boundary_edges"] = int((counts == 1).sum())
    out["nonmanifold_edges"] = int((counts > 2).sum())
    out["boundary_fraction"] = round(float((counts == 1).mean()), 4)

    # degenerate triangles
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    out["degenerate_tris"] = int((area < 1e-10).sum())

    # the head band: eye line sits ~55% of head height below the vertex, which
    # is far more reliable than a fixed 300 mm slab (that would swallow the
    # shoulders on a bust)
    top = float(verts[:, UP].max())
    eye_up = None
    for key in groups:
        if "high-poly" in key or "eye" in key.lower():
            idx = np.unique(tris[groups[key]].ravel())
            if len(idx) > 10:
                eye_up = float(np.median(verts[idx, UP]))
                break
    if eye_up is None:
        eye_up = top - 0.55 * 0.232
    head_h = (top - eye_up) / 0.55
    band_lo = top - head_h
    out["eye_line_mm"] = round(eye_up * 1000, 1)
    out["head_band_mm"] = [round(band_lo * 1000, 1), round(top * 1000, 1)]

    # mirror symmetry: distance from each head vertex to its mirrored self
    head = verts[verts[:, UP] > band_lo]
    if len(head) > 100:
        from scipy.spatial import cKDTree
        tree = cKDTree(head)
        mirrored = head.copy()
        mirrored[:, 0] *= -1.0
        d, _ = tree.query(mirrored, k=1)
        out["symmetry_rms_mm"] = round(float(np.sqrt((d ** 2).mean()) * 1000.0), 2)
        out["symmetry_p95_mm"] = round(float(np.percentile(d, 95) * 1000.0), 2)
        out["head_height_mm"] = round(float((head[:, UP].max() - head[:, UP].min()) * 1000), 1)

    # density on the skin surface only — hair cards would dilute the number
    skin_key = max(groups, key=lambda k: len(groups[k])) if groups else None
    if len(head):
        bb = head.max(0) - head.min(0)
        if skin_key is not None:
            skin_tris = np.array(groups[skin_key], np.int64)
        else:
            skin_tris = np.arange(len(tris))
        band_mask = verts[tris[skin_tris, 0], UP] > band_lo
        sel = skin_tris[band_mask]
        area_head = float(area[sel].sum())
        out["skin_group"] = skin_key
        out["head_area_cm2"] = round(area_head * 1e4, 1)
        out["head_verts_per_cm2"] = round(len(head) / max(area_head * 1e4, 1e-6), 2)
        out["head_tris_per_cm2"] = round(float(len(sel)) / max(area_head * 1e4, 1e-6), 2)
        out["head_bbox_mm"] = [round(float(v) * 1000, 1) for v in bb]

    # eye apertures, if the eye meshes came along
    eyes = [k for k in groups if "high-poly" in k or "eye" in k.lower()]
    for key in eyes:
        idx = np.unique(tris[groups[key]].ravel())
        if len(idx) < 10:
            continue
        p = verts[idx]
        w = float(np.linalg.norm(p[:, :2].max(0) - p[:, :2].min(0)))
        out.setdefault("eye_meshes", []).append(
            {"name": key, "verts": int(len(idx)), "diameter_mm": round(w * 1000, 1)})
    return out


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------
def _clear() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _import(path: Path) -> List[Any]:
    bpy.ops.wm.obj_import(filepath=str(path), forward_axis="NEGATIVE_Z", up_axis="Y")
    objs = [o for o in bpy.context.selected_objects if o.type == "MESH"]
    for ob in objs:
        bpy.context.view_layer.objects.active = ob
        ob.select_set(True)
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        ob.select_set(False)
    return objs


def _eye_mat() -> Any:
    """Sclera, iris and pupil from object coordinates.

    The eyeballs are inspected with their own material, not the clay: a clay
    sphere sitting in a clay socket has no iris to see, and the landmark model
    has nothing to lock onto.  A real bust carves or enamels the iris for the
    same reason.
    """
    mat = bpy.data.materials.new("Inspection eye")
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.15
    tex = nodes.new("ShaderNodeTexCoord")
    dot = nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    links.new(tex.outputs["Object"], dot.inputs[0])
    dot.inputs[1].default_value = (0.0, -1.0, 0.0)
    iris = nodes.new("ShaderNodeValToRGB")
    links.new(dot.outputs["Value"], iris.inputs[0])
    iris.color_ramp.elements[0].position = 0.70
    iris.color_ramp.elements[0].color = (0, 0, 0, 1)
    iris.color_ramp.elements[1].position = 0.77
    iris.color_ramp.elements[1].color = (1, 1, 1, 1)
    mix = nodes.new("ShaderNodeMixRGB")
    mix.inputs["Color1"].default_value = (0.86, 0.84, 0.82, 1.0)
    mix.inputs["Color2"].default_value = (0.20, 0.11, 0.06, 1.0)
    links.new(iris.outputs["Color"], mix.inputs["Fac"])
    pupil = nodes.new("ShaderNodeValToRGB")
    links.new(dot.outputs["Value"], pupil.inputs[0])
    pupil.color_ramp.elements[0].position = 0.93
    pupil.color_ramp.elements[0].color = (0, 0, 0, 1)
    pupil.color_ramp.elements[1].position = 0.96
    pupil.color_ramp.elements[1].color = (1, 1, 1, 1)
    mix2 = nodes.new("ShaderNodeMixRGB")
    links.new(pupil.outputs["Color"], mix2.inputs["Fac"])
    links.new(mix.outputs["Color"], mix2.inputs["Color1"])
    mix2.inputs["Color2"].default_value = (0.012, 0.010, 0.009, 1.0)
    links.new(mix2.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(bsdf.outputs[0], out.inputs["Surface"])
    return mat


def _clay() -> Any:
    mat = bpy.data.materials.new("Inspection clay")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.62, 0.58, 0.55, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.55
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.25
    return mat


def _rig(centre: np.ndarray, radius: float) -> Any:
    world = bpy.data.worlds.new("Inspection")
    bpy.context.scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.05, 0.05, 0.055, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 1.0

    for name, loc, energy, size in (
            ("key", (-1.6, -2.2, 1.9), 220.0, 2.4),
            ("fill", (2.2, -1.6, 0.9), 70.0, 3.2),
            ("rim", (0.6, 2.4, 1.6), 120.0, 2.0)):
        light = bpy.data.lights.new(name, "AREA")
        light.energy = energy * max(radius, 0.1) ** 2 * 40
        light.size = size * max(radius, 0.1) * 6
        ob = bpy.data.objects.new(name, light)
        ob.location = (loc[0] * radius * 6 + centre[0],
                       loc[1] * radius * 6 + centre[1],
                       loc[2] * radius * 6 + centre[2])
        bpy.context.collection.objects.link(ob)
        direction = centre - np.array(ob.location)
        ob.rotation_euler = (np.array([math.atan2(-direction[1], direction[2]), 0, 0]))
        track = ob.constraints.new("TRACK_TO")
        track.target = _aim(centre)
        track.track_axis = "TRACK_NEGATIVE_Z"
        track.up_axis = "UP_Y"
    cam_data = bpy.data.cameras.new("inspect_cam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = radius * 4.4
    cam = bpy.data.objects.new("inspect_cam", cam_data)
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    return cam


def _aim(centre: np.ndarray) -> Any:
    empty = bpy.data.objects.get("aim")
    if empty is None:
        empty = bpy.data.objects.new("aim", None)
        bpy.context.collection.objects.link(empty)
    empty.location = (float(centre[0]), float(centre[1]), float(centre[2]))
    return empty


def render_views(mesh: Path, out_dir: Path, yaws: List[int],
                 size: Tuple[int, int] = (1000, 1250)) -> List[Path]:
    _clear()
    objs = _import(mesh)
    clay = _clay()
    eye_mat = _eye_mat()
    for ob in objs:
        name = (ob.data.materials[0].name if ob.data.materials else ob.name).lower()
        if "hair" in name or "shirt" in name or "socle" in name:
            ob.hide_render = True
            continue
        ob.data.materials.clear()
        ob.data.materials.append(eye_mat if "eye" in ob.name.lower() else clay)

    # the head is the biggest island: hair, eyeballs and the socle are all
    # exported alongside it and must not define the framing
    head = max(objs, key=lambda o: len(o.data.vertices))
    pts = np.array([v.co[:] for v in head.data.vertices])
    top = pts[:, UP].max()
    head_pts = pts[pts[:, UP] > top - 0.30]
    centre = (head_pts.min(0) + head_pts.max(0)) * 0.5
    radius = float(head_pts[:, UP].max() - head_pts[:, UP].min()) * 0.5

    cam = _rig(centre, radius)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    for yaw in yaws:
        angle = math.radians(yaw)
        dist = radius * 8.0
        cam.location = (float(centre[0] + math.sin(angle) * dist),
                        float(centre[1] - math.cos(angle) * dist),
                        float(centre[2] + 0.02 * radius))
        cam.rotation_euler = (math.radians(90), 0, angle)
        p = out_dir / f"_view_{yaw:+04d}.png"
        scene.render.filepath = str(p)
        bpy.ops.render.render(write_still=True)
        paths.append(p)
        print(f"[inspect] rendered yaw {yaw:+d}° -> {p.name}")
    return paths


# ---------------------------------------------------------------------------
# render measurement (same landmark code as the photographs)
# ---------------------------------------------------------------------------
def measure_render(path: Path) -> Optional[Dict[str, Any]]:
    import subject_accuracy as SA
    ph = SA.analyse(path)
    if not ph.ok:
        return None
    return {"file": path.name, "metrics": ph.metrics, "quality": ph.quality}


WIDTH_FEATURES = {"face_index", "interocular", "inner_canthal", "eye_width",
                  "nose_width", "mouth_width", "jaw_width", "brow_gap"}


def compare(features_photo: Dict[str, Any],
            renders: List[Dict[str, Any]]) -> Dict[str, Any]:
    # the frontal render is frontal by construction; the pose estimator is too
    # noisy to be trusted for voting, so widths are read from that frame only
    frontal = [r for r in renders if "+000" in r["file"]] or renders
    by_key: Dict[str, List[float]] = {}
    for r in renders:
        for k, v in r["metrics"].items():
            if k.startswith("_"):
                continue
            by_key.setdefault(k, []).append(float(v))
    for r in frontal:
        for k, v in r["metrics"].items():
            if k in WIDTH_FEATURES and not k.startswith("_"):
                by_key[k] = [float(v)]
    table: Dict[str, Any] = {}
    for key, (label, pass_pct, warn_pct) in TOLERANCE.items():
        if key not in features_photo or key not in by_key:
            continue
        target = features_photo[key]["median"]
        got = float(np.median(by_key[key]))
        dev = (got - target) / target if target else 0.0
        verdict = "pass" if abs(dev) <= pass_pct else \
            ("warn" if abs(dev) <= warn_pct else "fail")
        table[key] = {
            "label": label,
            "target": round(target, 4),
            "sculpt": round(got, 4),
            "deviation_pct": round(dev * 100, 1),
            "direction": "too large" if dev > 0 else "too small",
            "verdict": verdict,
        }
    return table


def _report(mesh_stats: Dict[str, Any], table: Dict[str, Any],
            renders: List[Dict[str, Any]], out_md: Path,
            out_json: Path, sources: Dict[str, Any]) -> Dict[str, Any]:
    fails = [k for k, v in table.items() if v["verdict"] == "fail"]
    warns = [k for k, v in table.items() if v["verdict"] == "warn"]
    passes = [k for k, v in table.items() if v["verdict"] == "pass"]
    score = (len(passes) + 0.5 * len(warns)) / max(len(table), 1)

    lines = ["# Sculpt quality inspection", "",
             f"Mesh: `{sources['mesh']}`",
             f"Reference: `{sources['analysis']}` "
             f"({sources['photo_votes']} photograph votes across "
             f"{sources['photos_usable']} usable photographs)", "",
             f"**Likeness score {score*100:.0f}%** — "
             f"{len(passes)} pass / {len(warns)} warn / {len(fails)} fail "
             f"over {len(table)} measured features", ""]

    if fails:
        lines += ["## Failures (must be rebuilt)", ""]
        for k in fails:
            v = table[k]
            lines.append(f"- **{v['label']}** — sculpt {v['sculpt']:.3f} vs subject "
                         f"{v['target']:.3f} ({v['deviation_pct']:+.1f}%, {v['direction']})")
        lines.append("")
    if warns:
        lines += ["## Warnings", ""]
        for k in warns:
            v = table[k]
            lines.append(f"- {v['label']} — {v['deviation_pct']:+.1f}% "
                         f"({v['sculpt']:.3f} vs {v['target']:.3f})")
        lines.append("")

    lines += ["## All features", "",
              "| feature | subject | sculpt | delta | verdict |", "|---|---|---|---|---|"]
    for k, v in table.items():
        lines.append(f"| {v['label']} | {v['target']:.3f} | {v['sculpt']:.3f} | "
                     f"{v['deviation_pct']:+.1f}% | {v['verdict']} |")

    lines += ["", "## Geometry", ""]
    for k in ("verts", "tris", "boundary_edges", "nonmanifold_edges",
              "degenerate_tris", "symmetry_rms_mm", "symmetry_p95_mm",
              "head_verts_per_cm2", "head_tris_per_cm2", "head_height_mm"):
        if k in mesh_stats:
            lines.append(f"- {k}: {mesh_stats[k]}")
    density = mesh_stats.get("head_tris_per_cm2", 0)
    lines += ["",
              f"Detail budget: **{density:.0f} triangles per cm² of face surface** "
              f"(a hand-sculpted production head runs 3,000–20,000/cm² after "
              f"displacement; below ~1,500 a head reads as a mannequin).", ""]

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n")
    payload = {
        "stage": "quality_inspection",
        "sources": sources,
        "score": round(score, 3),
        "verdicts": {"pass": passes, "warn": warns, "fail": fails},
        "features": table,
        "geometry": mesh_stats,
        "renders": [{k: v for k, v in r.items() if k != "metrics"} | {
            "metrics": {mk: round(mv, 4) for mk, mv in r["metrics"].items()
                        if not mk.startswith("_")}} for r in renders],
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT_DIR))
    except ValueError:
        return str(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", default=str(MODELS / "current_sculpt.obj"))
    ap.add_argument("--analysis", default=str(ANALYSIS / "subject_analysis.json"))
    ap.add_argument("--out-dir", default=str(ANALYSIS))
    ap.add_argument("--yaws", nargs="*", type=int, default=[0, -20, 20, -40, 40])
    ap.add_argument("--reuse", action="store_true",
                    help="reuse renders already in qa/inspect instead of re-rendering")
    args = ap.parse_args()

    mesh_path = Path(args.mesh)
    analysis_path = Path(args.analysis)
    if not mesh_path.exists():
        sys.exit(f"missing mesh {mesh_path}")
    if not analysis_path.exists():
        sys.exit(f"missing {analysis_path} — run scripts/subject_accuracy.py first")
    analysis = json.loads(analysis_path.read_text())

    verts, tris, groups = read_obj(mesh_path)
    stats = mesh_checks(verts, tris, groups)
    print(f"[inspect] mesh {stats['verts']} verts / {stats['tris']} tris, "
          f"boundary {stats['boundary_edges']}, non-manifold {stats['nonmanifold_edges']}")

    out_dir = Path(args.out_dir)
    view_dir = QA / "inspect" / mesh_path.stem
    if args.reuse and any(view_dir.glob("_view_*.png")):
        print("[inspect] reusing renders in qa/inspect")
    else:
        render_views(mesh_path, view_dir, args.yaws)

    renders = []
    for p in sorted(view_dir.glob("_view_*.png")):
        m = measure_render(p)
        if m:
            renders.append(m)
            print(f"[inspect] {p.name}: yaw {m['metrics'].get('yaw', 0):+.2f}")
        else:
            print(f"[inspect] {p.name}: no face detected (profile view)")
    if not renders:
        sys.exit("no rendered view produced usable landmarks")

    table = compare(analysis.get("features", {}), renders)
    payload = _report(stats, table, renders,
                      out_dir / "quality_report.md", out_dir / "quality_report.json",
                      {"mesh": _rel(mesh_path),
                       "analysis": str(analysis_path.relative_to(ROOT_DIR)),
                       "photo_votes": int(sum(v["n"] for v in analysis.get("features", {}).values())),
                       "photos_usable": analysis.get("photos", {}).get("usable", 0)})
    print(f"[inspect] score {payload['score']*100:.0f}%  "
          f"({len(payload['verdicts']['fail'])} failing features)")
    for k, v in table.items():
        print(f"  {v['label']:32s} subject {v['target']:.3f}  sculpt {v['sculpt']:.3f}  "
              f"{v['deviation_pct']:+6.1f}%  {v['verdict']}")
    print(f"[inspect] wrote {_rel(out_dir/'quality_report.md')}")


if __name__ == "__main__":
    main()
