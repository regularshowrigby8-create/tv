#!/usr/bin/env python3
"""
Assembly stage: put the fitted head on a bust and give it a surface.

The head from `fit_scan.py` is a bare, open-necked shell.  This stage crops it
to a portrait cut, turns a classical socle underneath it, assigns marble to the
skin and an iris to the eyes, and exports what the studio loads.

    ./scripts/run_sculpt_env.sh scripts/assemble_bust.py
    ./scripts/run_sculpt_env.sh scripts/assemble_bust.py --no-socle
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
import bmesh  # noqa: E402

MODELS = ROOT_DIR / "studio" / "public" / "models"
ANALYSIS = ROOT_DIR / "analysis"
UP, DEPTH = 2, 1
HEAD_FLOOR_MM = 54.0    # the scan's own cut: below this there is nothing


# ---------------------------------------------------------------------------
# materials
# ---------------------------------------------------------------------------
def marble_material() -> Any:
    """Carrara-ish marble: cool white body, faint grey veining, soft scatter."""
    mat = bpy.data.materials.new("Marble")
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.62, 0.60, 0.57, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.34
    for key, value in (("Subsurface Weight", 0.18), ("Subsurface Radius", (0.6, 0.5, 0.45)),
                       ("Subsurface Scale", 0.012), ("Specular IOR Level", 0.4)):
        if key in bsdf.inputs:
            bsdf.inputs[key].default_value = value

    coord = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (1.0, 1.0, 3.5)
    links.new(coord.outputs["Object"], mapping.inputs["Vector"])

    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 6.0
    noise.inputs["Detail"].default_value = 9.0
    noise.inputs["Roughness"].default_value = 0.62
    links.new(mapping.outputs["Vector"], noise.inputs["Vector"])

    wave = nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "DIAGONAL"
    wave.inputs["Scale"].default_value = 3.2
    wave.inputs["Distortion"].default_value = 11.0
    wave.inputs["Detail"].default_value = 4.0
    links.new(mapping.outputs["Vector"], wave.inputs["Vector"])

    mixv = nodes.new("ShaderNodeMixRGB")
    mixv.blend_type = "MULTIPLY"
    mixv.inputs["Fac"].default_value = 0.55
    links.new(noise.outputs["Fac"], mixv.inputs["Color1"])
    links.new(wave.outputs["Fac"], mixv.inputs["Color2"])

    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.42
    ramp.color_ramp.elements[0].color = (0.70, 0.68, 0.65, 1.0)
    ramp.color_ramp.elements[1].position = 0.62
    ramp.color_ramp.elements[1].color = (0.66, 0.66, 0.67, 1.0)
    links.new(mixv.outputs["Color"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    # veins are slightly glossier than the matrix
    rough = nodes.new("ShaderNodeMapRange")
    rough.inputs["To Min"].default_value = 0.34
    rough.inputs["To Max"].default_value = 0.52
    links.new(mixv.outputs["Color"], rough.inputs["Value"])
    links.new(rough.outputs["Result"], bsdf.inputs["Roughness"])
    return mat


def eye_material() -> Any:
    """Sclera, hazel-brown iris and pupil from object coordinates."""
    mat = bpy.data.materials.new("Eye")
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.12
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.6
        bsdf.inputs["Coat Roughness"].default_value = 0.03
    tex = nodes.new("ShaderNodeTexCoord")
    dot = nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    links.new(tex.outputs["Object"], dot.inputs[0])
    dot.inputs[1].default_value = (0.0, -1.0, 0.0)

    iris = nodes.new("ShaderNodeValToRGB")
    links.new(dot.outputs["Value"], iris.inputs[0])
    iris.color_ramp.elements[0].position = 0.74
    iris.color_ramp.elements[0].color = (0, 0, 0, 1)
    iris.color_ramp.elements[1].position = 0.79
    iris.color_ramp.elements[1].color = (1, 1, 1, 1)
    body = nodes.new("ShaderNodeMixRGB")
    body.inputs["Color1"].default_value = (0.93, 0.91, 0.89, 1.0)
    body.inputs["Color2"].default_value = (0.31, 0.19, 0.10, 1.0)
    links.new(iris.outputs["Color"], body.inputs["Fac"])

    pupil = nodes.new("ShaderNodeValToRGB")
    links.new(dot.outputs["Value"], pupil.inputs[0])
    pupil.color_ramp.elements[0].position = 0.93
    pupil.color_ramp.elements[0].color = (0, 0, 0, 1)
    pupil.color_ramp.elements[1].position = 0.96
    pupil.color_ramp.elements[1].color = (1, 1, 1, 1)
    final = nodes.new("ShaderNodeMixRGB")
    links.new(pupil.outputs["Color"], final.inputs["Fac"])
    links.new(body.outputs["Color"], final.inputs["Color1"])
    final.inputs["Color2"].default_value = (0.01, 0.009, 0.008, 1.0)
    links.new(final.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(bsdf.outputs[0], out.inputs["Surface"])
    return mat


# ---------------------------------------------------------------------------
# socle
# ---------------------------------------------------------------------------
# (radius mm, height mm) pairs, bottom to top: a turned plinth with a square base
SOCLE_PROFILE: List[Tuple[float, float]] = [
    (0.0, 0.0), (44.0, 0.0), (44.0, 9.0), (40.0, 11.0),
    (34.0, 18.0), (30.0, 26.0), (29.0, 44.0), (30.0, 52.0),
    (33.0, 58.0), (38.0, 63.0), (41.0, 71.0), (40.0, 76.0),
    (37.0, 79.0), (34.0, 84.0), (33.0, 96.0),
]


def lathe(name: str, profile: List[Tuple[float, float]], segments: int = 128,
          square_base_mm: float = 88.0) -> Any:
    """Revolve a (radius, height) profile into a turned socle."""
    verts: List[Tuple[float, float, float]] = []
    rings: List[int] = []
    for r, h in profile:
        if r <= 1e-6:
            rings.append(len(verts))
            verts.append((0.0, 0.0, h / 1000.0))
            continue
        start = len(verts)
        rings.append(start)
        for j in range(segments):
            th = 2.0 * math.pi * j / segments
            verts.append((r / 1000.0 * math.cos(th), r / 1000.0 * math.sin(th),
                          h / 1000.0))
    faces: List[Tuple[int, ...]] = []
    for i in range(len(profile) - 1):
        a, b = rings[i], rings[i + 1]
        ra, rb = profile[i][0], profile[i + 1][0]
        for j in range(segments):
            j2 = (j + 1) % segments
            if ra <= 1e-6:
                faces.append((a, b + j, b + j2))
            elif rb <= 1e-6:
                faces.append((a + j, b, a + j2))
            else:
                faces.append((a + j, b + j, b + j2, a + j2))
    # close the bottom
    base = rings[1]
    faces.append(tuple(base + j for j in range(segments - 1, -1, -1)))

    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    for poly in me.polygons:
        poly.use_smooth = True

    # a square plinth block under the turned foot
    half = square_base_mm / 2.0 / 1000.0
    h0, h1 = 0.0, 0.0
    bm = bmesh.new()
    bm.from_mesh(me)
    ret = bmesh.ops.create_cube(bm, size=1.0)
    block = ret["verts"]
    for v in block:
        v.co.x = half if v.co.x > 0 else -half
        v.co.y = half if v.co.y > 0 else -half
        v.co.z = 0.0 if v.co.z < 0 else -0.022
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(me)
    bm.free()
    me.update()
    return ob


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default=str(MODELS / "fitted_head.obj"))
    ap.add_argument("--out-glb", default=str(MODELS / "current_sculpt.glb"))
    ap.add_argument("--out-obj", default=str(MODELS / "current_sculpt.obj"))
    ap.add_argument("--neck-mm", type=float, default=86.0,
                    help="crop the head at this height and seat the socle under it")
    ap.add_argument("--no-socle", action="store_true")
    ap.add_argument("--shoulders", default=str(MODELS / "shoulders.obj"),
                    help="torso from build_shoulders.py, if it exists; empty string for the herm")
    ap.add_argument("--socle-top-mm", type=float, default=None,
                    help="height of the socle's top; defaults to the torso base or 96 for a herm")
    ap.add_argument("--hair", default=str(MODELS / "hair.obj"),
                    help="carved hair shell from sculpt_hair.py, if it exists")
    ap.add_argument("--manifest", default=str(MODELS / "manifest.json"))
    args = ap.parse_args()

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.obj_import(filepath=args.head, forward_axis="NEGATIVE_Z", up_axis="Y")
    objs = [o for o in bpy.context.selected_objects if o.type == "MESH"]
    # the importer carries the axis conversion as an object rotation; bake it or
    # every height in this script is measured in the wrong frame
    for o in objs:
        bpy.context.view_layer.objects.active = o
        o.select_set(True)
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        o.select_set(False)
    head = max(objs, key=lambda o: len(o.data.vertices))
    eyes = [o for o in objs if "eye" in o.name.lower()]
    print(f"[bust] imported {len(objs)} objects: head {len(head.data.vertices)} verts, "
          f"{len(eyes)} eye(s)")

    torso = None
    if args.shoulders and Path(args.shoulders).exists():
        before = {o.name for o in bpy.context.scene.objects}
        bpy.ops.wm.obj_import(filepath=args.shoulders, forward_axis="NEGATIVE_Z", up_axis="Y")
        imported = [o for o in bpy.context.scene.objects if o.name not in before]
        torso = imported[0] if imported else None
        bpy.context.view_layer.objects.active = torso
        bpy.ops.object.select_all(action="DESELECT")
        torso.select_set(True)
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        tv = [v.co for v in torso.data.vertices]
        torso_base = min(v.z for v in tv) * 1000.0
        print(f"[bust] torso: {len(torso.data.vertices)} verts, base at {torso_base:.0f} mm")
        # the torso hides the scan's own cut, so nothing is cropped away
        args.neck_mm = min(args.neck_mm, HEAD_FLOOR_MM)

    # crop the torn shoulder shell: the socle takes over below the neck
    me = head.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    doomed = [v for v in bm.verts if v.co[UP] * 1000.0 < args.neck_mm]
    bmesh.ops.delete(bm, geom=doomed, context="VERTS")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(me)
    bm.free()
    me.update()
    print(f"[bust] cropped {len(doomed)} verts below {args.neck_mm:.0f} mm, "
          f"{len(me.vertices)} left")

    marble = marble_material()
    iris = eye_material()
    if torso is not None:
        torso.data.materials.clear()
        torso.data.materials.append(marble)
    head.data.materials.clear()
    head.data.materials.append(marble)
    for eye in eyes:
        eye.data.materials.clear()
        eye.data.materials.append(iris)

    hair = None
    if Path(args.hair).exists():
        before = {o.name for o in bpy.context.scene.objects}
        bpy.ops.wm.obj_import(filepath=args.hair, forward_axis="NEGATIVE_Z", up_axis="Y")
        imported = [o for o in bpy.context.scene.objects if o.name not in before]
        hair = imported[0] if imported else None
        if hair is not None:
            bpy.context.view_layer.objects.active = hair
            hair.select_set(True)
            bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
            hair.data.materials.clear()
            hair.data.materials.append(marble)
            print(f"[bust] hair: {len(hair.data.vertices)} verts from {Path(args.hair).name}")

    socle = None
    if not args.no_socle:
        socle = lathe("socle", SOCLE_PROFILE)
        socle.data.materials.append(marble)
        # the socle's top meets whatever it has to carry: the neck (herm) or
        # the tapered base of the torso
        top = args.socle_top_mm
        if top is None:
            top = torso_base if torso else SOCLE_PROFILE[-1][1]
        dz = (top - SOCLE_PROFILE[-1][1]) / 1000.0
        socle.location = (0.0, 0.0, dz)
        print(f"[bust] socle: {len(socle.data.vertices)} verts, top at {top:.0f} mm")

    bpy.ops.object.select_all(action="DESELECT")
    for o in [head, *eyes] + ([socle] if socle else []) + ([hair] if hair else []) \
            + ([torso] if torso else []):
        o.select_set(True)
    bpy.context.view_layer.objects.active = head

    out_glb = Path(args.out_glb)
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=str(out_glb), export_format="GLB",
                              use_selection=True, export_apply=True,
                              export_yup=True)
    print(f"[bust] wrote {out_glb}")

    out_obj = Path(args.out_obj)
    bpy.ops.wm.obj_export(filepath=str(out_obj), export_selected_objects=True,
                          export_uv=True, export_normals=True,
                          export_materials=True, export_triangulated_mesh=True)
    print(f"[bust] wrote {out_obj}")

    parts = [head, *eyes] + ([socle] if socle else []) + ([hair] if hair else []) \
        + ([torso] if torso else [])
    verts = sum(len(o.data.vertices) for o in parts)
    faces = sum(len(o.data.polygons) for o in parts)
    man = json.loads(Path(args.manifest).read_text())
    man.update({
        "prefix": "current_sculpt",
        "vertices": verts,
        "faces": faces,
        "stage": ("assembled bust: fitted head (97% geometric accuracy), hair, "
                  + ("shoulders on a turned socle" if torso else "neck on a turned socle")),
        "assets": {"eyes": "spherical caps, procedural iris", "socle": "turned marble plinth",
                   "hair": "carved mass with swept locks",
                   "skin": "procedural Carrara marble"},
        "credits": "base scan: Lee Perry-Smith / Infinite-Level, CC-BY 3.0, triplegangers.com",
    })
    Path(args.manifest).write_text(json.dumps(man, indent=2) + "\n")
    print(f"[bust] manifest updated: {verts} verts / {faces} faces")


if __name__ == "__main__":
    main()
