#!/usr/bin/env python3
"""
Parametric base: MakeHuman's CC0 morph targets, driven from Python.

Everything in this repository so far warps one laser scan of one man.  That is
why the piece measures like her and is shaped like him: there is no *space* of
heads to fit her inside.  MakeHuman ships one, in its repository, CC0:

    makehuman/data/3dobjs/base.obj        19,158 vertices, the neutral body
    makehuman/data/targets/head/*.target  28 head shapes
    makehuman/data/targets/{nose,mouth,eyes,cheek,chin,forehead,ears,neck}
                                          another 260 face shapes
    makehuman/data/targets/macrodetails/  age, sex and ancestry

A target is a plain text list of `index dx dy dz`, so a head is a sum of
weighted deltas on the neutral mesh.  Fit the weights to her photographs and
the result is a head *in the space of human heads* rather than a warp of a
stranger -- which is exactly what FLAME and FaceVerse provide, without the
licence form and without a GPU.

    ./scripts/run_sculpt_env.sh scripts/makehuman_base.py \
        --assets .cache/makehuman --crop 0.34 \
        --target caucasian-female-young=1.0 head-oval=0.4
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import bpy  # noqa: E402
import bmesh  # noqa: E402
import numpy as np  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS = ROOT_DIR / "studio" / "public" / "models"
UP = 2


def read_target(path: Path) -> Dict[int, Tuple[float, float, float]]:
    """MakeHuman .target: one `index dx dy dz` per line, deltas in metres."""
    out: Dict[int, Tuple[float, float, float]] = {}
    for line in path.read_text(errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            i = int(parts[0])
            out[i] = (float(parts[1]), float(parts[2]), float(parts[3]))
        except ValueError:
            continue
    return out


def read_obj_body(path: Path):
    """MakeHuman's base.obj carries the body plus helpers and joints; only the
    `g body` group is the mesh, and the targets index the file's vertex table,
    so it has to be parsed in order rather than imported as two objects."""
    verts: List[List[float]] = []
    faces: List[List[int]] = []
    in_body = False
    for line in path.read_text(errors="ignore").splitlines():
        if line.startswith("g "):
            in_body = line.split()[1] == "body"
        elif line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f ") and in_body:
            faces.append([int(t.split("/")[0]) - 1 for t in line.split()[1:]])
    return np.array(verts, dtype=float), faces


def find_target(assets: Path, name: str) -> Path:
    hits = list((assets / "data" / "targets").rglob(f"{name}.target"))
    if not hits:
        raise SystemExit(f"no target named {name} under {assets}")
    return hits[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", default=str(ROOT_DIR / ".cache" / "makehuman"))
    ap.add_argument("--target", action="append", default=[],
                    help="name=weight, e.g. caucasian-female-young=1.0")
    ap.add_argument("--crop", type=float, default=0.20,
                    help="keep the top fraction of the figure (head and neck)")
    ap.add_argument("--height", type=float, default=1.70,
                    help="rescale the figure to this height in metres")
    ap.add_argument("--out", default=str(MODELS / "mh_head.obj"))
    args = ap.parse_args()

    assets = Path(args.assets)
    base = assets / "data" / "3dobjs" / "base.obj"
    if not base.exists():
        raise SystemExit(f"missing {base} -- fetch the repository first (see docs)")

    verts, faces = read_obj_body(base)
    print(f"[mh] base body: {len(verts)} verts, {len(faces)} faces "
          f"(helpers and joints skipped)")

    # MakeHuman's frame is Y-up; everything below is Z-up
    verts = np.stack([verts[:, 0], -verts[:, 2], verts[:, 1]], axis=1)
    # the neutral copy decides the crop and the scale, so two runs that differ
    # only in their morph weights come out with identical topology
    neutral = verts.copy()
    h0 = float(neutral[:, UP].max() - neutral[:, UP].min())

    for spec in args.target:
        name, _, w = spec.partition("=")
        weight = float(w or 1.0)
        try:
            path = find_target(assets, name)
        except SystemExit as exc:            # a typo must not kill a whole fit
            print(f"[mh] skipped: {exc}")
            continue
        d = read_target(path)
        idx = np.fromiter(d.keys(), dtype=int, count=len(d))
        delta = np.array(list(d.values()), dtype=float)
        # the .target files are written in MakeHuman's own Y-up frame
        delta = np.stack([delta[:, 0], -delta[:, 2], delta[:, 1]], axis=1)
        keep = idx < len(verts)
        idx, delta = idx[keep], delta[keep]
        verts[idx] += weight * delta
        print(f"[mh] {name} x{weight:+.2f}: {len(idx)} verts moved ({path.parent.name})")

    # decimetres to metres, using the neutral height for both runs
    verts *= args.height / h0
    print(f"[mh] figure {h0:.2f} units tall -> scaled to {args.height:.2f} m")

    if args.crop > 0:
        zmax = float(neutral[:, UP].max()) * args.height / h0
        cut = zmax - args.crop * args.height
        alive = neutral[:, UP] * args.height / h0 >= cut
        remap = -np.ones(len(verts), dtype=int)
        remap[alive] = np.arange(int(alive.sum()))
        verts = verts[alive]
        faces = [f for f in faces if all(alive[i] for i in f)]
        faces = [[int(remap[i]) for i in f] for f in faces]
        print(f"[mh] cropped below {cut:.3f} m: {len(verts)} verts, "
              f"{1000 * (zmax - cut):.0f} mm of head")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    me = bpy.data.meshes.new("mh_head")
    me.from_pydata(verts.tolist(), [], faces)
    me.update()
    ob = bpy.data.objects.new("mh_head", me)
    bpy.context.collection.objects.link(ob)
    for poly in me.polygons:
        poly.use_smooth = True

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.wm.obj_export(filepath=str(out), export_selected_objects=True,
                          export_uv=False, export_normals=True,
                          export_materials=False, export_triangulated_mesh=True)
    print(f"[mh] wrote {out}")


if __name__ == "__main__":
    main()
