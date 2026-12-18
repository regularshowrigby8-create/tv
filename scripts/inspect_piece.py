#!/usr/bin/env python3
"""
Inspection: what is actually in the exported piece, and how good is the mesh.

    ./scripts/run_sculpt_env.sh scripts/inspect_piece.py

Reports, per part: vertex and face counts, size in millimetres, the median and
90th-percentile edge length (a fair measure of how much surface detail the mesh
can carry), the shell count and the non-manifold edges.  A scan-derived head
should show sub-millimetre edges on the face; a fused hair mass will be coarser
by design.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy  # noqa: E402  (initialises the module search path)
import bmesh  # noqa: E402
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "scripts"))
MODELS = ROOT_DIR / "studio" / "public" / "models"
ANALYSIS = ROOT_DIR / "analysis"
UP = 2


def main() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.obj_import(filepath=str(MODELS / "current_sculpt.obj"),
                          forward_axis="NEGATIVE_Z", up_axis="Y")
    parts = []
    total_v = total_f = 0
    for ob in sorted(bpy.context.scene.objects, key=lambda o: -len(o.data.vertices)):
        if ob.type != "MESH":
            continue
        bpy.context.view_layer.objects.active = ob
        bpy.ops.object.select_all(action="DESELECT")
        ob.select_set(True)
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        me = ob.data
        v = np.array([x.co[:] for x in me.vertices]) * 1000.0
        bm = bmesh.new()
        bm.from_mesh(me)
        boundary = sum(1 for e in bm.edges if e.is_boundary)
        nonmanifold = sum(1 for e in bm.edges if not e.is_manifold)
        edges = np.array([e.calc_length() for e in bm.edges]) * 1000.0
        bm.free()
        parts.append(dict(
            name=ob.name, verts=len(me.vertices), faces=len(me.polygons),
            size_mm=[round(float(x), 1) for x in (v.max(0) - v.min(0))],
            z_mm=[round(float(v[:, UP].min()), 1), round(float(v[:, UP].max()), 1)],
            edge_median_mm=round(float(np.median(edges)), 3),
            edge_p90_mm=round(float(np.percentile(edges, 90)), 3),
            boundary_edges=boundary, nonmanifold_edges=nonmanifold,
        ))
        total_v += len(me.vertices)
        total_f += len(me.polygons)
    out = dict(total_verts=total_v, total_faces=total_f, parts=parts)
    (ANALYSIS / "piece_inspection.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
