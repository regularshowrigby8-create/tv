#!/usr/bin/env python3
"""
Bust stage: give the neck shoulders to stand on.

The scan stops at the base of the neck, so everything below that has to be
built.  A herm (head on a socle) was the first answer; this builds the other
one — shoulders and chest, cut in the classical manner, tapering back into a
small base that can sit on the socle.

The join is the whole problem.  The torso is not glued on: its top ring is
*inside* the neck, measured from the neck itself and inset by 1.5 mm, so the
mass emerges from the neck where it first becomes wider than the neck.  There
is no seam because there is no boundary — the head simply hides the top of the
torso, and the cut at the bottom of the scan hides inside it.

    ./scripts/run_sculpt_env.sh scripts/build_shoulders.py
    ./scripts/run_sculpt_env.sh scripts/build_shoulders.py --no-arms
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "scripts"))

import bpy  # noqa: E402

MODELS = ROOT_DIR / "studio" / "public" / "models"
UP, DEPTH = 2, 1
N_RING = 160

# z (mm) -> a (half width), b (half depth), cy (depth centre), n (squareness)
# The neck is round; the chest is a flat-fronted oval; the cut tapers back in.
# plan outline of the bust: half width, half depth, depth centre, squareness
PLAN = (150.0, 68.0, -8.0, 2.60)
# azimuth (deg from the front) -> height of the shoulder edge
Z_TOP = ((0.0, 71.0), (20.0, 63.0), (40.0, 51.0), (55.0, 39.0), (75.0, 28.0),
         (90.0, 25.0), (105.0, 29.0), (130.0, 40.0), (155.0, 52.0), (180.0, 56.0))
# ... and how far the edge stands outside the neck: a little at the sternum and
# the nape, a lot at the acromion
GROWTH = ((0.0, 6.0), (20.0, 16.0), (40.0, 42.0), (55.0, 66.0), (75.0, 92.0),
          (90.0, 100.0), (105.0, 92.0), (130.0, 66.0), (155.0, 20.0), (180.0, 8.0))
# ... and height of the cut at the bottom
# a shallow cut, not a bowl: the chest runs down and stops
Z_BOT = ((0.0, -72.0), (60.0, -78.0), (90.0, -84.0), (130.0, -80.0), (180.0, -76.0))
N_SHOULDER = 30       # rings from the neck out to the shoulder edge
N_WALL = 18           # rings down the side to the cut
N_TAPER = 8           # rings tucking the cut into a foot
TAPER_MM = 30.0       # how far the foot hangs below the cut
TAPER_FRAC = 0.30     # how narrow the foot is against the chest


def neck_ring(head: np.ndarray, z0: float, z1: float) -> Tuple[np.ndarray, float, float]:
    """The neck's own silhouette, sampled around its axis at z0..z1."""
    P = head * 1000.0
    keep = (P[:, UP] > z0) & (P[:, UP] < z1)
    s = P[keep]
    if len(s) < 100:
        raise RuntimeError(f"only {len(s)} points in the neck slice")
    cx = float(np.median(s[:, 0]))
    cy = float(np.median(s[:, DEPTH]))
    dx, dy = s[:, 0] - cx, s[:, DEPTH] - cy
    th = np.arctan2(dx, -dy)
    r = np.hypot(dx, dy)
    thetas = np.linspace(-math.pi, math.pi, N_RING, endpoint=False)
    out = np.zeros(N_RING)
    for i, t in enumerate(thetas):
        d = np.abs((th - t + math.pi) % (2 * math.pi) - math.pi)
        near = d < (2 * math.pi / N_RING) * 1.6
        out[i] = r[near].max() if near.any() else np.nan
    bad = np.isnan(out)
    if bad.any():                                  # close the gaps by interpolation
        idx = np.arange(N_RING)
        out[bad] = np.interp(idx[bad], idx[~bad], out[~bad], period=N_RING)
    # a light smoothing pass keeps the join from inheriting scan noise
    out = (np.roll(out, 1) + 2 * out + np.roll(out, -1)) / 4.0
    return out, cx, cy


def super_point(theta: np.ndarray, a: float, b: float, cy: float,
                n: float) -> Tuple[np.ndarray, np.ndarray]:
    """Point on a superellipse, same angle convention as the neck ring."""
    s = np.sin(theta)
    c = np.cos(theta)
    x = a * np.sign(s) * np.abs(s) ** (2.0 / n)
    y = cy - b * np.sign(c) * np.abs(c) ** (2.0 / n)
    return x, y


def smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def table(theta: np.ndarray, pts) -> np.ndarray:
    a = np.degrees(np.abs(((theta + math.pi) % (2 * math.pi)) - math.pi))
    ang = np.array([p[0] for p in pts])
    val = np.array([p[1] for p in pts])
    return np.interp(a, ang, val)


def smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def build(inset_mm: float = 1.5) -> Any:
    """Shoulders, not a jar: an edge that hugs the neck at the sternum and the
    nape and reaches the acromion at the sides, a shoulder surface sweeping
    down to it, then a side wall cut below the deltoid."""
    thetas = np.linspace(-math.pi, math.pi, N_RING, endpoint=False)
    rn, cx, cy = neck_ring(HEAD, 70.0, 78.0)
    rn = rn - inset_mm
    z_neck = 74.0
    inner = np.stack([cx + rn * np.sin(thetas), cy - rn * np.cos(thetas)], axis=1)
    rt = rn + table(thetas, GROWTH)
    edge = np.stack([cx + rt * np.sin(thetas), cy - rt * np.cos(thetas)], axis=1)
    z_top = table(thetas, Z_TOP)
    z_bot = table(thetas, Z_BOT)
    a, b, cy0, n = PLAN
    sx, sy = super_point(thetas, a, b, cy0, n)
    plan = np.stack([sx, sy], axis=1)

    verts: List[Tuple[float, float, float]] = []
    rings: List[int] = []

    # 1. the shoulder surface: neck ring out to the shoulder edge
    for k in range(N_SHOULDER):
        u = k / (N_SHOULDER - 1)
        w = u
        # a shoulder is a straight slope, not a dome
        z = z_neck + (z_top - z_neck) * (u ** 1.05)
        rings.append(len(verts))
        for i in range(N_RING):
            verts.append((((1 - w) * inner[i, 0] + w * edge[i, 0]) / 1000.0,
                          ((1 - w) * inner[i, 1] + w * edge[i, 1]) / 1000.0,
                          z[i] / 1000.0))

    # 2. the side wall: opens out to the chest, arms cut, then tucks into the base
    for k in range(1, N_WALL + 1):
        v = k / N_WALL
        z = z_top + (z_bot - z_top) * v
        w = float(smoothstep(np.array([v / 0.35]))[0])
        tuck = 1.0 - 0.06 * float(smoothstep(np.array([(v - 0.55) / 0.45]))[0])
        rings.append(len(verts))
        for i in range(N_RING):
            x = (1 - w) * edge[i, 0] + w * plan[i, 0]
            y = (1 - w) * edge[i, 1] + w * plan[i, 1]
            verts.append((cx / 1000.0 + (x - cx) / 1000.0 * tuck,
                          cy0 / 1000.0 + (y - cy0) / 1000.0 * tuck,
                          z[i] / 1000.0))

    # 2b. the foot: the cut tucks in below the chest so the mass can stand on
    # a socle instead of overhanging it like a slab
    last_xy = np.array([[verts[rings[-1] + i][0], verts[rings[-1] + i][1]]
                        for i in range(N_RING)])
    for k in range(1, N_TAPER + 1):
        v = k / N_TAPER
        w = float(smoothstep(np.array([v]))[0])
        rings.append(len(verts))
        for i in range(N_RING):
            x = last_xy[i, 0] * (1 - (1 - TAPER_FRAC) * w)
            y = last_xy[i, 1] * (1 - (1 - TAPER_FRAC) * w)
            verts.append((x, y, (float(z_bot.mean()) - TAPER_MM * v) / 1000.0))

    faces: List[Tuple[int, ...]] = []
    for k in range(len(rings) - 1):
        a0, a1 = rings[k], rings[k + 1]
        for i in range(N_RING):
            j = (i + 1) % N_RING
            faces.append((a0 + i, a0 + j, a1 + j, a1 + i))

    # 3a. the top ring closes inside the neck, so the solid is watertight even
    # if nothing can see it
    cap_i = len(verts)
    verts.append((cx / 1000.0, cy / 1000.0, (z_neck + 2.0) / 1000.0))
    for i in range(N_RING):
        j = (i + 1) % N_RING
        faces.append((cap_i, rings[0] + j, rings[0] + i))

    # 3. the bottom cut, closed with a shallow dome
    bot = len(verts)
    last = rings[-1]
    verts.append((0.0, cy0 / 1000.0 * TAPER_FRAC,
                  (float(np.mean(z_bot)) - TAPER_MM - 4.0) / 1000.0))
    for i in range(N_RING):
        j = (i + 1) % N_RING
        faces.append((bot, last + i, last + j))

    me = bpy.data.meshes.new("shoulders")
    me.from_pydata(verts, [], faces)
    me.update()
    ob = bpy.data.objects.new("shoulders", me)
    bpy.context.collection.objects.link(ob)
    for poly in me.polygons:
        poly.use_smooth = True
    print(f"[bust] shoulders: {len(verts)} verts, {len(faces)} faces, "
          f"{2 * a:.0f} mm across, {2 * b:.0f} mm deep, edge "
          f"{max(p[1] for p in Z_TOP):.0f}..{min(p[1] for p in Z_TOP):.0f} mm, "
          f"cut to {min(p[1] for p in Z_BOT):.0f} mm")
    return ob


def main() -> None:
    global HEAD
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default=str(MODELS / "fitted_head.obj"))
    ap.add_argument("--out", default=str(MODELS / "shoulders.obj"))
    ap.add_argument("--inset", type=float, default=1.5)
    args = ap.parse_args()

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.obj_import(filepath=args.head, forward_axis="NEGATIVE_Z", up_axis="Y")
    objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    head_ob = max(objs, key=lambda o: len(o.data.vertices))
    bpy.context.view_layer.objects.active = head_ob
    bpy.ops.object.select_all(action="DESELECT")
    head_ob.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    HEAD = np.array([v.co[:] for v in head_ob.data.vertices])
    print(f"[bust] head z {HEAD[:, UP].min() * 1000:.1f}..{HEAD[:, UP].max() * 1000:.1f} mm")

    ob = build(args.inset)
    head_ob.hide_set(True)
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.wm.obj_export(filepath=args.out, export_selected_objects=True,
                          export_uv=False, export_normals=True,
                          export_materials=False, export_triangulated_mesh=True)
    print(f"[bust] wrote {args.out}")


HEAD: np.ndarray = np.zeros((0, 3))

if __name__ == "__main__":
    main()
