#!/usr/bin/env python3
"""
Hair stage: block in the mass, then carve the locks.

Her photographs show long, dark, voluminous curls that frame the face and fall
past the shoulders.  None of that exists on the scan, and without it the piece
reads as a male anatomical study rather than as her.

This builds the hair as a *carved* form, not as cards or a texture: a shell that
follows the skull, thickens where the hair has volume, drops into a fall beside
the face, and is then cut into locks — ridges separated by deep channels that
run down the length, with a wave along the way.  That is how the material
behaves when it is carved in stone, and it is what casts the shadows which make
hair read at all.

    ./scripts/run_sculpt_env.sh scripts/sculpt_hair.py                 # mass + locks
    ./scripts/run_sculpt_env.sh scripts/sculpt_hair.py --mass-only     # block it in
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
import bmesh  # noqa: E402

MODELS = ROOT_DIR / "studio" / "public" / "models"
ANALYSIS = ROOT_DIR / "analysis"
UP, DEPTH = 2, 1

N_THETA = 220          # around the head
N_Z = 150              # crown to the ends
Z_CROWN_MM = 231.0
Z_END_MM = 8.0


# ---------------------------------------------------------------------------
# the skull, sampled from the head itself
# ---------------------------------------------------------------------------
class Skull:
    """Radius of the head as a function of (azimuth, height)."""

    def __init__(self, verts: np.ndarray, x0: float, y0: float,
                 n_theta: int = N_THETA, n_z: int = N_Z,
                 z_crown: float = Z_CROWN_MM, z_end: float = Z_END_MM):
        self.x0, self.y0 = x0, y0
        self.n_theta, self.n_z = n_theta, n_z
        self.z_crown = z_crown
        self.z_end = z_end
        P = verts * 1000.0
        dx = P[:, 0] - x0
        dy = P[:, DEPTH] - y0
        r = np.hypot(dx, dy)
        theta = np.arctan2(dx, -dy)                      # 0 at the front, -y
        z = P[:, UP]
        ti = np.clip(((theta + math.pi) / (2 * math.pi) * n_theta).astype(int), 0, n_theta - 1)
        zi = np.clip(((self.z_crown - z) / (self.z_crown - self.z_end) * (n_z - 1)).astype(int),
                     0, n_z - 1)
        grid = np.full((n_z, n_theta), np.nan)
        keep = (z > self.z_end - 8) & (z < self.z_crown + 4)
        flat = zi[keep] * n_theta + ti[keep]
        order = np.argsort(-r[keep])
        flat_sorted = flat[order]
        r_sorted = r[keep][order]
        # keep the outermost radius in each cell: the skull, not the interior
        _, first = np.unique(flat_sorted, return_index=True)
        grid.ravel()[flat_sorted[first]] = r_sorted[first] / 1000.0
        self.grid = grid
        self._fill(grid)

    def _fill(self, grid: np.ndarray) -> None:
        """Fill holes by diffusing the valid cells outwards."""
        nan = np.isnan(grid)
        if not nan.any():
            return
        ys, xs = np.where(~nan)
        ty, tx = np.where(nan)
        if not len(ys):
            raise RuntimeError("no skull samples")
        # nearest valid cell, on the cylinder (wrap in theta)
        best = np.full(len(ty), 1e9)
        src = np.zeros(len(ty), dtype=int)
        chunk = 4096
        for start in range(0, len(ty), chunk):
            sl = slice(start, start + chunk)
            dth = np.abs(ty[sl, None] - ys[None, :])
            dth = np.minimum(dth, self.n_theta - dth)
            d2 = dth ** 2 + (tx[sl, None] - xs[None, :]) ** 2 * 0.6
            idx = np.argmin(d2, axis=1)
            best[sl] = d2[np.arange(len(idx)), idx]
            src[sl] = idx
        grid[ty, tx] = grid[ys[src], xs[src]]

    def r(self, theta: np.ndarray, z: np.ndarray) -> np.ndarray:
        ti = np.clip(((theta + math.pi) / (2 * math.pi) * self.n_theta).astype(int),
                     0, self.n_theta - 1)
        zi = ((self.z_crown - z) / (self.z_crown - self.z_end) * (self.n_z - 1))
        z0 = np.clip(np.floor(zi).astype(int), 0, self.n_z - 1)
        z1 = np.clip(z0 + 1, 0, self.n_z - 1)
        f = np.clip(zi - z0, 0.0, 1.0)
        return self.grid[z0, ti] * (1 - f) + self.grid[z1, ti] * f


# ---------------------------------------------------------------------------
# profile of the hair: how far it stands off the skull
# ---------------------------------------------------------------------------
# azimuth (degrees from the front) -> height the hair stops at
_HAIRLINE = ((0.0, 211.0), (20.0, 207.0), (36.0, 197.0), (50.0, 185.0),
             (62.0, 170.0), (74.0, 148.0), (84.0, 118.0), (94.0, 92.0),
             (180.0, 92.0))


def smooth_step(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def hairline_z(theta: np.ndarray) -> np.ndarray:
    """Where the hair stops, by azimuth (theta 0 = front)."""
    a = np.degrees(np.abs(((theta + math.pi) % (2 * math.pi)) - math.pi))
    ang = np.array([p[0] for p in _HAIRLINE])
    hz = np.array([p[1] for p in _HAIRLINE])
    return np.interp(a, ang, hz)


def volume_mm(theta: np.ndarray, z: np.ndarray, hairline: np.ndarray) -> np.ndarray:
    """How far the hair stands off the skull."""
    crown = np.clip((z - 150.0) / 80.0, 0.0, 1.0)
    a = np.degrees(np.abs(((theta + math.pi) % (2 * math.pi)) - math.pi))
    back = np.clip((a - 55.0) / 65.0, 0.0, 1.0)
    # snug over the forehead, full over the crown and heavy at the back
    cap = 5.0 + 5.0 * crown + 6.0 * back
    # below the hairline the mass hangs a little wider than the skull it left
    fall = np.clip((hairline - z) / 45.0, 0.0, 1.0)
    return cap + 3.0 * fall


# ---------------------------------------------------------------------------
def lock_specs(n_locks: int = 36) -> List[Dict[str, float]]:
    """Where each lock starts, where it ends, how thick it is."""
    specs: List[Dict[str, float]] = []
    window = math.radians(62.0)                       # keep clear of the face
    span = 2 * math.pi - 2 * window
    for k in range(n_locks):
        u = (k + 0.5) / n_locks
        theta0 = window + span * u
        if theta0 > math.pi:
            theta0 -= 2 * math.pi
        side = 1.0 if theta0 >= 0 else -1.0
        near_face = max(0.0, 1.0 - abs(theta0) / math.radians(95.0))
        specs.append(dict(
            theta0=theta0,
            # roots cluster at the crown and fan as they fall
            z0=224.0 + 6.0 * math.cos(theta0 * 1.7),
            theta1=theta0 + side * (0.13 + 0.06 * math.sin(k * 2.1)),
            # the locks describe the crown and the sides; the fall below the
            # shoulder line is left as a smooth mass, so the strands stop here
            z1=58.0 + 16.0 * (0.5 + 0.5 * math.sin(k * 1.3)),
            halfw=13.5 + 2.0 * math.sin(k * 0.9),
            depth=7.0 + 1.2 * math.cos(k * 1.7),
            wave=0.9 + 0.35 * math.sin(k * 2.3),
            phase=k * 2.4,
            # locks that frame the face stand off further and sweep wider
            flare=1.0 + 0.9 * near_face,
        ))
    return specs


def cape_base(skull: Skull, theta: np.ndarray, z: np.ndarray,
              torso: Any = None) -> np.ndarray:
    """The surface the hair lies on: skull, neck, then shoulders."""
    base = skull.r(theta, np.maximum(z, 110.0))
    if torso is not None:
        # below the jaw the hair drapes over whatever is under it: the neck,
        # then the shoulders.  Without this the fall ends in mid-air.
        base = np.where(z < 105.0, np.maximum(base, torso.r(theta, z)), base)
    return base


def cape_r(skull: Skull, theta: np.ndarray, z: np.ndarray,
           torso: Any = None) -> np.ndarray:
    """Outer surface of the mass the locks are carved on."""
    return cape_base(skull, theta, z, torso) + volume_mm(theta, z, hairline_z(theta)) / 1000.0


def build_cap(skull: Skull, mass_only: bool, torso: Any = None) -> Any:
    thetas = np.linspace(-math.pi, math.pi, N_THETA, endpoint=False)
    T = np.repeat(thetas[None, :], N_Z, axis=0)
    # every column runs from the crown down to where the hair ends at that
    # azimuth: the hairline over the face, the ends beside and behind it.  The
    # two are blended so the change of direction is a sweep, not a shelf.
    a_deg = np.degrees(np.abs(((thetas + math.pi) % (2 * math.pi)) - math.pi))
    blend = smooth_step((a_deg - 86.0) / 26.0)
    z_end = hairline_z(thetas) * (1 - blend) + Z_END_MM * blend
    frac = np.linspace(0.0, 1.0, N_Z)[:, None]
    Z = (Z_CROWN_MM - 1.0) * (1.0 - frac) + z_end[None, :] * frac
    R = cape_r(skull, T, Z, torso)
    if torso is not None:
        # the strands taper onto whatever they land on instead of ending as a
        # sheet floating above the shoulders
        taper = smooth_step((Z - z_end[None, :]) / 30.0)
        R = cape_base(skull, T, Z, torso) + (R - cape_base(skull, T, Z, torso)) * taper
    R = cape_r(skull, T, Z, torso)
    if torso is not None:
        # the strands taper onto whatever they land on instead of ending as a
        # sheet floating above the shoulders
        taper = smooth_step((Z - z_end[None, :]) / 30.0)
        R = cape_base(skull, T, Z, torso) + (R - cape_base(skull, T, Z, torso)) * taper
    verts: List[Tuple[float, float, float]] = []
    for i in range(N_Z):
        for j in range(N_THETA):
            th, zz, rr = thetas[j], Z[i, j], R[i, j]
            verts.append((skull.x0 / 1000.0 + rr * math.sin(th),
                          skull.y0 / 1000.0 - rr * math.cos(th),
                          zz / 1000.0))
    faces: List[Tuple[int, ...]] = []
    for i in range(N_Z - 1):
        for j in range(N_THETA):
            j2 = (j + 1) % N_THETA
            faces.append((i * N_THETA + j, i * N_THETA + j2,
                          (i + 1) * N_THETA + j2, (i + 1) * N_THETA + j))
    me = bpy.data.meshes.new("hair_cap")
    me.from_pydata(verts, [], faces)
    me.update()
    ob = bpy.data.objects.new("hair_cap", me)
    bpy.context.collection.objects.link(ob)
    print(f"[hair] cap: {len(verts)} verts, {len(faces)} quads")

    # thickness, so the open ends and the silhouette read as stone
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    mod = ob.modifiers.new("thickness", "SOLIDIFY")
    mod.thickness = 0.011
    mod.offset = -1.0
    mod.use_rim = True
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(me)
    bm.free()
    me.update()
    return ob


def build_locks(skull: Skull, specs: List[Dict[str, float]], torso: Any = None,
                n_t: int = 44) -> Any:
    """Sweep a rounded ridge along each strand, tapering to a point."""
    verts: List[Tuple[float, float, float]] = []
    faces: List[Tuple[int, ...]] = []
    acr = np.array([-1.0, -0.55, 0.0, 0.55, 1.0])          # across the lock
    t = np.linspace(0.0, 1.0, n_t)
    for sp in specs:
        th = (sp["theta0"] + (sp["theta1"] - sp["theta0"]) * t ** 1.15
              + 0.055 * sp["wave"] * np.sin(6.0 * t + sp["phase"]) * t)
        z = sp["z0"] + (sp["z1"] - sp["z0"]) * t
        base = cape_r(skull, th, z, torso)
        # taper: tucked in at the root, fullest a third of the way down, then
        # thinning to a point
        grow = np.clip(t / 0.3, 0.0, 1.0)
        tip = np.clip((1.0 - t) / 0.22, 0.0, 1.0)
        halfw = (0.0006 + sp["halfw"] * grow * (0.35 + 0.65 * tip)) / 1000.0
        depth = sp["depth"] * 0.001 * grow * tip ** 0.7
        # frames along the strand
        nx, ny = np.sin(th), -np.cos(th)
        for i in range(n_t):
            r0 = base[i]
            cx = skull.x0 / 1000.0 + r0 * nx[i]
            cy = skull.y0 / 1000.0 + r0 * ny[i]
            if i < n_t - 1:
                tvec = np.array([base[i + 1] * nx[i + 1] - r0 * nx[i],
                                 base[i + 1] * ny[i + 1] - r0 * ny[i],
                                 z[i + 1] - z[i]])
            else:
                tvec = np.array([nx[i], ny[i], 0.0])
            nvec = np.array([nx[i], ny[i], 0.0])
            bvec = np.cross(nvec, tvec)
            nb = np.linalg.norm(bvec)
            if nb > 1e-6:
                bvec = bvec / nb
            else:                                   # fall back to the tangent
                bvec = np.array([-ny[i], nx[i], 0.0])
            for s in acr:
                h = depth[i] * (1.0 - s * s) ** 0.55
                px = cx + bvec[0] * s * halfw[i] + nvec[0] * h
                py = cy + bvec[1] * s * halfw[i] + nvec[1] * h
                pz = z[i] / 1000.0 + bvec[2] * s * halfw[i]
                verts.append((px, py, pz))
        o = len(verts) - n_t * len(acr)
        for i in range(n_t - 1):
            for j in range(len(acr) - 1):
                a = o + i * 5 + j
                faces.append((a, a + 1, a + 6, a + 5))
    me = bpy.data.meshes.new("hair_locks")
    me.from_pydata(verts, [], faces)
    me.update()
    ob = bpy.data.objects.new("hair_locks", me)
    bpy.context.collection.objects.link(ob)
    print(f"[hair] locks: {len(specs)} strands, {len(verts)} verts, {len(faces)} quads")
    return ob


def join_objects(objs: List[Any], name: str) -> Any:
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if len(objs) > 1:
        bpy.ops.object.join()
    out = bpy.context.view_layer.objects.active
    out.name = name
    for poly in out.data.polygons:
        poly.use_smooth = True
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default=str(MODELS / "fitted_head.obj"))
    ap.add_argument("--out", default=str(MODELS / "hair.obj"))
    ap.add_argument("--locks", type=int, default=26)
    ap.add_argument("--lock-depth", type=float, default=6.0)
    ap.add_argument("--mass-only", action="store_true")
    ap.add_argument("--voxel", type=float, default=2.0, help="fusion voxel size, mm")
    ap.add_argument("--torso", default=str(MODELS / "shoulders.obj"),
                    help="torso the hair drapes over, if it exists")
    args = ap.parse_args()

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.obj_import(filepath=args.head, forward_axis="NEGATIVE_Z", up_axis="Y")
    objs = [o for o in bpy.context.selected_objects if o.type == "MESH"]
    head = max(objs, key=lambda o: len(o.data.vertices))
    bpy.context.view_layer.objects.active = head
    head.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    verts = np.empty(len(head.data.vertices) * 3)
    head.data.vertices.foreach_get("co", verts)
    verts = verts.reshape(-1, 3)

    # the head's own vertical axis and midline, from the scalp
    P = verts * 1000.0
    scalp = P[P[:, UP] > 150.0]
    x0 = float(np.median(scalp[:, 0]))
    y0 = float(np.median(scalp[:, DEPTH]) + 6.0)     # axis behind the face
    print(f"[hair] axis at ({x0:.1f}, {y0:.1f}) mm, {len(scalp)} scalp samples")

    skull = Skull(verts, x0, y0)
    torso = None
    if args.torso and Path(args.torso).exists():
        before = {o.name for o in bpy.context.scene.objects}
        bpy.ops.wm.obj_import(filepath=args.torso, forward_axis="NEGATIVE_Z", up_axis="Y")
        imported = [o for o in bpy.context.scene.objects if o.name not in before]
        if imported:
            tr = imported[0]
            tv = np.array([tr.matrix_world @ v.co for v in tr.data.vertices])
            torso = Skull(tv, x0, y0, z_crown=80.0, z_end=-110.0)
            print(f"[hair] torso sampled: {len(tv)} verts")

    parts = [build_cap(skull, args.mass_only, torso)]
    if not args.mass_only:
        parts.append(build_locks(skull, lock_specs(args.locks), torso))
    hair = join_objects(parts, "hair")

    # fuse the cap and the strands into one solid mass: separate sheets and
    # their open rims read as torn stone, a single fused volume reads as hair
    bpy.context.view_layer.objects.active = hair
    hair.select_set(True)
    mod = hair.modifiers.new("fuse", "REMESH")
    mod.mode = "VOXEL"
    mod.voxel_size = args.voxel / 1000.0
    mod.use_smooth_shade = True
    bpy.ops.object.modifier_apply(modifier=mod.name)
    print(f"[hair] fused at {args.voxel:g} mm: {len(hair.data.vertices)} verts")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    hair.select_set(True)
    bpy.context.view_layer.objects.active = hair
    bpy.ops.wm.obj_export(filepath=str(out), export_selected_objects=True,
                          export_uv=False, export_normals=True,
                          export_materials=False, export_triangulated_mesh=True)
    print(f"[hair] wrote {out} ({len(hair.data.vertices)} verts)")


if __name__ == "__main__":
    main()
