#!/usr/bin/env python3
"""
Correspondence: carry a parametric base's shape onto the scan, keeping its detail.

The two halves of this project cannot be combined as they stand.

* The scan (`fitted_head.obj`) has surface truth -- 0.39 mm edges, pores, lid
  creases, cartilage -- but its identity is one man's.
* The parametric base (`makehuman_base.py`) has an identity *space* -- 296 head
  and face morphs -- but its surface is 6k vertices of smooth nothing.

Neither alone renders with accuracy: the scan is the wrong person, the base is a
mannequin. What has been missing all along is **correspondence** -- a mapping
between the two, so that the base's shape can be moved onto the scan instead of
the scan being thrown away.

That is what this does:

1. rigidly align the neutral base to the scan (Umeyama, with scale);
2. take the base's own displacement D = fitted - neutral, which is smooth and
   low-frequency by construction (296 weighted morphs, not noise);
3. splat D onto the scan through a nearest-neighbour field, smoothed so it
   cannot waffle;
4. add it to the scan.

Out comes the scan's 0.39 mm surface wearing the base's proportions. Detail is
preserved because it is never resampled; only a smooth field is added.

    ./scripts/run_sculpt_env.sh scripts/transfer_shape.py \
        --base-neutral .cache/mh_head_neutral.obj --base-fitted .cache/mh_head_fit.obj
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS = ROOT_DIR / "studio" / "public" / "models"


def read_obj_verts(path: Path) -> np.ndarray:
    """Read an OBJ written by Blender: it is Y-up on disk, Z-up in our world."""
    v = []
    for line in path.read_text(errors="ignore").splitlines():
        if line.startswith("v "):
            v.append([float(x) for x in line.split()[1:4]])
    a = np.array(v, dtype=float)
    return np.stack([a[:, 0], -a[:, 2], a[:, 1]], axis=1)


def write_obj(path: Path, verts: np.ndarray, faces: list, header: str = "") -> None:
    with path.open("w") as fh:
        if header:
            fh.write(f"# {header}\n")
        for v in verts:
            fh.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for f in faces:
            fh.write("f " + " ".join(str(i + 1) for i in f) + "\n")


def read_obj_faces(path: Path) -> list:
    faces = []
    for line in path.read_text(errors="ignore").splitlines():
        if line.startswith("f "):
            faces.append([int(t.split("/")[0]) - 1 for t in line.split()[1:]])
    return faces


def umeyama(src: np.ndarray, dst: np.ndarray):
    """Least-squares similarity transform src -> dst (rotation, scale, shift)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s, d = src - mu_s, dst - mu_d
    cov = d.T @ s / len(src)
    u, sig, vt = np.linalg.svd(cov)
    w = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        w[2, 2] = -1.0
    r = u @ w @ vt
    scale = float((sig * np.diag(w)).sum() / (s ** 2).sum(1).mean())
    t = mu_d - scale * r @ mu_s
    return r, scale, t


def icp(base: np.ndarray, target: np.ndarray, iters: int = 30, trim: float = 0.8):
    """Rigid+scale ICP, trimmed so hair and shoulders do not drag the fit."""
    tree = cKDTree(target)
    # initialise from moments, not correspondences: the two point sets are not
    # paired, so only centroid and RMS radius are meaningful.  ICP does the rest.
    scale = np.sqrt((target ** 2).sum(1).mean() / (base ** 2).sum(1).mean())
    r = np.eye(3)
    t = target.mean(0) - scale * base.mean(0)
    cur = scale * base + t
    print(f"[xfer] initial: scale {scale:.3f}")
    for i in range(iters):
        dist, idx = tree.query(cur)
        keep = dist <= np.quantile(dist, trim)
        r, s, tt = umeyama(cur[keep], target[idx[keep]])
        cur = (s * (r @ cur.T)).T + tt
        scale *= s
        t = tt + s * (r @ t)
        if i in (0, 9, iters - 1):
            print(f"[xfer] icp {i:2d}: median {np.median(dist[keep]):.1f} mm")
    return cur, r, scale, t


def laplacian_smooth(values: np.ndarray, edges: np.ndarray, iters: int) -> np.ndarray:
    """Smooth a per-vertex field over the mesh, so the transferred shape cannot
    inherit nearest-neighbour patchiness."""
    n = len(values)
    deg = np.bincount(edges.ravel(), minlength=n).astype(float)
    deg[deg == 0] = 1.0
    out = values.copy()
    for _ in range(iters):
        acc = np.zeros_like(out)
        np.add.at(acc, edges[:, 0], out[edges[:, 1]])
        np.add.at(acc, edges[:, 1], out[edges[:, 0]])
        out = 0.5 * out + 0.5 * (acc / deg[:, None])
    return out


def grid_field(src_pts: np.ndarray, src_vec: np.ndarray, queries: np.ndarray,
               sigma: float = 7.0, res: float = 3.0, blur: int = 2) -> np.ndarray:
    """Splat a sparse displacement field into a voxel grid, smooth it there, then
    interpolate it back at full resolution.

    A nearest-neighbour splat onto a 194k-vertex scan from a 5.5k-vertex base
    moves whole Voronoi cells by different amounts and tears the surface into
    patches -- which is exactly what it did.  Smoothing in a coarse grid fixes
    the frequency mismatch: the field is low-frequency by construction, so it
    should be *represented* at low frequency too.
    """
    lo = np.minimum(src_pts.min(0), queries.min(0)) - 4 * sigma
    hi = np.maximum(src_pts.max(0), queries.max(0)) + 4 * sigma
    dims = np.maximum(((hi - lo) / res).astype(int) + 1, 4)
    grid_w = np.zeros(dims)
    grid_v = np.zeros((*dims, 3))
    idx = np.clip(((src_pts - lo) / res).astype(int), 0, dims - 1)
    rad = int(np.ceil(2.0 * sigma / res))
    offs = np.arange(-rad, rad + 1)
    tap = np.exp(-0.5 * (offs * res / sigma) ** 2)      # 1-D kernel
    kernels = []
    for d in range(3):
        o = np.clip(idx[:, d][:, None] + offs[None, :], 0, dims[d] - 1)
        kernels.append(o)
        kernels.append(tap)
    # accumulate a separable Gaussian kernel around every source point
    for i in range(len(src_pts)):
        cs = [kernels[2 * d][i] for d in range(3)]
        ws = [kernels[2 * d + 1] for d in range(3)]   # same tap for every point
        block_w = ws[0][:, None, None] * ws[1][None, :, None] * ws[2][None, None, :]
        grid_w[np.ix_(cs[0], cs[1], cs[2])] += block_w
        grid_v[np.ix_(cs[0], cs[1], cs[2])] += block_w[..., None] * src_vec[i]
    for _ in range(blur):
        for axis in range(3):
            grid_w = (np.roll(grid_w, 1, axis) + 2 * grid_w + np.roll(grid_w, -1, axis)) / 4
            grid_v = (np.roll(grid_v, 1, axis) + 2 * grid_v + np.roll(grid_v, -1, axis)) / 4
    grid_v /= np.maximum(grid_w, 1e-6)[..., None]

    f = (queries - lo) / res
    i0 = np.clip(np.floor(f).astype(int), 0, dims - 1)
    i1 = np.clip(i0 + 1, 0, dims - 1)
    t = np.clip(f - i0, 0.0, 1.0)
    out = np.zeros((len(queries), 3))
    for cx in (0, 1):
        for cy in (0, 1):
            for cz in (0, 1):
                w = ((t[:, 0] if cx else 1 - t[:, 0])
                     * (t[:, 1] if cy else 1 - t[:, 1])
                     * (t[:, 2] if cz else 1 - t[:, 2]))
                picked = grid_v[i0[:, 0] + cx, i0[:, 1] + cy, i0[:, 2] + cz]
                out += w[:, None] * picked
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-neutral", required=True)
    ap.add_argument("--base-fitted", required=True)
    ap.add_argument("--scan", default=str(MODELS / "fitted_head.obj"))
    ap.add_argument("--out", default=str(MODELS / "warped_head.obj"))
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--sigma", type=float, default=7.0, help="field kernel, mm")
    ap.add_argument("--res", type=float, default=3.0, help="field voxel, mm")
    ap.add_argument("--max-gap", type=float, default=25.0,
                    help="ignore base vertices further than this from the scan, mm")
    args = ap.parse_args()

    neutral = read_obj_verts(Path(args.base_neutral))
    fitted = read_obj_verts(Path(args.base_fitted))
    scan_v = read_obj_verts(Path(args.scan))
    scan_f = read_obj_faces(Path(args.scan))
    scan_v = scan_v * 1000.0                      # metres -> millimetres
    print(f"[xfer] base {len(neutral)} v, scan {len(scan_v)} v")

    if len(neutral) != len(fitted):
        raise SystemExit("neutral and fitted bases must share topology")

    # 1. put the base on the scan
    aligned, r, scale, t = icp(neutral, scan_v)
    print(f"[xfer] aligned: scale {scale:.4f}")

    # 2. the base's own displacement carries the identity change
    # base metres -> scan millimetres: exactly the alignment scale, once
    disp = ((fitted - neutral) * scale) @ r.T

    # 3. splat it onto the scan through a smoothed nearest-neighbour field.
    # Only the base vertices that actually sit on the scan take part: the crop
    # carries shoulders the scan never had, and they would drag the jaw out.
    near_dist, _ = cKDTree(scan_v).query(aligned)
    on_head = near_dist < args.max_gap
    print(f"[xfer] {on_head.sum()}/{len(aligned)} base verts within "
          f"{args.max_gap:.0f} mm of the scan")
    field = grid_field(aligned[on_head], disp[on_head], scan_v,
                       sigma=args.sigma, res=args.res)

    mag = np.linalg.norm(field, axis=1)
    print(f"[xfer] shape field: median {np.median(mag):.2f} mm, "
          f"p95 {np.percentile(mag, 95):.2f} mm, max {mag.max():.2f} mm")

    # 4. add it.  Detail survives because it is never resampled.
    out = scan_v + args.strength * field
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    # back to Y-up on disk, matching every other OBJ the pipeline writes
    disk = np.stack([out[:, 0], out[:, 2], -out[:, 1]], axis=1) / 1000.0
    write_obj(Path(args.out), disk, scan_f,
              "scan surface + parametric base displacement")
    print(f"[xfer] wrote {args.out} ({len(out)} verts)")


if __name__ == "__main__":
    main()
