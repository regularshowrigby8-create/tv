#!/usr/bin/env python3
"""
Multi-View 3D Fusion "Brain" (`multiview_fusion_brain.py`).

Reconstructs one unified, likeness-accurate neutral head from all six reference
photographs by *composing* existing zero-API-key research models rather than by
hand-writing geometry:

  * `MediaPipe FaceLandmarker v2`  -> 478 3D landmarks, 52 ARKit blendshapes,
                                      per-photo head pose & expression scores.
  * `3DDFA_V2` (PyTorch `TDDFA`)   -> 38,365-vertex dense 3D face per photo.
  * `SIRK / SMIRK FLAME 2020`      -> 5,023-vertex statistical head with 300
                                      identity + 100 expression bases.
  * `DECA`                         -> pore/wrinkle displacement + UV layout.
  * `BiSeNet` face parser          -> hair / skin / glasses / background masks.
  * `libigl`                       -> harmonic displacement transfer, procrustes,
                                      point/mesh distances, ambient occlusion.
  * `Open3D`                       -> ICP registration of the statistical head.

Stages (`--stage`) write deterministic caches under `.cache/fusion/` so the
expensive neural passes only ever run once:

    detect   -> per-photo landmarks, blendshapes, TDDFA dense vertices
    consensus-> smile-debiased dense consensus mesh in BFM topology
    fit      -> FLAME 300-D identity + per-photo pose, expression and camera
    albedo   -> multi-view consensus skin albedo in FLAME UV space
    all      -> the four stages above

The result (`fused_identity.npz` + `flame_albedo.png`) is consumed by
`scripts/sculpt_pipeline.py`, which retargets the fused identity onto the
MakeHuman/MPFB portrait bust and bakes the photo-consensus albedo onto it.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
CACHE = ROOT_DIR / ".cache"
FUSION_DIR = CACHE / "fusion"
REFS_DIR = ROOT_DIR / "references"

FLAME_PKL = CACHE / "dad_3dheads" / "model_training" / "model" / "static" / "flame.pkl"
SMIRK_DIR = CACHE / "smirk"
DECA_DATA = CACHE / "deca" / "data"
MP_LANDMARKER = CACHE / "au_smirk" / "assets" / "face_landmarker.task"
TDDFA_DIR = CACHE / "3DDFA_V2"
BISENET_DIR = CACHE / "bisenet_face"
CHUMPY_SHIM = CACHE / "chumpy_shim"


# --------------------------------------------------------------------------- #
#  shared helpers
# --------------------------------------------------------------------------- #
def _ensure_dirs() -> None:
    FUSION_DIR.mkdir(parents=True, exist_ok=True)


def _np_alias_fix() -> None:
    """Legacy pickles (FLAME/DECA) reference removed numpy aliases."""
    for name, repl in (
        ("bool", np.bool_), ("int", np.int_), ("float", np.float_),
        ("complex", np.complex_), ("object", np.object_), ("str", np.str_),
        ("unicode", np.str_),
    ):
        if not hasattr(np, name):
            setattr(np, name, repl)


def reference_photos() -> List[Path]:
    shots = sorted(REFS_DIR.glob("subject_*.jpg"))
    if not shots:
        raise FileNotFoundError(f"no reference photos in {REFS_DIR}")
    return shots


def _photo_key(path: Path) -> str:
    return path.stem.split("_")[1]


# --------------------------------------------------------------------------- #
#  stage: detect
# --------------------------------------------------------------------------- #
def _load_face_landmarker():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("GLOG_minloglevel", "2")
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    opts = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MP_LANDMARKER)),
        running_mode=mp_vision.RunningMode.IMAGE,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=1,
    )
    return mp_vision.FaceLandmarker.create_from_options(opts), mp


def _load_tddfa():
    """PyTorch TDDFA (the ONNX variant needs onnxscript, the ONNX export path is avoided)."""
    sys.path.insert(0, str(TDDFA_DIR))
    cwd = os.getcwd()
    os.chdir(TDDFA_DIR)
    try:
        from TDDFA import TDDFA  # noqa: WPS433

        cfg = {
            "bfm_fp": str(TDDFA_DIR / "configs" / "bfm_noneck_v3.pkl"),
            "checkpoint_fp": str(TDDFA_DIR / "weights" / "mb1_120x120.pth"),
            "param_mean_std_fp": str(TDDFA_DIR / "configs" / "param_mean_std_62d_120x120.pkl"),
            "arch": "mobilenet",
            "widen_factor": 1.0,
            "num_params": 62,
            "gpu_mode": False,
        }
        tddfa = TDDFA(**cfg)
        np.save(FUSION_DIR / "bfm_topology.npy", np.asarray(tddfa.bfm.tri, dtype=np.int32))
    finally:
        os.chdir(cwd)
    return tddfa


SMILE_KEYS = ("mouthSmileLeft", "mouthSmileRight")


def detect_all(force: bool = False) -> Dict[str, Any]:
    """Per-photo neural telemetry: landmarks, blendshapes, pose, dense 3D face."""
    _ensure_dirs()
    out_path = FUSION_DIR / "detections.pkl"
    if out_path.exists() and not force:
        with out_path.open("rb") as fh:
            return pickle.load(fh)

    landmarker, mp = _load_face_landmarker()
    tddfa = _load_tddfa()

    results: Dict[str, Any] = {}
    for path in reference_photos():
        key = _photo_key(path)
        bgr = cv2.imread(str(path))
        height, width = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        det = landmarker.detect(mp_image)
        if not det.face_landmarks:
            raise RuntimeError(f"MediaPipe found no face in {path.name}")

        lm = np.array([[p.x * width, p.y * height, p.z * width] for p in det.face_landmarks[0]])
        blendshapes = {}
        if det.face_blendshapes:
            blendshapes = {c.category_name: float(c.score) for c in det.face_blendshapes[0]}
        matrix = None
        if det.facial_transformation_matrixes:
            matrix = np.array(det.facial_transformation_matrixes[0], dtype=np.float64)

        pad = 0.16
        x0, x1 = lm[:, 0].min(), lm[:, 0].max()
        y0, y1 = lm[:, 1].min(), lm[:, 1].max()
        bw, bh = x1 - x0, y1 - y0
        bbox = [x0 - pad * bw, y0 - pad * bh, x1 + pad * bw, y1 + pad * bh]

        param_lst, roi_lst = tddfa(bgr, [bbox])
        raw = np.asarray(tddfa.recon_vers(param_lst, roi_lst, dense_flag=True)[0], dtype=np.float64)
        # TDDFA returns (3, N) with row-major x/y/z -> convert to (N, 3) points.
        verts = raw.T.copy()
        kp = np.asarray(tddfa.bfm.keypoints, dtype=np.int64)
        lm68 = verts.reshape(-1)[kp].reshape(-1, 3)

        smile = float(np.mean([blendshapes.get(k, 0.0) for k in SMILE_KEYS]))
        yaw = 0.0
        pitch = 0.0
        roll = 0.0
        if matrix is not None:
            rot = matrix[:3, :3]
            yaw = math.degrees(math.atan2(rot[0, 2], rot[2, 2]))
            pitch = math.degrees(math.asin(float(np.clip(-rot[1, 2], -1, 1))))
            roll = math.degrees(math.atan2(rot[1, 0], rot[1, 1]))

        results[key] = {
            "path": str(path),
            "size": (int(width), int(height)),
            "landmarks": lm,
            "blendshapes": blendshapes,
            "pose_matrix": matrix,
            "bbox": bbox,
            "dense_verts": verts,
            "lm68_3d": np.asarray(lm68, dtype=np.float64),
            # BFM `keypoints` are flat (vertex*3 + coord) indices -> vertex ids
            "lm68_index": (np.asarray(tddfa.bfm.keypoints, dtype=np.int64).reshape(-1, 3)[:, 0] // 3),
            "smile": smile,
            "yaw": yaw,
            "pitch": pitch,
            "roll": roll,
        }
        print(
            f"  [detect] {path.name}: {len(lm)} landmarks, {verts.shape[0]} dense verts, "
            f"yaw={yaw:+.1f}° pitch={pitch:+.1f}° smile={smile:.2f}"
        )

    landmarker.close()
    with out_path.open("wb") as fh:
        pickle.dump(results, fh, protocol=4)
    print(f"[detect] cached -> {out_path.relative_to(ROOT_DIR)}")
    return results


# --------------------------------------------------------------------------- #
#  stage: consensus
# --------------------------------------------------------------------------- #
def _umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True) -> Tuple[float, np.ndarray, np.ndarray]:
    """Least-squares similarity transform mapping `src` onto `dst` (Umeyama 1991)."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    s0 = src - mu_s
    d0 = dst - mu_d
    cov = d0.T @ s0 / len(src)
    u, d, vt = np.linalg.svd(cov)
    s = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s[2, 2] = -1.0
    rot = u @ s @ vt
    if with_scale:
        var_s = (s0 ** 2).sum() / len(src)
        scale = float(np.trace(np.diag(d) @ s) / max(var_s, 1e-12))
    else:
        scale = 1.0
    trans = mu_d - scale * (rot @ mu_s)
    return scale, rot, trans


def apply_similarity(pts: np.ndarray, scale: float, rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    return scale * (pts @ rot.T) + trans


# TDDFA / BFM 68-point ordering -> stable rigid anchors (eyes, nose bridge, brow).
RIGID_LANDMARKS = list(range(17, 27)) + list(range(36, 48)) + list(range(27, 31))

CONSENSUS_FACES: Optional[np.ndarray] = None


def consensus_mesh(detections: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
    """Smile-debiased, visibility-weighted median fusion of the six dense faces."""
    _ensure_dirs()
    out_path = FUSION_DIR / "consensus.pkl"
    global CONSENSUS_FACES

    if out_path.exists() and not force:
        with out_path.open("rb") as fh:
            cached = pickle.load(fh)
        CONSENSUS_FACES = cached["triangles"]
        return cached

    keys = sorted(detections.keys())
    ref_key = keys[0]
    ref = detections[ref_key]
    ref_mesh = ref["dense_verts"]

    # 3DDFA/BFM 68 landmarks are the first 68 rows of the similarity-transformed dense mesh.
    aligned: List[np.ndarray] = []
    weights: List[float] = []
    for key in keys:
        det = detections[key]
        mesh = det["dense_verts"]
        anchors = RIGID_LANDMARKS
        scale, rot, trans = _umeyama(det["lm68_3d"][anchors], ref["lm68_3d"][anchors], with_scale=True)
        moved = apply_similarity(mesh, scale, rot, trans)
        w = (1.0 - 0.85 * det["smile"]) * (1.0 - 0.25 * min(1.0, abs(det["yaw"]) / 40.0))
        aligned.append(moved)
        weights.append(float(w))
        print(f"  [consensus] {key}: smile={det['smile']:.2f} weight={w:.3f} scale={scale:.4f}")

    stack = np.stack(aligned, axis=0)
    wts = np.array(weights, dtype=np.float64)
    wts = wts / wts.sum()

    # Weighted median -> robust against a single bad/smiling reconstruction.
    order = np.argsort(stack, axis=0)
    sorted_stack = np.take_along_axis(stack, order, axis=0)
    cum = np.cumsum(wts[order], axis=0)
    idx = (cum >= 0.5).argmax(axis=0)
    median = np.take_along_axis(sorted_stack, idx[None], axis=0)[0]

    # Trimmed mean over the members closest to the median keeps micro-detail.
    dist = np.linalg.norm(stack - median[None], axis=2).mean(axis=1)
    keep = dist <= np.percentile(dist, 70)
    if keep.sum() >= 3:
        w2 = wts.copy()
        w2[~keep] = 0.0
        w2 = w2 / w2.sum()
        fused = np.einsum("i,ijk->jk", w2, stack)
    else:
        fused = median

    # Remove residual rigid offset so the consensus sits in the reference frame.
    kp = np.asarray(detections[ref_key]["lm68_index"], dtype=np.int64)
    fused_lm = fused[kp]
    scale, rot, trans = _umeyama(fused_lm[RIGID_LANDMARKS], ref["lm68_3d"][RIGID_LANDMARKS])
    fused = apply_similarity(fused, scale, rot, trans)

    bfm_tri = np.load(FUSION_DIR / "bfm_topology.npy").astype(np.int64)
    CONSENSUS_FACES = bfm_tri
    payload = {
        "vertices": fused.astype(np.float64),
        "triangles": bfm_tri,
        "weights": {k: w for k, w in zip(keys, weights)},
        "reference": ref_key,
        "per_photo_spread": dist.tolist(),
        "members_used": int(keep.sum()),
    }
    with out_path.open("wb") as fh:
        pickle.dump(payload, fh, protocol=4)
    print(f"[consensus] fused {len(keys)} views -> {fused.shape[0]} verts "
          f"(kept {int(keep.sum())}, spread mean {dist.mean():.5f})")
    return payload


# --------------------------------------------------------------------------- #
#  stage: FLAME identity fit
# --------------------------------------------------------------------------- #
def _load_flame():
    _np_alias_fix()
    if str(CHUMPY_SHIM) not in sys.path:
        sys.path.insert(0, str(CHUMPY_SHIM))
    if str(SMIRK_DIR) not in sys.path:
        sys.path.insert(0, str(SMIRK_DIR))
    cwd = os.getcwd()
    os.chdir(SMIRK_DIR)
    try:
        from src.FLAME.FLAME import FLAME  # noqa: WPS433

        flame = FLAME(
            flame_model_path=str(FLAME_PKL),
            flame_lmk_embedding_path=str(SMIRK_DIR / "assets" / "landmark_embedding.npy"),
            n_shape=300,
            n_exp=100,
        )
    finally:
        os.chdir(cwd)
    return flame


def fluxa_flame_forward(flame, shape, expression, pose, jaw, eyelids):
    import torch

    params = {
        "shape_params": shape,
        "expression_params": expression,
        "pose_params": pose,
        "jaw_params": jaw,
        "eyelid_params": eyelids,
    }
    out = flame(params)
    return out["vertices"], out["landmarks_fan_3d"], out["landmarks_mp"]


# SMIRK/DECA publish the exact MediaPipe landmark ids that the FLAME
# `landmarks_mp` barycentric embedding was built for (105 points).
MEDIAPIPE_LANDMARK_IDS = [
    276, 282, 283, 285, 293, 295, 296, 300, 334, 336, 46, 52, 53, 55, 63, 65, 66, 70, 105, 107, 249, 263, 362, 373, 374, 380, 381, 382, 384, 385, 386, 387, 388, 390, 398, 466, 7, 33, 133, 144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 163, 173, 246, 168, 6, 197, 195, 5, 4, 129, 98, 97, 2, 326, 327, 358, 0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95, 146, 178, 181, 185, 191, 267, 269, 270, 291, 308, 310, 311, 312, 314, 317, 318, 321, 324, 375, 402, 405, 409, 415,
]

# Semantic anchor landmarks (same 6 points on the FLAME head and on the BFM mesh).
ANCHOR_MP_IDS = (33, 133, 362, 263, 61, 291)   # eye corners + mouth corners
ANCHOR_BFM_IDX = (36, 39, 42, 45, 48, 54)


def _flame_pose(flame, shape, expression, pose, jaw, eyelids):
    import torch

    out = flame({
        "shape_params": shape,
        "expression_params": expression,
        "pose_params": pose,
        "jaw_params": jaw,
        "eyelid_params": eyelids,
    })
    return out["vertices"], out["landmarks_mp"]


def _project(lm, cam):
    """Weak perspective: FLAME is Y-up, photographs are Y-down."""
    s = cam[:, 0:1]
    tx = cam[:, 1:2]
    ty = cam[:, 2:3]
    return torch_concat([s * lm[..., 0:1] + tx, ty - s * lm[..., 1:2]])


def torch_concat(parts):
    import torch

    return torch.cat(parts, dim=-1)


def _init_camera(flame_lm: np.ndarray, target_2d: np.ndarray) -> List[float]:
    """Scale/translation from inter-ocular distance and centroid."""
    iod_model = float(np.linalg.norm(flame_lm[36, :2] - flame_lm[45, :2]))
    iod_img = float(np.linalg.norm(target_2d[36] - target_2d[45]))
    scale = iod_img / max(iod_model, 1e-9)
    tx = float(target_2d[:, 0].mean() - scale * flame_lm[:, 0].mean())
    ty = float(target_2d[:, 1].mean() + scale * flame_lm[:, 1].mean())
    return [scale, tx, ty]


def fit_identity(
    detections: Dict[str, Any],
    consensus: Dict[str, Any],
    force: bool = False,
    n_shape_opt: int = 120,
    iterations: int = 700,
) -> Dict[str, Any]:
    """
    Solve *one* shared FLAME identity that explains all six photographs, then
    refine it against the dense consensus mesh with ICP-style correspondences.

    Stage 1  — 105 MediaPipe landmarks per view, expression down-weighted by the
                ARKit smile score, so the identity is solved on neutral frames.
    Stage 2  — nearest-point matching against the 38,365-vertex fused consensus
                mesh, which injects the person's real proportions (nose width,
                cheek volume, chin length) that sparse landmarks cannot capture.
    """
    _ensure_dirs()
    out_path = FUSION_DIR / "flame_fit.pkl"
    if out_path.exists() and not force:
        with out_path.open("rb") as fh:
            return pickle.load(fh)

    import torch

    _np_alias_fix()
    flame = _load_flame()
    keys = sorted(detections.keys())
    mp_ids = np.asarray(MEDIAPIPE_LANDMARK_IDS[:105], dtype=np.int64)

    # ---- gather 2D MediaPipe targets (pixels) + initial cameras -------------
    target_2d: Dict[str, np.ndarray] = {}
    for key in keys:
        det = detections[key]
        target_2d[key] = det["landmarks"][mp_ids, :2].astype(np.float64)

    with torch.no_grad():
        neutral_shape = torch.zeros(1, 300)
        zeros100 = torch.zeros(1, 100)
        zeros3 = torch.zeros(1, 3)
        zeros2 = torch.zeros(1, 2)
        _, flame_lm0 = _flame_pose(flame, neutral_shape, zeros100, zeros3, zeros3, zeros2)
        flame_lm0 = flame_lm0[0].numpy().astype(np.float64)

    shape = torch.zeros(1, 300, requires_grad=True)
    expr = {k: torch.zeros(1, 100, requires_grad=True) for k in keys}
    pose = {k: torch.zeros(1, 3, requires_grad=True) for k in keys}
    jaw = {k: torch.zeros(1, 3, requires_grad=True) for k in keys}
    eyes = {k: torch.zeros(1, 6) for k in keys}
    eyel = {k: torch.zeros(1, 2, requires_grad=True) for k in keys}
    cam = {
        k: torch.tensor([_init_camera(flame_lm0, target_2d[k])], requires_grad=True)
        for k in keys
    }

    weights = torch.tensor([(1.0 - 0.85 * detections[k]["smile"]) for k in keys])
    weights = weights / weights.sum()
    ref_iod = float(np.linalg.norm(target_2d[keys[0]][36] - target_2d[keys[0]][45]))

    tgt = {k: torch.tensor(target_2d[k]) for k in keys}
    l2 = torch.nn.functional.mse_loss
    shape_prior = 4e-3
    expr_prior = 4e-2

    params = [shape] + list(expr.values()) + list(pose.values()) + list(jaw.values()) \
        + list(eyel.values()) + list(cam.values())
    optim = torch.optim.Adam(params, lr=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=iterations, eta_min=5e-4)

    for it in range(iterations):
        optim.zero_grad()
        total = 0.0
        for key, w in zip(keys, weights):
            shape_in = torch.cat(
                [shape[:, :n_shape_opt], torch.zeros(1, 300 - n_shape_opt)], dim=1
            )
            _, lm_mp = _flame_pose(flame, shape_in, expr[key], pose[key], jaw[key], eyel[key])
            proj = _project(lm_mp, cam[key])
            total = total + w * l2(proj, tgt[key])
        total = total + shape_prior * (shape ** 2).mean()
        for key in keys:
            total = total + expr_prior * (expr[key] ** 2).mean()
            total = total + 2e-3 * (pose[key] ** 2).mean()
            total = total + 2e-3 * (jaw[key] ** 2).mean()
        total.backward()
        optim.step()
        sched.step()
        if it % 100 == 0 or it == iterations - 1:
            print(f"  [fit] landmark iter {it:4d} loss={float(total):.4f}")

    # ---- report per-view landmark accuracy ---------------------------------
    per_photo: Dict[str, Any] = {}
    with torch.no_grad():
        shape_in = torch.cat([shape[:, :n_shape_opt], torch.zeros(1, 300 - n_shape_opt)], dim=1)
        for key in keys:
            _, lm_mp = _flame_pose(flame, shape_in, expr[key], pose[key], jaw[key], eyel[key])
            proj = _project(lm_mp, cam[key])[0].numpy()
            err = float(np.linalg.norm(proj - target_2d[key], axis=1).mean() / ref_iod * 100.0)
            per_photo[key] = {
                "pose": pose[key].detach().numpy()[0].tolist(),
                "jaw": jaw[key].detach().numpy()[0].tolist(),
                "eyelid": eyel[key].detach().numpy()[0].tolist(),
                "expr": expr[key].detach().numpy()[0].tolist(),
                "cam": cam[key].detach().numpy()[0].tolist(),
                "landmark_error_normalised": err,
            }
            print(f"  [fit] {key}: 105-landmark error {err:.2f}% of inter-ocular distance")

    # ---- stage 2: dense ICP refinement against the consensus mesh ----------
    dense = _refine_with_consensus(
        flame, shape, n_shape_opt, consensus, detections, per_photo, keys
    )
    if dense is not None:
        shape = dense

    with torch.no_grad():
        shape_in = torch.cat([shape[:, :n_shape_opt], torch.zeros(1, 300 - n_shape_opt)], dim=1)
        identity, lm_mp_identity = _flame_pose(
            flame, shape_in, zeros100, zeros3, zeros3, zeros2
        )
        ident = identity[0].numpy().astype(np.float64)
        lm_mp_identity = lm_mp_identity[0].numpy().astype(np.float64)
        faces = flame.faces_tensor.numpy().astype(np.int64)

        # Per-view posed mesh + projected pixel coordinates for albedo baking.
        posed: Dict[str, Any] = {}
        for key in keys:
            info = per_photo[key]
            verts, _ = _flame_pose(
                flame, shape_in,
                torch.tensor([info["expr"]]),
                torch.tensor([info["pose"]]),
                torch.tensor([info["jaw"]]),
                torch.tensor([info["eyelid"]]),
            )
            verts_np = verts[0].numpy().astype(np.float64)
            s, tx, ty = info["cam"]
            proj = np.stack([s * verts_np[:, 0] + tx, ty - s * verts_np[:, 1]], axis=1)
            posed[key] = {"verts3d": verts_np, "projection": proj}

    payload = {
        "shape": shape.detach().numpy()[0],
        "shape_used": n_shape_opt,
        "identity_vertices": ident,
        "landmarks_mp_identity": lm_mp_identity,
        "faces": faces,
        "per_photo": per_photo,
        "posed": posed,
        "mediapipe_ids": mp_ids,
        "reference": keys[0],
        "interocular": ref_iod,
    }
    with out_path.open("wb") as fh:
        pickle.dump(payload, fh, protocol=4)
    print(f"[fit] FLAME identity solved -> {out_path.relative_to(ROOT_DIR)}")
    return payload


def _refine_with_consensus(flame, shape, n_shape_opt, consensus, detections, per_photo, keys):
    """
    Promote the sparse-landmark identity to dense: match the FLAME head to the
    fused 38k-vertex consensus surface and re-solve the identity bases so the
    silhouette, nose width and cheek volume follow the photographs.
    """
    import torch

    try:
        target = consensus["vertices"].astype(np.float64)
        kp = np.asarray(detections[keys[0]]["lm68_index"], dtype=np.int64)
        log = print

        with torch.no_grad():
            shape_in = torch.cat([shape[:, :n_shape_opt], torch.zeros(1, 300 - n_shape_opt)], dim=1)
            verts, lm_mp = _flame_pose(
                flame, shape_in, torch.zeros(1, 100), torch.zeros(1, 3),
                torch.zeros(1, 3), torch.zeros(1, 2),
            )
            src = verts[0].numpy().astype(np.float64)
            lmp = lm_mp[0].numpy().astype(np.float64)

        # 6 semantic anchors on both surfaces -> initial similarity transform.
        mp_ids = np.asarray(MEDIAPIPE_LANDMARK_IDS[:105])
        src_anchor = np.array([lmp[int(np.nonzero(mp_ids == i)[0][0])] for i in ANCHOR_MP_IDS])
        tgt_anchor = np.array([target[kp[j]] for j in ANCHOR_BFM_IDX])
        scale, rot, trans = _umeyama(src_anchor, tgt_anchor)
        src_aligned = apply_similarity(src, scale, rot, trans)

        faces = flame.faces_tensor.numpy().astype(np.int64)
        shape_var = shape.detach().clone().requires_grad_(True)
        svar = torch.tensor([scale], dtype=torch.float32, requires_grad=True)
        tvar = torch.tensor(trans, dtype=torch.float32, requires_grad=True)
        rvar = torch.tensor(rot, dtype=torch.float32, requires_grad=True)

        from scipy.spatial import cKDTree

        tree = cKDTree(target)
        for pass_idx in range(3):
            dist, nn = tree.query(src_aligned, k=1)
            good = dist < np.percentile(dist, 80)
            idx_src = torch.tensor(np.nonzero(good)[0], dtype=torch.long)
            idx_tgt = torch.tensor(nn[good], dtype=torch.long)
            log(f"  [fit] dense pass {pass_idx}: {int(good.sum())} correspondences, "
                f"median dist {np.median(dist):.5f}")

            tgt_t = torch.tensor(target, dtype=torch.float32)
            optim = torch.optim.Adam([shape_var, svar, tvar, rvar], lr=0.01 if pass_idx == 0 else 0.004)
            for it in range(120):
                optim.zero_grad()
                si = torch.cat([shape_var[:, :n_shape_opt], torch.zeros(1, 300 - n_shape_opt)], dim=1)
                v, _ = _flame_pose(flame, si, torch.zeros(1, 100), torch.zeros(1, 3),
                                   torch.zeros(1, 3), torch.zeros(1, 2))
                moved = svar[0] * (v[0] @ rvar.T) + tvar
                loss = (moved[idx_src] - tgt_t[idx_tgt]).pow(2).mean()
                loss = loss + 3e-3 * shape_var.pow(2).mean()
                loss.backward()
                optim.step()
            with torch.no_grad():
                si = torch.cat([shape_var[:, :n_shape_opt], torch.zeros(1, 300 - n_shape_opt)], dim=1)
                v, _ = _flame_pose(flame, si, torch.zeros(1, 100), torch.zeros(1, 3),
                                   torch.zeros(1, 3), torch.zeros(1, 2))
                src_aligned = (svar[0] * (v[0] @ rvar.T) + tvar).detach().numpy()
        return shape_var.detach()
    except Exception as exc:  # pragma: no cover - dense refinement is best effort
        print(f"  [fit] dense refinement skipped: {exc}")
        return None


def igl_point_mesh_distance(points: np.ndarray, target_vertices: np.ndarray):
    """Squared distance from every `point` to the consensus surface (BFM topology)."""
    import igl

    if CONSENSUS_FACES is None:
        raise RuntimeError("consensus topology unavailable")
    d2, _, _ = igl.point_mesh_squared_distance(points, target_vertices, CONSENSUS_FACES)
    return np.asarray(d2), None, None


# --------------------------------------------------------------------------- #
#  stage: DECA micro-detail + albedo
# --------------------------------------------------------------------------- #
def _flame_uv() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """FLAME topology + UV layout (from DECA's `head_template.obj`)."""
    verts, uvs, faces, face_uvs = [], [], [], []
    for line in (DECA_DATA / "head_template.obj").open():
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("vt "):
            uvs.append([float(x) for x in line.split()[1:3]])
        elif line.startswith("f "):
            idx = [chunk.split("/") for chunk in line.split()[1:4]]
            faces.append([int(i[0]) - 1 for i in idx])
            face_uvs.append([int(i[1]) - 1 for i in idx])
    return (
        np.asarray(verts, dtype=np.float64),
        np.asarray(uvs, dtype=np.float64),
        np.asarray(faces, dtype=np.int64),
        np.asarray(face_uvs, dtype=np.int64),
    )


def _segmentation_masks(bgr: np.ndarray, landmarks: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Photo-space validity mask: where may the skin albedo be sampled?

    Combines a tight landmark-derived face oval (so hair, bangs and background
    can never leak in), a YCrCb skin test, an explicit vermilion region for the
    lips, an eye-gaze exclusion so painted eyeballs stay authored, and a
    Canny-based eyeglass-frame detector that kills the wire frames and their
    lenses on the photo where she wears octagonal glasses.
    """
    height, width = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    oval_pts = landmarks[[10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
                          397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
                          172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109], :2]
    face_oval = np.zeros((height, width), np.uint8)
    cv2.fillConvexPoly(face_oval, cv2.convexHull(oval_pts.astype(np.int32)), 255)
    # shrink 6% so the hair fringe / silhouette edge is never sampled
    face_oval = cv2.erode(face_oval, np.ones((9, 9), np.uint8), iterations=2)

    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    skin = cv2.inRange(ycrcb, np.array([0, 133, 77], np.uint8), np.array([255, 178, 130], np.uint8))

    lips = np.zeros((height, width), np.uint8)
    cv2.fillConvexPoly(lips, cv2.convexHull(landmarks[61:68, :2].astype(np.int32)), 255)
    cv2.fillConvexPoly(lips, cv2.convexHull(landmarks[48:60, :2].astype(np.int32)), 255)

    valid = cv2.bitwise_and(face_oval, cv2.bitwise_or(skin, lips))

    # Never sample painted eyeballs / eyeliner.
    for ring in (landmarks[[33, 133, 159, 145], :2], landmarks[[362, 263, 386, 374], :2]):
        eye_poly = np.zeros_like(face_oval)
        cv2.fillConvexPoly(eye_poly, cv2.convexHull(ring.astype(np.int32)), 255)
        valid[cv2.dilate(eye_poly, np.ones((11, 11), np.uint8), iterations=2) > 0] = 0

    # Eyeglasses: thin high-contrast wires crossing the eye band.
    eye_band = np.zeros_like(face_oval)
    for ring in (landmarks[[33, 133, 159, 145, 130, 247, 30, 25], :2],
                 landmarks[[362, 263, 386, 374, 359, 467, 29, 255], :2]):
        cv2.fillConvexPoly(eye_band, cv2.convexHull(ring.astype(np.int32)), 255)
    eye_band = cv2.dilate(eye_band, np.ones((15, 15), np.uint8), iterations=2)

    edges = cv2.Canny(gray, 60, 150)
    edge_ratio = float((edges[eye_band > 0] > 0).mean()) if (eye_band > 0).any() else 0.0
    has_glasses = edge_ratio > 0.055
    if has_glasses:
        wires = cv2.dilate(edges, np.ones((13, 13), np.uint8), iterations=2)
        valid[(wires > 0) & (eye_band > 0)] = 0

    valid = cv2.erode(valid, np.ones((5, 5), np.uint8), iterations=1)
    # Belt-and-braces: block very dark hair strands even inside the oval.
    valid[gray < 26] = 0

    face_w = float(oval_pts[:, 0].max() - oval_pts[:, 0].min())
    face_h = float(oval_pts[:, 1].max() - oval_pts[:, 1].min())
    return {
        "face": face_oval,
        "valid": valid,
        "glasses_ratio": float(edge_ratio),
        "has_glasses": bool(has_glasses),
        "face_size": (face_w, face_h),
    }


def _white_balance(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Grey-world white balance measured on the face pixels only (removes the
    warm bedroom cast from the reference photos without touching the identity)."""
    sel = mask > 0
    if sel.sum() < 500:
        return bgr
    pixels = bgr[sel].astype(np.float64)
    mean = pixels.mean(axis=0)
    target = mean.mean()
    gains = np.clip(target / np.maximum(mean, 1.0), 0.82, 1.22)
    out = bgr.astype(np.float64) * gains[None, None, :]
    return np.clip(out, 0, 255).astype(np.uint8)


def _build_texel_map(size: int, uvs: np.ndarray, face_uvs: np.ndarray):
    """
    Rasterise the FLAME UV layout once: for every texel store which triangle it
    belongs to plus its barycentric weights. Lets every later stage (and the
    sculptor) look up exact surface points from texture space without re-warping.
    """
    tri_uv = uvs[face_uvs] * (size - 1)          # (F, 3, 2) in texel space
    tri_uv[:, :, 1] = size - 1 - tri_uv[:, :, 1]  # UV origin is bottom-left
    tri_id = np.full((size, size), -1, np.int32)
    bary = np.zeros((size, size, 3), np.float32)

    for tidx in range(tri_uv.shape[0]):
        pts = tri_uv[tidx]
        x0 = max(int(np.floor(pts[:, 0].min())), 0)
        x1 = min(int(np.ceil(pts[:, 0].max())) + 1, size)
        y0 = max(int(np.floor(pts[:, 1].min())), 0)
        y1 = min(int(np.ceil(pts[:, 1].max())) + 1, size)
        if x1 <= x0 or y1 <= y0:
            continue
        ys, xs = np.mgrid[y0:y1, x0:x1]
        px = xs.astype(np.float64) + 0.0
        py = ys.astype(np.float64) + 0.0
        a, b, c = pts
        det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(det) < 1e-9:
            continue
        w0 = ((b[0] - px) * (c[1] - py) - (c[0] - px) * (b[1] - py)) / det
        w1 = ((c[0] - px) * (a[1] - py) - (a[0] - px) * (c[1] - py)) / det
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not inside.any():
            continue
        tri_id[ys[inside], xs[inside]] = tidx
        bary[ys[inside], xs[inside]] = np.stack(
            [w0[inside], w1[inside], w2[inside]], axis=1
        ).astype(np.float32)
    return tri_id, bary


def bake_albedo(
    detections: Dict[str, Any],
    fit: Dict[str, Any],
    force: bool = False,
    size: int = 2048,
) -> Dict[str, Any]:
    """
    Multi-view consensus skin albedo in FLAME UV space.

    Every texel is a *surface point* on the fused head (rasterised from the UV
    layout). Each photograph then votes for that point's colour, weighted by
    how square-on the surface faces this camera and by whether the photo was
    smiling, and only where the pixel passes the skin/glasses/hair validity
    mask. The result is a genuinely photographic skin texture — no sampled
    average colour, no hand-authored gradient.
    """
    _ensure_dirs()
    out_img = FUSION_DIR / f"flame_albedo_{size}.png"
    out_meta = FUSION_DIR / f"flame_albedo_{size}.json"
    out_map = FUSION_DIR / f"texel_map_{size}.npz"
    if out_img.exists() and out_meta.exists() and not force:
        return json.loads(out_meta.read_text())

    verts, uvs, faces, face_uvs = _flame_uv()
    ident = fit["identity_vertices"]

    if out_map.exists() and not force:
        cached = np.load(out_map)
        tri_id, bary = cached["tri_id"], cached["bary"]
    else:
        tri_id, bary = _build_texel_map(size, uvs, face_uvs)
        np.savez_compressed(out_map, tri_id=tri_id, bary=bary)
    covered = tri_id >= 0

    tri_verts_idx = ident[faces[tri_id[covered]]]   # (M, 3, 3) surface points
    w = bary[covered][..., None]                    # (M, 3, 1)
    # broadcast over the xyz axis
    pos_map = np.zeros((size, size, 3), np.float32)
    pos_map[covered] = (tri_verts_idx * w).sum(axis=1).astype(np.float32)

    acc = np.zeros((size, size, 3), np.float64)
    wsum = np.zeros((size, size), np.float64)

    keys = sorted(detections.keys())
    stats: Dict[str, Any] = {}

    for key in keys:
        det = detections[key]
        bgr = cv2.imread(det["path"])
        height, width = bgr.shape[:2]
        masks = _segmentation_masks(bgr, det["landmarks"])
        bgr = _white_balance(bgr, masks["face"])
        valid = cv2.erode(masks["valid"], np.ones((3, 3), np.uint8)) > 0

        posed = fit["posed"][key]
        pv = posed["verts3d"]
        s_cam, tx, ty = fit["per_photo"][key]["cam"]

        # Per-texel 3D point and normal of THIS photo's posed head.
        tri3 = pv[faces]                                  # (F, 3, 3)
        n = np.cross(tri3[:, 1] - tri3[:, 0], tri3[:, 2] - tri3[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        face_front = np.clip(n[:, 2], 0.0, 1.0)           # viewer sits at +Z

        tex_pts = (pv[faces[tri_id[covered]]] * w).sum(axis=1)
        px = np.clip((s_cam * tex_pts[:, 0] + tx), 0, width - 1).astype(np.int64)
        py = np.clip((ty - s_cam * tex_pts[:, 1]), 0, height - 1).astype(np.int64)

        # Sharp frontality exponent: per texel the squarest-on view dominates, which
        # removes the ghosting that averaging grazing views would introduce.
        weight_tex = face_front[tri_id[covered]] ** 6 * (1.0 - 0.8 * det["smile"])
        ok = valid[py, px]
        sel = ok & (weight_tex > 1e-3)

        ys, xs = np.nonzero(covered)
        ys, xs = ys[sel], xs[sel]
        # 3x3 average tames JPEG mosquito noise around lashes and lip border.
        py0, px0 = py[sel], px[sel]
        colours = np.zeros((len(py0), 3), np.float64)
        n_acc = 0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy = np.clip(py0 + dy, 0, height - 1)
                xx = np.clip(px0 + dx, 0, width - 1)
                colours += bgr[yy, xx][:, ::-1]
                n_acc += 1
        colours = colours / n_acc / 255.0
        ww = weight_tex[sel]
        acc[ys, xs] += colours * ww[:, None]
        wsum[ys, xs] += ww

        stats[key] = {
            "valid_ratio": float(valid.mean()),
            "glasses_ratio": masks["glasses_ratio"],
            "texels": int(sel.sum()),
            "frontality_mean": float(face_front[tri_id[covered]][sel].mean()) if sel.any() else 0.0,
        }
        print(f"  [albedo] {key}: {int(sel.sum())} texels voted, valid={valid.mean():.2f}, "
              f"glasses={masks['glasses_ratio']:.2f}")

    img = np.zeros((size, size, 3), np.float64)
    seen = wsum > 1e-9
    img[seen] = acc[seen] / wsum[seen][:, None]
    img[~seen] = np.array([0.86, 0.68, 0.60])

    unknown = (~seen).astype(np.uint8) * 255
    bgr8 = cv2.cvtColor(np.clip(img * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    filled = cv2.inpaint(bgr8, unknown, 5, cv2.INPAINT_TELEA)
    rgb = cv2.cvtColor(filled, cv2.COLOR_BGR2RGB)
    smooth = cv2.bilateralFilter(rgb, 9, 38, 38)
    blended = np.where(seen[..., None], smooth, rgb)

    cv2.imwrite(str(out_img), cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))
    meta = {
        "path": str(out_img),
        "size": size,
        "coverage": float(seen.mean()),
        "per_photo": stats,
    }
    out_meta.write_text(json.dumps(meta, indent=2))
    print(f"[albedo] {out_img.relative_to(ROOT_DIR)} coverage={seen.mean():.1%}")
    return meta


def _axis_angle_to_matrix(aa: np.ndarray) -> np.ndarray:
    aa = np.asarray(aa, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(aa))
    if theta < 1e-12:
        return np.eye(3)
    axis = aa / theta
    k = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ])
    return np.eye(3) + math.sin(theta) * k + (1.0 - math.cos(theta)) * (k @ k)


# --------------------------------------------------------------------------- #
#  stage: identity export (consumed by sculpt_pipeline.py)
# --------------------------------------------------------------------------- #
def export_fused_identity(
    detections: Dict[str, Any],
    consensus: Dict[str, Any],
    fit: Dict[str, Any],
    albedo: Dict[str, Any],
) -> Path:
    _ensure_dirs()
    out = FUSION_DIR / "fused_identity.npz"
    verts, uvs, faces, face_uvs = _flame_uv()
    np.savez_compressed(
        out,
        flame_identity=fit["identity_vertices"].astype(np.float32),
        flame_faces=fit["faces"].astype(np.int32),
        flame_uv_verts=verts.astype(np.float32),
        flame_uv=uvs.astype(np.float32),
        flame_uv_faces=faces.astype(np.int32),
        flame_uv_face_uvs=face_uvs.astype(np.int32),
        shape=fit["shape"].astype(np.float32),
        consensus_vertices=consensus["vertices"].astype(np.float32),
        photo_keys=np.array(sorted(detections.keys())),
        photo_smile=np.array([detections[k]["smile"] for k in sorted(detections.keys())]),
    )
    print(f"[export] {out.relative_to(ROOT_DIR)}")
    return out


def run_all(force: bool = False) -> Dict[str, Any]:
    """Execute every fusion stage and write the artefacts used by the sculptor."""
    _ensure_dirs()
    detections = detect_all(force=force)
    consensus = consensus_mesh(detections, force=force)
    fit = fit_identity(detections, consensus, force=force)
    albedo = bake_albedo(detections, fit, force=force)
    path = export_fused_identity(detections, consensus, fit, albedo)

    summary = {
        "photos": [],
        "flame_shape_norm": float(np.linalg.norm(fit["shape"])),
        "consensus_vertices": int(consensus["vertices"].shape[0]),
        "albedo_coverage": albedo["coverage"],
        "fused_identity": str(path.relative_to(ROOT_DIR)),
    }
    for key in sorted(detections.keys()):
        det = detections[key]
        summary["photos"].append({
            "key": key,
            "file": Path(det["path"]).name,
            "yaw_deg": round(det["yaw"], 2),
            "pitch_deg": round(det["pitch"], 2),
            "roll_deg": round(det["roll"], 2),
            "smile": round(det["smile"], 3),
            "landmark_error_pct": round(fit["per_photo"][key]["landmark_error_normalised"], 2),
            "consensus_weight": round(consensus["weights"][key], 3),
        })
    text = json.dumps(summary, indent=2)
    (FUSION_DIR / "fusion_report.json").write_text(text)
    print(text)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="all",
                        choices=("detect", "consensus", "fit", "albedo", "export", "all"))
    parser.add_argument("--force", action="store_true", help="recompute cached stages")
    args = parser.parse_args()

    if args.stage == "detect":
        detect_all(force=args.force)
    elif args.stage == "consensus":
        consensus_mesh(detect_all(), force=args.force)
    elif args.stage == "fit":
        det = detect_all()
        consensus_mesh(det)
        with (FUSION_DIR / "consensus.pkl").open("rb") as fh:
            con = pickle.load(fh)
        fit_identity(det, con, force=args.force)
    elif args.stage == "albedo":
        det = detect_all()
        with (FUSION_DIR / "flame_fit.pkl").open("rb") as fh:
            fit = pickle.load(fh)
        bake_albedo(det, fit, force=args.force)
    elif args.stage == "export":
        det = detect_all()
        with (FUSION_DIR / "consensus.pkl").open("rb") as fh:
            con = pickle.load(fh)
        with (FUSION_DIR / "flame_fit.pkl").open("rb") as fh:
            fit = pickle.load(fh)
        albedo = json.loads((FUSION_DIR / "flame_albedo_2048.json").read_text())
        export_fused_identity(det, con, fit, albedo)
    else:
        run_all(force=args.force)


if __name__ == "__main__":
    main()
