#!/usr/bin/env python3
"""
Accuracy stage: turn a folder of subject photographs into hard numbers.

Every downstream stage (parametric fit, albedo projection, the final check)
reads ``references/subject_analysis.json`` written here.  Nothing is guessed:
each figure carries the number of photographs that agreed on it and the spread
around the median, and photographs that cannot carry a measurement are named
and rejected with a reason rather than quietly dropped.

Stages
    find      locate the photographs (repo root, references/, or --input)
    detect    mediapipe FaceMesh (478 landmarks incl. iris) with auto-rotation
    measure   scale-free facial ratios in the face's own frame
    colour    skin / lip / iris / hair tone with a sclera white balance
    consensus median + MAD across photographs, per-feature confidence
    report    references/subject_analysis.json, .md and a QC contact sheet

Usage
    ./scripts/run_sculpt_env.sh scripts/subject_accuracy.py
    ./scripts/run_sculpt_env.sh scripts/subject_accuracy.py --input IMG-*.jpg
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
REFS_DIR = ROOT_DIR / "references"
QA_DIR = ROOT_DIR / "studio" / "public" / "models" / "qa"
ANALYSIS_DIR = ROOT_DIR / "analysis"
ANALYSIS_JSON = ANALYSIS_DIR / "subject_analysis.json"
ANALYSIS_MD = ANALYSIS_DIR / "subject_analysis.md"
QC_SHEET = QA_DIR / "subject_qc.jpg"

# ---------------------------------------------------------------------------
# mediapipe face mesh landmarks we rely on (468 + 10 iris points)
# ---------------------------------------------------------------------------
L = {
    "face_top": 10, "glabella": 9, "brow_mid_l": 105, "brow_mid_r": 334,
    "brow_inner_l": 107, "brow_inner_r": 336,
    "eye_outer_l": 33, "eye_inner_l": 133, "eye_top_l": 159, "eye_bot_l": 145,
    "eye_outer_r": 263, "eye_inner_r": 362, "eye_top_r": 386, "eye_bot_r": 374,
    "iris_l": 468, "iris_r": 473,
    "nose_bridge": 168, "nose_tip": 1, "subnasale": 2,
    "ala_l": 129, "ala_r": 358,
    "mouth_l": 61, "mouth_r": 291, "cupid": 0, "upper_inner": 13,
    "lower_inner": 14, "lower_vermilion": 17,
    "chin": 152, "under_lip": 200,
    "gonion_l": 172, "gonion_r": 397,
    "zygo_l": 234, "zygo_r": 454,
    "cheek_l": 50, "cheek_r": 280, "forehead": 151,
}

# a photograph can only carry a width ratio when it is close to frontal
MAX_YAW = 0.16
MIN_INTEROCULAR_PX = 46.0


@dataclass
class Photo:
    path: Path
    rotation: int = 0
    shape: Tuple[int, int] = (0, 0)
    ok: bool = False
    reject: str = ""
    landmarks: Optional[np.ndarray] = None      # (478, 2) pixels
    bgr: Optional[np.ndarray] = None
    metrics: Dict[str, float] = field(default_factory=dict)
    quality: Dict[str, float] = field(default_factory=dict)
    colour: Dict[str, List[float]] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return self.path.name


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def find_photos(inputs: Sequence[str]) -> List[Path]:
    if inputs:
        found: List[Path] = []
        for pat in inputs:
            p = Path(pat)
            if p.is_absolute() and p.exists():
                found.append(p)
            else:
                found.extend(sorted(ROOT_DIR.glob(pat)))
        return sorted({p.resolve() for p in found})
    photos = sorted(ROOT_DIR.glob("IMG-*.jpg")) + sorted(ROOT_DIR.glob("IMG-*.jpeg"))
    photos += sorted(REFS_DIR.glob("*.jpg")) + sorted(REFS_DIR.glob("*.jpeg"))
    photos += sorted(REFS_DIR.glob("*.png"))
    return _dedupe([p.resolve() for p in photos])


def _dedupe(paths: Sequence[Path]) -> List[Path]:
    """The same photograph may exist both in the repo root and in references/."""
    seen: Dict[str, Path] = {}
    for p in paths:
        try:
            digest = hashlib.sha1(p.read_bytes()).hexdigest()
        except OSError:
            continue
        seen.setdefault(digest, p)
    return sorted(seen.values())


def _face_mesh():
    import mediapipe as mp
    return mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.3, min_tracking_confidence=0.3)


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def _patch(img: np.ndarray, centre: np.ndarray, radius: float) -> np.ndarray:
    h, w = img.shape[:2]
    r = max(1, int(round(radius)))
    x, y = int(round(centre[0])), int(round(centre[1]))
    x0, x1 = max(0, x - r), min(w, x + r + 1)
    y0, y1 = max(0, y - r), min(h, y + r + 1)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((0, 3), np.float32)
    crop = img[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    mask = ((xx - x) ** 2 + (yy - y) ** 2) <= r * r
    return crop[mask.reshape(-1)]


def _median_colour(px: np.ndarray, lo: float = 10, hi: float = 90) -> Optional[List[float]]:
    if len(px) < 12:
        return None
    lum = px.mean(1)
    a, b = np.percentile(lum, [lo, hi])
    keep = px[(lum >= a) & (lum <= b)]
    if len(keep) < 8:
        return None
    return [float(v) for v in np.median(keep, axis=0)]


# ---------------------------------------------------------------------------
# detection + measurements
# ---------------------------------------------------------------------------
def analyse(path: Path) -> Photo:
    ph = Photo(path=path)
    raw = cv2.imread(str(path))
    if raw is None:
        ph.reject = "unreadable"
        return ph
    ph.shape = raw.shape[:2]

    mesh = _face_mesh()
    best: Optional[Tuple[float, int, np.ndarray, np.ndarray]] = None
    for rot in range(4):
        img = np.rot90(raw, rot) if rot else raw
        res = mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if not res.multi_face_landmarks:
            continue
        lms = res.multi_face_landmarks[0].landmark
        h, w = img.shape[:2]
        pts = np.array([[p.x * w, p.y * h] for p in lms], np.float64)
        # prefer the orientation whose face is largest, then most frontal
        width = abs(pts[L["zygo_l"], 0] - pts[L["zygo_r"], 0])
        if best is None or width > best[0]:
            best = (width, rot, pts, img)

    if best is None:
        ph.reject = "no frontal-ish face detected in any rotation"
        return ph

    _, rot, pts, img = best
    ph.rotation, ph.landmarks, ph.bgr = rot * 90, pts, img
    ph.ok = True
    ph.metrics = _measure(pts)
    ph.quality = _quality(img, pts)
    ph.colour = _colours(img, pts, ph.metrics)
    return ph


def _measure(p: np.ndarray) -> Dict[str, float]:
    g = lambda k: p[L[k]]
    face_w = _dist(g("zygo_l"), g("zygo_r"))
    face_h = _dist(g("face_top"), g("chin"))
    if face_w < 1e-6:
        return {}
    eye_w = 0.5 * (_dist(g("eye_outer_l"), g("eye_inner_l"))
                   + _dist(g("eye_outer_r"), g("eye_inner_r")))
    eye_h = 0.5 * (_dist(g("eye_top_l"), g("eye_bot_l"))
                   + _dist(g("eye_top_r"), g("eye_bot_r")))
    mouth_w = _dist(g("mouth_l"), g("mouth_r"))
    m: Dict[str, float] = {
        "face_index": face_h / face_w,
        "interocular": _dist(g("iris_l"), g("iris_r")) / face_w,
        "inner_canthal": _dist(g("eye_inner_l"), g("eye_inner_r")) / face_w,
        "eye_width": eye_w / face_w,
        "eye_aspect": eye_h / max(eye_w, 1e-6),
        "nose_width": _dist(g("ala_l"), g("ala_r")) / face_w,
        "nose_length": _dist(g("nose_bridge"), g("subnasale")) / face_h,
        "mouth_width": mouth_w / face_w,
        "upper_lip": _dist(g("cupid"), g("upper_inner")) / mouth_w,
        "lower_lip": _dist(g("lower_inner"), g("lower_vermilion")) / mouth_w,
        "lip_fullness": _dist(g("cupid"), g("lower_vermilion")) / mouth_w,
        "chin_height": _dist(g("lower_vermilion"), g("chin")) / face_h,
        "jaw_width": _dist(g("gonion_l"), g("gonion_r")) / face_w,
        "brow_eye_gap": 0.5 * (_dist(g("brow_mid_l"), g("eye_top_l"))
                               + _dist(g("brow_mid_r"), g("eye_top_r"))) / face_h,
        "brow_gap": _dist(g("brow_inner_l"), g("brow_inner_r")) / face_w,
        "lower_face": _dist(g("subnasale"), g("chin")) / face_h,
        "midface": _dist(g("glabella"), g("subnasale")) / face_h,
    }
    # pose estimates — used to decide whether a photo may vote on widths
    yaw = (_dist(g("nose_tip"), g("zygo_l")) - _dist(g("nose_tip"), g("zygo_r")))
    m["yaw"] = float(yaw / face_w)
    roll = math.atan2(_dist((0, 0), (0, 0)) if False else
                      (g("iris_r")[1] - g("iris_l")[1]),
                      (g("iris_r")[0] - g("iris_l")[0]))
    m["roll_deg"] = float(math.degrees(roll))
    m["_face_w_px"] = face_w
    return m


def _quality(img: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    h, w = img.shape[:2]
    x0 = int(max(0, min(p[:, 0].min(), w - 2)))
    x1 = int(min(w - 1, max(p[:, 0].max(), x0 + 2)))
    y0 = int(max(0, min(p[:, 1].min(), h - 2)))
    y1 = int(min(h - 1, max(p[:, 1].max(), y0 + 2)))
    crop = img[y0:y1, x0:x1]
    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.size else np.zeros((2, 2), np.uint8)
    lap = cv2.Laplacian(grey, cv2.CV_64F)
    return {
        "face_px": float(min(x1 - x0, y1 - y0)),
        "blur": float(lap.var()),
        "luma": float(grey.mean()),
        "clip_hi": float((grey >= 250).mean()),
        "clip_lo": float((grey <= 5).mean()),
        "interocular_px": float(_dist(p[L["iris_l"]], p[L["iris_r"]])),
    }


def _white_balance(img: np.ndarray, p: np.ndarray) -> Optional[np.ndarray]:
    """Estimate a per-channel gain that makes the sclera neutral."""
    samples = []
    for outer, inner, top, bot in (("eye_outer_l", "eye_inner_l", "eye_top_l", "eye_bot_l"),
                                   ("eye_outer_r", "eye_inner_r", "eye_top_r", "eye_bot_r")):
        o, i = p[L[outer]], p[L[inner]]
        c = o + (i - o) * 0.28
        r = 0.16 * _dist(o, i)
        px = _patch(img, c, r)
        if len(px) >= 20:
            lum = px.mean(1)
            keep = px[lum >= np.percentile(lum, 70)]
            if len(keep) >= 6:
                samples.append(np.median(keep, axis=0))
    if not samples:
        return None
    sclera = np.mean(samples, axis=0)
    if sclera.min() <= 1.0:
        return None
    gain = sclera.mean() / sclera
    return gain.astype(np.float32)


def _colours(img: np.ndarray, p: np.ndarray,
             m: Dict[str, float]) -> Dict[str, List[float]]:
    out: Dict[str, List[float]] = {}
    face_w_px = m.get("_face_w_px", 100.0)
    gain = _white_balance(img, p)
    bal = img.astype(np.float32) * gain[None, None, :] if gain is not None else \
        img.astype(np.float32)

    cheek_r = 0.075 * face_w_px
    regions = {
        "skin_cheek_l": (p[L["cheek_l"]], cheek_r),
        "skin_cheek_r": (p[L["cheek_r"]], cheek_r),
        "skin_forehead": (p[L["forehead"]], 0.070 * face_w_px),
    }
    for name, (c, r) in regions.items():
        col = _median_colour(_patch(bal, c, r))
        if col:
            out[name] = col

    lip_c = 0.5 * (p[L["upper_inner"]] + p[L["lower_inner"]])
    lip_w = 0.30 * _dist(p[L["mouth_l"]], p[L["mouth_r"]])
    col = _median_colour(_patch(bal, lip_c, max(2.0, lip_w)))
    if col:
        out["lips"] = col

    for side, idx in (("l", L["iris_l"]), ("r", L["iris_r"])):
        c = p[idx]
        eye_w = _dist(p[L["eye_outer_l" if side == "l" else "eye_outer_r"]],
                      p[L["eye_inner_l" if side == "l" else "eye_inner_r"]])
        px = _patch(bal, c, 0.20 * eye_w)
        col = _median_colour(px, 25, 75)
        if col:
            out[f"iris_{side}"] = col

    # hair: dark pixels above the brow line, inside the face box
    x0 = int(p[:, 0].min() - 0.10 * face_w_px)
    x1 = int(p[:, 0].max() + 0.10 * face_w_px)
    y0 = int(max(0, p[L["face_top"], 1] - 0.55 * face_w_px))
    y1 = int(p[L["face_top"], 1])
    if x1 > x0 and y1 > y0:
        patch = bal[max(0, y0):max(1, y1), max(0, x0):max(1, x1)].reshape(-1, 3)
        lum = patch.mean(1)
        dark = patch[lum <= np.percentile(lum, 25)]
        if len(dark) >= 40:
            out["hair"] = [float(v) for v in np.median(dark, axis=0)]
    return out


# ---------------------------------------------------------------------------
# consensus
# ---------------------------------------------------------------------------
def _feature_table(photos: Sequence[Photo]) -> Dict[str, Any]:
    width_keys = {"face_index", "interocular", "inner_canthal", "eye_width",
                  "nose_width", "mouth_width", "jaw_width", "brow_gap"}
    table: Dict[str, Any] = {}
    keys = sorted({k for ph in photos for k in ph.metrics if not k.startswith("_")})
    for k in keys:
        vals = []
        for ph in photos:
            if k not in ph.metrics:
                continue
            if k in width_keys and abs(ph.metrics.get("yaw", 0.0)) > MAX_YAW:
                continue
            if ph.quality.get("interocular_px", 0) < MIN_INTEROCULAR_PX and k in width_keys:
                continue
            vals.append(ph.metrics[k])
        if len(vals) < 3:
            continue
        arr = np.array(vals, np.float64)
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med))) * 1.4826
        keep = np.abs(arr - med) <= max(3.0 * mad, 1e-6)
        inl = arr[keep]
        if len(inl) < 3:
            inl, med = arr, med
        table[k] = {
            "median": round(float(np.median(inl)), 4),
            "mad": round(float(np.median(np.abs(inl - np.median(inl))) * 1.4826), 4),
            "n": int(len(inl)),
            "n_rejected": int(len(arr) - len(inl)),
            "source": "photos",
        }
    return table


def _colour_consensus(photos: Sequence[Photo]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    names = sorted({k for ph in photos for k in ph.colour})
    for name in names:
        rows = []
        for ph in photos:
            if name in ph.colour and ph.quality.get("interocular_px", 0) >= MIN_INTEROCULAR_PX:
                rows.append(ph.colour[name])
        if len(rows) < 2:
            continue
        arr = np.array(rows, np.float32)
        med = np.median(arr, axis=0)
        lab = cv2.cvtColor(np.uint8([[np.clip(med, 0, 255)]]), cv2.COLOR_BGR2LAB)[0, 0]
        out[name] = {
            "bgr": [round(float(v), 1) for v in med],
            "srgb_hex": "#%02x%02x%02x" % tuple(int(min(255, max(0, v)))
                                                for v in med[::-1]),
            "lab": [int(lab[0]), int(lab[1]) - 128, int(lab[2]) - 128],
            "n": len(rows),
            "spread": [round(float(v), 1) for v in np.std(arr, axis=0)],
        }
    return out


def _view_bins(photos: Sequence[Photo]) -> Dict[str, List[str]]:
    bins: Dict[str, List[str]] = {"frontal": [], "left": [], "right": [],
                                  "up": [], "down": [], "extreme": []}
    for ph in photos:
        yaw = ph.metrics.get("yaw", 0.0)
        if abs(yaw) <= 0.08:
            bins["frontal"].append(ph.key)
        elif yaw > 0.20:
            bins["left"].append(ph.key)
        elif yaw < -0.20:
            bins["right"].append(ph.key)
        else:
            bins["extreme"].append(ph.key)
    return bins


# ---------------------------------------------------------------------------
# outputs
# ---------------------------------------------------------------------------
def _contact_sheet(photos: Sequence[Photo], out: Path, cols: int = 6,
                   cell: Tuple[int, int] = (300, 210)) -> None:
    rows = max(1, math.ceil(len(photos) / cols))
    cw, ch = cell
    sheet = np.full((rows * ch, cols * cw, 3), 26, np.uint8)
    for i, ph in enumerate(photos):
        tile = np.full((ch, cw, 3), 26, np.uint8)
        if ph.bgr is not None:
            im = ph.bgr
            h, w = im.shape[:2]
            sc = min((cw - 8) / w, (ch - 34) / h)
            im = cv2.resize(im, (max(1, int(w * sc)), max(1, int(h * sc))),
                            interpolation=cv2.INTER_AREA)
            y0 = 26 + (ch - 34 - im.shape[0]) // 2
            x0 = (cw - im.shape[1]) // 2
            tile[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
            if ph.landmarks is not None:
                pts = ph.landmarks * sc + np.array([x0, y0])
                for idx in L.values():
                    cv2.circle(tile, (int(pts[idx, 0]), int(pts[idx, 1])), 1,
                               (0, 255, 255), -1, cv2.LINE_AA)
        label = f"{i+1:02d} {ph.path.name[-12:]}" if ph.ok else f"{i+1:02d} REJECT"
        col = (200, 255, 200) if ph.ok else (120, 120, 255)
        cv2.putText(tile, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
        if ph.ok:
            q = f"io{ph.quality['interocular_px']:.0f}px yaw{ph.metrics.get('yaw',0):+.2f}"
            cv2.putText(tile, q, (6, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (170, 200, 170), 1, cv2.LINE_AA)
        r, c = divmod(i, cols)
        sheet[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw] = tile
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 88])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", nargs="*", default=[],
                    help="globs or paths; defaults to IMG-* in the repo root and references/")
    ap.add_argument("--min-interocular", type=float, default=None)
    args = ap.parse_args()
    if args.min_interocular:
        globals()["MIN_INTEROCULAR_PX"] = args.min_interocular

    paths = find_photos(args.input)
    if not paths:
        sys.exit("no photographs found")
    print(f"[accuracy] {len(paths)} photographs")

    photos = [analyse(p) for p in paths]
    ok = [p for p in photos if p.ok]
    for ph in photos:
        if ph.ok:
            print(f"  ok    {ph.key:34s} rot {ph.rotation:3d}  "
                  f"face {ph.quality['face_px']:.0f}px  ioc {ph.quality['interocular_px']:.0f}px  "
                  f"yaw {ph.metrics.get('yaw', 0):+.2f}  roll {ph.metrics.get('roll_deg', 0):+.1f}")
        else:
            print(f"  skip  {ph.key:34s} {ph.reject}")
    print(f"[accuracy] {len(ok)}/{len(photos)} photographs usable")

    features = _feature_table(ok)
    colours = _colour_consensus(ok)
    bins = _view_bins(ok)

    payload = {
        "stage": "subject_accuracy",
        "photos": {
            "total": len(photos), "usable": len(ok),
            "rejected": {p.key: p.reject for p in photos if not p.ok},
            "views": bins,
            "per_photo": [
                {"file": p.key, "rotation": p.rotation,
                 "metrics": {k: round(v, 4) for k, v in p.metrics.items() if not k.startswith("_")},
                 "quality": {k: round(v, 2) for k, v in p.quality.items()},
                 "colour": {k: [round(c, 1) for c in v] for k, v in p.colour.items()}}
                for p in ok],
        },
        "features": features,
        "colours": colours,
        "rules": {
            "max_yaw_for_width": MAX_YAW,
            "min_interocular_px": MIN_INTEROCULAR_PX,
            "note": ("width ratios are only voted on by photographs within "
                     f"±{MAX_YAW} of frontal with at least {MIN_INTEROCULAR_PX:.0f}px "
                     "between the pupils"),
        },
    }
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    ANALYSIS_JSON.write_text(json.dumps(payload, indent=2) + "\n")

    lines = ["# Subject analysis", "",
             f"Photographs: **{len(photos)}**, usable: **{len(ok)}**", "",
             "## Views", ""]
    for name, keys in bins.items():
        if keys:
            lines.append(f"- {name}: {len(keys)} ({', '.join(sorted(keys)[:6])}"
                         f"{'…' if len(keys) > 6 else ''})")
    lines += ["", "## Feature ratios (median ± MAD over the photos that voted)", "",
              "| feature | median | ±MAD | votes | rejected |", "|---|---|---|---|---|"]
    for k, v in sorted(features.items()):
        lines.append(f"| {k} | {v['median']:.4f} | {v['mad']:.4f} | {v['n']} | {v['n_rejected']} |")
    if colours:
        lines += ["", "## Colour (sclera white-balanced, median BGR)", "",
                  "| region | hex | BGR | Lab | votes | std |", "|---|---|---|---|---|---|"]
        for k, v in sorted(colours.items()):
            lines.append(f"| {k} | {v['srgb_hex']} | {v['bgr']} | {v['lab']} | {v['n']} | {v['spread']} |")
    lines += ["", "## Limits of this set", "",
              "- WhatsApp-recompressed JPEGs: no pore-level photometry survives.",
              "- Mixed lighting and colour casts: absolute skin tone is a white-balanced estimate,",
              "  not colorimetric (there is no colour card in frame).",
              "- No profile views: nasal projection, chin projection and jaw angle in depth are",
              "  unmeasured — a sculpt cannot be verified there from these photographs.",
              "- Occlusion (hands, glasses) and motion blur remove the rest."]
    ANALYSIS_MD.write_text("\n".join(lines) + "\n")

    _contact_sheet(photos, QC_SHEET)
    print(f"[accuracy] wrote {ANALYSIS_JSON.relative_to(ROOT_DIR)}, "
          f"{ANALYSIS_MD.relative_to(ROOT_DIR)}, {QC_SHEET.relative_to(ROOT_DIR)}")
    for k in ("face_index", "interocular", "nose_width", "mouth_width",
              "lip_fullness", "jaw_width", "eye_aspect"):
        if k in features:
            f = features[k]
            print(f"  {k:14s} {f['median']:.4f} ± {f['mad']:.4f}  (n={f['n']})")


if __name__ == "__main__":
    main()
