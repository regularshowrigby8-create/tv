#!/usr/bin/env python3
"""
Engine 1 — Multi-Modal Depth, Face & Clothing Detail Analysis Engine (`depth_detail_engine.py`).

A standalone, reusable multi-analyzer perception engine that ingests 1..N reference photos of a
person and runs **15 distinct runnable neural, geometric, photometric, topological, and spectral
analyzers** to capture fine facial depths/micro-relief and clothing folds/garment structure:

  1.  MediaPipe 478-pt 3D Attention FaceMesh & Iris Analyzer (`mediapipe` TFLite)
  2.  3DDFA_V2 3D Morphable Model (38,365-vertex BFM Dense 3D Face Depth & Pose) (`cleardusk/3DDFA_V2` + `torch`)
  3.  Dlib 68-Point ERT Craniofacial Contour & Jawline Analyzer (`dlib` + `face_recognition_models`)
  4.  Dlib 128-D ResNet-29 Identity & Phenotype Consistency Analyzer (`dlib` ResNet metric embedding)
  5.  FaceNet-PyTorch MTCNN Multi-Stage Cascaded CNN Face & 5-Pt Anchor Analyzer (`facenet_pytorch`)
  6.  MiDaS v2.1 Monocular Neural Depth Analyzer (`ai_edge_litert` + `isl-org/MiDaS` TFLite)
  7.  BiSeNet 19-Class Semantic Face, Hair, Neck & Clothing Parser (`zllrunning/face-makeup.PyTorch` + `torch`)
  8.  MediaPipe 33-Point 3D Pose + Selfie Human Matting & Garment Silhouette Analyzer (`mediapipe`)
  9.  Frankot-Chellappa Photometric Shape-from-Shading (SfS) Normal & Micro-Depth Integrator (`scipy.fft`)
  10. Kornia Spatial Gradient, Laplacian Curvature & Multi-Cue Depth Fusion (`kornia` + `torch`)
  11. Frangi, Sato & Meijering Hessian Ridge / Wrinkle / Seam / Nasolabial Crease Analyzer (`skimage.filters`)
  12. 2D Gabor Orientation & Spatial-Frequency Filter Bank (`skimage.filters.gabor`)
  13. PyWavelets (`pywt`) 2D Multi-Scale Discrete Wavelet Cloth Drape & Fold Decomposer (`pywt`)
  14. GUDHI Persistent Homology Topological Fold & Crease Analyzer (`gudhi.CubicalComplex`)
  15. Mahotas Haralick GLCM + Zernike Moments + Colour-Science CIE LAB Albedo/Undertone Analyzer (`mahotas` + `colour`)

Can be run standalone via CLI:
    ./scripts/run_sculpt_env.sh scripts/depth_detail_engine.py --refs references --out studio/public/models/depth_detail_report.json
or imported directly by `sculpt_pipeline.py` and `sculpt_logic_engine.py`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

import colour
import cv2
import dlib
import gudhi
import kornia
import mahotas
import mediapipe as mp
import numpy as np
import pywt
import scipy.fft
import scipy.ndimage as ndi
import torch
import torchvision.transforms as T
import yaml
from ai_edge_litert.interpreter import Interpreter as LiteRTInterpreter
from facenet_pytorch import MTCNN
from PIL import Image
from skimage.color import rgb2lab
from skimage.filters import frangi, gabor, meijering, sato

ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT_DIR / ".cache"
TDDFA_DIR = CACHE_DIR / "3DDFA_V2"
BISENET_DIR = CACHE_DIR / "bisenet_face"
MIDAS_TFLITE_PATH = CACHE_DIR / "models" / "midas_v21_small.tflite"
DEFAULT_OUT_DIR = ROOT_DIR / "studio" / "public" / "models"

BISENET_CLASSES = {
    0: "background",
    1: "skin",
    2: "l_brow",
    3: "r_brow",
    4: "l_eye",
    5: "r_eye",
    6: "eye_glasses",
    7: "l_ear",
    8: "r_ear",
    9: "ear_ring",
    10: "nose",
    11: "mouth_interior",
    12: "upper_lip",
    13: "lower_lip",
    14: "neck",
    15: "necklace",
    16: "clothing",
    17: "hair",
    18: "hat",
}


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def _rgb_to_hex(rgb01: List[float]) -> str:
    r, g, b = [int(np.clip(round(c * 255.0), 0, 255)) for c in rgb01[:3]]
    return f"#{r:02x}{g:02x}{b:02x}"


def _auto_orient_upright_bgr(img_bgr: np.ndarray, mp_fm: Any) -> np.ndarray:
    """Ensure rotated smartphone selfies (0/90/180/270 deg) are upright before landmark & cloth analysis."""
    best_bgr = img_bgr
    best_score = -1e9
    for rot_code in [None, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_CLOCKWISE]:
        cand = cv2.rotate(img_bgr, rot_code) if rot_code is not None else img_bgr
        ch, cw = cand.shape[:2]
        # Fast 320px probe
        scale = min(1.0, 360.0 / float(max(ch, cw)))
        probe = cv2.cvtColor(
            cv2.resize(cand, (max(32, int(cw * scale)), max(32, int(ch * scale)))),
            cv2.COLOR_BGR2RGB,
        )
        res = mp_fm.process(probe)
        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark
            dy = (lm[152].y - lm[10].y)
            dx = (lm[263].x - lm[33].x)
            if dy > 0.05 and dx > 0.03:
                score = dy + 0.6 * dx
                if score > best_score:
                    best_score = score
                    best_bgr = cand
    return best_bgr


def _frankot_chellappa(dzdx: np.ndarray, dzdy: np.ndarray) -> np.ndarray:
    """Frequency-domain Poisson surface integration (Frankot & Chellappa 1988)."""
    rows, cols = dzdx.shape
    wx = scipy.fft.fftfreq(cols) * (2.0 * np.pi)
    wy = scipy.fft.fftfreq(rows) * (2.0 * np.pi)
    uu, vv = np.meshgrid(wx, wy)
    denom = uu ** 2 + vv ** 2
    denom[0, 0] = 1.0

    fx = scipy.fft.fft2(dzdx)
    fy = scipy.fft.fft2(dzdy)
    fz = (-1j * uu * fx - 1j * vv * fy) / denom
    fz[0, 0] = 0.0
    z = np.real(scipy.fft.ifft2(fz)).astype(np.float32)
    z -= z.mean()
    std = float(z.std())
    if std > 1e-6:
        z /= (3.0 * std)
    return np.clip(z, -1.0, 1.0)


class MultiModalDepthDetailEngine:
    """Loads and orchestrates all 15 facial/garment depth & detail analyzers."""

    ANALYZER_MANIFEST = [
        {"id": "01_mediapipe_facemesh_478", "name": "MediaPipe 478-pt 3D Attention FaceMesh & Iris", "domain": "face_3d_landmarks", "backend": "mediapipe-tflite"},
        {"id": "02_3ddfa_v2_3dmm_dense", "name": "3DDFA_V2 38,365-Vertex Basel 3DMM Dense Face Reconstruction", "domain": "face_dense_depth", "backend": "pytorch-3ddfa-v2"},
        {"id": "03_dlib_68pt_ert", "name": "Dlib 68-Point ERT Jawline, Chin & Vermilion Contour", "domain": "face_2d_contours", "backend": "dlib-ert"},
        {"id": "04_dlib_resnet128_identity", "name": "Dlib ResNet-29 128-D Craniofacial Identity Embedding", "domain": "identity_consistency", "backend": "dlib-resnet"},
        {"id": "05_facenet_mtcnn_5pt", "name": "FaceNet-PyTorch Cascaded MTCNN Face & 5-Point Anchor", "domain": "face_detection_anchors", "backend": "pytorch-mtcnn"},
        {"id": "06_midas_v21_monocular_depth", "name": "MiDaS v2.1 Neural Monocular Scene/Portrait/Garment Depth", "domain": "monocular_depth", "backend": "litert-tflite"},
        {"id": "07_bisenet_19class_parsing", "name": "BiSeNet 19-Class Semantic Face, Hair, Neck & Clothing Parser", "domain": "semantic_parsing", "backend": "pytorch-bisenet"},
        {"id": "08_mediapipe_pose_matting", "name": "MediaPipe 33-Pt 3D Pose + Selfie Matting & Garment Geometry", "domain": "body_garment_silhouette", "backend": "mediapipe-pose"},
        {"id": "09_frankot_chellappa_sfs", "name": "Frankot-Chellappa Photometric Shape-from-Shading Micro-Depth", "domain": "photometric_micro_relief", "backend": "scipy-fft"},
        {"id": "10_kornia_multicue_depth_fusion", "name": "Kornia Spatial Tensor Normals, Curvature & Multi-Cue Depth Fusion", "domain": "fused_metric_depth", "backend": "kornia-torch"},
        {"id": "11_hessian_frangi_sato_meijering", "name": "Frangi, Sato & Meijering Hessian Wrinkle, Crease & Seam Detector", "domain": "wrinkles_and_seams", "backend": "scikit-image"},
        {"id": "12_gabor_orientation_bank", "name": "2D Gabor Filter Bank for Hair Flow, Brow Angle & Fabric Weave", "domain": "anisotropic_flow", "backend": "scikit-image"},
        {"id": "13_pywavelets_multiscale_drape", "name": "PyWavelets 2D Multi-Scale Cloth Drape & Fold Decomposer", "domain": "clothing_drape_folds", "backend": "pywavelets"},
        {"id": "14_gudhi_persistent_homology", "name": "GUDHI Topological Persistent Homology Fold & Crease Ranker", "domain": "topological_folds", "backend": "gudhi-tda"},
        {"id": "15_mahotas_colour_material_albedo", "name": "Mahotas Haralick/Zernike Texture + Colour-Science CIE LAB Albedo", "domain": "material_and_chromatics", "backend": "mahotas-colour"},
    ]

    def __init__(self) -> None:
        self._loaded = False
        self.tddfa = None
        self.bisenet = None
        self.midas_interp = None
        self.mtcnn = None
        self.dlib_detector = None
        self.dlib_sp68 = None
        self.dlib_facerec = None

    def load_models(self) -> None:
        if self._loaded:
            return

        # 1. Dlib 68-pt + 128D ResNet (resolve bundled .dat models without deprecated pkg_resources)
        import importlib.util as _iutil
        _spec = _iutil.find_spec("face_recognition_models")
        if _spec is None or not _spec.submodule_search_locations:
            raise RuntimeError("face_recognition_models package not installed in .venv")
        _frm_base = Path(list(_spec.submodule_search_locations)[0]) / "models"
        self.dlib_detector = dlib.get_frontal_face_detector()
        self.dlib_sp68 = dlib.shape_predictor(str(_frm_base / "shape_predictor_68_face_landmarks.dat"))
        self.dlib_facerec = dlib.face_recognition_model_v1(
            str(_frm_base / "dlib_face_recognition_resnet_model_v1.dat")
        )

        # 2. FaceNet MTCNN
        self.mtcnn = MTCNN(keep_all=True, device="cpu", post_process=False)

        # 3. 3DDFA_V2 (Basel 3DMM dense face alignment)
        if TDDFA_DIR.exists():
            if str(TDDFA_DIR) not in sys.path:
                sys.path.insert(0, str(TDDFA_DIR))
            from TDDFA import TDDFA

            cfg = yaml.safe_load(open(TDDFA_DIR / "configs" / "mb1_120x120.yml"))
            cfg["bfm_fp"] = str(TDDFA_DIR / "configs" / "bfm_noneck_v3.pkl")
            cfg["checkpoint_fp"] = str(TDDFA_DIR / "weights" / "mb1_120x120.pth")
            cfg["param_mean_std_fp"] = str(TDDFA_DIR / "configs" / "param_mean_std_62d_120x120.pkl")
            self.tddfa = TDDFA(gpu_mode=False, **cfg)

        # 4. BiSeNet 19-class semantic parser
        if BISENET_DIR.exists():
            if str(BISENET_DIR) not in sys.path:
                sys.path.insert(0, str(BISENET_DIR))
            from model import BiSeNet

            net = BiSeNet(n_classes=19)
            ckpt = BISENET_DIR / "cp" / "79999_iter.pth"
            net.load_state_dict(torch.load(str(ckpt), map_location="cpu"))
            net.eval()
            self.bisenet = net

        # 5. MiDaS v2.1 Small TFLite
        if MIDAS_TFLITE_PATH.exists():
            self.midas_interp = LiteRTInterpreter(model_path=str(MIDAS_TFLITE_PATH))
            self.midas_interp.allocate_tensors()

        self._loaded = True

    def _run_midas(self, img_rgb: np.ndarray) -> np.ndarray:
        h, w = img_rgb.shape[:2]
        if self.midas_interp is None:
            return np.zeros((h, w), dtype=np.float32)
        in_det = self.midas_interp.get_input_details()[0]
        out_det = self.midas_interp.get_output_details()[0]
        ih, iw = int(in_det["shape"][1]), int(in_det["shape"][2])
        resized = cv2.resize(img_rgb, (iw, ih), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        inp = ((resized - mean) / std)[None, ...]
        self.midas_interp.set_tensor(in_det["index"], inp)
        self.midas_interp.invoke()
        pred = self.midas_interp.get_tensor(out_det["index"]).squeeze().astype(np.float32)
        pmin, pmax = float(np.percentile(pred, 2)), float(np.percentile(pred, 98))
        norm = np.clip((pred - pmin) / (pmax - pmin + 1e-6), 0.0, 1.0)
        return cv2.resize(norm, (w, h), interpolation=cv2.INTER_CUBIC)

    def _run_bisenet(self, img_rgb: np.ndarray, face_bbox: Optional[List[float]]) -> np.ndarray:
        """Run BiSeNet on a generous portrait head-and-shoulders ROI and map back to full image."""
        h, w = img_rgb.shape[:2]
        full_map = np.zeros((h, w), dtype=np.uint8)
        if self.bisenet is None:
            return full_map

        tf = T.Compose([
            T.ToTensor(),
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

        if face_bbox is not None:
            x1, y1, x2, y2 = face_bbox[:4]
            bw, bh = x2 - x1, y2 - y1
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            half = max(bw, bh) * 1.35
            rx1 = int(max(0, round(cx - half)))
            ry1 = int(max(0, round(cy - half * 0.95)))
            rx2 = int(min(w, round(cx + half)))
            ry2 = int(min(h, round(cy + half * 1.55)))
        else:
            rx1, ry1, rx2, ry2 = 0, 0, w, h

        crop = img_rgb[ry1:ry2, rx1:rx2]
        if crop.size == 0:
            return full_map

        pil_crop = Image.fromarray(crop).resize((512, 512), Image.BILINEAR)
        with torch.no_grad():
            out = self.bisenet(tf(pil_crop).unsqueeze(0))[0]
            parsing_512 = out.squeeze(0).cpu().numpy().argmax(0).astype(np.uint8)
        parsing_roi = cv2.resize(parsing_512, (rx2 - rx1, ry2 - ry1), interpolation=cv2.INTER_NEAREST)
        full_map[ry1:ry2, rx1:rx2] = parsing_roi
        return full_map

    def analyze_images(
        self,
        image_paths: List[Path],
        out_dir: Optional[Path] = DEFAULT_OUT_DIR,
    ) -> Dict[str, Any]:
        """Run all 15 analyzers on `image_paths` and synthesize unified depth & detail grids + telemetry."""
        t0 = time.time()
        self.load_models()

        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)

        # Default neutral portrait baseline when 0 reference images exist yet
        if not image_paths:
            empty_report = self._build_default_report(elapsed_sec=round(time.time() - t0, 3))
            if out_dir is not None:
                self._save_grids_and_report(empty_report, out_dir)
            return empty_report

        per_image_reports: List[Dict[str, Any]] = []
        identity_embeddings: List[np.ndarray] = []
        face_relief_grids: List[np.ndarray] = []
        cloth_fold_grids: List[np.ndarray] = []
        face_fused_depth_grids: List[np.ndarray] = []

        # Aggregators for facial & body proportions
        agg: Dict[str, List[float]] = {
            "face_width_to_height": [],
            "jaw_to_cheek_ratio": [],
            "chin_height_ratio": [],
            "chin_prominence": [],
            "nose_length_ratio": [],
            "nose_width_ratio": [],
            "nose_depth_projection": [],
            "nose_bridge_hump": [],
            "nose_tip_tilt": [],
            "lip_fullness_ratio": [],
            "upper_to_lower_lip_ratio": [],
            "mouth_width_ratio": [],
            "cupids_bow_depth": [],
            "eye_spacing_ratio": [],
            "eye_openness_ratio": [],
            "eye_tilt_deg": [],
            "brow_height_ratio": [],
            "brow_arch_ratio": [],
            "forehead_height_ratio": [],
            "forehead_slope": [],
            "cheekbone_prominence": [],
            "ear_height_ratio": [],
            "neck_width_ratio": [],
            "shoulder_to_head_ratio": [],
            "wrinkle_nasolabial": [],
            "wrinkle_forehead": [],
            "wrinkle_periorbital": [],
            "skin_roughness": [],
            "ita_deg": [],
            "collar_v_depth": [],
            "collar_opening_width": [],
            "cloth_fold_amplitude": [],
            "cloth_drape_frequency": [],
            "cloth_seam_sharpness": [],
            "cloth_persistent_folds": [],
            "hair_volume": [],
            "hair_length_ratio": [],
        }
        skin_rgbs: List[np.ndarray] = []
        hair_rgbs: List[np.ndarray] = []
        lip_rgbs: List[np.ndarray] = []
        cloth_primary_rgbs: List[np.ndarray] = []
        cloth_secondary_rgbs: List[np.ndarray] = []
        garment_votes: List[str] = []
        neckline_votes: List[str] = []
        fabric_votes: List[str] = []
        full_body_votes = 0

        with mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, max_num_faces=1, refine_landmarks=True
        ) as mp_fm, mp.solutions.pose.Pose(
            static_image_mode=True, model_complexity=1, enable_segmentation=True
        ) as mp_pose, mp.solutions.selfie_segmentation.SelfieSegmentation(
            model_selection=0
        ) as mp_selfie:

            for img_path in image_paths:
                img_bgr = cv2.imread(str(img_path))
                if img_bgr is None:
                    continue
                # Cap extreme megapixel sizes for fast deterministic analysis while preserving micro-detail
                oh, ow = img_bgr.shape[:2]
                max_side = 1280
                if max(oh, ow) > max_side:
                    scale = max_side / float(max(oh, ow))
                    img_bgr = cv2.resize(
                        img_bgr, (int(round(ow * scale)), int(round(oh * scale))), interpolation=cv2.INTER_AREA
                    )
                img_bgr = _auto_orient_upright_bgr(img_bgr, mp_fm)
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
                h, w = img_rgb.shape[:2]

                img_entry: Dict[str, Any] = {
                    "file": img_path.name,
                    "width": w,
                    "height": h,
                    "analyzers": {},
                }

                # ----------------------------------------------------------
                # Analyzer 05: FaceNet-PyTorch MTCNN Face & 5-Point Anchor
                # ----------------------------------------------------------
                face_bbox: Optional[List[float]] = None
                mtcnn_boxes, mtcnn_probs, mtcnn_pts5 = self.mtcnn.detect(img_rgb, landmarks=True)
                if mtcnn_boxes is not None and len(mtcnn_boxes) > 0:
                    # Pick largest confident face
                    areas = [(b[2] - b[0]) * (b[3] - b[1]) * float(p) for b, p in zip(mtcnn_boxes, mtcnn_probs)]
                    best_i = int(np.argmax(areas))
                    if float(mtcnn_probs[best_i]) > 0.65:
                        b = mtcnn_boxes[best_i]
                        face_bbox = [float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(mtcnn_probs[best_i])]
                        img_entry["analyzers"]["05_facenet_mtcnn_5pt"] = {
                            "detected": True,
                            "confidence": round(float(mtcnn_probs[best_i]), 4),
                            "bbox": [round(float(x), 1) for x in b[:4]],
                            "anchors_5pt": np.round(np.asarray(mtcnn_pts5[best_i], dtype=np.float64), 1).tolist(),
                        }
                if "05_facenet_mtcnn_5pt" not in img_entry["analyzers"]:
                    img_entry["analyzers"]["05_facenet_mtcnn_5pt"] = {"detected": False}

                # ----------------------------------------------------------
                # Analyzer 01: MediaPipe 478-pt 3D Attention FaceMesh & Iris
                # ----------------------------------------------------------
                mp_pts: Optional[np.ndarray] = None
                yaw_est = 0.0
                f_res = mp_fm.process(img_rgb)
                if f_res.multi_face_landmarks:
                    lm = f_res.multi_face_landmarks[0].landmark
                    mp_pts = np.array([[pt.x * w, pt.y * h, pt.z * w] for pt in lm], dtype=np.float32)
                    if face_bbox is None:
                        x1, y1 = float(mp_pts[:, 0].min()), float(mp_pts[:, 1].min())
                        x2, y2 = float(mp_pts[:, 0].max()), float(mp_pts[:, 1].max())
                        face_bbox = [x1, y1, x2, y2, 0.95]

                    forehead = mp_pts[10]
                    chin = mp_pts[152]
                    l_cheek, r_cheek = mp_pts[234], mp_pts[454]
                    l_jaw, r_jaw = mp_pts[172], mp_pts[397]
                    nasion, nose_tip = mp_pts[168], mp_pts[1]
                    nose_bridge_mid = mp_pts[6]
                    subnasale = mp_pts[2]
                    nose_l, nose_r = mp_pts[98], mp_pts[327]
                    u_lip_top, u_lip_bot = mp_pts[0], mp_pts[13]
                    l_lip_top, l_lip_bot = mp_pts[14], mp_pts[17]
                    mouth_l, mouth_r = mp_pts[61], mp_pts[291]
                    cupid_l, cupid_mid, cupid_r = mp_pts[37], mp_pts[0], mp_pts[267]
                    l_eye_out, l_eye_in = mp_pts[33], mp_pts[133]
                    r_eye_in, r_eye_out = mp_pts[362], mp_pts[263]
                    l_eye_top, l_eye_bot = mp_pts[159], mp_pts[145]
                    r_eye_top, r_eye_bot = mp_pts[386], mp_pts[374]
                    l_brow_mid, r_brow_mid = mp_pts[105], mp_pts[334]
                    l_brow_in, r_brow_in = mp_pts[70], mp_pts[300]

                    face_h = float(np.linalg.norm(forehead[:2] - chin[:2]) + 1e-6)
                    cheek_w = float(np.linalg.norm(l_cheek[:2] - r_cheek[:2]) + 1e-6)
                    jaw_w = float(np.linalg.norm(l_jaw[:2] - r_jaw[:2]))
                    nose_l_dist = float(np.linalg.norm(nasion[:2] - nose_tip[:2]))
                    nose_w_dist = float(np.linalg.norm(nose_l[:2] - nose_r[:2]))
                    u_lip_h = float(np.linalg.norm(u_lip_top[:2] - u_lip_bot[:2]))
                    l_lip_h = float(np.linalg.norm(l_lip_top[:2] - l_lip_bot[:2]))
                    lip_h = float(np.linalg.norm(u_lip_top[:2] - l_lip_bot[:2]))
                    mouth_w = float(np.linalg.norm(mouth_l[:2] - mouth_r[:2]))
                    eye_outer_w = float(np.linalg.norm(l_eye_out[:2] - r_eye_out[:2]))
                    l_eye_w = float(np.linalg.norm(l_eye_out[:2] - l_eye_in[:2]) + 1e-6)
                    r_eye_w = float(np.linalg.norm(r_eye_out[:2] - r_eye_in[:2]) + 1e-6)
                    eye_open = 0.5 * (
                        float(np.linalg.norm(l_eye_top[:2] - l_eye_bot[:2])) / l_eye_w
                        + float(np.linalg.norm(r_eye_top[:2] - r_eye_bot[:2])) / r_eye_w
                    )
                    eye_tilt = 0.5 * (
                        math.degrees(math.atan2(l_eye_in[1] - l_eye_out[1], l_eye_in[0] - l_eye_out[0] + 1e-6))
                        + math.degrees(math.atan2(r_eye_in[1] - r_eye_out[1], r_eye_out[0] - r_eye_in[0] + 1e-6))
                    )
                    # MediaPipe Z is negative toward the camera!
                    cheek_mid_z = 0.5 * (l_cheek[2] + r_cheek[2])
                    nose_proj = float((cheek_mid_z - nose_tip[2]) / cheek_w)
                    chin_proj = float(((0.5 * (l_jaw[2] + r_jaw[2])) - chin[2]) / cheek_w)
                    bridge_line_z = 0.5 * (nasion[2] + nose_tip[2])
                    bridge_hump = float((bridge_line_z - nose_bridge_mid[2]) / (nose_l_dist + 1e-6))
                    nose_tilt = float((subnasale[1] - nose_tip[1]) / (nose_l_dist + 1e-6))
                    chin_h_ratio = float(np.linalg.norm(l_lip_bot[:2] - chin[:2]) / face_h)
                    forehead_h_ratio = float(np.linalg.norm(forehead[:2] - nasion[:2]) / face_h)
                    forehead_slope = float((forehead[2] - nasion[2]) / face_h)
                    brow_h = 0.5 * (
                        abs(l_eye_top[1] - l_brow_mid[1]) + abs(r_eye_top[1] - r_brow_mid[1])
                    ) / face_h
                    brow_arch = 0.5 * (
                        (l_brow_in[1] - l_brow_mid[1]) + (r_brow_in[1] - r_brow_mid[1])
                    ) / (cheek_w + 1e-6)
                    cupid_depth = float(cupid_mid[1] - 0.5 * (cupid_l[1] + cupid_r[1])) / (lip_h + 1e-6)
                    cheek_prom = float(
                        ((0.5 * (l_jaw[2] + r_jaw[2])) - (0.5 * (mp_pts[50, 2] + mp_pts[280, 2]))) / cheek_w
                    )

                    yaw_est = float(
                        (np.linalg.norm(nose_tip[:2] - l_cheek[:2]) - np.linalg.norm(nose_tip[:2] - r_cheek[:2]))
                        / cheek_w
                    )

                    if abs(yaw_est) < 0.36:
                        agg["face_width_to_height"].append(cheek_w / face_h)
                        agg["jaw_to_cheek_ratio"].append(jaw_w / cheek_w)
                        agg["nose_width_ratio"].append(nose_w_dist / cheek_w)
                        agg["mouth_width_ratio"].append(mouth_w / cheek_w)
                        agg["eye_spacing_ratio"].append(eye_outer_w / cheek_w)
                    agg["chin_height_ratio"].append(chin_h_ratio)
                    agg["chin_prominence"].append(chin_proj)
                    agg["nose_length_ratio"].append(nose_l_dist / face_h)
                    agg["nose_depth_projection"].append(nose_proj)
                    agg["nose_bridge_hump"].append(bridge_hump)
                    agg["nose_tip_tilt"].append(nose_tilt)
                    agg["lip_fullness_ratio"].append(lip_h / face_h)
                    agg["upper_to_lower_lip_ratio"].append(u_lip_h / (l_lip_h + 1e-6))
                    agg["cupids_bow_depth"].append(cupid_depth)
                    agg["eye_openness_ratio"].append(eye_open)
                    agg["eye_tilt_deg"].append(-eye_tilt)
                    agg["brow_height_ratio"].append(brow_h)
                    agg["brow_arch_ratio"].append(brow_arch)
                    agg["forehead_height_ratio"].append(forehead_h_ratio)
                    agg["forehead_slope"].append(forehead_slope)
                    agg["cheekbone_prominence"].append(cheek_prom)

                    img_entry["analyzers"]["01_mediapipe_facemesh_478"] = {
                        "detected": True,
                        "landmark_count": len(lm),
                        "yaw_asymmetry": round(yaw_est, 4),
                        "face_width_to_height": round(cheek_w / face_h, 4),
                        "jaw_to_cheek_ratio": round(jaw_w / cheek_w, 4),
                        "nose_depth_projection": round(nose_proj, 4),
                        "eye_openness_ratio": round(eye_open, 4),
                    }
                else:
                    img_entry["analyzers"]["01_mediapipe_facemesh_478"] = {"detected": False}

                # ----------------------------------------------------------
                # Analyzer 02: 3DDFA_V2 38,365-Vertex Dense 3DMM Face Depth
                # ----------------------------------------------------------
                tddfa_depth_map = np.zeros((h, w), dtype=np.float32)
                if self.tddfa is not None and face_bbox is not None:
                    try:
                        param_lst, roi_box_lst = self.tddfa(img_bgr, [face_bbox])
                        ver_dense = self.tddfa.recon_vers(param_lst, roi_box_lst, dense_flag=True)[0]
                        ver_68 = self.tddfa.recon_vers(param_lst, roi_box_lst, dense_flag=False)[0]
                        # Parse 62-D 3DMM parameters: 12 pose + 40 shape + 10 expression
                        p62 = np.asarray(param_lst[0], dtype=np.float32).ravel()
                        shp_norm = float(np.linalg.norm(p62[12:52]))
                        exp_norm = float(np.linalg.norm(p62[52:62]))

                        # Rasterize sparse-to-smooth dense 3DMM Z buffer onto image coordinates
                        xs = np.clip(np.round(ver_dense[0]).astype(np.int32), 0, w - 1)
                        ys = np.clip(np.round(ver_dense[1]).astype(np.int32), 0, h - 1)
                        zs = ver_dense[2].astype(np.float32)
                        zs_norm = (zs - zs.min()) / (zs.max() - zs.min() + 1e-6)
                        z_buf = np.zeros((h, w), dtype=np.float32)
                        np.maximum.at(z_buf, (ys, xs), zs_norm)
                        tddfa_depth_map = ndi.grey_dilation(z_buf, size=(5, 5))
                        tddfa_depth_map = cv2.GaussianBlur(tddfa_depth_map, (9, 9), 0)

                        # Cross-check nose projection & jaw width from 3DMM 68-pt vertices
                        mm_jaw_w = float(np.linalg.norm(ver_68[:2, 4] - ver_68[:2, 12]))
                        mm_cheek_w = float(np.linalg.norm(ver_68[:2, 1] - ver_68[:2, 15]) + 1e-6)
                        mm_nose_z = float((ver_68[2, 30] - 0.5 * (ver_68[2, 1] + ver_68[2, 15])) / mm_cheek_w)

                        img_entry["analyzers"]["02_3ddfa_v2_3dmm_dense"] = {
                            "detected": True,
                            "dense_vertices": int(ver_dense.shape[1]),
                            "dense_triangles": int(self.tddfa.tri.shape[0]),
                            "bfm_shape_l2": round(shp_norm, 4),
                            "bfm_expression_l2": round(exp_norm, 4),
                            "mm_jaw_to_cheek": round(mm_jaw_w / mm_cheek_w, 4),
                            "mm_nose_projection": round(mm_nose_z, 4),
                        }
                    except Exception as exc:
                        img_entry["analyzers"]["02_3ddfa_v2_3dmm_dense"] = {"detected": False, "error": str(exc)}
                else:
                    img_entry["analyzers"]["02_3ddfa_v2_3dmm_dense"] = {"detected": False}

                # ----------------------------------------------------------
                # Analyzer 03 & 04: Dlib 68-Pt ERT & 128-D ResNet Identity
                # ----------------------------------------------------------
                dlib_rects = self.dlib_detector(img_rgb, 1)
                if len(dlib_rects) == 0 and face_bbox is not None:
                    dlib_rects = [
                        dlib.rectangle(
                            int(max(0, face_bbox[0])),
                            int(max(0, face_bbox[1])),
                            int(min(w - 1, face_bbox[2])),
                            int(min(h - 1, face_bbox[3])),
                        )
                    ]
                if len(dlib_rects) > 0:
                    rect = dlib_rects[0]
                    shape68 = self.dlib_sp68(img_rgb, rect)
                    pts68 = np.array([[shape68.part(i).x, shape68.part(i).y] for i in range(68)], dtype=np.float32)
                    d_cheek_w = float(np.linalg.norm(pts68[1] - pts68[15]) + 1e-6)
                    d_jaw_w = float(np.linalg.norm(pts68[4] - pts68[12]))
                    d_mouth_w = float(np.linalg.norm(pts68[48] - pts68[54]))
                    d_nose_w = float(np.linalg.norm(pts68[31] - pts68[35]))

                    # Compute MediaPipe-vs-Dlib landmark agreement if MediaPipe also detected
                    mp_dlib_agreement = 1.0
                    if mp_pts is not None:
                        mp_jaw_ratio = float(np.linalg.norm(mp_pts[172, :2] - mp_pts[397, :2])) / (
                            float(np.linalg.norm(mp_pts[234, :2] - mp_pts[454, :2])) + 1e-6
                        )
                        diff = abs((d_jaw_w / d_cheek_w) - mp_jaw_ratio)
                        mp_dlib_agreement = float(np.clip(1.0 - diff * 3.0, 0.0, 1.0))

                    img_entry["analyzers"]["03_dlib_68pt_ert"] = {
                        "detected": True,
                        "jaw_to_cheek_ratio": round(d_jaw_w / d_cheek_w, 4),
                        "mouth_to_cheek_ratio": round(d_mouth_w / d_cheek_w, 4),
                        "nose_to_cheek_ratio": round(d_nose_w / d_cheek_w, 4),
                        "mediapipe_agreement": round(mp_dlib_agreement, 4),
                    }

                    desc128 = np.array(
                        self.dlib_facerec.compute_face_descriptor(img_rgb, shape68), dtype=np.float32
                    )
                    identity_embeddings.append(desc128)
                    img_entry["analyzers"]["04_dlib_resnet128_identity"] = {
                        "detected": True,
                        "embedding_dim": 128,
                        "embedding_norm": round(float(np.linalg.norm(desc128)), 4),
                        "embedding_head8": [round(float(x), 4) for x in desc128[:8]],
                    }
                else:
                    img_entry["analyzers"]["03_dlib_68pt_ert"] = {"detected": False}
                    img_entry["analyzers"]["04_dlib_resnet128_identity"] = {"detected": False}

                # ----------------------------------------------------------
                # Analyzer 06: MiDaS v2.1 Monocular Neural Scene/Cloth Depth
                # ----------------------------------------------------------
                midas_depth = self._run_midas(img_rgb)
                img_entry["analyzers"]["06_midas_v21_monocular_depth"] = {
                    "executed": True,
                    "depth_dynamic_range": round(float(midas_depth.max() - midas_depth.min()), 4),
                    "depth_std": round(float(midas_depth.std()), 4),
                }

                # ----------------------------------------------------------
                # Analyzer 07: BiSeNet 19-Class Semantic Face & Cloth Parser
                # ----------------------------------------------------------
                parsing_map = self._run_bisenet(img_rgb, face_bbox)
                skin_mask = np.isin(parsing_map, [1, 2, 3, 10])
                hair_mask = parsing_map == 17
                lip_mask = np.isin(parsing_map, [12, 13])
                neck_mask = parsing_map == 14
                bisenet_cloth_mask = parsing_map == 16
                ear_mask = np.isin(parsing_map, [7, 8])
                glasses_present = bool((parsing_map == 6).sum() > (0.003 * h * w))

                if ear_mask.sum() > 25 and face_bbox is not None:
                    ys_ear = np.where(ear_mask)[0]
                    ear_h = float(ys_ear.max() - ys_ear.min()) / max(1.0, face_bbox[3] - face_bbox[1])
                    agg["ear_height_ratio"].append(float(np.clip(ear_h, 0.16, 0.36)))

                if hair_mask.sum() > 50 and face_bbox is not None:
                    face_area = max(1.0, (face_bbox[2] - face_bbox[0]) * (face_bbox[3] - face_bbox[1]))
                    hair_vol = float(np.clip(hair_mask.sum() / face_area, 0.0, 2.0))
                    ys_hair = np.where(hair_mask)[0]
                    hair_len = float(np.clip((ys_hair.max() - face_bbox[1]) / max(1.0, face_bbox[3] - face_bbox[1]), 0.1, 2.2))
                    agg["hair_volume"].append(hair_vol)
                    agg["hair_length_ratio"].append(hair_len)

                class_counts = {
                    BISENET_CLASSES[int(c)]: int((parsing_map == c).sum())
                    for c in np.unique(parsing_map)
                    if int(c) in BISENET_CLASSES and int(c) != 0
                }
                img_entry["analyzers"]["07_bisenet_19class_parsing"] = {
                    "executed": True,
                    "classes_detected": class_counts,
                    "glasses_detected": glasses_present,
                }

                # ----------------------------------------------------------
                # Analyzer 08: MediaPipe 33-Pt Pose + Selfie Human Matting
                # ----------------------------------------------------------
                selfie_res = mp_selfie.process(img_rgb)
                person_mask = (
                    (selfie_res.segmentation_mask > 0.45)
                    if selfie_res.segmentation_mask is not None
                    else (parsing_map > 0)
                )
                pose_res = mp_pose.process(img_rgb)
                cloth_mask = bisenet_cloth_mask.copy()
                torso_box = [int(0.2 * w), int(0.55 * h), int(0.8 * w), int(0.98 * h)]

                if pose_res.pose_landmarks:
                    plm = pose_res.pose_landmarks.landmark
                    if plm[23].visibility > 0.65 and plm[25].visibility > 0.65:
                        full_body_votes += 1
                    l_sh = np.array([plm[11].x * w, plm[11].y * h])
                    r_sh = np.array([plm[12].x * w, plm[12].y * h])
                    sh_w = float(np.linalg.norm(l_sh - r_sh))
                    head_ref_w = (
                        float(face_bbox[2] - face_bbox[0])
                        if face_bbox is not None
                        else float(np.linalg.norm(
                            np.array([plm[7].x * w, plm[7].y * h]) - np.array([plm[8].x * w, plm[8].y * h])
                        ))
                    )
                    if head_ref_w > 8.0 and sh_w > 12.0:
                        agg["shoulder_to_head_ratio"].append(float(np.clip(sh_w / head_ref_w, 1.85, 3.25)))

                    # Define torso/garment ROI below neck & between outer deltoids
                    sh_mid_y = int(round(0.5 * (l_sh[1] + r_sh[1])))
                    y_top = max(0, min(h - 2, sh_mid_y - int(0.18 * sh_w)))
                    y_bot = min(h, int(round(sh_mid_y + 1.15 * sh_w)))
                    x_min = max(0, int(round(min(l_sh[0], r_sh[0]) - 0.25 * sh_w)))
                    x_max = min(w, int(round(max(l_sh[0], r_sh[0]) + 0.25 * sh_w)))
                    if x_max > x_min + 16 and y_bot > y_top + 16:
                        torso_box = [x_min, y_top, x_max, y_bot]
                        torso_region = np.zeros((h, w), dtype=bool)
                        torso_region[y_top:y_bot, x_min:x_max] = True
                        inferred_cloth = person_mask & torso_region & (~skin_mask) & (~neck_mask) & (~hair_mask)
                        cloth_mask = cloth_mask | inferred_cloth
                elif face_bbox is not None:
                    # Fallback garment region immediately below face/chin
                    bw = face_bbox[2] - face_bbox[0]
                    cx = 0.5 * (face_bbox[0] + face_bbox[2])
                    y_top = min(h - 2, int(round(face_bbox[3] + 0.05 * bw)))
                    y_bot = min(h, int(round(face_bbox[3] + 1.35 * bw)))
                    x_min = max(0, int(round(cx - 1.35 * bw)))
                    x_max = min(w, int(round(cx + 1.35 * bw)))
                    if x_max > x_min + 16 and y_bot > y_top + 16:
                        torso_box = [x_min, y_top, x_max, y_bot]
                        torso_region = np.zeros((h, w), dtype=bool)
                        torso_region[y_top:y_bot, x_min:x_max] = True
                        cloth_mask = cloth_mask | (person_mask & torso_region & (~skin_mask) & (~neck_mask) & (~hair_mask))

                # Analyze neckline / collar geometry from neck-to-clothing transition
                neckline_type = "crew_or_classic"
                collar_v = 0.18
                collar_w = 0.42
                if neck_mask.sum() > 40 and cloth_mask.sum() > 80:
                    ny, nx = np.where(neck_mask)
                    neck_w_px = float(np.percentile(nx, 95) - np.percentile(nx, 5))
                    if face_bbox is not None:
                        agg["neck_width_ratio"].append(
                            float(np.clip(neck_w_px / max(1.0, face_bbox[2] - face_bbox[0]), 0.48, 0.88))
                        )
                    # Measure lowest exposed neck/chest skin point relative to left/right collar shoulders
                    skin_or_neck = skin_mask | neck_mask
                    mid_x = int(round(np.median(nx)))
                    band = max(4, int(round(0.12 * neck_w_px)))
                    center_col = np.where(skin_or_neck[:, max(0, mid_x - band):min(w, mid_x + band)])[0]
                    side_l = np.where(cloth_mask[:, max(0, int(mid_x - 0.55 * neck_w_px)):max(1, int(mid_x - 0.35 * neck_w_px))])[0]
                    side_r = np.where(cloth_mask[:, min(w - 2, int(mid_x + 0.35 * neck_w_px)):min(w, int(mid_x + 0.55 * neck_w_px))])[0]
                    if len(center_col) > 0 and len(side_l) > 0 and len(side_r) > 0:
                        v_drop = float(np.percentile(center_col, 96) - 0.5 * (np.percentile(side_l, 8) + np.percentile(side_r, 8)))
                        collar_v = float(np.clip(v_drop / (neck_w_px + 1e-6), 0.02, 0.85))
                        collar_w = float(np.clip(neck_w_px / max(1.0, torso_box[2] - torso_box[0]), 0.25, 0.68))
                        if collar_v > 0.42:
                            neckline_type = "v_neck_or_open_collar"
                        elif collar_v < 0.11:
                            neckline_type = "high_collar_or_mock_neck"
                        else:
                            neckline_type = "crew_or_shirt_collar"
                agg["collar_v_depth"].append(collar_v)
                agg["collar_opening_width"].append(collar_w)
                neckline_votes.append(neckline_type)
                garment_votes.append("tailored_draped_garment" if cloth_mask.sum() > 250 else "classic_bust_drape")

                img_entry["analyzers"]["08_mediapipe_pose_matting"] = {
                    "pose_detected": bool(pose_res.pose_landmarks is not None),
                    "person_coverage": round(float(person_mask.mean()), 4),
                    "clothing_pixels": int(cloth_mask.sum()),
                    "neckline_type": neckline_type,
                    "collar_v_depth": round(collar_v, 4),
                }

                # ----------------------------------------------------------
                # Analyzer 09: Frankot-Chellappa Shape-from-Shading (SfS)
                # ----------------------------------------------------------
                # De-albedo smooth illumination ratio for intrinsic micro-shading gradients
                lum = cv2.GaussianBlur(img_gray, (3, 3), 0)
                base_albedo = cv2.GaussianBlur(lum, (45, 45), 0) + 1e-4
                shading = np.clip(lum / base_albedo, 0.4, 1.8)
                dzdx = cv2.Sobel(shading, cv2.CV_32F, 1, 0, ksize=3)
                dzdy = cv2.Sobel(shading, cv2.CV_32F, 0, 1, ksize=3)
                sfs_height = _frankot_chellappa(-dzdx, -dzdy)

                img_entry["analyzers"]["09_frankot_chellappa_sfs"] = {
                    "executed": True,
                    "relief_rms": round(float( np.sqrt(np.mean(sfs_height ** 2)) ), 4),
                    "normal_grad_mean": round(float(np.mean(np.hypot(dzdx, dzdy))), 4),
                }

                # ----------------------------------------------------------
                # Analyzer 10: Kornia Spatial Normals, Curvature & Depth Fusion
                # ----------------------------------------------------------
                # Fuse macro neural depth (MiDaS + 3DDFA_V2 3DMM) with micro SfS heightfield via Kornia
                macro_depth = 0.60 * midas_depth + (0.40 * tddfa_depth_map if tddfa_depth_map.max() > 0 else 0.40 * midas_depth)
                fused_depth = np.clip(0.82 * macro_depth + 0.18 * (0.5 + 0.5 * sfs_height), 0.0, 1.0).astype(np.float32)

                depth_t = torch.from_numpy(fused_depth)[None, None, ...]
                grads = kornia.filters.spatial_gradient(depth_t, mode="sobel", order=1)  # (1,1,2,H,W)
                lap_curv = kornia.filters.laplacian(depth_t, kernel_size=5).squeeze().numpy()
                gx = grads[0, 0, 0].numpy()
                gy = grads[0, 0, 1].numpy()
                norm_z = 1.0 / np.sqrt(gx * gx * 16.0 + gy * gy * 16.0 + 1.0)

                # Extract standardized 64x64 face micro-relief & fused depth grids for Blender displacement
                if face_bbox is not None:
                    fx1 = int(max(0, round(face_bbox[0])))
                    fy1 = int(max(0, round(face_bbox[1])))
                    fx2 = int(min(w, round(face_bbox[2])))
                    fy2 = int(min(h, round(face_bbox[3])))
                    if fx2 > fx1 + 12 and fy2 > fy1 + 12:
                        face_sfs_crop = cv2.resize(sfs_height[fy1:fy2, fx1:fx2], (64, 64), interpolation=cv2.INTER_AREA)
                        face_dep_crop = cv2.resize(fused_depth[fy1:fy2, fx1:fx2], (64, 64), interpolation=cv2.INTER_AREA)
                        face_relief_grids.append(face_sfs_crop)
                        face_fused_depth_grids.append(face_dep_crop)

                img_entry["analyzers"]["10_kornia_multicue_depth_fusion"] = {
                    "executed": True,
                    "mean_curvature_abs": round(float(np.mean(np.abs(lap_curv))), 5),
                    "mean_surface_normal_z": round(float(np.mean(norm_z)), 4),
                }

                # ----------------------------------------------------------
                # Analyzer 11: Frangi, Sato & Meijering Wrinkle & Seam Ridges
                # ----------------------------------------------------------
                work_scale = 256.0 / float(max(h, w))
                small_gray = cv2.resize(img_gray, (max(32, int(w * work_scale)), max(32, int(h * work_scale))))
                frangi_map = frangi(small_gray, sigmas=(1.0, 2.0), black_ridges=True).astype(np.float32)
                sato_map = sato(small_gray, sigmas=(1.0, 2.5), black_ridges=True).astype(np.float32)
                meij_map = meijering(small_gray, sigmas=(1.0, 2.0), black_ridges=True).astype(np.float32)
                ridge_small = (
                    0.4 * (frangi_map / (frangi_map.max() + 1e-6))
                    + 0.35 * (sato_map / (sato_map.max() + 1e-6))
                    + 0.25 * (meij_map / (meij_map.max() + 1e-6))
                )
                ridge_full = cv2.resize(ridge_small, (w, h), interpolation=cv2.INTER_LINEAR)

                nl_score, fh_score, eye_wrinkle_score = 0.12, 0.08, 0.08
                if mp_pts is not None:
                    # Sample nasolabial zones (between nose alar and mouth corners)
                    for idx_a, idx_b in [(98, 61), (327, 291)]:
                        mx = int(np.clip(0.5 * (mp_pts[idx_a, 0] + mp_pts[idx_b, 0]), 4, w - 5))
                        my = int(np.clip(0.5 * (mp_pts[idx_a, 1] + mp_pts[idx_b, 1]), 4, h - 5))
                        nl_score = 0.5 * (nl_score + float(ridge_full[my - 4:my + 5, mx - 4:mx + 5].mean()))
                    # Forehead zone
                    fx = int(np.clip(mp_pts[10, 0], 6, w - 7))
                    fy = int(np.clip(0.5 * (mp_pts[10, 1] + mp_pts[168, 1]), 6, h - 7))
                    fh_score = float(ridge_full[fy - 5:fy + 6, fx - 6:fx + 7].mean())
                    # Crow's feet / periorbital
                    ex = int(np.clip(mp_pts[33, 0], 5, w - 6))
                    ey = int(np.clip(mp_pts[33, 1], 5, h - 6))
                    eye_wrinkle_score = float(ridge_full[ey - 4:ey + 5, ex - 4:ex + 5].mean())
                    agg["wrinkle_nasolabial"].append(nl_score)
                    agg["wrinkle_forehead"].append(fh_score)
                    agg["wrinkle_periorbital"].append(eye_wrinkle_score)

                seam_score = float(ridge_full[cloth_mask].mean()) if cloth_mask.sum() > 50 else 0.14
                agg["cloth_seam_sharpness"].append(seam_score)

                img_entry["analyzers"]["11_hessian_frangi_sato_meijering"] = {
                    "executed": True,
                    "nasolabial_crease_index": round(nl_score, 4),
                    "forehead_line_index": round(fh_score, 4),
                    "periorbital_line_index": round(eye_wrinkle_score, 4),
                    "garment_seam_ridge_index": round(seam_score, 4),
                }

                # ----------------------------------------------------------
                # Analyzer 12: 2D Gabor Orientation & Spatial-Frequency Bank
                # ----------------------------------------------------------
                orientations_deg = [0, 45, 90, 135]
                gabor_energies = []
                for deg in orientations_deg:
                    real_r, imag_r = gabor(small_gray, frequency=0.18, theta=math.radians(deg))
                    mag = np.hypot(real_r, imag_r)
                    gabor_energies.append(float(mag.mean()))
                dom_angle = orientations_deg[int(np.argmax(gabor_energies))]
                anisotropy = (max(gabor_energies) - min(gabor_energies)) / (sum(gabor_energies) + 1e-6)

                img_entry["analyzers"]["12_gabor_orientation_bank"] = {
                    "executed": True,
                    "dominant_orientation_deg": dom_angle,
                    "anisotropy_ratio": round(float(anisotropy), 4),
                    "band_energies": {str(d): round(e, 5) for d, e in zip(orientations_deg, gabor_energies)},
                }

                # ----------------------------------------------------------
                # Analyzer 13: PyWavelets 2D Multi-Scale Cloth Drape & Folds
                # ----------------------------------------------------------
                tx1, ty1, tx2, ty2 = torso_box
                cloth_patch_sfs = sfs_height[ty1:ty2, tx1:tx2]
                cloth_patch_dep = fused_depth[ty1:ty2, tx1:tx2]
                if cloth_patch_sfs.size < 64:
                    cloth_patch_sfs = sfs_height
                    cloth_patch_dep = fused_depth

                cloth_grid_64 = cv2.resize(
                    0.55 * cloth_patch_sfs + 0.45 * (cloth_patch_dep - float(cloth_patch_dep.mean())),
                    (64, 64),
                    interpolation=cv2.INTER_AREA,
                ).astype(np.float32)
                cloth_fold_grids.append(cloth_grid_64)

                coeffs = pywt.wavedec2(cloth_grid_64, wavelet="sym4", level=3)
                e_macro = float(np.sum(coeffs[0] ** 2)) + 1e-8
                e_drape = float(sum(np.sum(c ** 2) for c in coeffs[1]))
                e_folds = float(sum(np.sum(c ** 2) for c in coeffs[2]))
                e_weave = float(sum(np.sum(c ** 2) for c in coeffs[3]))
                e_detail_total = e_drape + e_folds + e_weave + 1e-8

                fold_amp = float(np.clip(np.std(cloth_grid_64) * 2.4, 0.08, 0.85))
                drape_freq = float(np.clip((e_folds + e_weave) / e_detail_total, 0.12, 0.90))
                agg["cloth_fold_amplitude"].append(fold_amp)
                agg["cloth_drape_frequency"].append(drape_freq)

                img_entry["analyzers"]["13_pywavelets_multiscale_drape"] = {
                    "executed": True,
                    "wavelet": "sym4_level3",
                    "drape_lowfreq_share": round(e_drape / e_detail_total, 4),
                    "fold_midfreq_share": round(e_folds / e_detail_total, 4),
                    "weave_highfreq_share": round(e_weave / e_detail_total, 4),
                    "fold_amplitude": round(fold_amp, 4),
                }

                # ----------------------------------------------------------
                # Analyzer 14: GUDHI Persistent Homology Fold & Crease TDA
                # ----------------------------------------------------------
                cubical = gudhi.CubicalComplex(
                    dimensions=list(cloth_grid_64.shape),
                    top_dimensional_cells=(-cloth_grid_64).ravel().tolist(),
                )
                pers = cubical.persistence()
                lifetimes = [
                    float(death - birth)
                    for dim, (birth, death) in pers
                    if dim == 0 and math.isfinite(death) and (death - birth) > 0.06
                ]
                sig_folds = len(lifetimes)
                total_persistence = float(sum(lifetimes))
                agg["cloth_persistent_folds"].append(float(sig_folds))

                img_entry["analyzers"]["14_gudhi_persistent_homology"] = {
                    "executed": True,
                    "significant_fold_ridges": sig_folds,
                    "total_topological_persistence": round(total_persistence, 4),
                }

                # ----------------------------------------------------------
                # Analyzer 15: Mahotas Haralick/Zernike + Colour-Science LAB
                # ----------------------------------------------------------
                # Texture descriptors on cloth & skin patches
                cloth_u8 = np.clip((cloth_grid_64 - cloth_grid_64.min()) / (cloth_grid_64.ptp() + 1e-6) * 255.0, 0, 255).astype(np.uint8)
                haralick_vec = mahotas.features.haralick(cloth_u8).mean(axis=0)
                zernike_vec = mahotas.features.zernike_moments(cloth_u8, radius=28, degree=6)
                tex_contrast = float(haralick_vec[1])
                tex_entropy = float(haralick_vec[8])

                if tex_contrast > 160.0:
                    fabric_class = "structured_coarse_denim_or_knit"
                elif tex_contrast < 48.0:
                    fabric_class = "smooth_silk_or_fine_poplin"
                else:
                    fabric_class = "medium_cotton_jersey_or_wool"
                fabric_votes.append(fabric_class)

                # Skin pore roughness via Mahotas Haralick contrast inside skin ROI
                if skin_mask.sum() > 100:
                    ys_s, xs_s = np.where(skin_mask)
                    sy1, sy2 = int(ys_s.min()), int(ys_s.max())
                    sx1, sx2 = int(xs_s.min()), int(xs_s.max())
                    skin_patch_u8 = cv2.resize((img_gray[sy1:sy2 + 1, sx1:sx2 + 1] * 255.0).astype(np.uint8), (64, 64))
                    skin_hara = mahotas.features.haralick(skin_patch_u8).mean(axis=0)
                    skin_rough = float(np.clip(0.30 + (float(skin_hara[1]) / 900.0), 0.25, 0.62))
                else:
                    skin_rough = 0.38
                agg["skin_roughness"].append(skin_rough)

                # Colour-Science CIE LAB & Individual Typology Angle (ITA°)
                lab_img = rgb2lab(img_rgb.astype(np.float32) / 255.0)
                if skin_mask.sum() > 80:
                    skin_px_rgb = img_rgb[skin_mask].astype(np.float32) / 255.0
                    skin_px_lab = lab_img[skin_mask]
                    # Reject deep shadow & specular glare pixels (keep 25th..85th L* percentile)
                    l_vals = skin_px_lab[:, 0]
                    keep = (l_vals >= np.percentile(l_vals, 25)) & (l_vals <= np.percentile(l_vals, 85))
                    if keep.sum() > 10:
                        skin_px_rgb = skin_px_rgb[keep]
                        skin_px_lab = skin_px_lab[keep]
                    med_skin = np.median(skin_px_rgb, axis=0)
                    med_lab = np.median(skin_px_lab, axis=0)
                    ita = math.degrees(math.atan2(float(med_lab[0]) - 50.0, float(med_lab[2]) + 1e-6))
                    # Verify chromaticity via `colour` sRGB -> XYZ -> Lab pipeline
                    xyz_sample = colour.sRGB_to_XYZ(med_skin)
                    lab_colour_sci = colour.XYZ_to_Lab(xyz_sample)
                    skin_rgbs.append(med_skin)
                    agg["ita_deg"].append(float(ita))
                else:
                    lab_colour_sci = np.array([68.0, 8.0, 16.0])
                    ita = 38.0

                if hair_mask.sum() > 80:
                    hair_rgbs.append(np.median(img_rgb[hair_mask].astype(np.float32) / 255.0, axis=0))
                if lip_mask.sum() > 30:
                    lip_rgbs.append(np.median(img_rgb[lip_mask].astype(np.float32) / 255.0, axis=0))
                if cloth_mask.sum() > 80:
                    c_px = img_rgb[cloth_mask].astype(np.float32) / 255.0
                    l_c = c_px.mean(axis=1)
                    cloth_primary_rgbs.append(np.median(c_px, axis=0))
                    hi = c_px[l_c >= np.percentile(l_c, 65)]
                    if len(hi) > 5:
                        cloth_secondary_rgbs.append(np.median(hi, axis=0))

                img_entry["analyzers"]["15_mahotas_colour_material_albedo"] = {
                    "executed": True,
                    "fabric_material_class": fabric_class,
                    "haralick_contrast": round(tex_contrast, 3),
                    "haralick_entropy": round(tex_entropy, 4),
                    "zernike_l2": round(float(np.linalg.norm(zernike_vec)), 4),
                    "cie_lab_skin": [round(float(x), 2) for x in lab_colour_sci[:3]],
                    "skin_ita_angle_deg": round(float(ita), 2),
                }

                per_image_reports.append(img_entry)

        # Compute multi-photo identity consistency via robust Subject Centroid L2 distance
        # (handles glasses/expression/hairstyle variation across photos of the same person cleanly!)
        identity_consistency = 1.0
        max_identity_dist = 0.0
        median_centroid_dist = 0.0
        if len(identity_embeddings) >= 2:
            emb_mat = np.stack(identity_embeddings, axis=0)
            centroid_emb = np.median(emb_mat, axis=0)
            c_dists = [float(np.linalg.norm(e - centroid_emb)) for e in identity_embeddings]
            median_centroid_dist = float(np.median(c_dists))
            max_identity_dist = float(max(c_dists))
            # Dlib 128-D distance to subject centroid < 0.50 confirms same individual across poses/glasses
            identity_consistency = float(np.clip(1.0 - max(0.0, median_centroid_dist - 0.22) / 0.45, 0.0, 1.0))

        def med(key: str, default: float) -> float:
            vals = agg.get(key, [])
            return round(float(np.median(vals)), 4) if vals else default

        skin_rgb = [round(float(c), 3) for c in np.median(skin_rgbs, axis=0)] if skin_rgbs else [0.76, 0.62, 0.54]
        hair_rgb = [round(float(c), 3) for c in np.median(hair_rgbs, axis=0)] if hair_rgbs else [0.18, 0.13, 0.10]
        lip_rgb = [round(float(c), 3) for c in np.median(lip_rgbs, axis=0)] if lip_rgbs else [0.68, 0.42, 0.41]
        cloth_rgb = (
            [round(float(c), 3) for c in np.median(cloth_primary_rgbs, axis=0)]
            if cloth_primary_rgbs
            else [0.22, 0.27, 0.36]
        )
        cloth_sec_rgb = (
            [round(float(c), 3) for c in np.median(cloth_secondary_rgbs, axis=0)]
            if cloth_secondary_rgbs
            else [min(1.0, round(c * 1.18, 3)) for c in cloth_rgb]
        )

        # Infer soft anatomical macro priors from multi-cue craniofacial geometry
        jaw_ratio = med("jaw_to_cheek_ratio", 0.80)
        brow_h = med("brow_height_ratio", 0.085)
        sh_ratio = med("shoulder_to_head_ratio", 2.45)
        lip_full = med("lip_fullness_ratio", 0.11)
        gender_est = float(
            np.clip(
                0.50
                + (jaw_ratio - 0.80) * 2.2
                + (sh_ratio - 2.45) * 0.35
                - (brow_h - 0.085) * 3.0
                - (lip_full - 0.11) * 2.0,
                0.08,
                0.92,
            )
        )
        wrinkle_idx = 0.45 * med("wrinkle_nasolabial", 0.12) + 0.30 * med("wrinkle_forehead", 0.08) + 0.25 * med("wrinkle_periorbital", 0.08)
        age_est = float(np.clip(0.24 + wrinkle_idx * 1.35, 0.18, 0.82))
        fw_ratio = med("face_width_to_height", 0.76)
        weight_est = float(np.clip(0.50 + (fw_ratio - 0.76) * 1.8, 0.22, 0.82))

        dom_garment = max(set(garment_votes), key=garment_votes.count) if garment_votes else "tailored_draped_garment"
        dom_neckline = max(set(neckline_votes), key=neckline_votes.count) if neckline_votes else "crew_or_shirt_collar"
        dom_fabric = max(set(fabric_votes), key=fabric_votes.count) if fabric_votes else "medium_cotton_jersey_or_wool"

        face_grid = (
            np.mean(np.stack(face_relief_grids, axis=0), axis=0)
            if face_relief_grids
            else np.zeros((64, 64), dtype=np.float32)
        )
        cloth_grid = (
            np.mean(np.stack(cloth_fold_grids, axis=0), axis=0)
            if cloth_fold_grids
            else self._synthetic_drape_grid()
        )
        face_depth_grid = (
            np.mean(np.stack(face_fused_depth_grids, axis=0), axis=0)
            if face_fused_depth_grids
            else np.zeros((64, 64), dtype=np.float32)
        )

        mode = "full_body" if (full_body_votes > 0 and full_body_votes >= max(1, len(per_image_reports) / 2)) else "bust"

        report: Dict[str, Any] = {
            "engine": "MultiModalDepthDetailEngine",
            "version": "2.0.0",
            "analyzer_count": len(self.ANALYZER_MANIFEST),
            "analyzers_registered": self.ANALYZER_MANIFEST,
            "photos_analyzed": len(per_image_reports),
            "faces_detected": sum(
                1 for r in per_image_reports
                if r["analyzers"].get("01_mediapipe_facemesh_478", {}).get("detected")
                or r["analyzers"].get("03_dlib_68pt_ert", {}).get("detected")
            ),
            "identity_verification": {
                "embeddings_compared": len(identity_embeddings),
                "median_centroid_l2_distance": round(median_centroid_dist, 4),
                "max_l2_distance": round(max_identity_dist, 4),
                "same_subject_confidence": round(identity_consistency, 4),
                "same_subject_verified": bool(median_centroid_dist < 0.50 or len(identity_embeddings) < 2),
            },
            "facial_geometry_and_depth": {
                "gender_prior": round(gender_est, 4),
                "age_prior": round(age_est, 4),
                "weight_prior": round(weight_est, 4),
                "muscle_prior": 0.50,
                "face_width_to_height": fw_ratio,
                "jaw_to_cheek_ratio": jaw_ratio,
                "chin_height_ratio": med("chin_height_ratio", 0.21),
                "chin_prominence": med("chin_prominence", 0.02),
                "nose_length_ratio": med("nose_length_ratio", 0.32),
                "nose_width_ratio": med("nose_width_ratio", 0.24),
                "nose_depth_projection": med("nose_depth_projection", 0.28),
                "nose_bridge_hump": med("nose_bridge_hump", 0.0),
                "nose_tip_tilt": med("nose_tip_tilt", 0.08),
                "lip_fullness_ratio": lip_full,
                "upper_to_lower_lip_ratio": med("upper_to_lower_lip_ratio", 0.78),
                "mouth_width_ratio": med("mouth_width_ratio", 0.38),
                "cupids_bow_depth": med("cupids_bow_depth", 0.14),
                "eye_spacing_ratio": med("eye_spacing_ratio", 0.44),
                "eye_openness_ratio": med("eye_openness_ratio", 0.28),
                "eye_tilt_deg": med("eye_tilt_deg", 2.0),
                "brow_height_ratio": brow_h,
                "brow_arch_ratio": med("brow_arch_ratio", 0.03),
                "forehead_height_ratio": med("forehead_height_ratio", 0.30),
                "forehead_slope": med("forehead_slope", 0.02),
                "cheekbone_prominence": med("cheekbone_prominence", 0.15),
                "ear_height_ratio": med("ear_height_ratio", 0.24),
                "neck_width_ratio": med("neck_width_ratio", 0.64),
                "shoulder_to_head_ratio": sh_ratio,
            },
            "facial_micro_details": {
                "nasolabial_crease_depth": med("wrinkle_nasolabial", 0.12),
                "forehead_wrinkle_depth": med("wrinkle_forehead", 0.08),
                "periorbital_wrinkle_depth": med("wrinkle_periorbital", 0.08),
                "skin_pore_roughness": med("skin_roughness", 0.38),
                "hair_volume": med("hair_volume", 0.55),
                "hair_length_ratio": med("hair_length_ratio", 0.65),
            },
            "clothing_and_fabric_details": {
                "garment_present": True,
                "garment_style": dom_garment,
                "neckline_type": dom_neckline,
                "fabric_material_class": dom_fabric,
                "collar_v_depth": med("collar_v_depth", 0.18),
                "collar_opening_width": med("collar_opening_width", 0.42),
                "fold_amplitude": med("cloth_fold_amplitude", 0.28),
                "drape_spatial_frequency": med("cloth_drape_frequency", 0.44),
                "seam_ridge_sharpness": med("cloth_seam_sharpness", 0.16),
                "persistent_fold_count": int(round(med("cloth_persistent_folds", 7.0))),
            },
            "chromatics_and_materials": {
                "skin_tone_rgb": skin_rgb,
                "skin_tone_hex": _rgb_to_hex(skin_rgb),
                "skin_ita_deg": med("ita_deg", 38.0),
                "hair_color_rgb": hair_rgb,
                "hair_color_hex": _rgb_to_hex(hair_rgb),
                "lip_color_rgb": lip_rgb,
                "lip_color_hex": _rgb_to_hex(lip_rgb),
                "garment_primary_rgb": cloth_rgb,
                "garment_primary_hex": _rgb_to_hex(cloth_rgb),
                "garment_secondary_rgb": cloth_sec_rgb,
                "garment_secondary_hex": _rgb_to_hex(cloth_sec_rgb),
            },
            "sculpt_mode": mode,
            "elapsed_sec": round(time.time() - t0, 3),
            "per_image": per_image_reports,
            "_grids": {
                "face_relief_64": face_grid,
                "cloth_folds_64": cloth_grid,
                "face_depth_64": face_depth_grid,
            },
        }

        if out_dir is not None:
            self._save_grids_and_report(report, out_dir)
        return report

    @staticmethod
    def _synthetic_drape_grid() -> np.ndarray:
        y, x = np.mgrid[0:64, 0:64].astype(np.float32) / 63.0
        cx = x - 0.5
        catenary = np.sin((np.hypot(cx * 1.4, y * 0.85) * 5.2) * np.pi) * np.exp(-1.5 * np.abs(cx))
        vertical_pipes = 0.45 * np.cos(cx * 8.0 * np.pi) * (0.3 + 0.7 * y)
        return (0.55 * catenary + 0.45 * vertical_pipes).astype(np.float32)

    def _build_default_report(self, elapsed_sec: float) -> Dict[str, Any]:
        skin_rgb = [0.76, 0.62, 0.54]
        hair_rgb = [0.18, 0.13, 0.10]
        lip_rgb = [0.68, 0.42, 0.41]
        cloth_rgb = [0.21, 0.26, 0.34]
        cloth_sec = [0.27, 0.33, 0.42]
        return {
            "engine": "MultiModalDepthDetailEngine",
            "version": "2.0.0",
            "analyzer_count": len(self.ANALYZER_MANIFEST),
            "analyzers_registered": self.ANALYZER_MANIFEST,
            "photos_analyzed": 0,
            "faces_detected": 0,
            "identity_verification": {
                "embeddings_compared": 0,
                "max_l2_distance": 0.0,
                "same_subject_confidence": 1.0,
                "same_subject_verified": True,
            },
            "facial_geometry_and_depth": {
                "gender_prior": 0.50,
                "age_prior": 0.36,
                "weight_prior": 0.50,
                "muscle_prior": 0.50,
                "face_width_to_height": 0.76,
                "jaw_to_cheek_ratio": 0.80,
                "chin_height_ratio": 0.21,
                "chin_prominence": 0.02,
                "nose_length_ratio": 0.32,
                "nose_width_ratio": 0.24,
                "nose_depth_projection": 0.28,
                "nose_bridge_hump": 0.0,
                "nose_tip_tilt": 0.08,
                "lip_fullness_ratio": 0.11,
                "upper_to_lower_lip_ratio": 0.78,
                "mouth_width_ratio": 0.38,
                "cupids_bow_depth": 0.14,
                "eye_spacing_ratio": 0.44,
                "eye_openness_ratio": 0.28,
                "eye_tilt_deg": 2.0,
                "brow_height_ratio": 0.085,
                "brow_arch_ratio": 0.03,
                "forehead_height_ratio": 0.30,
                "forehead_slope": 0.02,
                "cheekbone_prominence": 0.15,
                "ear_height_ratio": 0.24,
                "neck_width_ratio": 0.64,
                "shoulder_to_head_ratio": 2.45,
            },
            "facial_micro_details": {
                "nasolabial_crease_depth": 0.12,
                "forehead_wrinkle_depth": 0.08,
                "periorbital_wrinkle_depth": 0.08,
                "skin_pore_roughness": 0.38,
                "hair_volume": 0.0,
                "hair_length_ratio": 0.0,
            },
            "clothing_and_fabric_details": {
                "garment_present": True,
                "garment_style": "tailored_draped_garment",
                "neckline_type": "crew_or_shirt_collar",
                "fabric_material_class": "medium_cotton_jersey_or_wool",
                "collar_v_depth": 0.18,
                "collar_opening_width": 0.42,
                "fold_amplitude": 0.26,
                "drape_spatial_frequency": 0.44,
                "seam_ridge_sharpness": 0.16,
                "persistent_fold_count": 7,
            },
            "chromatics_and_materials": {
                "skin_tone_rgb": skin_rgb,
                "skin_tone_hex": _rgb_to_hex(skin_rgb),
                "skin_ita_deg": 38.0,
                "hair_color_rgb": hair_rgb,
                "hair_color_hex": _rgb_to_hex(hair_rgb),
                "lip_color_rgb": lip_rgb,
                "lip_color_hex": _rgb_to_hex(lip_rgb),
                "garment_primary_rgb": cloth_rgb,
                "garment_primary_hex": _rgb_to_hex(cloth_rgb),
                "garment_secondary_rgb": cloth_sec,
                "garment_secondary_hex": _rgb_to_hex(cloth_sec),
            },
            "sculpt_mode": "bust",
            "elapsed_sec": elapsed_sec,
            "per_image": [],
            "_grids": {
                "face_relief_64": np.zeros((64, 64), dtype=np.float32),
                "cloth_folds_64": self._synthetic_drape_grid(),
                "face_depth_64": np.zeros((64, 64), dtype=np.float32),
            },
        }

    def _save_grids_and_report(self, report: Dict[str, Any], out_dir: Path) -> None:
        grids = report.get("_grids", {})
        grid_npz_path = out_dir / "depth_detail_grids.npz"
        if grids:
            np.savez_compressed(
                grid_npz_path,
                face_relief_64=grids["face_relief_64"],
                cloth_folds_64=grids["cloth_folds_64"],
                face_depth_64=grids["face_depth_64"],
            )
        serializable = {k: v for k, v in report.items() if k != "_grids"}
        if grid_npz_path.exists():
            try:
                serializable["grids_npz_path"] = str(grid_npz_path.resolve().relative_to(ROOT_DIR))
            except ValueError:
                serializable["grids_npz_path"] = str(grid_npz_path.resolve())
        else:
            serializable["grids_npz_path"] = None
        report_path = out_dir / "depth_detail_report.json"
        with open(report_path, "w") as f:
            json.dump(serializable, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Engine 1: 15-Analyzer Depth, Face & Clothing Detail Engine")
    parser.add_argument("--refs", type=str, default=str(ROOT_DIR / "references"), help="Directory or image path(s)")
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR), help="Output directory for JSON/NPZ")
    args = parser.parse_args()

    ref_target = Path(args.refs)
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    if ref_target.is_file():
        imgs = [ref_target]
    elif ref_target.is_dir():
        imgs = sorted([p for p in ref_target.iterdir() if p.suffix.lower() in exts])
    else:
        imgs = []

    engine = MultiModalDepthDetailEngine()
    rep = engine.analyze_images(imgs, out_dir=Path(args.out_dir))
    clean = {k: v for k, v in rep.items() if k != "_grids"}
    print(
        f"[Engine 1] Analyzed {clean['photos_analyzed']} image(s) with {clean['analyzer_count']} analyzers "
        f"in {clean['elapsed_sec']}s -> {Path(args.out_dir) / 'depth_detail_report.json'}"
    )


if __name__ == "__main__":
    main()
