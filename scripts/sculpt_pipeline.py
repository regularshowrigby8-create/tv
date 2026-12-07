#!/usr/bin/env python3
"""
Unified Multi-Engine Photo-to-3D Human & Garment Sculpting Pipeline (`sculpt_pipeline.py`).

Architecture:
  - Engine 1 (`scripts/depth_detail_engine.py` — `MultiModalDepthDetailEngine`):
      Runs 15 neural, photometric, geometric, wavelet, and topological analyzers on reference
      photos to capture craniofacial depths, micro-wrinkles/relief, hair volume, and clothing
      collar/drape/fold/fabric details.
  - Engine 2 (`scripts/sculpt_logic_engine.py` — `SculptLogicVerificationEngine`):
      Pre-sculpt Z3 SMT solver (`z3-solver`) + cross-analyzer consensus & identity verification
      producing a `VerifiedSculptPlan`, followed by post-sculpt 10-check 3D mesh & garment
      poke-through verification (`trimesh` + `libigl` + `pymeshlab`) with an automatic
      solver-guided correction loop.
  - Sculptor Core (Blender 5.0 `bpy` + `bmesh` + MPFB2/MakeHuman + PyMeshLab):
      Applies 26+ verified craniofacial & body morph targets, sculpts facial micro-relief
      from Frankot-Chellappa SfS + Hessian wrinkle fields, sculpts cranial hair volume when
      present, generates a separate tailored 3D Garment & Collar submesh (`TailoredGarment`)
      displaced by PyWavelets + GUDHI fold fields with guaranteed outward skin clearance, and
      renders a studio Cycles preview.
  - Engine 3 (`scripts/build_offline_viewer.py`):
      Packages the verified multi-submesh `.glb`, Three.js WebGL PBR runtime, and analyzer/QA
      telemetry into a 100% self-contained offline HTML file (`offline_sculpture_viewer.html`).
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import bpy
import bmesh
import igl
import numpy as np
import pymeshlab
import trimesh

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_offline_viewer import build_offline_sculpture_html
from depth_detail_engine import MultiModalDepthDetailEngine
from sculpt_logic_engine import SculptLogicVerificationEngine

MODELS_DIR = ROOT_DIR / "studio" / "public" / "models"
REFS_DIR = ROOT_DIR / "references"
MPFB_SRC = ROOT_DIR / ".cache" / "mpfb2" / "src" / "mpfb"


def ensure_mpfb_loaded() -> None:
    ext_dir = Path(bpy.utils.user_resource("EXTENSIONS", path="user_default", create=True))
    link_path = ext_dir / "mpfb"
    if not link_path.exists():
        if link_path.is_symlink():
            link_path.unlink()
        os.symlink(str(MPFB_SRC.resolve()), str(link_path))
    bpy.ops.preferences.addon_enable(module="bl_ext.user_default.mpfb")


def mpfb_import(pkg_suffix: str, symbol: str) -> Any:
    for mod_name in list(sys.modules.keys()):
        if mod_name.endswith(pkg_suffix):
            mod = importlib.import_module(mod_name)
            return getattr(mod, symbol)
    raise RuntimeError(f"MPFB module ending with '{pkg_suffix}' not loaded")


def apply_bipolar_target(
    TargetService: Any,
    targets_root: str,
    human: Any,
    subdir: str,
    pos_name: str,
    neg_name: str,
    delta: float,
) -> None:
    val = float(np.clip(delta, -1.0, 1.0))
    if abs(val) < 0.015:
        return
    fname = pos_name if val > 0 else neg_name
    tpath = os.path.join(targets_root, subdir, fname)
    if os.path.exists(tpath):
        TargetService.load_target(human, tpath, weight=abs(val))


def _bilinear_sample_grid(grid: np.ndarray, u: float, v: float) -> float:
    """Sample a 2D float grid at normalized coordinates u, v in [0, 1]."""
    gh, gw = grid.shape
    fx = float(np.clip(u, 0.0, 1.0)) * (gw - 1)
    fy = float(np.clip(v, 0.0, 1.0)) * (gh - 1)
    x0, y0 = int(math.floor(fx)), int(math.floor(fy))
    x1, y1 = min(gw - 1, x0 + 1), min(gh - 1, y0 + 1)
    wx, wy = fx - x0, fy - y0
    v00 = float(grid[y0, x0])
    v10 = float(grid[y0, x1])
    v01 = float(grid[y1, x0])
    v11 = float(grid[y1, x1])
    return (1.0 - wy) * ((1.0 - wx) * v00 + wx * v10) + wy * ((1.0 - wx) * v01 + wx * v11)


def _srgb_to_linear(rgb: List[float]) -> Tuple[float, float, float]:
    out = []
    for c in rgb[:3]:
        x = float(np.clip(c, 0.01, 0.99))
        lin = x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4
        out.append(float(np.clip(lin, 0.002, 0.98)))
    return out[0], out[1], out[2]


def _create_pbr_material(
    name: str,
    rgb: List[float],
    roughness: float = 0.42,
    subsurface: float = 0.0,
    sheen: float = 0.0,
    specular_ior: float = 0.50,
) -> Any:
    mat = bpy.data.materials.new(name=name)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        r, g, b = _srgb_to_linear(rgb)
        bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0)
        bsdf.inputs["Roughness"].default_value = float(np.clip(roughness, 0.05, 0.98))
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = float(np.clip(specular_ior, 0.02, 1.0))
        if "Subsurface Weight" in bsdf.inputs and subsurface > 0:
            bsdf.inputs["Subsurface Weight"].default_value = float(subsurface)
        if "Sheen Weight" in bsdf.inputs and sheen > 0:
            bsdf.inputs["Sheen Weight"].default_value = float(sheen)
    return mat


def _build_tailored_garment_submesh(
    body_obj: Any,
    verified_plan: Dict[str, Any],
    cloth_folds_64: np.ndarray,
    is_bust: bool,
    z_chest_cut: float,
    x_sh_cut: float,
    full_h: float,
) -> Optional[Any]:
    """
    Extract and sculpt a separate, razor-clean 3D Tailored Garment & Collar submesh
    directly over the sculpted torso/shoulders using exact BMesh `bisect_plane` cuts
    (no stepped quad jaggedness!), displaced by Engine 1's SfS + Wavelet + GUDHI
    fold field and offset outward by Engine 2's Z3-verified `base_skin_clearance_mm`.
    """
    gp = verified_plan.get("garment_plan", {})
    if not gp.get("enabled", True):
        return None

    clearance_m = float(gp.get("base_skin_clearance_mm", 4.2)) * 0.001
    fold_amp_m = float(gp.get("fold_displacement_mm", 2.8)) * 0.001
    lapel_m = float(gp.get("collar_lapel_thickness_mm", 3.6)) * 0.001
    seam_m = float(gp.get("seam_ridge_mm", 1.1)) * 0.001
    collar_v = float(gp.get("collar_v_depth", 0.18))
    collar_w = float(gp.get("collar_opening_width", 0.42))
    drape_freq = float(gp.get("drape_frequency", 0.44))
    neckline_type = str(gp.get("neckline_type", "crew_or_shirt_collar"))

    bm = bmesh.new()
    bm.from_mesh(body_obj.data)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()

    zs = np.array([v.co.z for v in bm.verts], dtype=np.float32)
    z_top_head = float(zs.max())
    top_band = np.array([[v.co.x, v.co.y, v.co.z] for v in bm.verts if v.co.z > z_top_head - 0.16 * full_h], dtype=np.float32)
    head_w = float(np.percentile(top_band[:, 0], 98) - np.percentile(top_band[:, 0], 2)) if len(top_band) > 20 else 0.15

    z_collar_base = z_top_head - (1.36 * head_w)
    if "high_collar" in neckline_type or "mock" in neckline_type:
        z_collar_base += 0.12 * head_w
    z_hem = z_chest_cut if is_bust else (z_top_head - 0.44 * full_h)

    neck_half_x = (0.34 + 0.26 * collar_w) * head_w
    v_drop_m = (0.10 + 0.55 * collar_v) * head_w

    # 1. Exact planar bisect at bottom garment hem (removes everything below `z_hem` cleanly)
    geom_all = list(bm.verts) + list(bm.edges) + list(bm.faces)
    bmesh.ops.bisect_plane(
        bm,
        geom=geom_all,
        plane_co=(0.0, 0.0, z_hem + 0.0015),
        plane_no=(0.0, 0.0, -1.0),
        clear_outer=True,
    )

    # 2. Exact tilted planar bisect along the neckline / collar (higher at back of neck, scooping in front -Y)
    tilt_ny = 0.28 if ("v_neck" in neckline_type or "open" in neckline_type) else 0.16
    geom_all = list(bm.verts) + list(bm.edges) + list(bm.faces)
    bmesh.ops.bisect_plane(
        bm,
        geom=geom_all,
        plane_co=(0.0, -0.04, z_collar_base - 0.28 * v_drop_m),
        plane_no=(0.0, -tilt_ny, 1.0),
        clear_outer=True,
    )

    # 3. Exact sleeve/shoulder bisects matching the bust deltoid cuts cleanly (extended +4.5mm outward so sleeve cuffs cap the deltoids)
    if is_bust:
        for sign in (1.0, -1.0):
            geom_all = list(bm.verts) + list(bm.edges) + list(bm.faces)
            bmesh.ops.bisect_plane(
                bm,
                geom=geom_all,
                plane_co=(sign * (x_sh_cut + 0.0045), 0.0, z_chest_cut + 0.035 * full_h),
                plane_no=(sign * 1.0, 0.0, 0.22),
                clear_outer=True,
            )

    bm.faces.ensure_lookup_table()
    if len(bm.faces) < 40:
        bm.free()
        return None

    # Subdivide garment shell once, keeping exact planar bisect edges crisp!
    bmesh.ops.subdivide_edges(
        bm,
        edges=list(bm.edges),
        cuts=1,
        use_grid_fill=True,
    )
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()

    # Curve front V-neck or crew scoop smoothly by depressing collar-rim vertices on front (-Y) chest
    gx = np.array([v.co.x for v in bm.verts], dtype=np.float32)
    gz = np.array([v.co.z for v in bm.verts], dtype=np.float32)
    x_min, x_max = float(gx.min()), float(gx.max())
    z_min, z_max = float(gz.min()), float(gz.max())

    for v in bm.verts:
        if v.co.y < -0.02 and abs(v.co.x) < neck_half_x * 1.15 and v.co.z > (z_max - 0.055):
            nx_r = min(1.0, abs(v.co.x) / max(0.03, neck_half_x))
            rim_t = float(np.clip((v.co.z - (z_max - 0.055)) / 0.055, 0.0, 1.0))
            scoop = (1.0 - nx_r) if ("v_neck" in neckline_type or "open" in neckline_type) else math.cos(nx_r * math.pi * 0.5)
            v.co.z -= 0.45 * v_drop_m * scoop * rim_t

    bm.normal_update()
    gz = np.array([v.co.z for v in bm.verts], dtype=np.float32)
    z_min, z_max = float(gz.min()), float(gz.max())

    # Displace every garment vertex strictly OUTWARD along smooth vertex normal (`offset >= clearance_m`)
    # so Z3's zero skin-through-clothing invariant holds geometrically everywhere!
    for v in bm.verts:
        n = v.normal.copy()
        if n.length < 1e-6:
            continue
        u = (v.co.x - x_min) / (x_max - x_min + 1e-6)
        v_coord = 1.0 - (v.co.z - z_min) / (z_max - z_min + 1e-6)

        # 1. Sample real photo SfS + Wavelet fold grid from Engine 1 (`cloth_folds_64` in [-1, 1])
        photo_fold = _bilinear_sample_grid(cloth_folds_64, u, v_coord)
        fold_wave_01 = 0.5 + 0.5 * float(np.clip(photo_fold, -1.0, 1.0))

        # 2. Physical catenary chest drape + deltoid tension pipes modulated by `drape_frequency`
        k_freq = 4.0 + 8.0 * drape_freq
        catenary = 0.5 + 0.5 * math.cos((v.co.x * k_freq * 3.14159) + 1.8 * (z_max - v.co.z) * k_freq)
        drape_disp = fold_amp_m * (0.62 * fold_wave_01 + 0.38 * catenary) * (0.30 + 0.70 * v_coord)

        # 3. Smooth rolled collarband / lapel thickening along upper neckline rim
        collar_dist = max(0.0, (z_max - 0.008) - v.co.z)
        collar_band = math.exp(-collar_dist / 0.016) * lapel_m

        # 4. Tailored shoulder seam ridge along superior deltoid crest
        seam_ridge = 0.0
        if abs(v.co.x) > neck_half_x * 1.05 and abs(v.co.y + 0.035) < 0.016:
            seam_ridge = seam_m * math.exp(-((v.co.y + 0.035) / 0.011) ** 2)

        total_outward = clearance_m + drape_disp + collar_band + seam_ridge
        v.co += n * total_outward

    # Gentle Laplacian polish on garment interior while preserving fold crests
    bm.normal_update()
    garment_mesh_data = bpy.data.meshes.new("TailoredGarmentMesh")
    bm.to_mesh(garment_mesh_data)
    bm.free()

    for poly in garment_mesh_data.polygons:
        poly.use_smooth = True

    garment_obj = bpy.data.objects.new("TailoredGarment", garment_mesh_data)
    bpy.context.collection.objects.link(garment_obj)

    # Add Solidify modifier (inward towards skin by only 45% of clearance_m) + Catmull-Clark level 1 smoothing!
    sol = garment_obj.modifiers.new("ClothThickness", "SOLIDIFY")
    sol.thickness = min(0.0022, clearance_m * 0.45)
    sol.offset = -1.0  # thicken slightly inward while staying safely outside skin!
    sol.use_rim = True

    bpy.ops.object.select_all(action="DESELECT")
    garment_obj.select_set(True)
    bpy.context.view_layer.objects.active = garment_obj
    bpy.ops.object.modifier_apply(modifier=sol.name)

    mats = verified_plan.get("materials", {})
    cloth_mat = _create_pbr_material(
        name="GarmentFabricPBR",
        rgb=mats.get("garment_primary_rgb", [0.21, 0.26, 0.34]),
        roughness=float(gp.get("fabric_roughness", 0.62)),
        subsurface=0.0,
        sheen=float(gp.get("fabric_sheen", 0.32)),
    )
    garment_obj.data.materials.append(cloth_mat)
    return garment_obj


def _build_styled_hair_submesh(
    unmasked_mesh: Any,
    scalp_vert_indices: set[int],
    helper_hair_indices: set[int],
    verified_plan: Dict[str, Any],
    z_chest_cut: float,
    full_h: float,
) -> Optional[Any]:
    """
    Build a dedicated 3D Volumetric Curly Hair & Curtain-Fringe submesh (`SculptedHair`)
    from MPFB's `scalp` + `helper-hair` drapery shells when Engine 1 detects hair volume!
    """
    hair_mm = float(verified_plan.get("hair_cap_thickness_mm", 0.0))
    if hair_mm < 1.2:
        return None

    bm = bmesh.new()
    bm.from_mesh(unmasked_mesh)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    # Keep `scalp` + `helper-hair` polygons EXCEPT directly over the central facial window (`|x| < face_half_w` below `z_brow_cut`)!
    scalp_zs = [bm.verts[i].co.z for i in scalp_vert_indices if i < len(bm.verts)]
    z_crown_h = max(scalp_zs) if scalp_zs else float(max(v.co.z for v in bm.verts))
    z_brow_cut = z_crown_h - 0.056 * full_h
    face_half_w = 0.044 * full_h  # ~0.064m clear facial window width

    keep_faces = []
    for f in bm.faces:
        is_scalp_f = all(v.index in scalp_vert_indices for v in f.verts)
        is_hhair_f = all(v.index in helper_hair_indices for v in f.verts)
        if not (is_scalp_f or is_hhair_f):
            continue
        c = f.calc_center_median()
        if is_scalp_f:
            # Keep ALL side/temple & back scalp (`|x| >= face_half_w` or `y >= -0.055`),
            # only trimming the central forehead skin below `z_brow_cut + 0.006`!
            if (c.y < -0.055) and (abs(c.x) < face_half_w) and (c.z < z_brow_cut + 0.006):
                continue
        else:
            # `helper-hair` drapery: open clear facial window for forehead/brows, eyes, cheeks & lips,
            # while keeping parted curtain-bang top & lush cascading temple/shoulder/back curls!
            if (c.y < -0.052) and (abs(c.x) < face_half_w) and (c.z < z_brow_cut):
                continue
        keep_faces.append(f)

    if len(keep_faces) < 30:
        bm.free()
        return None

    keep_set = set(keep_faces)
    del_faces = [f for f in bm.faces if f not in keep_set]
    bmesh.ops.delete(bm, geom=del_faces, context="FACES")

    # Weld crown & upper fringe seams (`z >= z_crown_h - 0.070 * full_h`) so curtain bangs & top hair form a unified canopy
    # instead of separated strips, while keeping lower shoulder/back locks distinct for rich 360-degree curls!
    canopy_verts = [v for v in bm.verts if v.co.z >= (z_crown_h - 0.070 * full_h)]
    if canopy_verts:
        bmesh.ops.remove_doubles(bm, verts=canopy_verts, dist=0.0075)

    # Trim hair cleanly slightly above bust pedestal hem so long curls rest over shoulders
    geom_all = list(bm.verts) + list(bm.edges) + list(bm.faces)
    bmesh.ops.bisect_plane(
        bm,
        geom=geom_all,
        plane_co=(0.0, 0.0, z_chest_cut + 0.018 * full_h),
        plane_no=(0.0, 0.0, -1.0),
        clear_outer=True,
    )

    # Subdivide twice + smooth boundary rims slightly so locks & curtain fringe have soft, organic tapered tips
    bmesh.ops.subdivide_edges(
        bm,
        edges=list(bm.edges),
        cuts=2,
        use_grid_fill=True,
    )
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    b_verts = [v for v in bm.verts if v.is_boundary]
    for _ in range(3):
        bmesh.ops.smooth_vert(bm, verts=b_verts, factor=0.42, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    bm.normal_update()

    zs = np.array([v.co.z for v in bm.verts], dtype=np.float32)
    z_max = float(zs.max())
    z_min = float(zs.min())
    z_span = max(0.08, z_max - z_min)
    z_brow = z_brow_cut

    base_lift = (0.0020 + (hair_mm * 0.00038))
    for v in bm.verts:
        n = v.normal.copy()
        if n.length < 1e-6:
            continue
        radial = v.co.copy()
        radial.x = v.co.x
        radial.y = v.co.y + 0.042
        radial.z = max(0.0, (v.co.z - (z_max - 0.07)) * 0.45)
        if radial.length > 1e-5:
            radial.normalize()
        out_dir = (0.62 * n + 0.38 * radial)
        if out_dir.length > 1e-5:
            out_dir.normalize()

        cascade = float(np.clip((z_max - v.co.z) / z_span, 0.0, 1.0))

        # Keep crown sleek against skull (`0.22` at part/crown) while sculpting deep wavy ringlets down the locks!
        crown_taper = 0.22 + 0.78 * float(np.clip(cascade / 0.32, 0.0, 1.0))
        part_groove = 1.0 - 0.65 * math.exp(-((v.co.x / 0.008) ** 2)) * float(np.clip(1.0 - cascade * 2.5, 0.0, 1.0))

        theta = math.atan2(v.co.x, -(v.co.y + 0.04))
        strand_ridges = 0.5 + 0.5 * math.cos(theta * 34.0 + v.co.z * 46.0)
        curl_primary = 0.5 + 0.5 * math.sin(v.co.z * 112.0 + abs(v.co.x) * 68.0 + v.co.y * 45.0)
        curl_locks = 0.5 + 0.5 * math.cos(v.co.x * 155.0 - v.co.z * 88.0)
        curl_amp = (
            base_lift
            * crown_taper
            * part_groove
            * (0.45 + 1.15 * cascade)
            * (0.25 + 0.55 * strand_ridges + 0.55 * curl_primary + 0.40 * curl_locks)
        )

        # Expressive S-wave spiral ringlets along temple & shoulder locks
        if cascade > 0.16:
            sway_x = 0.0085 * (cascade - 0.16) * math.sin(v.co.z * 88.0 + v.co.y * 40.0 + (1.2 if v.co.x >= 0 else -1.2))
            sway_y = 0.0055 * (cascade - 0.16) * math.cos(v.co.z * 88.0 + abs(v.co.x) * 55.0)
            v.co.x += sway_x + (0.004 * cascade * (1.0 if v.co.x >= 0 else -1.0))
            v.co.y += sway_y - 0.004 * cascade

        # Soft center-parted curtain-bangs arch above eyebrows + temple sweep!
        if v.co.y < -0.065 and v.co.z >= (z_brow - 0.025) and abs(v.co.x) < face_half_w * 1.15:
            center_arch = math.exp(-((v.co.x / (0.35 * face_half_w)) ** 2))
            v.co.z += 0.015 * center_arch
            v.co.y += 0.0055 * (0.5 + 0.5 * center_arch)
            if abs(v.co.x) > 0.003:
                v.co.x += (0.0055 * (1.0 - center_arch)) * (1.0 if v.co.x > 0 else -1.0)
            curl_amp *= (0.35 + 0.30 * (1.0 - center_arch))

        v.co += out_dir * curl_amp

    bm.normal_update()
    hair_mesh = bpy.data.meshes.new("SculptedHairMesh")
    bm.to_mesh(hair_mesh)
    bm.free()

    for poly in hair_mesh.polygons:
        poly.use_smooth = True

    hair_obj = bpy.data.objects.new("SculptedHair", hair_mesh)
    bpy.context.collection.objects.link(hair_obj)

    sol = hair_obj.modifiers.new("HairThickness", "SOLIDIFY")
    sol.thickness = 0.0024
    sol.offset = 1.0
    sol.use_rim = True
    bpy.ops.object.select_all(action="DESELECT")
    hair_obj.select_set(True)
    bpy.context.view_layer.objects.active = hair_obj
    bpy.ops.object.modifier_apply(modifier=sol.name)

    # Use Smooth modifier (preserving crisp spiral curl waves!) instead of heavy Subsurf
    h_sm = hair_obj.modifiers.new("HairPolish", "SMOOTH")
    h_sm.factor = 0.35
    h_sm.iterations = 2
    bpy.ops.object.modifier_apply(modifier=h_sm.name)

    mats = verified_plan.get("materials", {})
    # Rich jet-brown/espresso hair (`#181013` sRGB) with low dielectric specular (`specular_ior=0.14`) so studio lights don't wash it gray!
    raw_hair_rgb = mats.get("hair_rgb", [0.10, 0.068, 0.078])
    deep_hair_rgb = [min(0.095, float(c) * 0.72) for c in raw_hair_rgb]
    hair_mat = _create_pbr_material(
        name="SculptedHairPBR",
        rgb=deep_hair_rgb,
        roughness=0.58,
        sheen=0.18,
        specular_ior=0.14,
    )
    hair_obj.data.materials.append(hair_mat)
    return hair_obj


def _apply_facial_micro_relief_and_hair(
    sculpt_obj: Any,
    verified_plan: Dict[str, Any],
    face_relief_64: np.ndarray,
) -> None:
    """
    Sculpt subtle facial micro-relief (nasolabial folds, forehead lines, lip vermilion contour,
    and SfS relief from Engine 1) plus cranial hair volume onto the high-res head mesh.
    """
    relief_m = float(verified_plan.get("face_micro_relief_mm", 0.75)) * 0.001
    hair_m = float(verified_plan.get("hair_cap_thickness_mm", 0.0)) * 0.001

    bm = bmesh.new()
    bm.from_mesh(sculpt_obj.data)
    bm.verts.ensure_lookup_table()
    bm.normal_update()

    zs = np.array([v.co.z for v in bm.verts], dtype=np.float32)
    z_crown = float(zs.max())
    z_chin_approx = z_crown - 0.215

    # Head/face bounding box on front (-Y) hemisphere
    face_verts = [
        v for v in bm.verts
        if (z_chin_approx <= v.co.z <= z_crown - 0.02) and (v.co.y < -0.045) and (abs(v.co.x) < 0.088)
    ]
    if face_verts:
        fx_min = min(v.co.x for v in face_verts)
        fx_max = max(v.co.x for v in face_verts)
        fz_min = min(v.co.z for v in face_verts)
        fz_max = max(v.co.z for v in face_verts)

        has_photo_relief = float(np.std(face_relief_64)) > 1e-4
        for v in face_verts:
            if not has_photo_relief:
                continue
            u = (v.co.x - fx_min) / (fx_max - fx_min + 1e-6)
            vv = 1.0 - (v.co.z - fz_min) / (fz_max - fz_min + 1e-6)
            # Attenuate around eye sockets so eyeballs/eyelids stay crisp
            eye_band = math.exp(-((vv - 0.40) / 0.08) ** 2)
            edge_fade = math.sin(math.pi * float(np.clip(u, 0.02, 0.98))) * math.sin(math.pi * float(np.clip(vv, 0.02, 0.98)))
            sfs_val = _bilinear_sample_grid(face_relief_64, u, vv)
            disp = relief_m * 0.55 * sfs_val * edge_fade * (1.0 - 0.75 * eye_band)
            v.co += v.normal * disp

    # Note: volumetric hair is now sculpted onto the dedicated `SculptedHair` submesh (`_build_styled_hair_submesh`),
    # so keep cranial skull bone clean underneath!
    if False and hair_m > 0.001:
        for v in bm.verts:
            if v.co.z < (z_crown - 0.165):
                continue
            # Scalp mask: crown, back of head (+Y), and temples (|X| > 0.062), excluding front facial mask
            is_scalp = (v.co.z > z_crown - 0.055) or (v.co.y > -0.045) or (abs(v.co.x) > 0.068 and v.co.z > z_crown - 0.13)
            if not is_scalp:
                continue
            height_t = float(np.clip((v.co.z - (z_crown - 0.165)) / 0.15, 0.0, 1.0))
            front_taper = float(np.clip((v.co.y - (-0.115)) / 0.065, 0.0, 1.0)) if v.co.z < z_crown - 0.045 else 1.0
            strand_wave = 1.0 + 0.16 * math.sin(v.co.x * 95.0 + v.co.z * 40.0)
            v.co += v.normal * (hair_m * height_t * front_taper * strand_wave)

    bm.normal_update()
    bm.to_mesh(sculpt_obj.data)
    bm.free()


def build_verified_sculpture(
    verified_plan: Dict[str, Any],
    grids: Dict[str, np.ndarray],
) -> List[Any]:
    """Build the human + facial micro-relief + tailored 3D garment + plinth in Blender."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ensure_mpfb_loaded()

    HumanService = mpfb_import("mpfb.services.humanservice", "HumanService")
    TargetService = mpfb_import("mpfb.services.targetservice", "TargetService")
    LocationService = mpfb_import("mpfb.services.locationservice", "LocationService")
    HumanObjectProperties = mpfb_import("mpfb.entities.objectproperties", "HumanObjectProperties")

    human = HumanService.create_human(
        mask_helpers=True,
        detailed_helpers=True,
        extra_vertex_groups=True,
        feet_on_ground=True,
        scale=0.1,
    )

    mt = verified_plan["morph_targets"]
    HumanObjectProperties.set_value("gender", float(mt["gender"]), entity_reference=human)
    HumanObjectProperties.set_value("age", float(mt["age"]), entity_reference=human)
    HumanObjectProperties.set_value("weight", float(mt["weight"]), entity_reference=human)
    HumanObjectProperties.set_value("muscle", float(mt["muscle"]), entity_reference=human)
    TargetService.reapply_macro_details(human)

    targets_root = LocationService.get_mpfb_data("targets")

    # Apply all 26 Z3-verified craniofacial, neck & shoulder morph targets
    bipolar_specs = [
        ("head", "head-scale-horiz-incr.target.gz", "head-scale-horiz-decr.target.gz", mt["head_horiz_scale"]),
        ("forehead", "forehead-scale-vert-incr.target.gz", "forehead-scale-vert-decr.target.gz", mt["forehead_height"]),
        ("forehead", "forehead-trans-backward.target.gz", "forehead-trans-forward.target.gz", mt["forehead_slope"]),
        ("eyebrows", "eyebrows-trans-up.target.gz", "eyebrows-trans-down.target.gz", mt["brow_height"]),
        ("eyebrows", "eyebrows-angle-up.target.gz", "eyebrows-angle-down.target.gz", mt["brow_arch"]),
        ("nose", "nose-scale-vert-incr.target.gz", "nose-scale-vert-decr.target.gz", mt["nose_vert_scale"]),
        ("nose", "nose-scale-horiz-incr.target.gz", "nose-scale-horiz-decr.target.gz", mt["nose_horiz_scale"]),
        ("nose", "nose-scale-depth-incr.target.gz", "nose-scale-depth-decr.target.gz", mt["nose_depth_scale"]),
        ("nose", "nose-hump-incr.target.gz", "nose-hump-decr.target.gz", mt["nose_hump"]),
        ("nose", "nose-point-up.target.gz", "nose-point-down.target.gz", mt["nose_tip_angle"]),
        ("mouth", "mouth-upperlip-volume-incr.target.gz", "mouth-upperlip-volume-decr.target.gz", mt["upper_lip_volume"]),
        ("mouth", "mouth-lowerlip-volume-incr.target.gz", "mouth-lowerlip-volume-decr.target.gz", mt["lower_lip_volume"]),
        ("mouth", "mouth-scale-horiz-incr.target.gz", "mouth-scale-horiz-decr.target.gz", mt["mouth_width"]),
        ("mouth", "mouth-cupidsbow-incr.target.gz", "mouth-cupidsbow-decr.target.gz", mt["cupids_bow"]),
        ("mouth", "mouth-laugh-lines-in.target.gz", "mouth-laugh-lines-out.target.gz", mt["laugh_lines"]),
        ("mouth", "mouth-angles-up.target.gz", "mouth-angles-down.target.gz", 0.24),
        ("chin", "chin-width-incr.target.gz", "chin-width-decr.target.gz", mt["chin_width"]),
        ("chin", "chin-height-incr.target.gz", "chin-height-decr.target.gz", mt["chin_height"]),
        ("chin", "chin-prominent-incr.target.gz", "chin-prominent-decr.target.gz", mt["chin_prominence"]),
        ("neck", "neck-scale-horiz-incr.target.gz", "neck-scale-horiz-decr.target.gz", mt["neck_width"]),
        ("torso", "measure-shoulder-dist-incr.target.gz", "measure-shoulder-dist-decr.target.gz", mt["shoulder_width"]),
    ]
    for subdir, pos_f, neg_f, val in bipolar_specs:
        apply_bipolar_target(TargetService, targets_root, human, subdir, pos_f, neg_f, float(val))

    for side in ("l", "r"):
        apply_bipolar_target(
            TargetService, targets_root, human, "eyes",
            f"{side}-eye-trans-out.target.gz", f"{side}-eye-trans-in.target.gz", float(mt["eye_spacing"])
        )
        apply_bipolar_target(
            TargetService, targets_root, human, "eyes",
            f"{side}-eye-scale-incr.target.gz", f"{side}-eye-scale-decr.target.gz", float(mt["eye_scale"])
        )
        apply_bipolar_target(
            TargetService, targets_root, human, "eyes",
            f"{side}-eye-corner2-up.target.gz", f"{side}-eye-corner2-down.target.gz", float(mt["eye_tilt"])
        )
        apply_bipolar_target(
            TargetService, targets_root, human, "cheek",
            f"{side}-cheek-bones-incr.target.gz", f"{side}-cheek-bones-decr.target.gz", float(mt["cheekbone_prominence"])
        )
        apply_bipolar_target(
            TargetService, targets_root, human, "cheek",
            f"{side}-cheek-volume-incr.target.gz", f"{side}-cheek-volume-decr.target.gz", float(mt["cheek_volume"])
        )
        apply_bipolar_target(
            TargetService, targets_root, human, "cheek",
            f"{side}-cheek-inner-incr.target.gz", f"{side}-cheek-inner-decr.target.gz", float(mt["cheek_volume"]) * 0.65
        )
        apply_bipolar_target(
            TargetService, targets_root, human, "ears",
            f"{side}-ear-scale-incr.target.gz", f"{side}-ear-scale-decr.target.gz", float(mt["ear_scale"])
        )

    # Capture `scalp` and `helper-hair` vertex index sets + morphed unmasked mesh BEFORE removing `human`
    scalp_vg = human.vertex_groups.get("scalp")
    hhair_vg = human.vertex_groups.get("helper-hair")
    scalp_idx_set = {
        v.index for v in human.data.vertices
        if scalp_vg and any(g.group == scalp_vg.index and g.weight > 0.1 for g in v.groups)
    }
    hhair_idx_set = {
        v.index for v in human.data.vertices
        if hhair_vg and any(g.group == hhair_vg.index and g.weight > 0.1 for g in v.groups)
    }

    # Keep eyeballs visible alongside body & capture multi-material vertex groups (`lips`, `helper-l-eye`, `helper-r-eye`)
    body_vg = human.vertex_groups.get("body")
    for eye_vg_name in ("helper-l-eye", "helper-r-eye"):
        evg = human.vertex_groups.get(eye_vg_name)
        if evg and body_vg:
            eye_verts = [
                v.index for v in human.data.vertices
                if any(g.group == evg.index and g.weight > 0.1 for g in v.groups)
            ]
            body_vg.add(eye_verts, 1.0, "REPLACE")

    # Assign multi-material slots (0=Skin, 1=Lips, 2=Sclera, 3=Iris/Pupil) directly on `human` polygons BEFORE bake/subsurf!
    mats = verified_plan.get("materials", {})
    lips_vg = human.vertex_groups.get("lips")
    leye_vg = human.vertex_groups.get("helper-l-eye")
    reye_vg = human.vertex_groups.get("helper-r-eye")
    lips_set = {v.index for v in human.data.vertices if lips_vg and any(g.group == lips_vg.index and g.weight > 0.15 for g in v.groups)}
    leye_set = {v.index for v in human.data.vertices if leye_vg and any(g.group == leye_vg.index and g.weight > 0.15 for g in v.groups)}
    reye_set = {v.index for v in human.data.vertices if reye_vg and any(g.group == reye_vg.index and g.weight > 0.15 for g in v.groups)}

    # Temporarily disable ALL mask modifiers to snapshot full morphed topology (`scalp` + `helper-hair`)
    toggled_mods = []
    for md in human.modifiers:
        if md.type == "MASK" and md.show_viewport:
            md.show_viewport = False
            toggled_mods.append(md)
    bpy.context.view_layer.update()
    unmasked_eval = human.evaluated_get(bpy.context.evaluated_depsgraph_get())
    unmasked_mesh = bpy.data.meshes.new_from_object(unmasked_eval)

    # Create & bind 4 anatomical PBR materials on `human` BEFORE baking/subsurf so lips, sclera & irises preserve exact borders!
    skin_mat = _create_pbr_material(
        name="HumanSkinPBR",
        rgb=mats.get("skin_rgb", [0.76, 0.62, 0.54]),
        roughness=float(mats.get("skin_roughness", 0.38)),
        subsurface=0.20,
    )
    lip_mat = _create_pbr_material(
        name="HumanLipsPBR",
        rgb=mats.get("lip_rgb", [0.69, 0.39, 0.41]),
        roughness=0.28,
        subsurface=0.25,
    )
    brow_mat = _create_pbr_material(
        name="HumanEyebrowPBR",
        rgb=[0.20, 0.135, 0.14],
        roughness=0.68,
        subsurface=0.05,
        specular_ior=0.14,
    )
    sclera_mat = _create_pbr_material(
        name="HumanEyeScleraPBR",
        rgb=[0.93, 0.92, 0.91],
        roughness=0.09,
        subsurface=0.10,
    )
    iris_mat = _create_pbr_material(
        name="HumanEyeIrisPBR",
        rgb=[0.18, 0.11, 0.09],
        roughness=0.05,
        subsurface=0.05,
    )
    human.data.materials.clear()
    for m in (skin_mat, lip_mat, sclera_mat, iris_mat, brow_mat):
        human.data.materials.append(m)

    # Compute morphed eyeball centers from `unmasked_mesh` so anterior iris/pupil cap gets `material_index = 3`
    # and arched eyebrow bands right above each eye get `material_index = 4`!
    eye_sets = [("L", leye_set), ("R", reye_set)]
    eye_bounds = {}
    for label, eset in eye_sets:
        if eset:
            eys = [unmasked_mesh.vertices[i].co.y for i in eset if i < len(unmasked_mesh.vertices)]
            exz = [(unmasked_mesh.vertices[i].co.x, unmasked_mesh.vertices[i].co.z) for i in eset if i < len(unmasked_mesh.vertices)]
            if eys:
                y_front = min(eys)
                y_back = max(eys)
                cx = sum(p[0] for p in exz) / len(exz)
                cz = sum(p[1] for p in exz) / len(exz)
                rad = max(0.008, 0.5 * (y_back - y_front))
                eye_bounds[label] = (cx, y_front, cz, rad)

    for poly in human.data.polygons:
        v_ids = poly.vertices
        if lips_set and all(vi in lips_set for vi in v_ids):
            poly.material_index = 1
        elif (leye_set and all(vi in leye_set for vi in v_ids)) or (reye_set and all(vi in reye_set for vi in v_ids)):
            label = "L" if (leye_set and all(vi in leye_set for vi in v_ids)) else "R"
            if label in eye_bounds:
                cx, y_front, cz, rad = eye_bounds[label]
                pts = [unmasked_mesh.vertices[vi].co for vi in v_ids]
                py = sum(p.y for p in pts) / len(pts)
                px = sum(p.x for p in pts) / len(pts)
                pz = sum(p.z for p in pts) / len(pts)
                r_2d = math.hypot(px - cx, pz - cz)
                if py < (y_front + 0.36 * rad) and r_2d < (0.54 * rad):
                    poly.material_index = 3
                else:
                    poly.material_index = 2
            else:
                poly.material_index = 2
        else:
            poly.material_index = 0

    for md in toggled_mods:
        md.show_viewport = True

    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = human.evaluated_get(depsgraph)
    baked_mesh = bpy.data.meshes.new_from_object(eval_obj)

    body_obj = bpy.data.objects.new("HumanBodySculpt", baked_mesh)
    bpy.context.collection.objects.link(body_obj)
    bpy.data.objects.remove(human, do_unlink=True)

    bpy.context.view_layer.objects.active = body_obj
    body_obj.select_set(True)

    is_bust = verified_plan.get("sculpt_mode", "bust") == "bust"
    # Measure actual full-body height `full_h` and crown `z_crown_full` BEFORE bisecting so busts work for all heights!
    body_zs_full = np.array([v.co.z for v in body_obj.data.vertices], dtype=np.float32)
    z_crown_full = float(body_zs_full.max())
    full_h = max(0.5, z_crown_full - float(body_zs_full.min()))
    z_chest_cut = z_crown_full - 0.252 * full_h
    x_sh_cut = 0.125 * full_h

    # Build Tailored 3D Garment & Collar submesh from uncut body using exact `bisect_plane` cuts!
    garment_obj = _build_tailored_garment_submesh(
        body_obj=body_obj,
        verified_plan=verified_plan,
        cloth_folds_64=grids.get("cloth_folds_64", np.zeros((64, 64), dtype=np.float32)),
        is_bust=is_bust,
        z_chest_cut=z_chest_cut,
        x_sh_cut=x_sh_cut,
        full_h=full_h,
    )

    # Build 3D Volumetric Curly Hair & Curtain-Fringe submesh (`SculptedHair`) when hair volume detected!
    hair_obj = _build_styled_hair_submesh(
        unmasked_mesh=unmasked_mesh,
        scalp_vert_indices=scalp_idx_set,
        helper_hair_indices=hhair_idx_set,
        verified_plan=verified_plan,
        z_chest_cut=z_chest_cut,
        full_h=full_h,
    )
    bpy.data.meshes.remove(unmasked_mesh)

    bpy.ops.object.select_all(action="DESELECT")
    body_obj.select_set(True)
    bpy.context.view_layer.objects.active = body_obj

    if is_bust:
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.bisect(
            plane_co=(0.0, 0.0, z_chest_cut),
            plane_no=(0.0, 0.0, -1.0),
            use_fill=True,
            clear_outer=True,
        )
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.bisect(
            plane_co=(x_sh_cut - 0.004, 0.0, z_chest_cut + 0.035 * full_h),
            plane_no=(1.0, 0.0, 0.22),
            use_fill=True,
            clear_outer=True,
        )
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.bisect(
            plane_co=(-(x_sh_cut - 0.004), 0.0, z_chest_cut + 0.035 * full_h),
            plane_no=(-1.0, 0.0, 0.22),
            use_fill=True,
            clear_outer=True,
        )
        bpy.ops.object.mode_set(mode="OBJECT")

    # Subdivide body for high-resolution facial anatomy & apply Engine 1 SfS micro-relief + smooth 3D sculpted eyebrows
    bpy.ops.object.select_all(action="DESELECT")
    body_obj.select_set(True)
    bpy.context.view_layer.objects.active = body_obj
    sub = body_obj.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    bpy.ops.object.modifier_apply(modifier=sub.name)

    if eye_bounds:
        from mathutils.bvhtree import BVHTree
        body_bvh = BVHTree.FromObject(body_obj, bpy.context.evaluated_depsgraph_get())
        body_bm = bmesh.new()
        body_bm.from_mesh(body_obj.data)
        for label, (cx, y_front, cz, rad) in eye_bounds.items():
            sign = 1.0 if label == "L" else -1.0
            n_seg = 22
            ring_verts = []
            for k in range(n_seg + 1):
                t = k / float(n_seg)  # 0 = medial (inner brow), 1 = lateral (outer brow tail)
                dx_lat = -0.0120 + 0.0310 * t
                px = cx + sign * dx_lat
                arch_z = cz + 0.0162 + 0.0030 * math.sin(t * math.pi * 0.88) - 0.0018 * (t ** 2)
                half_h = 0.0022 * math.sin(math.pi * (0.12 + 0.82 * t)) * (1.0 - 0.42 * max(0.0, t - 0.52))
                row = []
                for dz, lift in ((-half_h, 0.0003), (0.0, 0.0008), (half_h, 0.0003)):
                    ray_orig = (px, y_front - 0.035, arch_z + dz)
                    hit_loc, hit_norm, _, _ = body_bvh.ray_cast(ray_orig, (0.0, 1.0, 0.0), 0.08)
                    if hit_loc is not None and hit_norm is not None:
                        co = hit_loc + hit_norm * lift
                    else:
                        py_fb = (y_front - 0.001) + 0.009 * (t ** 1.8)
                        co = (px, py_fb - lift, arch_z + dz)
                    row.append(body_bm.verts.new(co))
                ring_verts.append(row)
            for k in range(n_seg):
                b0, m0, t0 = ring_verts[k]
                b1, m1, t1 = ring_verts[k + 1]
                # Ensure outward (-Y) winding for both L (`sign=+1`) and R (`sign=-1`)
                if sign > 0:
                    f1 = body_bm.faces.new((b0, b1, m1, m0))
                    f2 = body_bm.faces.new((m0, m1, t1, t0))
                else:
                    f1 = body_bm.faces.new((b1, b0, m0, m1))
                    f2 = body_bm.faces.new((m1, m0, t0, t1))
                f1.material_index = 4
                f2.material_index = 4
                f1.smooth = True
                f2.smooth = True
        body_bm.normal_update()
        body_bm.to_mesh(body_obj.data)
        body_bm.free()

    _apply_facial_micro_relief_and_hair(
        sculpt_obj=body_obj,
        verified_plan=verified_plan,
        face_relief_64=grids.get("face_relief_64", np.zeros((64, 64), dtype=np.float32)),
    )

    scene_objs = [body_obj]
    if hair_obj is not None:
        scene_objs.append(hair_obj)
    if garment_obj is not None:
        scene_objs.append(garment_obj)

    if is_bust:
        col_r = 0.044 * full_h
        col_d = 0.038 * full_h
        disc_r = 0.070 * full_h
        disc_d = 0.020 * full_h
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=64, radius=col_r, depth=col_d, location=(0.0, -0.025 * full_h, z_chest_cut - 0.5 * col_d)
        )
        column = bpy.context.active_object
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=64, radius=disc_r, depth=disc_d, location=(0.0, -0.025 * full_h, z_chest_cut - col_d - 0.4 * disc_d)
        )
        base_disc = bpy.context.active_object
        for p_obj in (column, base_disc):
            bev = p_obj.modifiers.new("Bevel", "BEVEL")
            bev.width = 0.004
            bev.segments = 3
            bpy.ops.object.select_all(action="DESELECT")
            p_obj.select_set(True)
            bpy.context.view_layer.objects.active = p_obj
            bpy.ops.object.modifier_apply(modifier=bev.name)

        bpy.ops.object.select_all(action="DESELECT")
        column.select_set(True)
        base_disc.select_set(True)
        bpy.context.view_layer.objects.active = column
        bpy.ops.object.join()
        plinth_obj = bpy.context.active_object
        plinth_obj.name = "SculpturePedestal"
        for poly in plinth_obj.data.polygons:
            poly.use_smooth = True
        plinth_mat = _create_pbr_material(
            name="PedestalBronzeStone",
            rgb=[0.16, 0.165, 0.18],
            roughness=0.35,
        )
        plinth_obj.data.materials.append(plinth_mat)
        scene_objs.append(plinth_obj)

    for obj in scene_objs:
        for poly in obj.data.polygons:
            poly.use_smooth = True

    # Uniformly center & normalize ALL submeshes in world space, then reset object transforms to identity!
    bpy.context.view_layer.update()
    all_pts = []
    for obj in scene_objs:
        mw = obj.matrix_world.copy()
        all_pts.extend([np.array(mw @ v.co, dtype=np.float64) for v in obj.data.vertices])
    pts_np = np.vstack(all_pts)
    bmin = pts_np.min(axis=0)
    bmax = pts_np.max(axis=0)
    center = 0.5 * (bmin + bmax)
    max_dim = float(np.max(bmax - bmin))
    scale_factor = 1.80 / max(1e-5, max_dim)

    for obj in scene_objs:
        mw = obj.matrix_world.copy()
        for v in obj.data.vertices:
            wco = mw @ v.co
            v.co.x = (wco.x - center[0]) * scale_factor
            v.co.y = (wco.y - center[1]) * scale_factor
            v.co.z = (wco.z - center[2]) * scale_factor
        obj.matrix_world.identity()
        obj.location = (0.0, 0.0, 0.0)
        obj.rotation_euler = (0.0, 0.0, 0.0)
        obj.scale = (1.0, 1.0, 1.0)
        obj.data.update()
    bpy.context.view_layer.update()

    return scene_objs


def export_and_render_scene(scene_objs: List[Any], out_prefix: str = "current_sculpt") -> Dict[str, Any]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    glb_path = MODELS_DIR / f"{out_prefix}.glb"
    obj_path = MODELS_DIR / f"{out_prefix}.obj"
    preview_path = MODELS_DIR / f"{out_prefix}_preview.png"

    bpy.ops.object.select_all(action="DESELECT")
    for obj in scene_objs:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = scene_objs[0]

    # Export uncompressed GLB (no Draco external WASM needed -> works 100% offline!)
    bpy.ops.export_scene.gltf(
        filepath=str(glb_path),
        export_format="GLB",
        use_selection=True,
        export_draco_mesh_compression_enable=False,
    )

    bpy.ops.wm.obj_export(
        filepath=str(obj_path),
        export_selected_objects=True,
        export_materials=False,
        forward_axis="NEGATIVE_Z",
        up_axis="Y",
    )

    # Polish unified OBJ via PyMeshLab Taubin non-shrinking filter for SculptGL clay sculpting
    ms = pymeshlab.MeshSet()
    ms.load_new_mesh(str(obj_path))
    ms.apply_filter("apply_coord_taubin_smoothing", lambda_=0.38, mu=-0.40, stepsmoothnum=2)
    ms.save_current_mesh(str(obj_path))

    # Studio 3-point portrait lighting & 3/4 portrait camera
    bpy.ops.object.camera_add(
        location=(0.88, -3.22, 0.14),
        rotation=(math.radians(87.2), 0.0, math.radians(15.2)),
    )
    cam = bpy.context.active_object
    cam.data.lens = 62
    bpy.context.scene.camera = cam

    bpy.ops.object.light_add(
        type="AREA",
        location=(1.9, -2.0, 1.6),
        rotation=(math.radians(55), 0.0, math.radians(42)),
    )
    key = bpy.context.active_object
    key.data.energy = 170
    key.data.size = 1.6
    key.data.color = (1.0, 0.96, 0.92)

    bpy.ops.object.light_add(
        type="AREA",
        location=(-2.0, -1.6, 0.5),
        rotation=(math.radians(75), 0.0, math.radians(-48)),
    )
    fill = bpy.context.active_object
    fill.data.energy = 65
    fill.data.size = 2.2
    fill.data.color = (0.86, 0.92, 1.0)

    bpy.ops.object.light_add(
        type="AREA",
        location=(-0.5, 1.9, 1.5),
        rotation=(math.radians(-125), 0.0, math.radians(15)),
    )
    rim = bpy.context.active_object
    rim.data.energy = 140
    rim.data.size = 1.5

    world = bpy.data.worlds.new("StudioWorld")
    bpy.context.scene.world = world
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.04, 0.045, 0.058, 1.0)

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 32
    scene.render.resolution_x = 768
    scene.render.resolution_y = 768
    scene.render.filepath = str(preview_path)
    bpy.ops.render.render(write_still=True)

    tm = trimesh.load(str(obj_path), force="mesh")
    v_arr = np.asarray(tm.vertices, dtype=np.float64)
    f_arr = np.asarray(tm.faces, dtype=np.int64)
    bary = igl.barycenter(v_arr, f_arr)

    return {
        "name": out_prefix,
        "vertices": int(len(v_arr)),
        "faces": int(len(f_arr)),
        "submeshes": [obj.name for obj in scene_objs],
        "barycenter_count": int(len(bary)),
        "glb_path": str(glb_path),
        "preview_path": str(preview_path),
        "glb_url": f"/models/{glb_path.name}",
        "obj_url": f"/models/{obj_path.name}",
        "preview_url": f"/models/{preview_path.name}",
        "offline_viewer_url": "/models/offline_sculpture_viewer.html",
    }


def run_full_pipeline(image_paths: List[Path], out_prefix: str = "current_sculpt") -> Dict[str, Any]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Step 1: Engine 1 — 15-Analyzer Depth, Face & Clothing Detail Engine
    # ------------------------------------------------------------------
    print(f"[Pipeline] Running Engine 1 (15 analyzers) on {len(image_paths)} reference photo(s)...")
    depth_engine = MultiModalDepthDetailEngine()
    analysis_report = depth_engine.analyze_images(image_paths, out_dir=MODELS_DIR)
    grids = analysis_report.get("_grids", {})

    # ------------------------------------------------------------------
    # Step 2 & 3: Engine 2 (Z3 Solver) + Blender Sculpt + Closed-Loop QA
    # ------------------------------------------------------------------
    logic_engine = SculptLogicVerificationEngine()
    corrections: Dict[str, float] = {}
    verified_plan: Dict[str, Any] = {}
    export_meta: Dict[str, Any] = {}
    qa_report: Dict[str, Any] = {}

    max_attempts = 2
    for attempt in range(1, max_attempts + 1):
        print(f"[Pipeline] Engine 2 Z3 Pre-Sculpt Solver (pass {attempt}/{max_attempts})...")
        verified_plan = logic_engine.synthesize_verified_plan(
            analysis_report, correction_adjustments=corrections
        )
        with open(MODELS_DIR / "verified_sculpt_plan.json", "w") as f:
            json.dump(verified_plan, f, indent=2)

        print("[Pipeline] Sculpting anatomical human, facial micro-relief & tailored 3D garment in Blender 5.0...")
        scene_objs = build_verified_sculpture(verified_plan, grids)
        export_meta = export_and_render_scene(scene_objs, out_prefix=out_prefix)

        print("[Pipeline] Engine 2 Post-Sculpt 10-Point Geometric & Garment QA Verification...")
        qa_report = logic_engine.verify_sculpted_mesh(
            glb_path=Path(export_meta["glb_path"]),
            verified_plan=verified_plan,
            preview_path=Path(export_meta["preview_path"]),
        )
        qa_report["attempt"] = attempt
        with open(MODELS_DIR / "verification_report.json", "w") as f:
            json.dump(qa_report, f, indent=2)

        if qa_report["overall_passed"] or not qa_report.get("recommended_corrections"):
            break

        for k, delta in qa_report["recommended_corrections"].items():
            corrections[k] = corrections.get(k, 0.0) + float(delta)
        print(f"[Pipeline] Auto-correcting sculpt with Engine 2 feedback: {corrections}")

    # ------------------------------------------------------------------
    # Step 4: Engine 3 — Self-Contained Offline 3D Sculpture Viewer File
    # ------------------------------------------------------------------
    print("[Pipeline] Engine 3 Building standalone zero-network Offline 3D Sculpture HTML file...")
    offline_info = build_offline_sculpture_html(
        glb_path=Path(export_meta["glb_path"]),
        analysis_report_path=MODELS_DIR / "depth_detail_report.json",
        verification_report_path=MODELS_DIR / "verification_report.json",
        out_html_paths=[
            ROOT_DIR / "offline_sculpture_viewer.html",
            MODELS_DIR / "offline_sculpture_viewer.html",
        ],
    )

    clean_analysis = {k: v for k, v in analysis_report.items() if k != "_grids"}
    manifest = {
        **export_meta,
        "offline_bundle": offline_info,
        "engine1_summary": {
            "analyzer_count": clean_analysis["analyzer_count"],
            "photos_analyzed": clean_analysis["photos_analyzed"],
            "faces_detected": clean_analysis["faces_detected"],
            "clothing_details": clean_analysis["clothing_and_fabric_details"],
            "chromatics": clean_analysis["chromatics_and_materials"],
        },
        "engine2_verification": {
            "overall_passed": qa_report["overall_passed"],
            "quality_score_pct": qa_report["quality_score_pct"],
            "checks_passed": qa_report["checks_passed"],
            "checks_total": qa_report["checks_total"],
            "solver_status": verified_plan["solver_status"],
            "z3_constraints_checked": verified_plan["z3_constraints_checked"],
            "analyzer_consensus_score": verified_plan["analyzer_consensus_score"],
        },
    }
    with open(MODELS_DIR / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"[Pipeline Complete] {export_meta['vertices']:,} verts, {export_meta['faces']:,} faces | "
        f"QA: {qa_report['checks_passed']}/{qa_report['checks_total']} ({qa_report['quality_score_pct']}%) | "
        f"Offline file: {ROOT_DIR / 'offline_sculpture_viewer.html'} ({offline_info['offline_size_mb']} MB)"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Engine Photo-to-3D Human & Garment Sculpting Pipeline")
    parser.add_argument("--refs", type=str, default=str(REFS_DIR), help="Directory or image path(s)")
    parser.add_argument("--prefix", type=str, default="current_sculpt", help="Output model prefix")
    args = parser.parse_args()

    ref_p = Path(args.refs)
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    if ref_p.is_file():
        imgs = [ref_p]
    elif ref_p.is_dir():
        ref_p.mkdir(parents=True, exist_ok=True)
        imgs = sorted([p for p in ref_p.iterdir() if p.suffix.lower() in exts])
    else:
        imgs = []

    run_full_pipeline(imgs, out_prefix=args.prefix)


if __name__ == "__main__":
    main()
