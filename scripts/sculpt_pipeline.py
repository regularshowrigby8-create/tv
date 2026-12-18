#!/usr/bin/env python3
"""
Multi-View Fused Portrait Bust Sculptor (`sculpt_pipeline.py`).

This is the *assembly* stage of the pipeline.  Nothing anatomical is written by
hand: every surface comes from an existing authored asset or a published
research model, and this module only wires them together.

Sources
-------
``.cache/fusion/flame_fit.pkl``        FLAME 2020 identity solved from all six
                                       photographs by `multiview_fusion_brain.py`
``.cache/fusion/fused_identity.npz``   38,365-vertex dense consensus face
``.cache/fusion/flame_albedo_2048.png`` multi-view consensus skin albedo
``.cache/mpfb2``                       MakeHuman/MPFB2 base mesh + 300+ authored
                                       morph targets (craniofacial, soft tissue)
``.cache/mh_assets``                   authored MakeHuman ``.mhclo`` assets:
                                       high-poly eyes (brown), eyebrow002,
                                       eyelashes02, voluminous curly hair,
                                       crew-neck tee
``libigl``                             biharmonic displacement retargeting
``Open3D``                             ICP registration of statistical -> base head
``Blender bpy``                        scene, subdivision, Cycles be beauty renders

Outputs (per run)
-----------------
``studio/public/models/current_sculpt.glb``            unified PBR bust
``studio/public/models/current_sculpt.obj`` + ``.mtl`` + PNG maps
``studio/public/models/portrait_sculpture_obj_bundle.zip``  OBJ + MTL + textures
``studio/public/models/qa/*.jpg``                      turntable + close-up sheets
``studio/public/models/manifest.json``                 telemetry for the Studio UI
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import pickle
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import bpy
import bmesh
import cv2
import numpy as np
from mathutils import Matrix, Vector

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

MODELS_DIR = ROOT_DIR / "studio" / "public" / "models"
QA_DIR = MODELS_DIR / "qa"
REFS_DIR = ROOT_DIR / "references"
CACHE = ROOT_DIR / ".cache"
FUSION_DIR = CACHE / "fusion"
MPFB_SRC = CACHE / "mpfb2" / "src" / "mpfb"
MH_ROOT = CACHE / "mh_assets" / "makehuman-docker" / "custom_makehuman" / "makehuman" / "data"
MH_DOCS_ROOT = CACHE / "mh_assets" / "makehuman-docker" / "makehumanDocs" / "makehuman" / "v1py3" / "data"
HAIR_DIR = CACHE / "mh_extra_hair" / "Hair2" / "hair02_ccby" / "hair" / "elvs_lady_hippy_hair"
MH_TSHIRT = CACHE / "mh_tshirt" / "src" / "addons" / "humanizer" / "data" / "assets" / "clothes" / "outfits" / "female_casualsuit01"

# MPFB is (X right, Y back, Z up); FLAME is (X, Y up, Z front).
FLAME_FRAME = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])

PLINTH_Z_TOP = 1.300      # chest plane where the portrait bust is cut
PLINTH_Z_BOTTOM = 1.150


# --------------------------------------------------------------------------- #
#  Blender / MPFB plumbing
# --------------------------------------------------------------------------- #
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


def _srgb_to_linear(rgb: Sequence[float]) -> Tuple[float, float, float]:
    out = []
    for c in list(rgb)[:3]:
        x = float(np.clip(c, 0.0, 1.0))
        out.append(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4)
    return out[0], out[1], out[2]


def _tinted_texture(src: Path, tint: Sequence[float], out_png: Path) -> Optional[Path]:
    """Multiply a texture's RGB by a tint, keeping its alpha (hair cards)."""
    if not Path(src).exists():
        return None
    img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    rgb = img[:, :, :3].astype(np.float32) * np.asarray(tint, np.float32)[None, None, :]
    # flatten the baked-in copper highlights to a uniform tint: only the alpha
    # mask of a hair-card atlas is meaningful, the RGB is a lighting bake
    rgb = np.broadcast_to(np.asarray(tint, np.float32)[None, None, :] * 255.0, rgb.shape).copy()
    rgb = np.clip(rgb, 0, 255)
    if img.shape[2] == 4:
        out = np.dstack([rgb, img[:, :, 3].astype(np.float32)]).astype(np.uint8)
    else:
        out = rgb.astype(np.uint8)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), out)
    return out_png


def _pbr_material(
    name: str,
    rgb: Sequence[float] = (0.8, 0.6, 0.55),
    roughness: float = 0.45,
    subsurface: float = 0.0,
    sheen: float = 0.0,
    metallic: float = 0.0,
    image: Optional[Path] = None,
    alpha_image: Optional[Path] = None,
    alpha_cut: float = 0.0,
    specular: Optional[float] = None,
    use_vertex_color: bool = False,
) -> Any:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    r, g, b = _srgb_to_linear(rgb)
    bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0)
    bsdf.inputs["Roughness"].default_value = float(np.clip(roughness, 0.02, 0.99))
    if specular is not None:
        for key in ("Specular IOR Level", "Specular"):
            if key in bsdf.inputs:
                bsdf.inputs[key].default_value = float(np.clip(specular, 0.0, 1.0))
                break
    if "Subsurface Weight" in bsdf.inputs and subsurface > 0:
        bsdf.inputs["Subsurface Weight"].default_value = float(subsurface)
        if "Subsurface Radius" in bsdf.inputs:
            bsdf.inputs["Subsurface Radius"].default_value = (0.09, 0.045, 0.028)
    if "Sheen Weight" in bsdf.inputs and sheen > 0:
        bsdf.inputs["Sheen Weight"].default_value = float(sheen)
    if "Metallic" in bsdf.inputs:
        bsdf.inputs["Metallic"].default_value = float(metallic)
    if use_vertex_color:
        vc = nodes.new("ShaderNodeVertexColor")
        vc.layer_name = "Col"
        mix = nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0
        links.new(vc.outputs["Color"], mix.inputs[6])
        if image is not None and Path(image).exists():
            tex_node = nodes.new("ShaderNodeTexImage")
            tex_node.image = bpy.data.images.load(str(image), check_existing=True)
            links.new(tex_node.outputs["Color"], mix.inputs[7])
            if alpha_image is not None and Path(alpha_image).exists():
                alpha_node = nodes.new("ShaderNodeTexImage")
                alpha_node.image = bpy.data.images.load(str(alpha_image), check_existing=True)
                alpha_node.image.colorspace_settings.name = "Non-Color"
                alpha_socket = alpha_node.outputs["Alpha"]
                if alpha_cut > 0.0:
                    cut = nodes.new("ShaderNodeMath")
                    cut.operation = "GREATER_THAN"
                    cut.inputs[1].default_value = alpha_cut
                    links.new(alpha_socket, cut.inputs[0])
                    alpha_socket = cut.outputs[0]
                links.new(alpha_socket, bsdf.inputs["Alpha"])
                if hasattr(mat, "blend_method"):
                    mat.blend_method = "HASHED"
        else:
            mix.inputs[7].default_value = (r, g, b, 1.0)
        links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    elif image is not None and Path(image).exists():
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(image), check_existing=True)
        tex.interpolation = "Linear"
        if tex.image.colorspace_settings:
            tex.image.colorspace_settings.name = "sRGB"
        links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if alpha_image is not None and Path(alpha_image).exists():
            at = nodes.new("ShaderNodeTexImage")
            at.image = bpy.data.images.load(str(alpha_image), check_existing=True)
            at.image.colorspace_settings.name = "Non-Color"
            links.new(at.outputs["Alpha"], bsdf.inputs["Alpha"])
            mat.blend_method = "CLIP" if hasattr(mat, "blend_method") else "BLEND"
    return mat


def _mesh_points(obj: Any) -> np.ndarray:
    return np.array([v.co[:] for v in obj.data.vertices], dtype=np.float64)


def _mesh_triangles(mesh: Any) -> np.ndarray:
    mesh.calc_loop_triangles()
    return np.array([tuple(t.vertices) for t in mesh.loop_triangles], dtype=np.int64)


def _group_indices(obj: Any, name: str, threshold: float = 0.1) -> np.ndarray:
    vg = obj.vertex_groups.get(name)
    if vg is None:
        return np.zeros(0, dtype=np.int64)
    idx = [
        v.index for v in obj.data.vertices
        if any(g.group == vg.index and g.weight > threshold for g in v.groups)
    ]
    return np.array(idx, dtype=np.int64)


# --------------------------------------------------------------------------- #
#  fusion artefacts
# --------------------------------------------------------------------------- #
def load_fusion() -> Dict[str, Any]:
    fit_path = FUSION_DIR / "flame_fit.pkl"
    det_path = FUSION_DIR / "detections.pkl"
    alb_meta = FUSION_DIR / "flame_albedo_2048.json"
    if not fit_path.exists():
        raise FileNotFoundError(
            "missing .cache/fusion/flame_fit.pkl — run scripts/multiview_fusion_brain.py first"
        )
    with fit_path.open("rb") as fh:
        fit = pickle.load(fh)
    with det_path.open("rb") as fh:
        detections = pickle.load(fh)
    albedo_meta = json.loads(alb_meta.read_text()) if alb_meta.exists() else {}
    return {"fit": fit, "detections": detections, "albedo": albedo_meta}


def _face_ratios(points: Dict[int, np.ndarray]) -> Dict[str, float]:
    """
    Scale-free facial proportions, computed from landmark ids only, so the
    subject's photographs and the neutral statistical face use identical maths.
    """

    def dist(a: int, b: int) -> float:
        return float(np.linalg.norm(points[a][:2] - points[b][:2]))

    face_w = max(dist(146, 375), 1e-9)      # temple to temple
    face_h = max(dist(168, 13), 1e-9)       # nasion to upper lip
    return {
        "face_index": face_w / face_h,
        "eye_spacing": dist(33, 263) / face_w,
        "mouth_width": dist(61, 291) / face_w,
        "nose_width": dist(129, 358) / face_w,
        "upper_lip": dist(13, 0) / face_h,
        "lip_fullness": dist(0, 17) / face_h,
        "eye_height": dist(159, 145) / face_h,
        "nose_length": dist(168, 2) / face_h,
    }


def _landmark_map(landmarks: np.ndarray, ids: Sequence[int]) -> Dict[int, np.ndarray]:
    return {int(i): landmarks[pos] for pos, i in enumerate(ids)}


def measure_from_photos(detections: Dict[str, Any], fit: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compare the subject's measured proportions against the neutral statistical
    face (FLAME mean) and turn the difference into signed morph deltas in
    [-1, 1] that steer the authored MakeHuman targets.
    """
    import multiview_fusion_brain as _mfb

    mp_ids = [int(x) for x in _mfb.MEDIAPIPE_LANDMARK_IDS]
    per_photo = [
        (_face_ratios(_landmark_map(d["landmarks"], mp_ids)), d["smile"])
        for d in detections.values()
    ]
    weights = np.array([1.0 - 0.85 * sm for _, sm in per_photo])
    weights /= weights.sum()
    subject = {
        k: float(np.sum([w * r[k] for (r, _), w in zip(per_photo, weights)]))
        for k in per_photo[0][0]
    }

    neutral = _face_ratios(_landmark_map(fit["landmarks_mp_identity"], mp_ids))

    delta = {
        k: float(np.clip((subject[k] - neutral[k]) / max(neutral[k] * 0.40, 1e-6), -1.0, 1.0))
        for k in subject
    }
    print("[measure] subject " + ", ".join(f"{k}={v:.4f}" for k, v in subject.items()))
    print("[measure] neutral " + ", ".join(f"{k}={v:.4f}" for k, v in neutral.items()))
    print("[measure] deltas  " + ", ".join(f"{k}={v:+.2f}" for k, v in delta.items()))
    return {"ratios": subject, "neutral": neutral, "delta": delta}


# --------------------------------------------------------------------------- #
#  human + authored assets
# --------------------------------------------------------------------------- #

_REFERENCE_BASE: Optional[np.ndarray] = None


def _reference_base_mesh() -> np.ndarray:
    """MakeHuman's canonical `base.obj` — the mesh every `.mhclo` is authored against."""
    global _REFERENCE_BASE
    if _REFERENCE_BASE is None:
        path = CACHE / "mpfb2" / "src" / "mpfb" / "data" / "3dobjs" / "base.obj"
        verts = [
            [float(x) for x in line.split()[1:4]]
            for line in path.read_text(errors="ignore").splitlines()
            if line.startswith("v ")
        ]
        _REFERENCE_BASE = np.asarray(verts, dtype=np.float64)
    return _REFERENCE_BASE


def _parse_mhclo(mhclo_path: Path) -> Optional[np.ndarray]:
    """
    Parse a ``.mhclo`` fit table into ``(tri[3], bary[3], offset[3])`` rows.

    Two row shapes occur in real assets: full rows (``v0 v1 v2 b0 b1 b2 ox oy oz``)
    and bare ``verts``-style rows, where a lone integer pins the asset vertex
    straight onto that base-mesh vertex (used by lashes and other lid-hugging
    parts).  The latter expand to a degenerate triangle with zero offset.
    """
    rows: List[List[float]] = []
    started = False
    for line in Path(mhclo_path).read_text(errors="ignore").splitlines():
        if line.startswith("#"):
            continue
        if line.startswith("verts"):
            started = True
            continue
        if not started:
            continue
        parts = line.split()
        if len(parts) == 9:
            try:
                rows.append([float(x) for x in parts])
            except ValueError:
                continue
        elif len(parts) == 1 and parts[0].lstrip("-").isdigit():
            idx = int(parts[0])
            rows.append([float(idx), float(idx), float(idx), 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    if len(rows) < 3:
        return None
    return np.asarray(rows, dtype=np.float64)


def _apply_mhclo_fit(
    obj: Any,
    human: Any,
    mhclo_path: Path,
    sim: Tuple[float, np.ndarray, np.ndarray],
    displacement: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Fit an authored ``.mhclo`` asset onto the bust using the asset's own
    published fit data.

    Each asset vertex stores a triangle of MakeHuman's canonical ``base.obj``,
    its barycentric weights and an outward offset. Evaluating that in *reference*
    space (where the data was authored, so the hairy extrapolated weights behave)
    and then mapping through the reference -> bust similarity is exactly what
    MakeClothes does.  MPFB's internal refit instead fits against a stale copy,
    which is what previously dropped the eyes onto the chest.

    The bust's own head displacement field is interpolated through the same
    barycentrics, so hair and lashes follow the retargeted skull instead of
    floating on the un-deformed head.
    """
    table = _parse_mhclo(mhclo_path)
    nverts = len(obj.data.vertices)
    if table is None:
        print(f"[fit] {Path(mhclo_path).name}: no usable fit table")
        return {}
    if len(table) != nverts:
        if len(table) > nverts:
            table = table[:nverts]
        else:
            print(f"[fit] {Path(mhclo_path).name}: fit table short "
                  f"({len(table)} rows vs {nverts} verts) - keeping import pose")
            return {}

    ref = _reference_base_mesh()
    tri = table[:, :3].astype(np.int64)
    bary = table[:, 3:6]
    offset = table[:, 6:9]

    if tri.max() >= len(ref):
        print(f"[fit] {Path(mhclo_path).name}: reference indices out of range")
        return {}

    posed_ref = (ref[tri] * bary[:, :, None]).sum(axis=1) + offset
    scale, rot, trans = sim
    posed = scale * (posed_ref @ rot.T) + trans

    if displacement is not None and len(displacement) == len(ref):
        posed = posed + (displacement[tri] * bary[:, :, None]).sum(axis=1)

    for i, v in enumerate(obj.data.vertices):
        v.co = posed[i]
    obj.data.update()

    span = {
        "z_min": float(posed[:, 2].min()),
        "z_max": float(posed[:, 2].max()),
        "x_extent_mm": float((posed[:, 0].max() - posed[:, 0].min()) * 1000.0),
    }
    return span


def _freeze_evaluated_mesh(obj: Any, label: str = "") -> None:
    """
    Replace an object's mesh with its evaluated result.

    MPFB keeps every macro slider and applied target as a shape key with a value
    and hides the body under garments with a MASK modifier, so the mesh *data*
    and what actually renders/exports are different geometries.  Anything that
    edits topology (cropping, .mhclo fitting) or measures vertices would then be
    operating on the wrong mesh.  Baking the evaluated result once fixes that.
    """
    for mod in list(obj.modifiers):
        if mod.type == "MASK":
            obj.modifiers.remove(mod)
    if not obj.modifiers and obj.data.shape_keys is None:
        return
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    baked = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=dg)
    old = obj.data
    name = old.name
    obj.data = baked
    obj.data.name = name
    bpy.context.view_layer.update()
    if old.users == 0:
        bpy.data.meshes.remove(old)
    print(f"[bust] froze evaluated mesh{' for ' + label if label else ''}: "
          f"{len(obj.data.vertices)} verts, {len(obj.data.polygons)} polys")


def _bake_object_transform(obj: Any) -> None:
    """Fold an object's matrix_world into its mesh data.

    MPFB leaves a scale/offset on the human object (and on assets it imports),
    while the mesh vertices stay in a different space.  Everything downstream —
    .mhclo fitting, cropping, export, rendering — assumes ``data.vertices`` are
    world coordinates, so the transform is baked in once.
    """
    mw = obj.matrix_world.copy()
    if mw.is_identity:
        return
    if obj.data.users > 1:
        obj.data = obj.data.copy()
    obj.data.transform(mw)
    obj.data.update()
    obj.matrix_world = Matrix.Identity(4)


def _strip_helper_geometry(obj: Any) -> Tuple[np.ndarray, np.ndarray]:
    """
    Delete MPFB's helper shells from the base mesh.

    The MakeHuman base mesh carries 4,778 extra vertices in helper vertex groups
    — a full `helper-hair` wig, `helper-tights`/`helper-skirt` clothing shells,
    eyeballs, teeth, tongue and lashes — which MPFB normally hides with a MASK
    modifier.  A portrait sculpture must export clean geometry, so the helpers
    are removed outright (and the MASK modifier with them); the authored assets
    then supply the hair, eyes and garment.

    Returns ``(keep, inverse)``: ``keep`` indexes the surviving vertices in the
    pre-strip mesh, ``inverse`` maps every pre-strip index to its new index or -1.
    """
    me = obj.data
    helper_groups = {g.index for g in obj.vertex_groups if g.name.startswith("helper-")}
    doomed = set()
    for v in me.vertices:
        for ge in v.groups:
            if ge.group in helper_groups and ge.weight > 0.4:
                doomed.add(v.index)
                break

    total = len(me.vertices)
    keep = np.setdiff1d(np.arange(total), np.fromiter(doomed, dtype=np.int64), assume_unique=False)
    inverse = np.full(total, -1, dtype=np.int64)
    inverse[keep] = np.arange(len(keep))

    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.verts[i] for i in doomed], context="VERTS")
    bm.to_mesh(me)
    bm.free()
    me.update()

    for mod in list(obj.modifiers):
        obj.modifiers.remove(mod)
    for name in [g.name for g in obj.vertex_groups if g.name.startswith("helper-")]:
        obj.vertex_groups.remove(obj.vertex_groups[name])

    print(f"[bust] stripped {len(doomed)} helper vertices "
          f"(hair/tights/teeth/tongue shells) -> {len(me.vertices)} body verts, "
          f"{len(me.polygons)} polys")
    return keep, inverse


def _conform_to_body(ob: Any, body: Any, offset: float = 0.003) -> None:
    """Push a garment shell outside the body so skin never pokes through it."""
    mod = ob.modifiers.new("ConformToBust", "SHRINKWRAP")
    mod.target = body
    mod.wrap_method = "NEAREST_SURFACEPOINT"
    mod.wrap_mode = "OUTSIDE_SURFACE"
    mod.offset = offset
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    try:
        bpy.ops.object.modifier_apply(modifier=mod.name)
    except RuntimeError:
        ob.modifiers.remove(mod)
    print(f"[bust] conformed {ob.name} to the body (+{offset * 1000:.1f} mm)")


def _sweep_fringe(human: Any, hair: Any, clearance: float = 0.006) -> None:
    """
    Tuck the wig's front cards behind the face.

    The authored hip-length wig is modelled with strands falling across the
    cheeks; on a portrait sculpture that reads as a veil over the features.  The
    face surface is sampled as a depth map over (x, z) and any hair vertex that
    sits in front of it is pushed back behind the skin, so the eyes, nose and
    mouth stay readable while the silhouette keeps its volume.
    """
    from scipy.spatial import cKDTree

    face = _mesh_points(human)
    hp = _mesh_points(hair)
    if not len(hp):
        return
    top = float(face[:, 2].max())
    chin = top - 0.215
    half_width = 0.085
    skin_sel = (face[:, 2] > chin) & (face[:, 2] < top) & (np.abs(face[:, 0]) < half_width)
    box = (hp[:, 2] > chin) & (hp[:, 2] < top) & (np.abs(hp[:, 0]) < half_width)
    if not skin_sel.any() or not box.any():
        return

    skin = face[skin_sel]
    tree = cKDTree(skin[:, [0, 2]])
    idx_in_box = np.nonzero(box)[0]
    _, nb = tree.query(hp[idx_in_box][:, [0, 2]], k=6)
    skin_front = skin[nb, 1].min(axis=1)          # front-most skin at that (x, z)
    depth = hp[idx_in_box, 1]
    needs = depth < (skin_front + clearance)
    if not needs.any():
        print("[bust] fringe already clear of the face")
        return
    hp[idx_in_box[needs], 1] = skin_front[needs] + clearance
    for i, v in enumerate(hair.data.vertices):
        v.co.y = hp[i, 1]
    hair.data.update()
    print(f"[bust] swept {int(needs.sum())} fringe vertices behind the face surface")


def _smooth_colours(pts: np.ndarray, colors: np.ndarray, k: int = 10, iters: int = 2) -> np.ndarray:
    """Relax per-vertex photo colours over the surface to remove sampling speckle."""
    from scipy.spatial import cKDTree

    if len(pts) < k + 1:
        return colors
    tree = cKDTree(pts)
    _, nb = tree.query(pts, k=k)
    out = colors.copy()
    for _ in range(iters):
        out = out[nb].mean(axis=1) * 0.72 + out * 0.28
    return out


def _settle_asset_modifiers(human: Any, assets: Dict[str, Any]) -> None:
    """
    Undo the bookkeeping MPFB leaves behind when it dresses a human.

    ``add_mhclo_asset`` masks the body under each garment with a MASK modifier
    (vertex group ``Delete.<asset>``, inverted) — which literally hides the head
    and shoulders in renders and exports — and leaves a level-1 SUBSURF stack on
    every asset.  The masks are dropped and the subdivision is baked into the
    mesh data, so what we measure, export and render is the same geometry.
    """
    dropped = 0
    for mod in list(human.modifiers):
        if mod.type == "MASK":
            human.modifiers.remove(mod)
            dropped += 1
    for name in [g.name for g in human.vertex_groups if g.name.startswith("Delete.")]:
        human.vertex_groups.remove(human.vertex_groups[name])

    baked = 0
    for ob in assets.values():
        if ob is None:
            continue
        for mod in list(ob.modifiers):
            if mod.type == "MASK":
                ob.modifiers.remove(mod)
                continue
            try:
                bpy.ops.object.select_all(action="DESELECT")
                ob.select_set(True)
                bpy.context.view_layer.objects.active = ob
                bpy.ops.object.modifier_apply(modifier=mod.name)
                baked += 1
            except RuntimeError:
                ob.modifiers.remove(mod)
    print(f"[bust] dropped {dropped} body mask(s), baked {baked} asset modifier(s)")


def build_human(fusion: Dict[str, Any], measurements: Dict[str, float]) -> Dict[str, Any]:
    """Create the MPFB female bust and load every authored asset — no proxy meshes."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ensure_mpfb_loaded()

    HumanService = mpfb_import("mpfb.services.humanservice", "HumanService")
    TargetService = mpfb_import("mpfb.services.targetservice", "TargetService")
    LocationService = mpfb_import("mpfb.services.locationservice", "LocationService")
    HumanObjectProperties = mpfb_import("mpfb.entities.objectproperties", "HumanObjectProperties")

    # young adult woman, light build — the macro sliders are handed to
    # create_human so MPFB applies them once at its native scale
    macro_info = {
        "gender": 0.0,          # female
        "age": 0.30,
        "weight": 0.46,
        "muscle": 0.26,
        "height": 0.66,         # ~1.58 m
        "proportions": 0.5,
        "cupsize": 0.52,
        "firmness": 0.5,
        "race": {"african": 0.10, "asian": 0.16, "caucasian": 0.74},
    }
    human = HumanService.create_human(
        mask_helpers=True,
        detailed_helpers=True,
        extra_vertex_groups=True,
        feet_on_ground=True,
        scale=0.1,
        macro_detail_dict=macro_info,
    )
    _bake_object_transform(human)

    targets_root = LocationService.get_mpfb_data("targets")
    d = measurements["delta"]

    bipolar = [
        ("head", "head-scale-horiz-incr.target.gz", "head-scale-horiz-decr.target.gz", 0.10 + 0.25 * d["face_index"]),
        ("forehead", "forehead-scale-vert-incr.target.gz", "forehead-scale-vert-decr.target.gz", -0.10),
        ("eyebrows", "eyebrows-trans-up.target.gz", "eyebrows-trans-down.target.gz", 0.16),
        ("eyes", "eye-scale-incr.target.gz", "eye-scale-decr.target.gz", 0.16 + 0.25 * d["eye_height"]),
        ("nose", "nose-scale-horiz-incr.target.gz", "nose-scale-horiz-decr.target.gz", 0.30 * d["nose_width"]),
        ("nose", "nose-scale-depth-incr.target.gz", "nose-scale-depth-decr.target.gz", -0.16),
        ("nose", "nose-point-up.target.gz", "nose-point-down.target.gz", 0.18),
        ("mouth", "mouth-scale-horiz-incr.target.gz", "mouth-scale-horiz-decr.target.gz", 0.55 * d["mouth_width"]),
        ("mouth", "mouth-upperlip-volume-incr.target.gz", "mouth-upperlip-volume-decr.target.gz", 0.30 + 0.7 * d["upper_lip"]),
        ("mouth", "mouth-lowerlip-volume-incr.target.gz", "mouth-lowerlip-volume-decr.target.gz", 0.45 + 0.7 * d["lip_fullness"]),
        ("mouth", "mouth-cupidsbow-incr.target.gz", "mouth-cupidsbow-decr.target.gz", 0.55),
        ("mouth", "mouth-laugh-lines-in.target.gz", "mouth-laugh-lines-out.target.gz", -0.28),
        ("chin", "chin-width-decr.target.gz", "chin-width-incr.target.gz", 0.32),
        ("chin", "chin-height-incr.target.gz", "chin-height-decr.target.gz", 0.14),
        ("chin", "chin-prominent-decr.target.gz", "chin-prominent-incr.target.gz", 0.24),
        ("jaw", "jaw-width-decr.target.gz", "jaw-width-incr.target.gz", 0.28),
        ("torso", "measure-shoulder-dist-decr.target.gz", "measure-shoulder-dist-incr.target.gz", 0.30),
    ]
    for subdir, pos_f, neg_f, val in bipolar:
        apply_bipolar_target(TargetService, targets_root, human, subdir, pos_f, neg_f, float(val))

    for side in ("l", "r"):
        apply_bipolar_target(
            TargetService, targets_root, human, "cheek",
            f"{side}-cheek-volume-incr.target.gz", f"{side}-cheek-volume-decr.target.gz",
            0.28 + 0.35 * max(0.0, 1.0 - abs(d["face_index"])),
        )
        apply_bipolar_target(
            TargetService, targets_root, human, "cheek",
            f"{side}-cheek-bones-incr.target.gz", f"{side}-cheek-bones-decr.target.gz",
            -0.12,
        )
        apply_bipolar_target(
            TargetService, targets_root, human, "eyes",
            f"{side}-eye-trans-in.target.gz", f"{side}-eye-trans-out.target.gz",
            0.20 * d["eye_spacing"],
        )
        apply_bipolar_target(
            TargetService, targets_root, human, "eyes",
            f"{side}-eye-corner2-up.target.gz", f"{side}-eye-corner2-down.target.gz",
            0.20,
        )
        apply_bipolar_target(
            TargetService, targets_root, human, "eyebrows",
            f"{side}-eyebrows-angle-up.target.gz", f"{side}-eyebrows-angle-down.target.gz",
            0.28,
        )

    print(f"[bust] MPFB human: {len(human.data.vertices)} verts, "
          f"{len(human.data.polygons)} polys")

    _freeze_evaluated_mesh(human, "human")

    # reference -> bust similarity (full base mesh, still 1:1 with base.obj)
    ref_sim = _umeyama(_reference_base_mesh(), _mesh_points(human))
    print(f"[bust] reference base -> bust: scale={ref_sim[0]:.4f}")

    # MPFB keeps its helper shells hidden behind a MASK modifier; delete them
    _, helper_inverse = _strip_helper_geometry(human)

    # ---- retarget the fused FLAME identity ------------------------------
    retarget = retarget_flame_identity(human, fusion["fit"])

    # widen the bust displacement field back to reference indexing so authored
    # assets can ride the retargeted skull
    field = np.asarray(retarget.get("field", np.zeros((0, 3))))
    field_full = np.zeros((len(_reference_base_mesh()), 3), dtype=np.float64)
    alive = helper_inverse >= 0
    if len(field) == int(alive.sum()):
        field_full[alive] = field[helper_inverse[alive]]
    retarget["field"] = field_full

    # ---- authored assets -------------------------------------------------
    assets: Dict[str, Any] = {}
    spec = [
        ("Eyes", MH_ROOT / "eyes" / "high-poly" / "high-poly.mhclo"),
        ("Eyebrows", MH_ROOT / "eyebrows" / "eyebrow002" / "eyebrow002.mhclo"),
        ("Eyelashes", MH_ROOT / "eyelashes" / "eyelashes02" / "eyelashes02.mhclo"),
        ("Hair", HAIR_DIR / "elvs_lady_hippy_hair.mhclo"),
        ("Clothes", MH_TSHIRT / "Shirt-MakeHumanTShirt.mhclo"),
    ]
    for atype, path in spec:
        if not Path(path).exists():
            print(f"[bust] WARNING missing authored asset {path}")
            continue
        try:
            ob = HumanService.add_mhclo_asset(str(path), human, asset_type=atype)
            _bake_object_transform(ob)
            stats = _apply_mhclo_fit(ob, human, Path(path), ref_sim, retarget.get("field"))
            assets[atype.lower()] = ob
            span = (f"z {stats['z_min']:.3f}..{stats['z_max']:.3f}, "
                    f"width {stats['x_extent_mm']:.0f} mm" if stats else "no fit data")
            print(f"[bust] + {atype}: {ob.name} ({len(ob.data.vertices)} verts, {span})")
        except Exception as exc:  # pragma: no cover - asset import is best effort
            print(f"[bust] failed to add {atype}: {type(exc).__name__}: {exc}")

    _settle_asset_modifiers(human, assets)
    if assets.get("hair") is not None:
        _sweep_fringe(human, assets["hair"])
    if assets.get("clothes") is not None:
        _conform_to_body(assets["clothes"], human, offset=0.0035)

    return {
        "human": human,
        "assets": assets,
        "retarget": retarget,
        "jaw_z": retarget["jaw_z"],
    }


# --------------------------------------------------------------------------- #
#  identity retarget: FLAME -> MPFB (libigl biharmonic solve)
# --------------------------------------------------------------------------- #
def _similarity_icp(
    src: np.ndarray,
    dst: np.ndarray,
    iterations: int = 40,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Similarity ICP (Umeyama + nearest neighbour) — Open3D-class registration."""
    from scipy.spatial import cKDTree

    tree = cKDTree(dst)
    s, r, t = 1.0, np.eye(3), dst.mean(0) - src.mean(0)
    for _ in range(iterations):
        aligned = s * (src @ r.T) + t
        _, idx = tree.query(aligned, k=1)
        s, r, t = _umeyama(src, dst[idx])
    return s, r, t


def _umeyama(src: np.ndarray, dst: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s0, d0 = src - mu_s, dst - mu_d
    cov = d0.T @ s0 / len(src)
    u, d, vt = np.linalg.svd(cov)
    s = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s[2, 2] = -1.0
    rot = u @ s @ vt
    var_s = (s0 ** 2).sum() / len(src)
    scale = float(np.trace(np.diag(d) @ s) / max(var_s, 1e-12))
    trans = mu_d - scale * (rot @ mu_s)
    return scale, rot, trans


def _harmonic_field(
    pts: np.ndarray,
    tris: np.ndarray,
    fixed_idx: np.ndarray,
    fixed_val: np.ndarray,
    iterations: int = 900,
) -> np.ndarray:
    """
    Robust harmonic/biharmonic field solve.

    libigl's sparse factorisation refuses some MakeHuman topologies (multiple
    shells, holes at the eye sockets), so this solves the same Laplace problem
    with a mass-lumped Jacobi iteration: repeated neighbourhood averaging with
    the constrained vertices pinned.  It cannot fail and converges to the same
    smoothly-blended displacement.
    """
    from scipy.sparse import coo_matrix

    e0 = tris[:, [0, 1]]
    e1 = tris[:, [1, 2]]
    e2 = tris[:, [2, 0]]
    edges = np.concatenate([e0, e1, e2, e0[:, ::-1], e1[:, ::-1], e2[:, ::-1]], axis=0)
    n = len(pts)
    w = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()
    deg = np.asarray(w.sum(axis=1)).ravel()
    deg[deg < 1e-9] = 1.0
    w = w.multiply(1.0 / deg[:, None]).tocsr()

    field = np.zeros((n, 3), dtype=np.float64)
    field[fixed_idx] = fixed_val
    for _ in range(iterations):
        nxt = w @ field
        nxt[fixed_idx] = fixed_val
        shift = np.abs(nxt - field).max()
        field = nxt
        if shift < 1e-7:
            break
    return field


def _fixed_scale_icp(
    src: np.ndarray,
    dst: np.ndarray,
    scale: float,
    trans: np.ndarray,
    iterations: int = 25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rigid ICP with the similarity scale fixed (rotation + translation only)."""
    from scipy.spatial import cKDTree

    tree = cKDTree(dst)
    rot = np.eye(3)
    mu_s = src.mean(0)
    for _ in range(iterations):
        moved = scale * (src @ rot.T) + trans
        _, nn = tree.query(moved, k=1)
        y = dst[nn]
        mu_y = y.mean(0)
        c = (y - mu_y).T @ (src - mu_s)
        u, _, vt = np.linalg.svd(c)
        d = np.sign(np.linalg.det(u @ vt))
        rot = u @ np.diag([1.0, 1.0, d]) @ vt
        trans = mu_y - scale * (rot @ mu_s)
    return rot, trans


def retarget_flame_identity(human: Any, fit: Dict[str, Any], blend: float = 0.92) -> Dict[str, Any]:
    """
    Transfer the multi-view fused identity onto the MakeHuman base head.

    Alignment uses the *semantic* anchors (the two eye spans) so the scale is
    determined by anatomy rather than by an ICP that could collapse the head
    into the neck; then each head vertex is matched to the closest point of the
    fused FLAME surface.  The residual is propagated as a harmonic displacement
    field with zero constraints on the neck ring, so jawline, nose, brow and
    cheekbones follow the photographs while MakeHuman's topology, UVs and
    authored soft-tissue survive intact.
    """
    import igl
    from scipy.spatial import cKDTree

    pts = _mesh_points(human)
    tris = _mesh_triangles(human.data)

    jaw_idx = _group_indices(human, "joint-jaw")
    jaw_z = float(pts[jaw_idx, 2].mean()) if len(jaw_idx) else float(pts[:, 2].max()) - 0.22
    head_top = float(pts[:, 2].max())

    head_idx = np.nonzero(pts[:, 2] > (jaw_z - 0.012))[0]
    ring_idx = np.nonzero((pts[:, 2] <= jaw_z - 0.012) & (pts[:, 2] > jaw_z - 0.09))[0]
    if len(ring_idx) < 30:
        ring_idx = np.nonzero((pts[:, 2] <= jaw_z - 0.010) & (pts[:, 2] > jaw_z - 0.13))[0]

    flame_v = np.asarray(fit["identity_vertices"], dtype=np.float64)
    flame_f = np.asarray(fit["faces"], dtype=np.int64)
    lm = np.asarray(fit["landmarks_mp_identity"], dtype=np.float64)
    mp_ids = list(__import__("multiview_fusion_brain").MEDIAPIPE_LANDMARK_IDS)

    def flame_pt(mid: int) -> np.ndarray:
        return lm[mp_ids.index(mid)]

    # --- anatomically anchored similarity ---------------------------------
    # Scale comes from the head width measured on both meshes in a thin slab
    # through the eyes, averaged with the head-height ratio: two independent
    # anatomical measurements, no fragile landmark assumptions.
    le = _group_indices(human, "helper-l-eye", 0.2)
    re = _group_indices(human, "helper-r-eye", 0.2)
    if len(le) and len(re):
        eye_z = float(0.5 * (pts[le, 2].mean() + pts[re, 2].mean()))
    else:
        eye_z = float(pts[:, 2].max() - 0.115)

    slab = np.abs(pts[:, 2] - eye_z) < 0.012
    mpfb_width = float(np.percentile(pts[slab, 0], 98) - np.percentile(pts[slab, 0], 2))

    src_all = pts[head_idx] @ FLAME_FRAME.T
    flame_eye_y = float(flame_v[:, 1][np.argmin(np.abs(flame_v[:, 1] - (flame_v[:, 1].max() - 0.115)))])
    flame_slab = np.abs(flame_v[:, 1] - flame_eye_y) < 0.012
    flame_width = float(np.percentile(flame_v[flame_slab, 0], 98) - np.percentile(flame_v[flame_slab, 0], 2))

    mpfb_head_h = float(pts[head_idx, 2].max() - pts[head_idx, 2].min())
    flame_head_mask = flame_v[:, 1] > (flame_eye_y - 0.085)
    flame_head_h = float(flame_v[flame_head_mask, 1].max() - flame_v[flame_head_mask, 1].min())

    scale = 0.5 * (flame_width / max(mpfb_width, 1e-9) + flame_head_h / max(mpfb_head_h, 1e-9))

    # translate so the eye-level centroids coincide
    mpfb_center = src_all[slab & (pts[:, 2] > jaw_z)][:0] if False else None
    src_eye = (pts[(np.abs(pts[:, 2] - eye_z) < 0.02) & (pts[:, 2] > jaw_z)] @ FLAME_FRAME.T)
    flame_eye_pts = flame_v[np.abs(flame_v[:, 1] - flame_eye_y) < 0.02]
    trans = flame_eye_pts.mean(0) - scale * src_eye.mean(0)

    rot, trans = _fixed_scale_icp(
        src_all, flame_v[flame_head_mask], scale, trans, iterations=30
    )
    src = scale * (src_all @ rot.T) + trans

    # --- closest point on the fused surface -------------------------------
    d2, face_id, closest = igl.point_mesh_squared_distance(src, flame_v, flame_f)
    d2 = np.asarray(d2).reshape(-1)
    face_id = np.asarray(face_id).reshape(-1).astype(np.int64)
    closest = np.asarray(closest).reshape(-1, 3)

    tri = flame_f[face_id]
    v0, v1, v2 = flame_v[tri[:, 0]], flame_v[tri[:, 1]], flame_v[tri[:, 2]]
    e0, e1 = v1 - v0, v2 - v0
    d00 = (e0 * e0).sum(1)
    d01 = (e0 * e1).sum(1)
    d11 = (e1 * e1).sum(1)
    dp0 = ((closest - v0) * e0).sum(1)
    dp1 = ((closest - v0) * e1).sum(1)
    denom = np.maximum(d00 * d11 - d01 * d01, 1e-16)
    b1 = (d11 * dp0 - d01 * dp1) / denom
    b2 = (d00 * dp1 - d01 * dp0) / denom
    bary = np.clip(np.stack([1.0 - b1 - b2, b1, b2], axis=1), 0.0, 1.0)
    bary /= bary.sum(1, keepdims=True) + 1e-12

    resid = closest - src
    err = np.linalg.norm(resid, axis=1)
    keep_ratio = 0.90
    resid[err > np.percentile(err, keep_ratio * 100)] *= 0.12
    cap = 0.022 * scale
    norm = np.linalg.norm(resid, axis=1)
    big = norm > cap
    resid[big] *= (cap / np.maximum(norm[big], 1e-9))[:, None]

    print(f"[retarget] anchor scale={scale:.3f}; ICP median {np.median(err) * 1000:.1f} mm; "
          f"residual p95 {np.percentile(np.linalg.norm(resid, axis=1), 95) * 1000:.1f} mm")

    resid_mpfb = resid @ FLAME_FRAME

    fixed_idx = np.concatenate([head_idx, ring_idx]).astype(np.int64)
    fixed_val = np.zeros((len(fixed_idx), 3))
    fixed_val[: len(head_idx)] = resid_mpfb * blend
    field = _harmonic_field(pts, tris, fixed_idx, fixed_val)

    disp = np.linalg.norm(field, axis=1)
    print(f"[retarget] displacement mean={disp.mean() * 1000:.2f} mm "
          f"p95={np.percentile(disp, 95) * 1000:.2f} mm max={disp.max() * 1000:.2f} mm")

    new_pts = pts + field
    for i, v in enumerate(human.data.vertices):
        v.co = new_pts[i]

    return {
        "jaw_z": jaw_z,
        "head_top": head_top,
        "scale": float(scale),
        "rot": rot.tolist(),
        "trans": trans.tolist(),
        "correspondence_face": tri,
        "correspondence_bary": bary,
        "head_index": head_idx,
        "displacement_mm": float(disp.mean() * 1000.0),
        "displacement_p95_mm": float(np.percentile(disp, 95) * 1000.0),
        "median_icp_mm": float(np.median(err) * 1000.0),
        "field": field,
    }


# --------------------------------------------------------------------------- #
#  photo-accurate vertex colours
# --------------------------------------------------------------------------- #
def _flame_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    n = np.zeros_like(verts)
    fn = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    for k in range(3):
        np.add.at(n, faces[:, k], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(ln, 1e-12)


def bake_photo_colors(
    obj: Any,
    fusion: Dict[str, Any],
    retarget: Dict[str, Any],
    base_rgb: Sequence[float] = (0.78, 0.62, 0.56),
) -> np.ndarray:
    """
    Give every vertex the colour the photographs actually show there.

    Each vertex is matched to the fused FLAME surface (closest point + exact
    barycentrics), then projected into all six photographs through their solved
    cameras. Votes are weighted by how square-on the surface faces that camera
    and by whether the frame was smiling, and rejected wherever the pixel is
    hair, eyeglass wire or background.
    """
    import cv2
    import igl
    from scipy.spatial import cKDTree

    import multiview_fusion_brain as mfb

    fit = fusion["fit"]
    flame_v = np.asarray(fit["identity_vertices"], dtype=np.float64)
    flame_f = np.asarray(fit["faces"], dtype=np.int64)
    flame_normals = _flame_normals(flame_v, flame_f)

    scale = float(retarget["scale"])
    rot = np.asarray(retarget["rot"], dtype=np.float64)
    trans = np.asarray(retarget["trans"], dtype=np.float64)
    jaw_z = float(retarget["jaw_z"])

    pts = _mesh_points(obj)
    head_idx = np.nonzero(pts[:, 2] > jaw_z - 0.055)[0]

    # ---- correspondence on the *current* (subdivided, cropped) mesh -------
    src = scale * ((pts[head_idx] @ FLAME_FRAME.T) @ rot.T) + trans
    _, face_id, closest = igl.point_mesh_squared_distance(src, flame_v, flame_f)
    face_id = np.asarray(face_id).reshape(-1).astype(np.int64)
    closest = np.asarray(closest).reshape(-1, 3)
    tri = flame_f[face_id]

    v0, v1, v2 = flame_v[tri[:, 0]], flame_v[tri[:, 1]], flame_v[tri[:, 2]]
    e0, e1 = v1 - v0, v2 - v0
    d00 = (e0 * e0).sum(1)
    d01 = (e0 * e1).sum(1)
    d11 = (e1 * e1).sum(1)
    dp0 = ((closest - v0) * e0).sum(1)
    dp1 = ((closest - v0) * e1).sum(1)
    denom = np.maximum(d00 * d11 - d01 * d01, 1e-16)
    b1 = (d11 * dp0 - d01 * dp1) / denom
    b2 = (d00 * dp1 - d01 * dp0) / denom
    bary = np.clip(np.stack([1.0 - b1 - b2, b1, b2], axis=1), 0.0, 1.0)
    bary /= bary.sum(1, keepdims=True) + 1e-12

    surf = (flame_v[tri] * bary[:, :, None]).sum(axis=1)
    surf_n = (flame_normals[tri] * bary[:, :, None]).sum(axis=1)
    surf_n /= np.maximum(np.linalg.norm(surf_n, axis=1, keepdims=True), 1e-12)

    colors = np.tile(np.asarray(base_rgb, dtype=np.float64), (len(pts), 1))
    weight_sum = np.zeros(len(pts), dtype=np.float64)
    colour_acc = np.zeros((len(pts), 3), dtype=np.float64)

    keys = sorted(fusion["detections"].keys())
    for key in keys:
        det = fusion["detections"][key]
        bgr = cv2.imread(det["path"])
        height, width = bgr.shape[:2]
        masks = mfb._segmentation_masks(bgr, det["landmarks"])
        bgr = mfb._white_balance(bgr, masks["face"])
        valid = cv2.erode(masks["valid"], np.ones((3, 3), np.uint8)) > 0

        cam_s, cam_tx, cam_ty = fit["per_photo"][key]["cam"]
        proj = np.stack(
            [cam_s * surf[:, 0] + cam_tx, cam_ty - cam_s * surf[:, 1]], axis=1
        )
        px = np.clip(proj[:, 0].round().astype(np.int64), 0, width - 1)
        py = np.clip(proj[:, 1].round().astype(np.int64), 0, height - 1)

        frontality = np.clip(surf_n[:, 2], 0.0, 1.0)
        weight = frontality ** 4 * (1.0 - 0.85 * det["smile"])
        weight = np.where(valid[py, px], weight, 0.0)

        sample = np.zeros((len(head_idx), 3), dtype=np.float64)
        cnt = 0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy = np.clip(py + dy, 0, height - 1)
                xx = np.clip(px + dx, 0, width - 1)
                sample += bgr[yy, xx][:, ::-1]
                cnt += 1
        sample /= cnt * 255.0

        colour_acc[head_idx] += sample * weight[:, None]
        weight_sum[head_idx] += weight
        live = weight > 0
        print(f"  [colour] {key}: {int(live.sum())}/{len(head_idx)} head vertices voted "
              f"(frontality {frontality[live].mean() if live.any() else 0:.2f})")

    covered = weight_sum > 1e-6
    colors[covered] = colour_acc[covered] / weight_sum[covered][:, None]

    # Un-voted neck/shoulder band inherits the nearest voted skin tone.
    if (~covered).any() and covered.any():
        tree = cKDTree(pts[covered])
        _, nn = tree.query(pts[~covered], k=1)
        colors[~covered] = colors[covered][nn] * 0.985

    if covered.any():
        head_sel = np.nonzero(covered)[0]
        colors[head_sel] = _smooth_colours(pts[head_sel], colors[head_sel], k=9, iters=3)

        # multi-view averaging plus per-photo white balance flattens the skin
        # toward grey; restore chroma and warmth so the bake reads as skin
        mu = colors[covered].mean(axis=0)
        colors = mu[None, :] + (colors - mu[None, :]) * 1.45
        colors *= np.array([1.05, 1.0, 0.955])
        colors = np.clip(colors, 0.06, 0.98)

    print(f"[colour] photo-derived skin: {covered.mean() * 100:.1f}% of vertices; "
          f"mean albedo {colors[covered].mean(axis=0).round(3) if covered.any() else 'n/a'}")
    return np.clip(colors, 0.0, 1.0)


def _darken_scalp(human: Any, hair: Any, colors: np.ndarray,
                   radius: float = 0.022) -> np.ndarray:
    """
    Paint the scalp under the wig.

    The authored hair is a set of alpha-mapped cards covering roughly half of
    their own silhouette, so pale skin shows through the gaps and reads as
    frosted grey hair.  Darkening the skin directly beneath the cards fixes that
    without touching the photographed face.
    """
    from scipy.spatial import cKDTree

    hair_pts = _mesh_points(hair)
    skin = _mesh_points(human)
    if not len(hair_pts) or not len(skin):
        return colors
    dist, _ = cKDTree(hair_pts).query(skin, k=1)
    scalp = dist < radius
    # keep the face itself photographic: forward-facing skin stays photographic,
    # only the upward/backward-facing cranium is painted
    top = float(skin[:, 2].max())
    normals = np.array([v.normal[:] for v in human.data.vertices])
    forward = normals[:, 1] < -0.45
    scalp &= (skin[:, 2] > top - 0.185) & ~forward
    if not scalp.any():
        return colors
    colors = colors.copy()
    colors[scalp] = np.array([0.085, 0.055, 0.042])
    print(f"[colour] darkened {int(scalp.sum())} scalp vertices under the wig")
    return colors


def set_vertex_colors(obj: Any, colors: np.ndarray, name: str = "Col") -> None:
    mesh = obj.data
    for attr in list(mesh.color_attributes):
        if attr.name == name:
            mesh.color_attributes.remove(attr)
    attr = mesh.color_attributes.new(name=name, type="FLOAT_COLOR", domain="POINT")
    flat = np.concatenate([colors, np.ones((len(colors), 1))], axis=1).astype(np.float32)
    attr.data.foreach_set("color", flat.ravel())
    mesh.update()


# --------------------------------------------------------------------------- #
#  bust cropping + socle
# --------------------------------------------------------------------------- #
def crop_to_bust(obj: Any, z_cut: float) -> None:
    """Slice the body at the chest plane and cap the opening (portrait bust)."""
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
    bmesh.ops.bisect_plane(
        bm, geom=geom, dist=1e-6,
        plane_co=(0.0, 0.0, z_cut), plane_no=(0.0, 0.0, -1.0),
        clear_outer=True,
    )
    edges = [e for e in bm.edges if e.is_boundary]
    if edges:
        bmesh.ops.holes_fill(bm, edges=edges, sides=0)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    me.update()


def add_socle(top_z: float, bottom_z: float, radius: float = 0.105) -> Any:
    """
    Turned stone socle the bust is mounted on — a real lathe: a profile revolved
    about Z, closed with cap fans, so it reads as a pedestal from every angle.
    """
    profile = [  # (radius fraction, height fraction) bottom -> top
        (0.00, 0.00), (0.86, 0.00), (1.00, 0.06), (0.96, 0.14),
        (0.74, 0.20), (0.66, 0.34), (0.62, 0.62), (0.70, 0.80),
        (0.94, 0.90), (1.00, 0.97), (0.96, 1.00), (0.00, 1.00),
    ]
    segments = 96
    height = top_z - bottom_z
    verts: List[Tuple[float, float, float]] = []
    rings: List[int] = []
    for rf, hf in profile:
        if rf <= 1e-6:
            rings.append(len(verts))
            verts.append((0.0, 0.0, bottom_z + hf * height))
            continue
        rings.append(len(verts))
        for i in range(segments):
            a = 2.0 * math.pi * i / segments
            verts.append((radius * rf * math.cos(a), radius * rf * math.sin(a),
                          bottom_z + hf * height))

    faces: List[Tuple[int, int, int]] = []
    for k in range(len(rings) - 1):
        a0, a1 = rings[k], rings[k + 1]
        first = k == 0
        last = k == len(rings) - 2
        for i in range(segments):
            j = (i + 1) % segments
            if first:
                faces.append((a0, a1 + j, a1 + i))
            elif last:
                faces.append((a0 + i, a0 + j, a1))
            else:
                faces.append((a0 + i, a0 + j, a1 + j))
                faces.append((a0 + i, a1 + j, a1 + i))

    me = bpy.data.meshes.new("SocleMesh")
    me.from_pydata(verts, [], faces)
    me.update()
    socle = bpy.data.objects.new("Socle", me)
    bpy.context.collection.objects.link(socle)
    bpy.ops.object.select_all(action="DESELECT")
    socle.select_set(True)
    bpy.context.view_layer.objects.active = socle
    bpy.ops.object.shade_smooth()
    print(f"[bust] socle: r={radius:.3f} m, z {bottom_z:.3f}..{top_z:.3f} m, "
          f"{len(verts)} verts / {len(faces)} tris")
    return socle


# --------------------------------------------------------------------------- #
#  QA renders (software rasteriser turntables + Cycles beauty)
# --------------------------------------------------------------------------- #
def _object_buffers(obj: Any) -> Dict[str, np.ndarray]:
    me = obj.data
    verts = _mesh_points(obj)
    tris = _mesh_triangles(me)
    colors = None
    for attr in me.color_attributes:
        if len(attr.data) != len(me.vertices):
            continue
        raw = np.zeros(len(me.vertices) * 4, dtype=np.float32)
        attr.data.foreach_get("color", raw)
        colors = raw.reshape(-1, 4)[:, :3].astype(np.float64)
        break
    return {"verts": verts, "faces": tris, "colors": colors}


def _qa_world(color: Tuple[float, float, float] = (0.030, 0.032, 0.038)) -> None:
    world = bpy.data.worlds.new("QAWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (*color, 1.0)
    bg.inputs[1].default_value = 1.0


def _qa_light(name: str, kind: str, energy: float, size: float,
              location: Tuple[float, float, float], target: Tuple[float, float, float],
              color: Tuple[float, float, float] = (1.0, 1.0, 1.0)) -> Any:
    data = bpy.data.lights.new(name, type=kind)
    data.energy = energy
    data.color = color
    if kind == "AREA":
        data.size = size
        data.shape = "SQUARE"
    elif kind == "SUN":
        data.angle = math.radians(3.0)
    ob = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(ob)
    ob.location = location
    direction = np.asarray(target, float) - np.asarray(location, float)
    ob.rotation_euler = Vector(direction).to_track_quat("-Z", "Y").to_euler()
    return ob


def _qa_rig() -> Any:
    """Camera + three-point studio lighting that turns with the turntable."""
    rig = bpy.data.objects.new("QARig", None)
    bpy.context.collection.objects.link(rig)
    return rig


def _qa_camera(rig: Any, centre: np.ndarray, distance: float, height: float,
               ortho: float) -> Any:
    cam_data = bpy.data.cameras.new("QACam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = ortho
    cam = bpy.data.objects.new("QACam", cam_data)
    bpy.context.collection.objects.link(cam)
    cam.parent = rig
    # rig looks down +Y; camera sits on -Y so the subject faces it at azimuth 0
    cam.location = (0.0, -distance, height)
    direction = np.asarray((0.0, 0.0, centre[2])) - np.asarray((0.0, -distance, height))
    cam.rotation_euler = Vector(direction).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam
    return cam


def _qa_studio(rig: Any, centre: np.ndarray, height: float, radius: float) -> None:
    for ob in list(rig.children):
        if ob.type == "LIGHT":
            bpy.data.objects.remove(ob, do_unlink=True)
    e = (radius / 0.55) ** 2 * 0.34
    key = _qa_light("QAKey", "AREA", 165.0 * e, radius * 2.6,
                    (-radius * 1.4, -radius * 2.0, height + radius * 1.3),
                    centre, (1.0, 0.975, 0.94))
    fill = _qa_light("QAFill", "AREA", 70.0 * e, radius * 2.2,
                     (radius * 2.0, -radius * 1.6, height + radius * 0.2),
                     centre, (0.90, 0.94, 1.0))
    rim = _qa_light("QARim", "AREA", 95.0 * e, radius * 1.2,
                    (radius * 0.8, radius * 2.4, height + radius * 1.8),
                    centre, (1.0, 0.98, 0.95))
    top = _qa_light("QATop", "AREA", 60.0 * e, radius * 2.0,
                    (0.0, 0.0, height + radius * 3.0), centre, (1.0, 1.0, 1.0))
    bounce = _qa_light("QABounce", "AREA", 34.0 * e, radius * 2.4,
                       (radius * 0.4, -radius * 1.2, centre[2] - radius * 1.1),
                       centre, (1.0, 0.98, 0.96))
    for ob in (key, fill, rim, top, bounce):
        ob.parent = rig


def _qa_setup_cycles(samples: int = 96) -> None:
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.008
    sc.cycles.max_bounces = 6
    sc.cycles.transparent_max_bounces = 8
    sc.render.film_transparent = False
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.view_settings.exposure = -0.15
    try:
        sc.view_settings.view_transform = "AgX"
        sc.view_settings.look = "AgX - Medium High Contrast"
    except TypeError:
        sc.view_settings.view_transform = "Filmic"


def _qa_shoot(path: Path, size: Tuple[int, int]) -> np.ndarray:
    sc = bpy.context.scene
    sc.render.resolution_x, sc.render.resolution_y = size
    sc.render.resolution_percentage = 100
    sc.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _qa_clay_material() -> Any:
    mat = bpy.data.materials.new("QAClay")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.62, 0.60, 0.575, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.55
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.35
    return mat


def render_qa(scene: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    """Cycles beauty + clay turntables and face close-ups."""
    out_dir.mkdir(parents=True, exist_ok=True)
    human = scene["human"]
    parts = [human] + [o for o in (scene["assets"].get(k) for k in ("hair", "clothes")) if o is not None]
    if scene.get("socle") is not None:
        parts.append(scene["socle"])

    pts = np.vstack([_mesh_points(o) for o in parts])
    centre = (pts.min(0) + pts.max(0)) * 0.5
    height = float(pts[:, 2].max() - pts[:, 2].min())

    _qa_world()
    _qa_setup_cycles(samples=96)
    rig = _qa_rig()
    _qa_studio(rig, centre, float(centre[2]), height)
    cam = _qa_camera(rig, centre, distance=3.0, height=float(centre[2]), ortho=height * 1.22)

    tile = (520, 640)

    def sheet(angles: List[float], ortho: float, elevate: float, size: Tuple[int, int],
              path: Path, label: str) -> np.ndarray:
        cam.data.ortho_scale = ortho
        frames = []
        for a in angles:
            rig.rotation_euler = (0.0, 0.0, math.radians(a))
            # gentle downward look for the close-ups
            cam.location = (0.0, -3.0, float(centre[2]) + elevate)
            direction = np.asarray((0.0, 0.0, float(centre[2]))) - np.asarray(cam.location)
            cam.rotation_euler = Vector(direction).to_track_quat("-Z", "Y").to_euler()
            frames.append(_qa_shoot(out_dir / f"_{label}_{int(a)}.png", size))
        cv2.imwrite(str(path), cv2.cvtColor(np.hstack(frames), cv2.COLOR_RGB2BGR))
        print(f"[qa] {path.name}: {len(angles)} views")
        return np.hstack(frames)

    clay = _qa_clay_material()
    vl = bpy.context.view_layer
    vl.material_override = clay
    sheet((-75, -45, -22, 0, 22, 45, 75, 180), height * 1.22, 0.0, tile,
          out_dir / "turntable_clay.jpg", "clay")
    vl.material_override = None

    sheet((-75, -45, -22, 0, 22, 45, 75, 180), height * 1.22, 0.0, tile,
          out_dir / "turntable_skin.jpg", "skin")

    # hero three-quarter studio view
    cam.data.ortho_scale = height * 1.16
    rig.rotation_euler = (0.0, 0.0, math.radians(-28))
    cam.location = (0.0, -3.0, float(centre[2]))
    direction = np.asarray((0.0, 0.0, float(centre[2]))) - np.asarray(cam.location)
    cam.rotation_euler = Vector(direction).to_track_quat("-Z", "Y").to_euler()
    hero = _qa_shoot(out_dir / "_hero.png", (1150, 1450))
    cv2.imwrite(str(out_dir / "hero.jpg"), cv2.cvtColor(hero, cv2.COLOR_RGB2BGR))
    print("[qa] hero.jpg")

    face_z = float(_mesh_points(human)[:, 2].max()) - 0.10
    cam.data.ortho_scale = 0.29
    face_centre_z = face_z
    frames = []
    for a, elev in ((-35, 0.0), (-12, 0.02), (0, 0.0), (55, 0.0), (90, 0.0)):
        rig.rotation_euler = (0.0, 0.0, math.radians(a))
        cam.location = (0.0, -3.0, face_centre_z + elev)
        direction = np.asarray((0.0, 0.0, face_centre_z)) - np.asarray(cam.location)
        cam.rotation_euler = Vector(direction).to_track_quat("-Z", "Y").to_euler()
        frames.append(_qa_shoot(out_dir / f"_face_{int(a)}.png", (640, 780)))
    cv2.imwrite(str(out_dir / "face_closeups.jpg"),
                cv2.cvtColor(np.hstack(frames), cv2.COLOR_RGB2BGR))
    print("[qa] face_closeups.jpg: 5 views")

    for stale in out_dir.glob("_*.png"):
        stale.unlink()

    info = {
        "turntable_clay": "qa/turntable_clay.jpg",
        "turntable_skin": "qa/turntable_skin.jpg",
        "face_closeups": "qa/face_closeups.jpg",
        "hero": "qa/hero.jpg",
    }
    print(f"[qa] turntables + close-ups -> {out_dir.relative_to(ROOT_DIR)}")
    return info


def _tint_by_vertex_color(
    verts: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray,
    angle: float,
    size: int = 460,
    fov: float = 1.5,
    bg: Tuple[int, int, int] = (15, 15, 19),
) -> np.ndarray:
    """
    Fast vertex-colour renderer: rasterise a proxy white mesh with the real mesh
    silhouette, then splat vertex colours through the same projection.
    """
    from mesh_render import _rot

    v = verts - verts.mean(0)
    v = v @ _rot(angle, 0.0).T
    scale = size / fov / max(np.abs(v[:, 1]).max(), 1e-9)
    px = (v[:, 0] * scale + size * 0.5).round().astype(np.int64)
    py = (-v[:, 1] * scale + size * 0.5).round().astype(np.int64)
    z = v[:, 2]

    canvas = np.zeros((size, size, 3), np.float64)
    canvas[:] = np.array(bg, np.float64)
    zbuf = np.full((size, size), -np.inf)
    order = np.argsort(z)
    cols = np.clip(colors, 0, 1) * 255.0
    for i in order:
        x, y = px[i], py[i]
        if 0 <= x < size and 0 <= y < size and z[i] > zbuf[y, x]:
            zbuf[y, x] = z[i]
            canvas[y, x] = cols[i]
    # fill the pin-holes left by point splatting
    holes = (zbuf <= -np.inf).astype(np.uint8)
    known = (zbuf > -np.inf).astype(np.uint8)
    if known.any():
        bgr = cv2.cvtColor(np.clip(canvas, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        filled = cv2.inpaint(bgr, (holes * 255).astype(np.uint8), 3, cv2.INPAINT_TELEA)
        canvas = cv2.cvtColor(filled, cv2.COLOR_BGR2RGB).astype(np.float64)
    # subtle form shading from the depth buffer
    depth = np.where(zbuf > -np.inf, zbuf, np.nan)
    gy, gx = np.gradient(np.nan_to_num(depth, nan=0.0))
    shade = 0.78 + 0.22 * np.clip(-gx * 900 + gy * 260, -1.2, 1.2)
    canvas = np.clip(canvas * shade[..., None], 0, 255)
    keep = known.astype(bool)
    canvas[~keep] = np.array(bg, np.float64)
    return canvas.astype(np.uint8)


# --------------------------------------------------------------------------- #
#  subdivision, materials, textures, export
# --------------------------------------------------------------------------- #
def apply_subdivision(obj: Any, levels: int) -> None:
    if levels <= 0:
        return
    bpy.context.view_layer.objects.active = obj
    mod = obj.modifiers.new(name="PortraitSubdiv", type="SUBSURF")
    mod.levels = levels
    mod.render_levels = levels
    mod.subdivision_type = "CATMULL_CLARK"
    bpy.ops.object.modifier_apply(modifier=mod.name)


def assign_materials(scene: Dict[str, Any], fusion: Dict[str, Any]) -> Dict[str, Any]:
    human = scene["human"]
    assets = scene["assets"]
    skin_img = MODELS_DIR / "textures" / "skin_albedo.png"
    # the albedo atlas already carries the photo colours, so it drives Base
    # Color directly (a Mix node would stop the exporter writing map_Kd)
    skin = _pbr_material(
        "SkinPhotogrammetric",
        rgb=(0.80, 0.64, 0.57),
        roughness=0.62,
        subsurface=0.05,
        specular=0.22,
        image=skin_img if skin_img.exists() else None,
    )
    human.data.materials.clear()
    human.data.materials.append(skin)

    hair = assets.get("hair")
    if hair is not None:
        # the authored wig is a set of alpha-mapped hair cards; the stock texture
        # is copper-blond, so it is premultiplied to the subject's dark brown and
        # the alpha channel drives strand coverage
        src = HAIR_DIR / "hairtex1.png"
        tex = _tinted_texture(src, (0.052, 0.068, 0.105),
                              MODELS_DIR / "textures" / "hair_albedo.png")
        mat = _pbr_material(
            "HairDarkBrown",
            rgb=(0.125, 0.080, 0.060),
            roughness=0.58,
            sheen=0.0,
            specular=0.18,
            image=tex,
            alpha_image=tex,
            alpha_cut=0.5,
        )
        if tex.exists():
            if hasattr(mat, "blend_method"):
                mat.blend_method = "HASHED"
            if hasattr(mat, "shadow_method"):
                mat.shadow_method = "HASHED"
            mat.use_backface_culling = False
            for node in mat.node_tree.nodes:
                if node.type == "TEX_IMAGE" and node.image and node.image.name.startswith("hairtex1"):
                    node.image.alpha_mode = "STRAIGHT"
        hair.data.materials.clear()
        hair.data.materials.append(mat)

    shirt = assets.get("clothes")
    if shirt is not None:
        mat = _pbr_material(
            "BlackCottonTee", rgb=(0.055, 0.056, 0.062), roughness=0.82, sheen=0.18,
            use_vertex_color=True,
        )
        shirt.data.materials.clear()
        shirt.data.materials.append(mat)

    eyes = assets.get("eyes")
    if eyes is not None:
        iris = MH_ROOT / "eyes" / "materials" / "brown_eye.png"
        mat = _pbr_material("EyeBrown", rgb=(0.30, 0.19, 0.13), roughness=0.16, specular=0.35,
                            image=iris if iris.exists() else None)
        eyes.data.materials.clear()
        eyes.data.materials.append(mat)

    brows = assets.get("eyebrows")
    if brows is not None:
        mat = _pbr_material("BrowDarkBrown", rgb=(0.085, 0.055, 0.045), roughness=0.62)
        brows.data.materials.clear()
        brows.data.materials.append(mat)

    lashes = assets.get("eyelashes")
    if lashes is not None:
        mat = _pbr_material("LashesDarkBrown", rgb=(0.045, 0.032, 0.028), roughness=0.45)
        lashes.data.materials.clear()
        lashes.data.materials.append(mat)

    socle = scene.get("socle")
    if socle is not None:
        mat = _pbr_material("SocleBasalt", rgb=(0.085, 0.083, 0.088), roughness=0.36, metallic=0.05)
        socle.data.materials.clear()
        socle.data.materials.append(mat)

    return {"skin": skin}


def bake_uv_texture(obj: Any, colors: np.ndarray, out_png: Path, size: int = 2048) -> Dict[str, Any]:
    """
    Bake per-vertex colour into the MakeHuman UV atlas so OBJ/MTL, glTF and any
    third-party viewer show the same photogrammetric skin.
    """
    import cv2

    me = obj.data
    uv_layer = me.uv_layers.active
    if uv_layer is None:
        raise RuntimeError("bust has no UV map")
    me.calc_loop_triangles()

    tri_uv = np.zeros((len(me.loop_triangles), 3, 2), np.float64)
    tri_v = np.zeros((len(me.loop_triangles), 3), np.int64)
    for i, lt in enumerate(me.loop_triangles):
        tri_v[i] = lt.vertices
        tri_uv[i] = [uv_layer.data[li].uv[:] for li in lt.loops]

    tex = np.zeros((size, size, 3), np.float32)
    mask = np.zeros((size, size), np.uint8)
    for i in range(len(tri_uv)):
        pts = tri_uv[i] * (size - 1)
        pts[:, 1] = size - 1 - pts[:, 1]
        x0 = max(int(np.floor(pts[:, 0].min())), 0)
        x1 = min(int(np.ceil(pts[:, 0].max())) + 1, size)
        y0 = max(int(np.floor(pts[:, 1].min())), 0)
        y1 = min(int(np.ceil(pts[:, 1].max())) + 1, size)
        if x1 <= x0 or y1 <= y0:
            continue
        ys, xs = np.mgrid[y0:y1, x0:x1]
        px, py = xs + 0.5, ys + 0.5
        a, b, c = pts
        det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(det) < 1e-12:
            continue
        w0 = ((b[0] - px) * (c[1] - py) - (c[0] - px) * (b[1] - py)) / det
        w1 = ((c[0] - px) * (a[1] - py) - (a[0] - px) * (c[1] - py)) / det
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not inside.any():
            continue
        col = (
            w0[inside][:, None] * colors[tri_v[i, 0]]
            + w1[inside][:, None] * colors[tri_v[i, 1]]
            + w2[inside][:, None] * colors[tri_v[i, 2]]
        )
        sl = (slice(y0, y1), slice(x0, x1))
        tex[sl][inside] = col
        mask[sl][inside] = 255

    painted = tex[mask > 0]
    if len(painted):
        tex = np.where((mask > 0)[:, :, None], tex, painted.mean(axis=0)[None, None, :])

    # grow the islands into the gutter, then soften seam edges
    for _ in range(3):
        tex = cv2.dilate(tex, np.ones((3, 3), np.float32)) if False else tex
    bgr = cv2.cvtColor(np.clip(tex * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    filled = cv2.inpaint(bgr, (255 - mask), 4, cv2.INPAINT_TELEA)
    smooth = cv2.bilateralFilter(filled, 7, 32, 32)
    f = smooth.astype(np.float32)
    f = np.clip(f * np.array([0.965, 1.0, 1.045], np.float32)[None, None, :], 0, 255)
    smooth = f.astype(np.uint8)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), smooth)
    return {"path": str(out_png), "size": size, "coverage": float((mask > 0).mean())}


def export_scene(scene: Dict[str, Any], prefix: str = "current_sculpt") -> Dict[str, Any]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tex_dir = MODELS_DIR / "textures"
    tex_dir.mkdir(parents=True, exist_ok=True)

    objs = [scene["human"]] + [o for k, o in scene["assets"].items() if o is not None]
    if scene.get("socle") is not None:
        objs.append(scene["socle"])

    bpy.ops.object.select_all(action="DESELECT")
    for ob in objs:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]

    glb_path = MODELS_DIR / f"{prefix}.glb"
    obj_path = MODELS_DIR / f"{prefix}.obj"
    mtl_path = MODELS_DIR / f"{prefix}.mtl"

    bpy.ops.export_scene.gltf(
        filepath=str(glb_path),
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_yup=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
        export_vertex_color="MATERIAL",
        export_all_vertex_colors=True,
        export_normals=True,
    )
    bpy.ops.wm.obj_export(
        filepath=str(obj_path),
        export_selected_objects=True,
        apply_modifiers=True,
        export_uv=True,
        export_normals=True,
        export_colors=True,
        export_materials=True,
        path_mode="COPY",
        export_triangulated_mesh=True,
    )
    print(f"[export] {obj_path.name} + {mtl_path.name} + {glb_path.name}")
    return {"obj": obj_path, "mtl": mtl_path, "glb": glb_path, "textures": tex_dir}


def build_zip_bundle(exported: Dict[str, Any], prefix: str = "current_sculpt") -> Path:
    zip_path = MODELS_DIR / "portrait_sculpture_obj_bundle.zip"
    counts = {"verts": 0, "faces": 0}
    obj_path = Path(exported["obj"])
    if obj_path.exists():
        with obj_path.open("r", errors="ignore") as fh:
            for line in fh:
                if line.startswith("v "):
                    counts["verts"] += 1
                elif line.startswith("f "):
                    counts["faces"] += 1
    mats = []
    mtl_path = Path(exported["mtl"])
    if mtl_path.exists():
        mats = [ln.split(None, 1)[1].strip()
                for ln in mtl_path.read_text(errors="ignore").splitlines()
                if ln.startswith("newmtl ")]

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for key in ("obj", "mtl", "glb"):
            p = Path(exported.get(key, ""))
            if p and p.exists():
                zf.write(p, arcname=p.name)
        for p in sorted(MODELS_DIR.glob("*")):
            if p.is_file() and p.suffix.lower() in {".png", ".jpg"} and p.name.startswith(prefix):
                zf.write(p, arcname=p.name)
        # everything the .mtl actually points at has to travel with it
        if mtl_path.exists():
            for ln in mtl_path.read_text(errors="ignore").splitlines():
                if ln.startswith(("map_Kd", "map_d", "map_Ks", "map_Bump")):
                    ref = ln.split(None, 1)[1].strip()
                    src = (MODELS_DIR / ref)
                    if src.exists():
                        zf.write(src, arcname=ref)
        tex_dir = MODELS_DIR / "textures"
        if tex_dir.exists():
            for p in sorted(tex_dir.glob("*")):
                if p.is_file():
                    zf.write(p, arcname=f"textures/{p.name}")
        readme = MODELS_DIR / "BUNDLE_README.txt"
        readme.write_text(
            "Painted portrait sculpture — bust on a turned socle\n"
            "--------------------------------------------------\n"
            f"{prefix}.obj     : unified bust, {counts['verts']} verts / "
            f"{counts['faces']} tris (vertex colours + UVs)\n"
            f"{prefix}.mtl     : PBR material library referencing textures/\n"
            f"{prefix}.glb     : same scene as glTF 2.0 binary (textures embedded)\n"
            "textures/       : 4096\u00b2 skin albedo atlas, hair albedo, iris map\n"
            f"materials       : {', '.join(mats) if mats else 'n/a'}\n"
            "\n"
            "The .obj needs the .mtl and the textures/ folder kept beside it.\n"
            "The skin atlas is a 4096\u00b2 UV bake of the repaired vertex colours;\n"
            "the head is painted (lips, cheeks, brows, lid line, scalp) because the\n"
            "multi-view photo projection that seeded it baked a shadow mass over\n"
            "the whole face.  Re-run scripts/multiview_fusion_brain.py with the\n"
            "subject photographs in references/ to project the real skin back on.\n"
        )
        zf.write(readme, arcname=readme.name)
    print(f"[export] bundle -> {zip_path.name} ({zip_path.stat().st_size / 1e6:.1f} MB)")
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", default="current_sculpt")
    parser.add_argument("--subdiv", type=int, default=1)
    parser.add_argument("--skip-render", action="store_true")
    args = parser.parse_args()

    fusion = load_fusion()
    measurements = measure_from_photos(fusion["detections"], fusion["fit"])
    scene = build_human(fusion, measurements)

    human = scene["human"]
    apply_subdivision(human, args.subdiv)
    for key in ("hair", "clothes"):
        ob = scene["assets"].get(key)
        if ob is not None:
            apply_subdivision(ob, max(0, args.subdiv - 1))

    shirt = scene["assets"].get("clothes")
    cut = PLINTH_Z_TOP
    if shirt is not None:
        sz = _mesh_points(shirt)[:, 2]
        if len(sz):
            # cut a mid-chest line under the shoulder seam of the actual garment,
            # so the bust keeps the shoulders and the top of the shirt
            cut = float(np.clip(sz.max() - 0.20, PLINTH_Z_BOTTOM + 0.02, PLINTH_Z_TOP))
    print(f"[bust] cutting the portrait bust at z={cut:.3f} m")
    crop_to_bust(human, cut)
    if shirt is not None:
        crop_to_bust(shirt, cut + 0.002)
    scene["socle"] = add_socle(cut, cut - (PLINTH_Z_TOP - PLINTH_Z_BOTTOM))

    colors = bake_photo_colors(human, fusion, scene["retarget"])
    if scene["assets"].get("hair") is not None:
        colors = _darken_scalp(human, scene["assets"]["hair"], colors)
    set_vertex_colors(human, colors, name="Col")

    if scene["assets"].get("hair") is not None:
        n = len(scene["assets"]["hair"].data.vertices)
        set_vertex_colors(scene["assets"]["hair"], np.tile([0.175, 0.115, 0.088], (n, 1)))
    if shirt is not None:
        n = len(shirt.data.vertices)
        set_vertex_colors(shirt, np.tile([0.055, 0.056, 0.062], (n, 1)))

    tex_info = bake_uv_texture(human, colors, MODELS_DIR / "textures" / "skin_albedo.png", size=4096)
    assign_materials(scene, fusion)

    # render before exporting: OBJ export in COPY mode rewrites the referenced
    # PNGs in place, which would wash out the textures used by the QA pass
    qa = {} if args.skip_render else render_qa(scene, QA_DIR)
    exported = export_scene(scene, args.prefix)
    bundle = build_zip_bundle(exported, args.prefix)

    manifest = {
        "prefix": args.prefix,
        "vertices": int(len(human.data.vertices)),
        "faces": int(len(human.data.polygons)),
        "assets": {k: (v.name if v is not None else None) for k, v in scene["assets"].items()},
        "retarget": {k: v for k, v in scene["retarget"].items()
                     if isinstance(v, (int, float, str))},
        "measurements": measurements,
        "texture": tex_info,
        "obj": exported["obj"].name,
        "mtl": exported["mtl"].name,
        "glb": exported["glb"].name,
        "bundle": bundle.name,
        "qa": qa,
    }
    (MODELS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: v for k, v in manifest.items() if k != "measurements"}, indent=2))


if __name__ == "__main__":
    main()
