#!/usr/bin/env python3
"""
Polish the exported portrait sculpture without re-deriving the identity.

The pipeline that produced ``studio/public/models/current_sculpt.*`` needs the
six reference photographs (``references/subject_*.jpg``) plus the cached FLAME
fit.  When only the exported artefact survives, this script still lifts the
deliverable:

* reload the OBJ and fold the axis conversion into the mesh data,
* repair the skin albedo — the photo projection baked a shadowed mass over the
  whole face, so the head is repainted from the measured neck/chest tone with
  painted lips, cheek warmth and a darkened scalp,
* relax and subdivide every part to the density a sculpture deserves,
* rebuild the PBR materials, hair included, with a hard alpha cut so the cards
  stay opaque in Cycles,
* re-render the QA plates with the studio rig.

Usage:
    ./scripts/run_sculpt_env.sh scripts/polish_sculpture.py [--quick]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import bpy
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "scripts"))

import sculpt_pipeline as S  # noqa: E402  (needs sys.path first)

MODELS_DIR = S.MODELS_DIR
TEX_DIR = MODELS_DIR / "textures"

ROLE_BY_MATERIAL = {
    "SkinPhotogrammetric": "human",
    "HairDarkBrown": "hair",
    "BlackCottonTee": "clothes",
    "SocleBasalt": "socle",
    "EyeBrown": "eyes",
    "BrowDarkBrown": "brows",
    "LashesDarkBrown": "eyelashes",
}

SKIN_TINT = np.array([1.0, 1.0, 1.0])
LIP_RGB = np.array([0.440, 0.190, 0.180])
SCALP_RGB = np.array([0.052, 0.038, 0.031])


# --------------------------------------------------------------------------
# colour plumbing
# --------------------------------------------------------------------------
def _vertex_colours(obj: Any) -> np.ndarray:
    me = obj.data
    attr = me.color_attributes.active_color or me.color_attributes[0]
    return np.array([tuple(d.color) for d in attr.data], dtype=np.float64)[:, :3]


def _write_vertex_colours(obj: Any, colours: np.ndarray) -> None:
    me = obj.data
    attr = me.color_attributes.active_color or me.color_attributes[0]
    rgba = np.concatenate([colours, np.ones((len(colours), 1))], axis=1)
    attr.data.foreach_set("color", rgba.astype(np.float32).ravel())


def _edges(obj: Any) -> np.ndarray:
    e = np.zeros(len(obj.data.edges) * 2, dtype=np.int64)
    obj.data.edges.foreach_get("vertices", e)
    return e.reshape(-1, 2)


def _laplacian(colours: np.ndarray, edges: np.ndarray, iters: int, factor: float) -> np.ndarray:
    a, b = edges[:, 0], edges[:, 1]
    deg = np.bincount(np.concatenate([a, b]), minlength=len(colours)).astype(np.float64)
    deg[deg == 0] = 1.0
    out = colours.copy()
    for _ in range(iters):
        acc = np.zeros_like(out)
        for c in range(3):
            acc[:, c] = np.bincount(a, weights=out[b, c], minlength=len(out)) \
                + np.bincount(b, weights=out[a, c], minlength=len(out))
        out = (1.0 - factor) * out + factor * (acc / deg[:, None])
    return out


def _smoothstep(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((x - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# --------------------------------------------------------------------------
# skin repaint
# --------------------------------------------------------------------------
def _eye_frame(eyes: Any) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Return (mid point, interpupillary distance, left centre, right centre)."""
    p = S._mesh_points(eyes)
    xmid = 0.5 * (p[:, 0].min() + p[:, 0].max())
    right = p[p[:, 0] >= xmid].mean(0)
    left = p[p[:, 0] < xmid].mean(0)
    ipd = float(abs(right[0] - left[0]))
    return 0.5 * (left + right), ipd, left, right


UP = 2      # world Z is height
DEPTH = 1   # world -Y points out of the face


def _repaint_skin(human: Any, eyes: Optional[Any]) -> Dict[str, float]:
    """Replace the shadow-baked head with a painted sculpture head."""
    colours = _vertex_colours(human)
    verts = S._mesh_points(human)
    normals = np.array([v.normal[:] for v in human.data.vertices], dtype=np.float64)

    lum = colours.mean(1)
    good = lum >= 0.22
    if good.sum() < 100:
        good[:] = True
    base = np.median(colours[good], axis=0)
    print(f"[paint] measured body tone {base.round(3)} "
          f"({int((~good).sum())}/{len(lum)} shadowed verts)")

    smoothed = _laplacian(colours, _edges(human), iters=6, factor=0.55)
    out = np.tile(base, (len(colours), 1))
    out[good] = 0.55 * base + 0.45 * smoothed[good]
    out = (0.85 * out + 0.15 * base) * np.array([0.900, 0.840, 0.815])

    info: Dict[str, float] = {"base_lum": float(base.mean())}
    if eyes is None:
        _write_vertex_colours(human, out)
        return info

    centre, ipd, eye_l, eye_r = _eye_frame(eyes)
    v_up = verts[:, UP]
    eye_up = float(centre[UP])
    head_depth = float(np.median(verts[v_up > eye_up][:, DEPTH]))
    fwd = -1.0 if centre[DEPTH] < head_depth else 1.0   # -Y in this asset
    info.update({"ipd": ipd, "eye_up": eye_up, "fwd": fwd})

    n_fwd = np.clip(normals[:, DEPTH] * fwd, 0.0, 1.0)
    front = _smoothstep(n_fwd, 0.02, 0.45)
    lateral = 1.0 - _smoothstep(np.abs(verts[:, 0] - centre[0]), 0.62 * ipd, 1.20 * ipd)
    face = front * lateral

    # --- lips -------------------------------------------------------------
    mouth_up = eye_up - 1.02 * ipd
    dx = (verts[:, 0] - centre[0]) / (0.360 * ipd)
    dy = (v_up - mouth_up) / (0.112 * ipd)
    r = np.sqrt(dx * dx + dy * dy)
    lip = (1.0 - _smoothstep(r, 0.55, 1.05)) * face
    # a whisper of shadow where the lips meet
    seam = np.exp(-(((v_up - mouth_up) / (0.022 * ipd)) ** 2)) * lip
    out = out * (1.0 - 0.78 * lip[:, None]) + LIP_RGB[None, :] * (0.78 * lip[:, None])
    out *= (1.0 - 0.16 * seam[:, None])

    # --- cheek warmth -----------------------------------------------------
    for sx in (-1.0, 1.0):
        cx = centre[0] + sx * 0.66 * ipd
        cu = eye_up - 0.72 * ipd
        d2 = ((verts[:, 0] - cx) / (0.46 * ipd)) ** 2 + ((v_up - cu) / (0.40 * ipd)) ** 2
        w = np.exp(-d2) * face * 0.55
        out = out * (1.0 - w[:, None]) + np.array([0.62, 0.315, 0.30])[None, :] * w[:, None]

    # --- brows: a soft painted arc over each eye
    for ec in (eye_l, eye_r):
        side = 1.0 if ec[0] >= centre[0] else -1.0
        bx = ec[0] + side * 0.02 * ipd
        bu = float(ec[UP]) + 0.40 * ipd
        du = (v_up - bu) / (0.075 * ipd)
        dxx = (verts[:, 0] - bx) / (0.40 * ipd)
        rr = np.sqrt(dxx * dxx + du * du)
        taper = 1.0 - 0.35 * np.clip(side * (verts[:, 0] - bx) / (0.40 * ipd), 0.0, 1.0)
        brow = (1.0 - _smoothstep(rr, 0.35, 1.0)) * face * taper
        out = out * (1.0 - 0.88 * brow[:, None]) \
            + np.array([0.105, 0.066, 0.052])[None, :] * (0.88 * brow[:, None])

    # --- upper lid line: a thin dark band hugging the top of each eye
    for ec in (eye_l, eye_r):
        dxx = (verts[:, 0] - ec[0]) / (0.30 * ipd)
        band = ((v_up - (float(ec[UP]) + 0.10 * ipd)) / (0.055 * ipd))
        rr = np.sqrt(dxx * dxx)
        lid = (1.0 - _smoothstep(rr, 0.45, 1.00)) * \
              np.exp(-((v_up - (float(ec[UP]) + 0.11 * ipd)) / (0.034 * ipd)) ** 2)
        lid *= face
        out = out * (1.0 - 0.45 * lid[:, None]) \
            + np.array([0.085, 0.058, 0.050])[None, :] * (0.45 * lid[:, None])

    # --- scalp: everything above the hairline goes dark so no skin shows
    #     through the wig cards
    hair_line = eye_up + 0.72 * ipd
    up_mask = _smoothstep(v_up - hair_line, -0.28 * ipd, 0.48 * ipd)
    # temples / sides of the skull, but only above the eye line — the jaw and
    # cheeks stay skin
    side = _smoothstep(np.abs(verts[:, 0] - centre[0]), 0.95 * ipd, 1.35 * ipd) \
        * _smoothstep(v_up - eye_up, 0.02 * ipd, 0.55 * ipd)
    scalp = np.clip(np.maximum(up_mask, side), 0.0, 1.0)
    out = out * (1.0 - scalp[:, None]) + SCALP_RGB[None, :] * scalp[:, None]

    info["scalp_verts"] = float((scalp > 0.5).sum())
    info["lip_verts"] = float((lip > 0.5).sum())
    _write_vertex_colours(human, out)
    print(f"[paint] head repainted: ipd {ipd*1000:.1f} mm, eye line z={eye_up:.4f}, "
          f"forward {'-Y' if fwd < 0 else '+Y'}, lips {int(info['lip_verts'])} verts, "
          f"scalp {int(info['scalp_verts'])} verts")
    return info


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------
def _import_reference(source: Path) -> List[Any]:
    if not source.exists():
        raise FileNotFoundError(f"missing {source} — run sculpt_pipeline.py first")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.obj_import(filepath=str(source), forward_axis="NEGATIVE_Z", up_axis="Y")
    parts = [o for o in bpy.context.selected_objects if o.type == "MESH"]
    if not parts:
        raise RuntimeError("OBJ import produced no mesh")
    # the importer leaves the Y-up -> Z-up conversion on the object matrix
    for ob in parts:
        S._bake_object_transform(ob)
    print(f"[polish] imported {source.name}: "
          f"{sum(len(o.data.vertices) for o in parts)} verts, "
          f"{sum(len(o.data.polygons) for o in parts)} polys")
    return parts


def _relax_and_subdivide(obj: Any, smooth_iters: int, smooth_factor: float,
                         levels: int, label: str, simple: bool = False) -> None:
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    if smooth_iters > 0:
        mod = obj.modifiers.new("Relax", "SMOOTH")
        mod.factor = smooth_factor
        mod.iterations = smooth_iters
        mod.use_x = mod.use_y = mod.use_z = True
        bpy.ops.object.modifier_apply(modifier=mod.name)
    if levels > 0:
        mod = obj.modifiers.new("Subdiv", "SUBSURF")
        mod.subdivision_type = "SIMPLE" if simple else "CATMULL_CLARK"
        mod.levels = levels
        mod.render_levels = levels
        bpy.ops.object.modifier_apply(modifier=mod.name)
    for poly in obj.data.polygons:
        poly.use_smooth = True
    print(f"[polish] {label}: relaxed {smooth_iters}x{smooth_factor:.2f}, "
          f"subdiv {levels} -> {len(obj.data.vertices)} verts, "
          f"{len(obj.data.polygons)} polys")


# --------------------------------------------------------------------------
# hair
# --------------------------------------------------------------------------
def _skin_height(skin: np.ndarray, x: float, z: float, k: int = 6) -> float:
    d2 = (skin[:, 0] - x) ** 2 + (skin[:, UP] - z) ** 2
    idx = np.argpartition(d2, k)[:k]
    w = 1.0 / (d2[idx] + 1e-8)
    return float(np.sum(skin[idx, DEPTH] * w) / np.sum(w))


def _trim_face_hair(hair: Any, human: Any, centre: np.ndarray, ipd: float,
                    eye_up: float, eyes_centres: Optional[List[np.ndarray]] = None) -> int:
    """Delete the wig strands that fall across the face.

    The authored fringe has locks that cut straight through the eyes, which
    read as shards in close-up.  Anything that sits in front of the skin inside
    the face window is removed; the fringe line and the sides stay.
    """
    import bmesh

    skin = S._mesh_points(human)
    x0, x1 = centre[0] - 0.80 * ipd, centre[0] + 0.80 * ipd
    z0, z1 = eye_up - 1.55 * ipd, eye_up + 0.62 * ipd

    bm = bmesh.new()
    bm.from_mesh(hair.data)
    # the wig cards are large quads: refine the ones near the face first so the
    # trim can cut a clean hairline instead of punching out whole sheets
    def in_pad(co) -> bool:
        return (x0 - 0.25 * ipd <= co[0] <= x1 + 0.25 * ipd
                and z0 - 0.25 * ipd <= co[UP] <= z1 + 0.25 * ipd)

    region = [f for f in bm.faces if any(in_pad(v.co) for v in f.verts)]
    if region:
        edges = list({e for f in region for e in f.edges})
        bmesh.ops.subdivide_edges(bm, edges=edges, cuts=2, use_grid_fill=True)
        bm.faces.ensure_lookup_table()

    def in_front(co) -> bool:
        if not (x0 <= co[0] <= x1 and z0 <= co[UP] <= z1):
            return False
        return float(co[DEPTH]) < _skin_height(skin, float(co[0]), float(co[UP])) - 0.0015

    doomed = [f for f in bm.faces if any(in_front(v.co) for v in f.verts)]

    # second pass: clear the eye windows outright — stray card fragments there
    # belong to locks that pass between the cheek and the eye
    if eyes_centres:
        extra = []
        for f in bm.faces:
            if f in doomed:
                continue
            c = f.calc_center_median()
            for ec in eyes_centres:
                flat = (((c[0] - ec[0]) / (0.60 * ipd)) ** 2
                        + ((c[UP] - ec[UP]) / (0.52 * ipd)) ** 2)
                # anything that sits inside the eye socket shows through the
                # lid opening, whichever side of the skin it is on
                socket = float(np.linalg.norm(np.asarray(c) - ec)) < 0.72 * ipd
                if flat < 1.0 or socket:
                    extra.append(f)
                    break
        doomed += extra
    if doomed:
        bmesh.ops.delete(bm, geom=doomed, context="FACES")
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    before = len(hair.data.polygons)
    bm.to_mesh(hair.data)
    bm.free()
    hair.data.update()
    print(f"[polish] trimmed {len(doomed)} wig faces crossing the face "
          f"({before} -> {len(hair.data.polygons)} faces, "
          f"{len(hair.data.vertices)} verts)")
    return len(doomed)


# --------------------------------------------------------------------------
# face cards
# --------------------------------------------------------------------------
def _seat_face_cards(human: Any, cards: List[Any], offset: float = 0.0015,
                     k: int = 6) -> None:
    """Push brow / lash cards back onto the sculpted skin.

    The head was ICP-landed onto the subject, so the authored brow and lash
    cards now sink into the surface and only fragments poke through.  For every
    card vertex we sample the skin height at the same (x, z) and re-seat the
    card a hair in front of it.
    """
    skin = S._mesh_points(human)
    for ob in cards:
        p = S._mesh_points(ob)
        moved = 0
        for i in range(len(p)):
            dx = skin[:, 0] - p[i, 0]
            dz = skin[:, UP] - p[i, UP]
            d2 = dx * dx + dz * dz
            idx = np.argpartition(d2, k)[:k]
            w = 1.0 / (d2[idx] + 1e-8)
            surf = float(np.sum(skin[idx, DEPTH] * w) / np.sum(w))
            if abs(surf - p[i, DEPTH]) > 0.012:
                continue
            target = surf - offset
            if abs(target - p[i, DEPTH]) > 1e-5:
                moved += 1
            p[i, DEPTH] = min(p[i, DEPTH], target)
        for v, co in zip(ob.data.vertices, p):
            v.co[:] = co
        ob.data.update()
        print(f"[polish] seated {moved}/{len(p)} card verts of {ob.name}")


# --------------------------------------------------------------------------
# materials
# --------------------------------------------------------------------------
def _image_node(nodes: Any, links: Any, path: Path, non_color: bool = False) -> Any:
    img = bpy.data.images.load(str(path), check_existing=True)
    node = nodes.new("ShaderNodeTexImage")
    node.image = img
    node.interpolation = "Cubic"
    if non_color:
        img.colorspace_settings.name = "Non-Color"
    return node


def _hair_material_render(tex: Path) -> Any:
    """Dark hair with a hard alpha cut — Cycles renders the cards opaque."""
    mat = bpy.data.materials.new("HairDarkBrown")
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.58
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.18
    bsdf.inputs["Base Color"].default_value = (0.115, 0.075, 0.056, 1.0)
    tex_node = _image_node(nodes, links, tex)
    links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(bsdf.outputs[0], out.inputs["Surface"])
    return mat


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="current_sculpt")
    parser.add_argument("--source", default=None,
                        help="pristine OBJ to polish (defaults to the current export)")
    parser.add_argument("--skin-subsurf", type=int, default=2)
    parser.add_argument("--skin-relax", type=int, default=3,
                        help="Laplacian relax iterations on the skin (swells the "
                             "surface and buries the brow/lash cards)")
    parser.add_argument("--prop-subsurf", type=int, default=1)
    parser.add_argument("--atlas", type=int, default=4096)
    parser.add_argument("--repaint", action="store_true", default=True)
    parser.add_argument("--no-repaint", dest="repaint", action="store_false")
    parser.add_argument("--skip-render", action="store_true")
    parser.add_argument("--eye-scale", type=float, default=0.94,
                        help="shrink the eyeballs about their own centres so the "
                             "lids cover more of the sclera")
    parser.add_argument("--trim-hair", action="store_true", default=True)
    parser.add_argument("--no-trim-hair", dest="trim_hair", action="store_false")
    parser.add_argument("--keep-cards", action="store_true",
                        help="keep the authored brow/lash card meshes (they are "
                             "replaced by painted brows by default)")
    parser.add_argument("--hide", default="",
                        help="comma separated roles to hide in the QA renders")
    parser.add_argument("--quick", action="store_true",
                        help="single hero frame, low samples (fast look-dev)")
    args = parser.parse_args()

    source = Path(args.source) if args.source else MODELS_DIR / f"{args.prefix}.obj"
    parts = _import_reference(source)

    roles: Dict[str, Any] = {}
    for ob in parts:
        raw = ob.data.materials[0].name if ob.data.materials else ""
        name = re.sub(r"\.\d{3}$", "", raw)
        roles[ROLE_BY_MATERIAL.get(name, f"part_{len(roles)}")] = ob
        print(f"[polish] {ob.name} -> role ({raw})")

    human = roles.get("human")
    if human is None:
        raise RuntimeError("no SkinPhotogrammetric part in the source OBJ")

    paint_info: Dict[str, float] = {}
    if args.repaint:
        paint_info = _repaint_skin(human, roles.get("eyes"))

    if args.eye_scale != 1.0 and roles.get("eyes") is not None:
        ob = roles["eyes"]
        p = S._mesh_points(ob)
        xmid = 0.5 * (p[:, 0].min() + p[:, 0].max())
        for mask in (p[:, 0] >= xmid, p[:, 0] < xmid):
            c = p[mask].mean(0)
            p[mask] = c + (p[mask] - c) * args.eye_scale
        for v, co in zip(ob.data.vertices, p):
            v.co[:] = co
        ob.data.update()
        print(f"[polish] eyeballs scaled to {args.eye_scale:.2f}")

    if args.keep_cards:
        cards = [roles[k] for k in ("brows", "eyelashes") if roles.get(k) is not None]
        if cards:
            _seat_face_cards(human, cards)
    else:
        for role in ("brows", "eyelashes"):
            ob = roles.pop(role, None)
            if ob is not None:
                print(f"[polish] dropping {role} cards ({len(ob.data.vertices)} verts) "
                      f"— the brow and lid line are painted instead")
                bpy.data.objects.remove(ob, do_unlink=True)

    # ---- topology --------------------------------------------------------
    for role, ob in roles.items():
        if role == "human":
            _relax_and_subdivide(ob, args.skin_relax, 0.30, args.skin_subsurf, "skin")
        elif role == "clothes":
            _relax_and_subdivide(ob, 1, 0.25, args.prop_subsurf, role)
        elif role == "hair":
            # hair, brow and lash cards are open sheets: Catmull-Clark would
            # shrink and curl them into blobs, so refine them linearly
            _relax_and_subdivide(ob, 0, 0.0, args.prop_subsurf, role, simple=True)
        elif role in ("brows", "eyelashes"):
            print(f"[polish] {role}: kept at authored card density "
                  f"({len(ob.data.vertices)} verts)")
        else:
            _relax_and_subdivide(ob, 0, 0.0, max(0, args.prop_subsurf), role)

    trimmed = 0
    if args.trim_hair and roles.get("hair") is not None and paint_info:
        eye_centres: List[np.ndarray] = []
        frame = np.zeros(3)
        if roles.get("eyes") is not None:
            frame, _, eye_l, eye_r = _eye_frame(roles["eyes"])
            eye_centres = [eye_l, eye_r]
        trimmed = _trim_face_hair(roles["hair"], human, frame,
                                  paint_info.get("ipd", 0.057),
                                  paint_info.get("eye_up", 1.437), eye_centres)

    # ---- albedo atlas from the repaired colours --------------------------
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    skin_tex = TEX_DIR / "skin_albedo.png"
    atlas = S.bake_uv_texture(human, _vertex_colours(human), skin_tex, size=args.atlas)
    print(f"[polish] skin atlas {atlas['size']}² -> {skin_tex.name} "
          f"(coverage {atlas['coverage']:.3f})")

    hair_tex = TEX_DIR / "hair_albedo.png"
    iris_tex = MODELS_DIR / "brown_eye.png"

    # ---- materials -------------------------------------------------------
    for m in list(bpy.data.materials):
        bpy.data.materials.remove(m, do_unlink=True)

    skin = S._pbr_material("SkinPhotogrammetric", rgb=(0.80, 0.64, 0.57),
                           roughness=0.62, subsurface=0.05, specular=0.22,
                           image=skin_tex)
    hair_render = _hair_material_render(hair_tex) if hair_tex.exists() else \
        S._pbr_material("HairDarkBrown", rgb=(0.115, 0.075, 0.056),
                        roughness=0.58, specular=0.18)
    shirt = S._pbr_material("BlackCottonTee", rgb=(0.052, 0.053, 0.058),
                            roughness=0.86, sheen=0.12, specular=0.12)
    eyes = S._pbr_material("EyeBrown", rgb=(0.30, 0.19, 0.13), roughness=0.16,
                           specular=0.35, image=iris_tex if iris_tex.exists() else None)
    brows = S._pbr_material("BrowDarkBrown", rgb=(0.075, 0.048, 0.038), roughness=0.66)
    lashes = S._pbr_material("LashesDarkBrown", rgb=(0.038, 0.027, 0.023), roughness=0.55)
    socle = S._pbr_material("SocleBasalt", rgb=(0.068, 0.067, 0.071),
                            roughness=0.52, metallic=0.02, specular=0.20)

    mat_for = {"human": skin, "hair": hair_render, "clothes": shirt, "socle": socle,
               "eyes": eyes, "brows": brows, "eyelashes": lashes}
    for role, ob in roles.items():
        mat = mat_for.get(role)
        if mat is None:
            continue
        mat.name = re.sub(r"\.\d{3}$", "", mat.name)
        ob.data.materials.clear()
        ob.data.materials.append(mat)

    scene = {
        "human": human,
        "assets": {k: roles.get(k) for k in
                   ("hair", "clothes", "eyes", "brows", "eyelashes")},
        "socle": roles.get("socle"),
    }

    if roles.get("hair") is not None:
        # the wig casts hard card shadows across the face in close-up
        roles["hair"].visible_shadow = False
        roles["hair"].visible_diffuse = True

    for role in [r.strip() for r in args.hide.split(",") if r.strip()]:
        ob = roles.get(role)
        if ob is not None:
            ob.hide_render = True
            print(f"[polish] hidden from QA: {role}")

    # ---- QA --------------------------------------------------------------
    if not args.skip_render:
        if args.quick:
            S._qa_world()
            S._qa_setup_cycles(samples=40)
            rig = S._qa_rig()
            parts_pts = np.vstack([S._mesh_points(o) for o in
                                   [human] + [o for o in scene["assets"].values()
                                              if o is not None]])
            centre = (parts_pts.min(0) + parts_pts.max(0)) * 0.5
            height = float(parts_pts[:, 2].max() - parts_pts[:, 2].min())
            S._qa_studio(rig, centre, float(centre[2]), height)
            cam = S._qa_camera(rig, centre, distance=3.0, height=float(centre[2]),
                               ortho=height * 1.22)
            import cv2
            S._qa_shoot(S.QA_DIR / "_quick.png", (620, 780))
            img = cv2.imread(str(S.QA_DIR / "_quick.png"))
            cv2.imwrite(str(S.QA_DIR / "quick.jpg"), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

            head = S._mesh_points(human)
            chin = float(paint_info.get("eye_up", head[:, UP].max())) - 2.3 * float(
                paint_info.get("ipd", 0.06))
            head = head[head[:, UP] > chin]
            head_centre = (head.min(0) + head.max(0)) * 0.5
            S._qa_camera(rig, head_centre, distance=2.4, height=float(head_centre[UP]),
                         ortho=float(head[:, UP].max() - head[:, UP].min()) * 1.05)
            S._qa_shoot(S.QA_DIR / "_quickface.png", (620, 780))
            img = cv2.imread(str(S.QA_DIR / "_quickface.png"))
            cv2.imwrite(str(S.QA_DIR / "quickface.jpg"), img,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            print("[polish] quick views -> qa/quick.jpg, qa/quickface.jpg")
        else:
            qa = S.render_qa(scene, S.QA_DIR)
            print(f"[polish] QA written: {qa}")

    # ---- export: swap the hair back to a plain alpha-mapped Principled so
    #      the MTL/glTF alpha test survives -------------------------------
    if hair_tex.exists():
        # free the canonical name so the exported material does not inherit .001
        for m in bpy.data.materials:
            if m.name == "HairDarkBrown":
                m.name = "HairDarkBrownRender"
        export_hair = S._pbr_material("HairDarkBrown", rgb=(0.115, 0.075, 0.056),
                                      roughness=0.58, specular=0.18,
                                      image=hair_tex)
        roles["hair"].data.materials.clear()
        roles["hair"].data.materials.append(export_hair)

    report = {
        "stage": "polish_sculpture",
        "source": str(args.source or source),
        "skin_subsurf": args.skin_subsurf,
        "prop_subsurf": args.prop_subsurf,
        "skin_relax": args.skin_relax,
        "atlas": args.atlas,
        "eye_scale": args.eye_scale,
        "cards": "dropped" if not args.keep_cards else "kept",
        "hair_trimmed_faces": trimmed,
        "head_repainted": bool(args.repaint),
        "note": ("reference photographs and the FLAME fusion cache were unavailable, "
                 "so the head is painted from the measured body tone instead of the "
                 "photo projection"),
    }
    (MODELS_DIR / "polish_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[polish] wrote polish_report.json")

    exported = S.export_scene(scene, args.prefix)
    bundle = S.build_zip_bundle(exported, args.prefix)
    verts = sum(len(o.data.vertices) for o in roles.values())
    polys = sum(len(o.data.polygons) for o in roles.values())
    print(f"[polish] exported {verts} verts / {polys} polys -> "
          f"{exported['glb'].name}, {exported['obj'].name}, {bundle.name}")


if __name__ == "__main__":
    main()
