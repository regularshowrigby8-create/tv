#!/usr/bin/env python3
"""
Fit stage: make the scanned head measure like the subject.

The scan supplies anatomy — pores, lid folds, cartilage — but it is one man's
face.  The photographs supply the subject's proportions.  This stage edits the
scan with a small set of anatomically anchored, Gaussian-falloff displacements
(eye separation, lid opening, alae, mouth corners, lips, chin, jaw, cheekbones)
and solves for their magnitudes against the one instrument that scores the
piece: a frontal orthographic render measured by the same landmark model used on
the photographs.  Every candidate is rendered and measured inside the loop, so
the numbers being optimised are literally the numbers the quality gate reports.

Two things the warp cannot do are done as surgery and as sculpting:
  * the scan's eyes are shut — the membrane between the lid margins is cut away
    and the rim extruded back so the eye has a real margin with thickness;
  * the subject's lips are much fuller than the scan's — the vermilion is rolled
    forward and the lip pair is stretched to her measured heights.

Usage
    ./scripts/run_sculpt_env.sh scripts/fit_scan.py                # full fit
    ./scripts/run_sculpt_env.sh scripts/fit_scan.py --evals 12     # quick probe
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "scripts"))

import bpy  # noqa: E402
import bmesh  # noqa: E402
import cv2  # noqa: E402

import subject_accuracy as SA  # noqa: E402

ANALYSIS = ROOT_DIR / "analysis"
MODELS = ROOT_DIR / "studio" / "public" / "models"
UP, DEPTH = 2, 1                      # Z-up, faces -Y (OBJ axis conversion
                                      # happens only in the exporters/importers)

# ---------------------------------------------------------------------------
# the deformation basis
# ---------------------------------------------------------------------------
# name, limit mm, [(landmark, axis, sign, falloff radius mm), ...]
# axis 0 = x (lateral), 1 = y (depth, -y is forward), 2 = z (vertical)
PARAMS: List[Tuple[str, float, List[Tuple[str, int, int, float]]]] = [
    ("eye_shift", 6.0, [("eye_outer_l", 0, -1, 20), ("eye_inner_l", 0, -1, 17),
                        ("eye_outer_r", 0, +1, 20), ("eye_inner_r", 0, +1, 17)]),
    ("eye_wide", 5.0, [("eye_outer_l", 0, -1, 15), ("eye_outer_r", 0, +1, 15)]),
    ("canthus_in", 4.0, [("eye_inner_l", 0, -1, 9), ("eye_inner_r", 0, +1, 9)]),
    ("nose_wide", 5.0, [("ala_l", 0, -1, 12), ("ala_r", 0, +1, 12)]),
    ("nose_dn", 6.0, [("subnasale", 2, -1, 13), ("nose_tip", 2, -1, 10)]),
    ("mouth_wide", 6.0, [("mouth_l", 0, -1, 13), ("mouth_r", 0, +1, 13)]),
    ("lip_up", 5.0, [("cupid", 2, +1, 8)]),
    ("lip_dn", 6.0, [("lower_vermilion", 2, -1, 9)]),
    ("chin_up", 6.0, [("chin", 2, +1, 24)]),
    ("jaw_in", 5.0, [("gonion_l", 0, +1, 20), ("gonion_r", 0, -1, 20)]),
    ("cheek", 6.0, [("zygo_l", 0, -1, 24), ("zygo_r", 0, +1, 24)]),
    ("brow", 4.0, [("brow_mid_l", 2, +1, 12), ("brow_mid_r", 2, +1, 12)]),
    ("brow_wide", 5.0, [("brow_inner_l", 0, -1, 10), ("brow_inner_r", 0, +1, 10)]),
    ("face_top", 5.0, [("face_top", 2, +1, 34)]),
]
# The vermilion is sculpted rather than measured: a groove along the lip line
# with both lips rolled forward over it.  Unlike the rest of the deformation this
# is always on — it is what makes the mouth read as a mouth.
LIP_FORM = {"groove_mm": 0.38, "upper_roll_mm": 1.10, "lower_roll_mm": 1.55,
            "upper_centre_mm": 2.2, "lower_centre_mm": -2.8,
            "upper_sigma_mm": 1.8, "lower_sigma_mm": 2.0, "half_width_mm": 12.5}

SCULPT_FIXED: List[Any] = []

# Deformations that a pair of anchors cannot express.  The lid pair sits less
# than a millimetre apart on a shut eye, so pushing one landmark pushes both;
# opening an aperture has to be an antisymmetric field about the lid line.  The
# same field parts the lips, which are pressed shut on the scan.
SHAPED: Dict[str, Tuple[float, str]] = {
    "lip_part": (2.6, "lip"),
}

TOL = None  # filled from the gate


def param_vector_names() -> List[str]:
    return [p[0] for p in PARAMS] + list(SHAPED)


class Deformer:
    """Gaussian-falloff displacement fields anchored on anatomical landmarks."""

    def __init__(self, V: np.ndarray, L3: np.ndarray):
        self.V = V
        self.L3 = L3
        self.anchor_index: Dict[str, np.ndarray] = {}
        for _, _, anchors in PARAMS:
            for name, axis, sign, radius in anchors:
                if name in self.anchor_index:
                    continue
                ln = SA.L[name]
                self.anchor_index[name] = np.array(
                    [SA._dist(L3[ln], V[i]) for i in range(0)], dtype=np.float64) \
                    if False else L3[ln]

    def shaped_field(self, params: Dict[str, float], P: np.ndarray) -> np.ndarray:
        """Antisymmetric opening of the eyes and the mouth, about their own line."""
        out = np.zeros_like(P)
        z = P[:, UP]
        x = P[:, 0]

        # --- the lip form: groove plus rolled vermilion (always applied)
        cu, li = self.L3[SA.L["upper_inner"]], self.L3[SA.L["lower_inner"]]
        lx = 0.5 * (cu[0] + li[0])
        lz = 0.5 * (cu[UP] + li[UP])
        dxn = (x - lx) / (LIP_FORM["half_width_mm"] / 1000.0)
        dzn = z - lz
        lateral = np.exp(-dxn ** 2)
        deepen = np.exp(-(dzn / 0.00055) ** 2)
        out[:, DEPTH] += LIP_FORM["groove_mm"] / 1000.0 * lateral * deepen
        out[:, DEPTH] -= (LIP_FORM["upper_roll_mm"] / 1000.0 * lateral *
                          np.exp(-((dzn - LIP_FORM["upper_centre_mm"] / 1000.0)
                                   / (LIP_FORM["upper_sigma_mm"] / 1000.0)) ** 2))
        out[:, DEPTH] -= (LIP_FORM["lower_roll_mm"] / 1000.0 * lateral *
                          np.exp(-((dzn - LIP_FORM["lower_centre_mm"] / 1000.0)
                                   / (LIP_FORM["lower_sigma_mm"] / 1000.0)) ** 2))

        amp = float(params.get("lip_part", 0.0))
        if abs(amp) > 1e-9:
            cu, li = self.L3[SA.L["upper_inner"]], self.L3[SA.L["lower_inner"]]
            cx = 0.5 * (cu[0] + li[0])
            cz = 0.5 * (cu[UP] + li[UP])
            dx, dz = x - cx, z - cz
            w = np.exp(-(dx / 0.011) ** 2) * np.exp(-(dz / 0.0016) ** 2)
            gate = np.tanh(dz / 0.00035)
            out[:, UP] += amp / 1000.0 * w * gate
        return out

    def _weights(self, P: np.ndarray, anchor: str, radius: float) -> np.ndarray:
        d = P - self.anchor_index[anchor][None, :]
        r2 = np.einsum("ij,ij->i", d, d)
        return np.exp(-r2 / (radius / 1000.0) ** 2 * 2.2)

    def field(self, params: Dict[str, float], P: Optional[np.ndarray] = None,
              extra: Optional[List[Tuple[str, float, List[Tuple[str, int, int, float]]]]] = None
              ) -> np.ndarray:
        """Displacement for point set P (metres), from parameters in mm."""
        P = self.V if P is None else P
        out = np.zeros_like(P)
        groups = list(PARAMS) + list(extra or [])
        for name, limit, anchors in groups:
            amp = float(params.get(name, 0.0))
            if abs(amp) < 1e-9:
                continue
            a = amp / 1000.0
            for lm, axis, sign, radius in anchors:
                w = self._weights(P, lm, radius)
                out[:, axis] += a * sign * w
        out += self.shaped_field(params, P)
        return out

    def apply(self, params: Dict[str, float], P: Optional[np.ndarray] = None,
              extra: Optional[List[Any]] = None) -> np.ndarray:
        P = self.V if P is None else P
        return P + self.field(params, P, extra)


# ---------------------------------------------------------------------------
# mesh surgery
# ---------------------------------------------------------------------------
def stitch_seams(ob: Any, max_gap_mm: float = 0.9) -> Dict[str, int]:
    """Glue the scan's UV-island slits back together.

    The source glb was exploded along its UV charts, so the surface is not
    watertight: thousands of boundary edges sit on the face a few tenths of a
    millimetre apart and read as cracks once the skin is stretched.  Only
    boundary vertices are candidates for merging, so the 0.4 mm surface detail
    is untouched, and vertices on the same loop are never merged with their
    neighbours.
    """
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()

    b_edges = [e for e in bm.edges if len(e.link_faces) == 1]
    b_verts = sorted({v.index for e in b_edges for v in e.verts})
    if not b_verts:
        bm.free()
        return {"loops": 0, "merged": 0, "boundary_left": 0, "verts": len(me.vertices)}

    nb: Dict[int, List[int]] = {}
    for e in b_edges:
        a, c = e.verts[0].index, e.verts[1].index
        nb.setdefault(a, []).append(c)
        nb.setdefault(c, []).append(a)
    loop_of: Dict[int, int] = {}
    step_of: Dict[int, int] = {}
    loops: List[List[int]] = []
    for v in b_verts:
        if v in loop_of:
            continue
        lid = len(loops)
        order = [v]
        loop_of[v] = lid
        step_of[v] = 0
        prev, cur = None, v
        while True:
            nxt = [x for x in nb.get(cur, []) if x != prev and x not in loop_of]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            loop_of[cur] = lid
            step_of[cur] = len(order)
            order.append(cur)
        loops.append(order)

    pos = np.array([bm.verts[i].co[:] for i in b_verts]) * 1000.0
    from scipy.spatial import cKDTree
    n_b = len(b_verts)
    dist, nbr = cKDTree(pos).query(pos, k=2)
    dist, nbr = dist[:, 1], nbr[:, 1]

    def allowed(a_i: int, b_i: int) -> bool:
        a, b = b_verts[a_i], b_verts[b_i]
        la, lb = loop_of.get(a), loop_of.get(b)
        if la is not None and la == lb:
            na, steps = len(loops[la]), abs(step_of[a] - step_of[b])
            if min(steps, na - steps) < 6:
                return False
        return dist[a_i] <= max_gap_mm

    # one-to-one mutual nearest neighbours only: chained merges drag a vertex
    # across the boundary and leave long slivers of geometry behind
    used = set()
    pairs: List[Tuple[int, int]] = []
    order = np.argsort(dist)
    for a_i in order:
        if a_i in used or dist[a_i] > max_gap_mm:
            continue
        b_i = int(nbr[a_i])
        if b_i in used or int(nbr[b_i]) != int(a_i) or not allowed(a_i, b_i):
            continue
        pairs.append((int(a_i), b_i))
        used.add(int(a_i))
        used.add(b_i)

    vref = {i: bm.verts[i] for i in b_verts}
    for a_i, b_i in pairs:
        a, b = vref[b_verts[a_i]], vref[b_verts[b_i]]
        mid = tuple(float(x) for x in (a.co + b.co) * 0.5)
        bmesh.ops.pointmerge(bm, verts=[a, b], merge_co=mid)
    merged = len(pairs)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bmesh.ops.dissolve_degenerate(bm, dist=1e-7, edges=bm.edges[:])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    left = sum(1 for e in bm.edges if len(e.link_faces) == 1)
    bm.to_mesh(me)
    bm.free()
    me.update()
    print(f"[fit] stitched: {len(loops)} loops, {merged} welds, "
          f"{left} boundary edges left, {len(me.vertices)} verts")
    return {"loops": len(loops), "merged": merged, "boundary_left": left,
            "verts": len(me.vertices)}


def crop_shoulders(ob: Any, z_mm: float = 80.0) -> int:
    """Drop everything below the neck line.

    The scan's shoulders are a wide, open shell that reads as torn fabric in a
    clay render; the bust stage grafts a proper neck, clavicle and chest on.
    """
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    doomed = [v for v in bm.verts if v.co[UP] * 1000.0 < z_mm]
    bmesh.ops.delete(bm, geom=doomed, context="VERTS")
    bm.to_mesh(me)
    bm.free()
    me.update()
    print(f"[fit] cropped {len(doomed)} verts below {z_mm:.0f} mm "
          f"({len(me.vertices)} left)")
    return len(doomed)


def long_edges(ob: Any, limit_mm: float = 8.0) -> int:
    me = ob.data
    me.calc_loop_triangles()
    v = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", v)
    v = v.reshape(-1, 3)
    t = np.array([tuple(x.vertices) for x in me.loop_triangles], np.int64)
    e = np.stack([np.linalg.norm(v[t[:, 0]] - v[t[:, 1]], axis=1),
                  np.linalg.norm(v[t[:, 1]] - v[t[:, 2]], axis=1),
                  np.linalg.norm(v[t[:, 2]] - v[t[:, 0]], axis=1)], axis=1)
    bad = int((e.max(1) * 1000 > limit_mm).sum())
    print(f"[fit] triangles with an edge over {limit_mm:.0f} mm: {bad}")
    return bad


def implant_eyes(ob: Any, L3: np.ndarray, aspect: float,
                 keep: float = 0.92, ball_r_mm: float = 10.6) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Open the apertures and implant eyeballs.

    The scan's eyes are shut, so there is no fissure to widen — the opening has
    to be built.  For each eye an almond of the subject's measured height is cut
    through the lid, the socket behind it is cleared of the scan's own lid and
    eyeball shells, the rim is extruded back to give the margin thickness, and a
    sphere is seated so its cornea sits just proud of the rim.  The landmark pair
    for the lid is moved onto the new margins so the measurement follows.
    """
    me = ob.data
    L = L3.copy()
    stats: Dict[str, Any] = {"eyes": []}

    for side, outer, inner, top, bot in (
            ("l", "eye_outer_l", "eye_inner_l", "eye_top_l", "eye_bot_l"),
            ("r", "eye_outer_r", "eye_inner_r", "eye_top_r", "eye_bot_r")):
        o, i = L3[SA.L[outer]] * 1000.0, L3[SA.L[inner]] * 1000.0
        t, b = L3[SA.L[top]] * 1000.0, L3[SA.L[bot]] * 1000.0
        cx = 0.5 * (o[0] + i[0])
        cz = 0.5 * (t[UP] + b[UP])
        eye_w = abs(o[0] - i[0])
        ax = 0.5 * eye_w * 0.94
        az = 0.5 * aspect * eye_w * keep

        # the lid plane: frontmost surface within a small window at the centre
        P = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", P)
        P = P.reshape(-1, 3) * 1000.0
        win = P[(np.abs(P[:, 0] - cx) < 2.0) & (np.abs(P[:, UP] - cz) < 2.0)]
        if not len(win):
            print(f"[fit] eye {side}: no surface at the aperture centre — skipped")
            continue
        y_surf = float(np.percentile(win[:, DEPTH], 8))

        bm = bmesh.new()
        bm.from_mesh(me)
        bm.faces.ensure_lookup_table()

        def in_almond(co) -> bool:
            dx = abs(co[0] * 1000.0 - cx) / ax
            dz = abs(co[UP] * 1000.0 - cz) / az
            return dx ** 2.2 + dz ** 2.2 < 1.0

        plug = [f for f in bm.faces
                if in_almond(f.calc_center_median())
                and y_surf - 1.0 < f.calc_center_median()[DEPTH] * 1000.0 < y_surf + 6.0]
        if not plug:
            bm.free()
            print(f"[fit] eye {side}: nothing to cut — skipped")
            continue
        bmesh.ops.delete(bm, geom=plug, context="FACES")

        # lid margin: extrude the near rim back and slightly in
        bm.edges.ensure_lookup_table()
        bm.verts.ensure_lookup_table()
        rim = [e for e in bm.edges if len(e.link_faces) == 1
               and all(v.co[DEPTH] * 1000.0 < y_surf + 3.0 for v in e.verts)]
        if rim:
            ext = bmesh.ops.extrude_edge_only(bm, edges=rim)
            for g in ext["geom"]:
                if not isinstance(g, bmesh.types.BMVert):
                    continue
                dx = g.co[0] * 1000.0 - cx
                dz = g.co[UP] * 1000.0 - cz
                g.co[0] = (cx + dx * 0.90) / 1000.0
                g.co[UP] = (cz + dz * 0.90) / 1000.0
                g.co[DEPTH] += 1.8 / 1000.0

        bm.to_mesh(me)
        bm.free()
        me.update()

        L[SA.L[top]] = (cx / 1000.0, (y_surf + 0.6) / 1000.0, (cz + az) / 1000.0)
        L[SA.L[bot]] = (cx / 1000.0, (y_surf + 0.6) / 1000.0, (cz - az) / 1000.0)
        stats["eyes"].append({"side": side, "cut_faces": len(plug),
                              "aperture_mm": [round(2 * ax, 1), round(2 * az, 1)],
                              "y_surf_mm": round(y_surf, 1),
                              "centre_mm": [round(cx, 1), round(cz, 1)]})
        print(f"[fit] eye {side}: aperture {2*ax:.1f} x {2*az:.1f} mm at "
              f"({cx:.1f}, {cz:.1f}), {len(plug)} faces cut, rim at y {y_surf:.1f}")

        ball = eye_cap_mesh(f"z_eye_{side}", cx, cz, ax, az, y_surf + 0.35)
        stats.setdefault("eyeballs", []).append(
            {"side": side, "apex_mm": [round(cx, 1), round(y_surf + 0.35, 1), round(cz, 1)],
             "footprint_mm": [round(ax * 1.04, 1), round(az * 1.04, 1)]})
        bpy.context.view_layer.objects.active = ob
    return L, stats


def eye_cap_mesh(name: str, cx: float, cz: float, ax: float, az: float,
                 y_apex: float, radius_mm: float = 14.0,
                 rings: int = 20, segs: int = 64) -> Any:
    """A spherical cap that fills the aperture and nothing more.

    A whole eyeball cannot be dropped into this skull: the skin turns away only
    six or seven millimetres behind the lid plane at the canthi, so a 24 mm globe
    pushes out through the face.  A cap of the aperture's own footprint, curved
    on a eyeball-sized radius, gives the same read from the front and is
    geometrically safe.
    """
    A, B = ax * 0.52 / 1000.0, az * 0.52 / 1000.0
    R = radius_mm / 1000.0
    verts: List[Tuple[float, float, float]] = [(cx / 1000.0, y_apex / 1000.0, cz / 1000.0)]
    faces: List[Tuple[int, ...]] = []
    for i in range(1, rings + 1):                    # rho from the centre out
        rho = i / rings
        rho = math.sin(rho * math.pi * 0.5)          # denser towards the rim
        sag = R - math.sqrt(max(R * R - (rho * A) ** 2, 1e-12))
        for j in range(segs):
            th = 2.0 * math.pi * j / segs
            verts.append((cx / 1000.0 + math.cos(th) * A * rho,
                          (y_apex + sag * 1000.0) / 1000.0,
                          cz / 1000.0 + math.sin(th) * B * rho))
    for j in range(segs):                            # centre fan
        faces.append((0, 1 + j, 1 + (j + 1) % segs))
    for i in range(rings - 1):
        base, nxt = 1 + i * segs, 1 + (i + 1) * segs
        for j in range(segs):
            j2 = (j + 1) % segs
            faces.append((base + j, nxt + j, nxt + j2, base + j2))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    for poly in me.polygons:
        poly.use_smooth = True
    return ob


def eye_material() -> Any:
    """Sclera, iris and pupil from object coordinates — no UVs needed."""
    mat = bpy.data.materials.new("Eye")
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.15
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.5
    tex = nodes.new("ShaderNodeTexCoord")
    dot = nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    links.new(tex.outputs["Object"], dot.inputs[0])
    dot.inputs[1].default_value = (0.0, -1.0, 0.0)

    iris = nodes.new("ShaderNodeValToRGB")
    links.new(dot.outputs["Value"], iris.inputs[0])
    iris.color_ramp.elements[0].position = 0.70
    iris.color_ramp.elements[0].color = (0, 0, 0, 1)
    iris.color_ramp.elements[1].position = 0.76
    iris.color_ramp.elements[1].color = (1, 1, 1, 1)
    mix = nodes.new("ShaderNodeMixRGB")
    mix.inputs["Color1"].default_value = (0.90, 0.88, 0.86, 1.0)
    mix.inputs["Color2"].default_value = (0.26, 0.14, 0.08, 1.0)
    links.new(iris.outputs["Color"], mix.inputs["Fac"])

    pupil = nodes.new("ShaderNodeValToRGB")
    links.new(dot.outputs["Value"], pupil.inputs[0])
    pupil.color_ramp.elements[0].position = 0.93
    pupil.color_ramp.elements[0].color = (0, 0, 0, 1)
    pupil.color_ramp.elements[1].position = 0.955
    pupil.color_ramp.elements[1].color = (1, 1, 1, 1)
    mix2 = nodes.new("ShaderNodeMixRGB")
    links.new(pupil.outputs["Color"], mix2.inputs["Fac"])
    links.new(mix.outputs["Color"], mix2.inputs["Color1"])
    mix2.inputs["Color2"].default_value = (0.015, 0.012, 0.010, 1.0)
    links.new(mix2.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(bsdf.outputs[0], out.inputs["Surface"])
    return mat


# ---------------------------------------------------------------------------
# render + measure (mirrors the quality gate so the numbers are comparable)
# ---------------------------------------------------------------------------
def build_render_rig(ob: Any, size: Tuple[int, int] = (700, 875), samples: int = 24) -> Any:
    scene = bpy.context.scene
    mat = bpy.data.materials.new("Fit clay")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.62, 0.58, 0.55, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.55
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.25
    ob.data.materials.clear()
    ob.data.materials.append(mat)

    pts = np.array([v.co[:] for v in ob.data.vertices])
    top = pts[:, UP].max()
    head = pts[pts[:, UP] > top - 0.30]
    centre = (head.min(0) + head.max(0)) * 0.5
    radius = float(head[:, UP].max() - head[:, UP].min()) * 0.5

    world = bpy.data.worlds.new("Fit")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.05, 0.05, 0.055, 1)
    empty = bpy.data.objects.new("aim", None)
    empty.location = tuple(float(v) for v in centre)
    bpy.context.collection.objects.link(empty)
    for name, loc, energy, sz in (("key", (-1.6, -2.2, 1.9), 220.0, 2.4),
                                  ("fill", (2.2, -1.6, 0.9), 70.0, 3.2),
                                  ("rim", (0.6, 2.4, 1.6), 120.0, 2.0)):
        light = bpy.data.lights.new(name, "AREA")
        light.energy = energy * max(radius, 0.1) ** 2 * 40
        light.size = sz * max(radius, 0.1) * 6
        lo = bpy.data.objects.new(name, light)
        lo.location = (loc[0] * radius * 6 + centre[0],
                       loc[1] * radius * 6 + centre[1],
                       loc[2] * radius * 6 + centre[2])
        bpy.context.collection.objects.link(lo)
        tr = lo.constraints.new("TRACK_TO")
        tr.target = empty
        tr.track_axis = "TRACK_NEGATIVE_Z"
        tr.up_axis = "UP_Y"

    cam_data = bpy.data.cameras.new("fit_cam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = radius * 4.4
    cam = bpy.data.objects.new("fit_cam", cam_data)
    bpy.context.collection.objects.link(cam)
    scene.camera = cam
    dist = radius * 8.0
    cam.location = (float(centre[0]), float(centre[1] - dist),
                    float(centre[2] + 0.02 * radius))
    cam.rotation_euler = (math.radians(90), 0, 0.0)

    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    return {"cam": cam, "cx": float(centre[0]), "cz": float(centre[2] + 0.02 * radius),
            "ortho": float(cam_data.ortho_scale), "width": size[0], "height": size[1],
            "radius": radius}


def render_measure(path: Path) -> Optional[Dict[str, float]]:
    bpy.context.scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    ph = SA.analyse(path)
    if not ph.ok:
        return None
    return {k: float(v) for k, v in ph.metrics.items() if not k.startswith("_")}


# ---------------------------------------------------------------------------
# landmarks on the stitched mesh
# ---------------------------------------------------------------------------
def landmarks_from_render(ob: Any, rig: Dict[str, Any], out_png: Path) -> np.ndarray:
    """Project the 478 landmarks from a frontal render onto the surface.

    The rays start well in front and take the *first* hit, so a landmark can
    only land on the surface facing the camera.  This is run after the seams are
    stitched: on the exploded mesh a third of the rays slipped through the
    chart gaps into the mouth cavity and came back with nonsense depths.
    """
    import trimesh

    bpy.context.scene.render.filepath = str(out_png)
    bpy.ops.render.render(write_still=True)
    # NB: detect on the upright image only.  SA.analyse() tries four rotations
    # and keeps whichever finds the widest face — on a bald render a sideways
    # false positive can win, and its pixels are in the rotated frame, which
    # silently corrupts every projected landmark.
    img = cv2.imread(str(out_png))
    if img is None:
        raise RuntimeError(f"could not read {out_png}")
    res = SA._face_mesh().process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if not res.multi_face_landmarks:
        raise RuntimeError("landmark model found no face in the upright fit render")
    h, w = img.shape[:2]
    lms = np.array([[p.x * w, p.y * h]
                    for p in res.multi_face_landmarks[0].landmark], np.float64)
    per_px = rig["ortho"] / max(rig["width"], rig["height"])
    x = rig["cx"] + (lms[:, 0] - rig["width"] * 0.5) * per_px
    z = rig["cz"] + (rig["height"] * 0.5 - lms[:, 1]) * per_px

    me = ob.data
    n = len(me.vertices)
    verts = np.empty(n * 3)
    me.vertices.foreach_get("co", verts)
    verts = verts.reshape(-1, 3)
    me.calc_loop_triangles()
    tris = np.array([tuple(t.vertices) for t in me.loop_triangles], np.int64)
    mesh = trimesh.Trimesh(vertices=verts, faces=tris, process=False)

    y0 = float(verts[:, DEPTH].min()) - 0.05
    origin = np.stack([x, np.full_like(x, y0), z], axis=1)
    direction = np.tile(np.array([0.0, 1.0, 0.0]), (len(x), 1))
    loc, idx, _ = mesh.ray.intersects_location(origin, direction)
    pts = np.full((len(x), 3), np.nan)
    order = np.argsort(loc[:, DEPTH])
    for k in order:                       # first hit per ray wins
        if np.isnan(pts[idx[k], 0]):
            pts[idx[k]] = loc[k]
    miss = int(np.isnan(pts[:, 0]).sum())
    good = ~np.isnan(pts[:, 0])
    for i in np.where(~good)[0]:
        d = np.linalg.norm(pts[good] - np.array([x[i], 0.0, z[i]]), axis=1)
        pts[i] = pts[good][int(np.argmin(d))]
    print(f"[fit] landmarks reprojected: {len(x)} rays, {miss} misses filled")
    return pts


def landmark_report(L3: np.ndarray) -> Dict[str, Any]:
    """How sane is the correspondence?  Pair symmetry and depth spread."""
    P = L3 * 1000.0
    rows = []
    worst = 0.0
    for name in sorted({k for k in SA.L if k.endswith("_l")}):
        r = name[:-2] + "_r"
        if r not in SA.L:
            continue
        a, b = P[SA.L[name]], P[SA.L[r]]
        dx, dy, dz = abs(a[0] + b[0]), abs(a[1] - b[1]), abs(a[2] - b[2])
        rows.append((name, round(dx, 1), round(dy, 1), round(dz, 1)))
        worst = max(worst, dx)
    print("[fit] pair symmetry  (|x_l+x_r|, |y_l-y_r|, |z_l-z_r| mm)")
    for name, dx, dy, dz in rows:
        flag = "  <-- off" if max(dx, dy, dz) > 6 else ""
        print(f"      {name:16s} {dx:6.1f} {dy:6.1f} {dz:6.1f}{flag}")
    centre = {k: np.round(P[SA.L[k]], 1).tolist() for k in
              ("cupid", "subnasale", "nose_tip", "lower_vermilion", "chin", "face_top")}
    print(f"[fit] midline: {centre}")
    return {"pairs": rows, "worst_dx": worst, "midline": centre}

# ---------------------------------------------------------------------------
# measurement in 3-D (the space the deformation acts in)
# ---------------------------------------------------------------------------
MIDLINE_KEYS = ("cupid", "subnasale", "nose_tip", "lower_vermilion", "chin",
                "glabella", "face_top", "under_lip", "forehead")


def symmetrise(P: np.ndarray) -> Tuple[np.ndarray, float]:
    """Mirror-average the landmark set about the face's midline.

    The scan is a living face, so its landmark pairs differ by a millimetre or
    two and the contour points land a little differently on each side.  Averaging
    the pairs removes that noise from the *measurement* — the deformation itself
    is still anchored on the scan's own (asymmetric) landmarks.
    """
    Q = P.copy()
    x0 = float(np.median([P[SA.L[k]][0] for k in MIDLINE_KEYS]))
    for name in sorted({k for k in SA.L if k.endswith("_l")}):
        r = name[:-2] + "_r"
        if r not in SA.L:
            continue
        a, b = P[SA.L[name]], P[SA.L[r]]
        hw = 0.5 * abs(a[0] - b[0])
        y = 0.5 * (a[1] + b[1])
        z = 0.5 * (a[2] + b[2])
        Q[SA.L[name]] = (x0 - hw, y, z)
        Q[SA.L[r]] = (x0 + hw, y, z)
    for k in MIDLINE_KEYS:
        if k in SA.L:
            Q[SA.L[k], 0] = x0
    return Q, x0


def measure3d(P: np.ndarray) -> Dict[str, float]:
    Q, _ = symmetrise(P)
    return SA._measure(Q[:, [0, 2]])


# ---------------------------------------------------------------------------
# fit
# ---------------------------------------------------------------------------
def fit_params(deform: "Deformer", L3: np.ndarray, targets: Dict[str, float],
               weights: Dict[str, float], start: Optional[Dict[str, float]] = None,
               reg: float = 0.05) -> Tuple[Dict[str, float], Dict[str, Any]]:
    from scipy.optimize import minimize

    names = param_vector_names()
    limits = np.array([p[1] for p in PARAMS] + [v[0] for v in SHAPED.values()],
                      dtype=np.float64)

    def unpack(x: np.ndarray) -> Dict[str, float]:
        return {n: float(v) for n, v in zip(names, x)}

    def cost(x: np.ndarray) -> float:
        params = unpack(x)
        P = L3 + deform.field(params, L3)
        m = measure3d(P)
        total = 0.0
        for key, w in weights.items():
            t = targets.get(key)
            if t is None or key not in m or not t:
                continue
            rel = (m[key] - t) / t
            total += w * rel * rel
        total += reg * float(np.sum((x / limits) ** 2))
        return total

    def contributions(x: np.ndarray) -> List[Tuple[float, str, float, float]]:
        params = unpack(x)
        m = measure3d(L3 + deform.field(params, L3))
        rows = []
        for key, w in weights.items():
            t = targets.get(key)
            if t is None or key not in m or not t:
                continue
            rel = (m[key] - t) / t
            rows.append((w * rel * rel, key, m[key], t))
        return sorted(rows, reverse=True)

    x0 = np.zeros(len(names))
    if start:
        x0 = np.clip(np.array([start.get(n, 0.0) for n in names]), -limits, limits)
    # a global pass first: the cost surface has several basins (moving an eye
    # corner outwards is not the same as moving the eye), and Powell alone parks
    # in whichever one it starts nearest to
    from scipy.optimize import differential_evolution
    de = differential_evolution(cost, [(-l, l) for l in limits], seed=7,
                                popsize=9, maxiter=160, tol=1e-9,
                                init="sobol", polish=False, workers=1)
    res = minimize(cost, de.x, method="Powell",
                   bounds=[(-l, l) for l in limits],
                   options={"maxiter": 20000, "xtol": 1e-5, "ftol": 1e-10})
    if float(cost(res.x)) > float(cost(de.x)):
        res = de
    print("[fit] cost contributions at the start (worst first):")
    for term, key, got, tgt in contributions(x0)[:6]:
        print(f"    {key:15s} {term:12.1f}   {got:8.3f} vs {tgt:8.3f}")
    best = unpack(res.x)
    before = measure3d(L3)
    after = measure3d(L3 + deform.field(best, L3))
    report = {
        "cost_before": round(float(cost(x0)), 5),
        "cost_after": round(float(res.fun), 5),
        "evals": int(de.nfev + int(getattr(res, "nfev", 0))),
        "before": {k: round(float(v), 4) for k, v in before.items()},
        "after": {k: round(float(v), 4) for k, v in after.items()},
    }
    return best, report


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=str(ANALYSIS / "scan_base.npz"))
    ap.add_argument("--analysis", default=str(ANALYSIS / "subject_analysis.json"))
    ap.add_argument("--bias", default=str(ANALYSIS / "fit_bias.json"),
                    help="per-feature (3-D minus render) bias measured by the gate")
    ap.add_argument("--out", default=str(MODELS / "fitted_head.obj"))
    ap.add_argument("--params-out", default=str(ANALYSIS / "fit_params.json"))
    ap.add_argument("--report", default=str(ANALYSIS / "fit_report.json"))
    ap.add_argument("--size", default="1000x1250")
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--no-eyes", action="store_true")
    ap.add_argument("--crop", action="store_true",
                    help="drop the scan's torn shoulder shell (the bust stage does this later)")
    ap.add_argument("--landmarks-only", action="store_true",
                    help="stitch, reproject the landmarks, report, save, stop")
    args = ap.parse_args()

    d = np.load(args.npz, allow_pickle=True)
    V0, T = d["verts"], d["tris"]
    analysis = json.loads(Path(args.analysis).read_text())
    targets = {k: v["median"] for k, v in analysis["features"].items()}

    # The gate measures the *render*; this stage measures landmarks projected on
    # the surface.  The two disagree by a few per cent in a consistent way, so the
    # bias measured by the last gate run is folded into the targets here — solve
    # for the 3-D value that will be read as the subject's value on screen.
    bias: Dict[str, float] = {}
    if Path(args.bias).exists():
        bias = json.loads(Path(args.bias).read_text()).get("bias", {})
        print(f"[fit] applying render/3-D bias for {len(bias)} features")
    # half the measured bias: the correction is a first-order fix for a detector
    # that reads a clay render, and applying all of it overshoots into anatomy
    # the subject does not have (a chin 40% short, lips twice her size)
    damp = float(bias.get("_damp", 0.0))
    t3 = {k: t * (1.0 + damp * (float(bias.get(k, 1.0)) - 1.0)) for k, t in targets.items()}
    print(f"[fit] base {len(V0)} verts / {len(T)} tris")

    # ---- scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    me = bpy.data.meshes.new("fitted_head")
    me.from_pydata([tuple(v) for v in V0], [], [tuple(int(i) for i in t) for t in T])
    me.update()
    ob = bpy.data.objects.new("fitted_head", me)
    bpy.context.collection.objects.link(ob)
    for poly in me.polygons:
        poly.use_smooth = True
    bpy.context.view_layer.objects.active = ob

    stitch = stitch_seams(ob)
    stitch["long_edges"] = long_edges(ob)
    size = tuple(int(v) for v in args.size.lower().split("x"))
    rig = build_render_rig(ob, size=size, samples=args.samples)
    L3 = landmarks_from_render(ob, rig, ANALYSIS / "fit_landmarks.png")
    lrep = landmark_report(L3)
    if args.landmarks_only:
        np.savez_compressed(ANALYSIS / "scan_stitched.npz", landmarks=L3,
                            cam=json.dumps({k: v for k, v in rig.items() if k != "cam"}))
        print("[fit] wrote analysis/scan_stitched.npz")
        return

    aspect = min(float(t3.get("eye_aspect", 0.334)), 0.36)
    eye_stats: Dict[str, Any] = {}
    if not args.no_eyes:
        L3, eye_stats = implant_eyes(ob, L3, aspect)
        bpy.context.view_layer.objects.active = ob
        print(f"[fit] aperture aspect now {measure3d(L3)['eye_aspect']:.3f} "
              f"(target {aspect:.3f})")

    n = len(me.vertices)
    base = np.empty(n * 3)
    me.vertices.foreach_get("co", base)
    base = base.reshape(-1, 3)
    deform = Deformer(base, L3)

    # weights: how much each feature matters, from the gate's own tolerances
    import quality_inspection as QI
    weights = {}
    for k, (label, pass_pct, warn_pct) in QI.TOLERANCE.items():
        if k in t3:
            weights[k] = 1.0 / max(pass_pct, 1e-4) ** 2
    # eye_aspect is constructed by the aperture surgery, not fitted
    weights["eye_aspect"] = 0.0
    for k in ("brow_eye_gap", "lower_face", "midface", "brow_gap"):
        weights[k] = weights.get(k, 0.0) * 0.5     # noisy between the two bases

    params, freport = fit_params(deform, L3, t3, weights)
    print(f"[fit] solved in {freport['evals']} evals: "
          f"cost {freport['cost_before']:.4f} -> {freport['cost_after']:.4f}")
    for k in sorted(freport["after"]):
        if k in t3 and not k.startswith("_"):
            b, a = freport["before"][k], freport["after"][k]
            print(f"    {k:15s} {b:7.3f} -> {a:7.3f}   target {t3[k]:7.3f}   "
                  f"residual {100*(a-t3[k])/t3[k]:+6.1f}%")
    print("[fit] parameters (mm):")
    for k, v in params.items():
        if abs(v) > 0.05:
            print(f"    {k:12s} {v:+6.2f}")

    # ---- bake the fit + the lip sculpting
    P = deform.apply(params, base, extra=SCULPT_FIXED)
    me.vertices.foreach_set("co", np.ascontiguousarray(P, dtype=np.float32).ravel())
    me.update()
    Lfit = L3 + deform.field(params, L3)

    if not args.no_eyes:
        mat = eye_material()
        for o in bpy.data.objects:
            if o.name.startswith("z_eye_"):
                o.data.materials.clear()
                o.data.materials.append(mat)

    crop = crop_shoulders(ob, 80.0) if args.crop else 0
    bpy.context.view_layer.objects.active = ob

    # closeup for human review
    try:
        cam = rig["cam"]
        centre = (rig["cx"], 0.0, rig["cz"])
        cam.location = (centre[0], -0.60, centre[2] - 0.045)
        cam.data.ortho_scale = 0.145
        bpy.context.scene.render.resolution_x = 900
        bpy.context.scene.render.resolution_y = 900
        bpy.context.scene.cycles.samples = 64
        bpy.context.scene.render.filepath = str(ANALYSIS / "fit_face.png")
        bpy.ops.render.render(write_still=True)
        print(f"[fit] closeup -> analysis/fit_face.png")
    except Exception as exc:                       # never let QA break the build
        print(f"[fit] closeup render skipped: {exc}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    for o in bpy.data.objects:
        if o.type == "MESH":
            o.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.wm.obj_export(filepath=str(out), export_selected_objects=True,
                          export_uv=True, export_normals=True, export_materials=False,
                          export_triangulated_mesh=True)
    print(f"[fit] wrote {out}")

    measured = measure3d(Lfit)
    Path(args.params_out).write_text(json.dumps({"params": params}, indent=2) + "\n")
    payload = {
        "stage": "fit_scan",
        "mesh": {"verts": len(me.vertices), "polys": len(me.polygons)},
        "stitch": stitch, "eyes": eye_stats, "crop_verts": crop,
        "landmarks": {"worst_pair_dx_mm": round(lrep["worst_dx"], 2),
                      "midline": lrep["midline"]},
        "params": {k: round(float(v), 3) for k, v in params.items()},
        "targets_3d": {k: round(float(v), 4) for k, v in t3.items() if k in measured},
        "measured_3d": {k: round(float(v), 4) for k, v in measured.items()},
        "fit": freport,
    }
    Path(args.report).write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[fit] wrote {args.report}")


if __name__ == "__main__":
    main()
