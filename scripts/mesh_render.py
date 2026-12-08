#!/usr/bin/env python3
"""
Tiny NumPy/SciPy software renderer used for visual QA and turntable sheets.

It is a z-buffered triangle rasteriser with per-pixel barycentric UV
interpolation, so we can look at the *actual* baked textures on the *actual*
mesh without a GPU, without Blender, and without any external renderer.
Blender/Cycles remains the path for the final beauty renders; this module is
what the pipeline uses to prove geometry and texture agree.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np


def _rot(yaw_deg: float, elev_deg: float) -> np.ndarray:
    yaw, elev = math.radians(yaw_deg), math.radians(elev_deg)
    ry = np.array([[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]])
    rx = np.array([[1, 0, 0], [0, math.cos(elev), -math.sin(elev)], [0, math.sin(elev), math.cos(elev)]])
    return rx @ ry


def render_textured(
    verts: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    face_uvs: np.ndarray,
    texture: np.ndarray,
    yaw_deg: float = 0.0,
    elev_deg: float = 0.0,
    size: int = 560,
    fov: float = 1.5,
    bg: Tuple[int, int, int] = (16, 16, 20),
    texture_bgr: bool = True,
    shade: float = 0.55,
    ambient: float = 0.42,
) -> np.ndarray:
    """Render `verts/faces` with `texture` (sampled through `uvs/face_uvs`)."""
    v = np.asarray(verts, np.float64)
    v = v - v.mean(axis=0)
    v = v @ _rot(yaw_deg, elev_deg).T

    scale = size / fov / max(np.abs(v[:, 1]).max(), 1e-9)
    sx = v[:, 0] * scale + size * 0.5
    sy = -v[:, 1] * scale + size * 0.5
    sz = v[:, 2]

    colour = np.empty((size, size, 3), np.float32)
    colour[:] = np.array(bg, np.float32)
    zbuf = np.full((size, size), -np.inf, np.float64)

    tex = np.asarray(texture)
    th, tw = tex.shape[:2]
    tri_uv = np.asarray(uvs)[np.asarray(face_uvs)]
    uvpix = np.stack(
        [tri_uv[..., 0] * (tw - 1), (1.0 - tri_uv[..., 1]) * (th - 1)], axis=-1
    )

    faces = np.asarray(faces, np.int32)
    n = np.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    # direction toward the key light (front-upper-left of the viewer)
    light = np.array([-0.34, 0.46, 0.82])
    light /= np.linalg.norm(light)
    lam = np.clip((n * light).sum(axis=1), 0.0, 1.0)

    order = np.argsort(sz[faces].mean(axis=1))
    for fi in order:
        i0, i1, i2 = faces[fi]
        x0, x1, x2 = sx[i0], sx[i1], sx[i2]
        y0, y1, y2 = sy[i0], sy[i1], sy[i2]
        minx = max(int(math.floor(min(x0, x1, x2))), 0)
        maxx = min(int(math.ceil(max(x0, x1, x2))) + 1, size)
        miny = max(int(math.floor(min(y0, y1, y2))), 0)
        maxy = min(int(math.ceil(max(y0, y1, y2))) + 1, size)
        if maxx <= minx or maxy <= miny:
            continue
        det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(det) < 1e-12:
            continue
        xs = np.arange(minx, maxx) + 0.5
        ys = np.arange(miny, maxy) + 0.5
        px, py = np.meshgrid(xs, ys)
        w0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / det
        w1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / det
        w2 = 1.0 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue
        z = w0 * sz[i0] + w1 * sz[i1] + w2 * sz[i2]
        sub_z = zbuf[miny:maxy, minx:maxx]
        closer = inside & (z > sub_z)
        if not closer.any():
            continue
        u = w0 * uvpix[fi, 0, 0] + w1 * uvpix[fi, 1, 0] + w2 * uvpix[fi, 2, 0]
        vv = w0 * uvpix[fi, 0, 1] + w1 * uvpix[fi, 1, 1] + w2 * uvpix[fi, 2, 1]
        ui = np.clip(u[closer].round().astype(np.int32), 0, tw - 1)
        vi = np.clip(vv[closer].round().astype(np.int32), 0, th - 1)
        sampled = tex[vi, ui].astype(np.float32)
        if texture_bgr:
            sampled = sampled[:, ::-1]
        brightness = ambient + shade * float(lam[fi])
        out = np.clip(sampled * brightness, 0, 255)
        sub_z[closer] = z[closer]
        colour[miny:maxy, minx:maxx][closer] = out
        zbuf[miny:maxy, minx:maxx] = sub_z
    return colour.astype(np.uint8)


def render_clay(
    verts: np.ndarray,
    faces: np.ndarray,
    yaw_deg: float = 0.0,
    elev_deg: float = 0.0,
    size: int = 560,
    fov: float = 1.5,
    bg: Tuple[int, int, int] = (20, 20, 24),
    base: Tuple[float, float, float] = (0.86, 0.83, 0.79),
) -> np.ndarray:
    """Flat matte-clay turntable render (silhouette / form inspection)."""
    faces = np.asarray(faces, np.int32)
    v = np.asarray(verts, np.float64)
    v = v - v.mean(axis=0)
    v = v @ _rot(yaw_deg, elev_deg).T
    scale = size / fov / max(np.abs(v[:, 1]).max(), 1e-9)
    sx = v[:, 0] * scale + size * 0.5
    sy = -v[:, 1] * scale + size * 0.5
    sz = v[:, 2]

    img = np.empty((size, size, 3), np.float32)
    img[:] = np.array(bg, np.float32)
    zbuf = np.full((size, size), -np.inf)

    n = np.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    lights = [
        (np.array([-0.40, 0.50, 0.77]), 0.62),
        (np.array([0.72, 0.22, 0.60]), 0.26),
        (np.array([0.05, -0.78, 0.42]), 0.14),
    ]
    for d, _w in lights:
        d = d / np.linalg.norm(d)

    for fi in np.argsort(sz[faces].mean(axis=1)):
        i0, i1, i2 = faces[fi]
        x0, x1, x2 = sx[i0], sx[i1], sx[i2]
        y0, y1, y2 = sy[i0], sy[i1], sy[i2]
        minx = max(int(math.floor(min(x0, x1, x2))), 0)
        maxx = min(int(math.ceil(max(x0, x1, x2))) + 1, size)
        miny = max(int(math.floor(min(y0, y1, y2))), 0)
        maxy = min(int(math.ceil(max(y0, y1, y2))) + 1, size)
        if maxx <= minx or maxy <= miny:
            continue
        det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(det) < 1e-12:
            continue
        xs = np.arange(minx, maxx) + 0.5
        ys = np.arange(miny, maxy) + 0.5
        px, py = np.meshgrid(xs, ys)
        w0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / det
        w1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / det
        w2 = 1.0 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue
        z = w0 * sz[i0] + w1 * sz[i1] + w2 * sz[i2]
        sub_z = zbuf[miny:maxy, minx:maxx]
        closer = inside & (z > sub_z)
        if not closer.any():
            continue
        shade = 0.16
        for d, wgt in lights:
            shade += wgt * np.clip((n[fi] * d).sum(), 0.0, 1.0)
        col = np.clip(np.array(base) * shade * 255.0, 0, 255)
        sub_z[closer] = z[closer]
        img[miny:maxy, minx:maxx][closer] = col
        zbuf[miny:maxy, minx:maxx] = sub_z
    return img.astype(np.uint8)


def turntable(render_fn, angles: Sequence[float]) -> np.ndarray:
    tiles = [render_fn(a) for a in angles]
    return np.hstack(tiles)
