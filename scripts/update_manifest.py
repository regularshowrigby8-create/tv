#!/usr/bin/env python3
"""Refresh studio/public/models/manifest.json from the files on disk.

Run after sculpt_pipeline.py or polish_sculpture.py has written the exports so
the web studio, the bundle README and the manifest stay in agreement.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "studio" / "public" / "models"


def _obj_counts(path: Path) -> tuple[int, int]:
    verts = faces = 0
    with path.open("r", errors="ignore") as fh:
        for line in fh:
            if line.startswith("v "):
                verts += 1
            elif line.startswith("f "):
                faces += 1
    return verts, faces


def _mtl_maps(path: Path) -> list[str]:
    maps: list[str] = []
    if not path.exists():
        return maps
    for line in path.read_text(errors="ignore").splitlines():
        if line.startswith("map_Kd"):
            maps.append(line.split(None, 1)[1].strip())
    return maps


def main() -> None:
    prefix = "current_sculpt"
    manifest_path = MODELS / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    verts, faces = _obj_counts(MODELS / f"{prefix}.obj")
    manifest["prefix"] = prefix
    manifest["vertices"] = verts
    manifest["faces"] = faces

    tex = manifest.setdefault("texture", {})
    skin = MODELS / "textures" / "skin_albedo.png"
    tex["path"] = "textures/skin_albedo.png"
    tex["exists"] = skin.exists()
    if skin.exists():
        tex["size"] = _png_size(skin)[0]

    manifest.setdefault("obj", f"{prefix}.obj")
    manifest["mtl"] = f"{prefix}.mtl"
    manifest["glb"] = f"{prefix}.glb"
    manifest["bundle"] = "portrait_sculpture_obj_bundle.zip"
    manifest["qa"] = {
        "turntable_clay": "qa/turntable_clay.jpg",
        "turntable_skin": "qa/turntable_skin.jpg",
        "face_closeups": "qa/face_closeups.jpg",
        "hero": "qa/hero.jpg",
    }
    manifest["mtl_maps"] = _mtl_maps(MODELS / f"{prefix}.mtl")
    report = MODELS / "polish_report.json"
    if report.exists():
        manifest["process"] = json.loads(report.read_text())
    manifest["files"] = {
        p.name: p.stat().st_size
        for p in [MODELS / f"{prefix}.obj", MODELS / f"{prefix}.mtl",
                  MODELS / f"{prefix}.glb", MODELS / "portrait_sculpture_obj_bundle.zip",
                  skin, MODELS / "textures" / "hair_albedo.png"]
        if p.exists()
    }

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[manifest] {verts} verts / {faces} faces -> {manifest_path.name}")
    print(f"[manifest] maps: {manifest['mtl_maps']}")


def _png_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as fh:
        head = fh.read(33)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        return (0, 0)
    w = int.from_bytes(head[16:20], "big")
    h = int.from_bytes(head[20:24], "big")
    return (w, h)


if __name__ == "__main__":
    main()
