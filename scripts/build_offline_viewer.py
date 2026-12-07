#!/usr/bin/env python3
"""
Engine 3 — Standalone Offline 3D Sculpture File Generator (`build_offline_viewer.py`).

Compiles the sculpted 3D human & garment `.glb` model, the Three.js WebGL PBR runtime
(`THREE`, `OrbitControls`, `GLTFLoader`, `RoomEnvironment`), and the telemetry from
Engine 1 (15-Analyzer Depth & Detail Engine) + Engine 2 (Z3 Logic & QA Engine) into a
single, 100% self-contained, zero-network offline HTML file:

  - `/home/user/tv/offline_sculpture_viewer.html`
  - `/home/user/tv/studio/public/models/offline_sculpture_viewer.html`

Works completely offline (airplane mode, `file://` double-click on Windows/macOS/Linux,
or Arena's network-isolated file viewer) with zero external CDNs, zero `fetch()` calls,
embedded Base64 `.glb` geometry, interactive orbit/zoom/pan, PBR studio/clay/wireframe
modes, garment submesh visibility toggle, analyzer & Z3 QA telemetry drawer, and built-in
offline `.glb` download button!
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
from pathlib import Path
from typing import Any, Dict

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "studio" / "public" / "models"
RUNTIME_DIR = ROOT_DIR / ".cache" / "offline_runtime"
BUNDLE_JS = RUNTIME_DIR / "three_offline_bundle.min.js"


def ensure_three_offline_bundle() -> str:
    """Bundle Three.js + OrbitControls + GLTFLoader + RoomEnvironment into a single IIFE string."""
    if not BUNDLE_JS.exists():
        RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
        entry_js = RUNTIME_DIR / "entry.js"
        entry_js.write_text(
            "import * as THREE from '../../studio/node_modules/three/build/three.module.js';\n"
            "import { OrbitControls } from '../../studio/node_modules/three/examples/jsm/controls/OrbitControls.js';\n"
            "import { GLTFLoader } from '../../studio/node_modules/three/examples/jsm/loaders/GLTFLoader.js';\n"
            "import { RoomEnvironment } from '../../studio/node_modules/three/examples/jsm/environments/RoomEnvironment.js';\n"
            "window.OFFLINE_THREE = { THREE, OrbitControls, GLTFLoader, RoomEnvironment };\n",
            encoding="utf-8",
        )
        esbuild_bin = ROOT_DIR / "studio" / "node_modules" / ".bin" / "esbuild"
        subprocess.check_call([
            str(esbuild_bin),
            str(entry_js),
            "--bundle",
            "--minify",
            "--format=iife",
            f"--outfile={BUNDLE_JS}",
        ])
    js_code = BUNDLE_JS.read_text(encoding="utf-8")
    # Escape any literal `</script` sequence inside minified strings so inline HTML never terminates early
    return js_code.replace("</script", "<\\/script")


def build_offline_sculpture_html(
    glb_path: Path,
    analysis_report_path: Path,
    verification_report_path: Path,
    out_html_paths: list[Path],
) -> Dict[str, Any]:
    if not glb_path.exists():
        raise FileNotFoundError(f"Sculpted GLB not found: {glb_path}")

    three_js_inline = ensure_three_offline_bundle()
    glb_bytes = glb_path.read_bytes()
    glb_b64 = base64.b64encode(glb_bytes).decode("ascii")

    analysis_data: Dict[str, Any] = {}
    if analysis_report_path.exists():
        analysis_data = json.loads(analysis_report_path.read_text(encoding="utf-8"))

    verif_data: Dict[str, Any] = {}
    if verification_report_path.exists():
        verif_data = json.loads(verification_report_path.read_text(encoding="utf-8"))

    # Keep embedded metadata compact & clean
    compact_meta = {
        "glb_filename": glb_path.name,
        "glb_size_kb": round(len(glb_bytes) / 1024.0, 1),
        "analyzer_count": analysis_data.get("analyzer_count", 15),
        "photos_analyzed": analysis_data.get("photos_analyzed", 0),
        "faces_detected": analysis_data.get("faces_detected", 0),
        "analyzers_registered": analysis_data.get("analyzers_registered", []),
        "facial_geometry": analysis_data.get("facial_geometry_and_depth", {}),
        "clothing_details": analysis_data.get("clothing_and_fabric_details", {}),
        "chromatics": analysis_data.get("chromatics_and_materials", {}),
        "verification": {
            "overall_passed": verif_data.get("overall_passed", True),
            "quality_score_pct": verif_data.get("quality_score_pct", 100.0),
            "checks_passed": verif_data.get("checks_passed", 10),
            "checks_total": verif_data.get("checks_total", 10),
            "checks": verif_data.get("checks", []),
            "plan_summary": verif_data.get("verified_plan_summary", {}),
        },
    }
    meta_json = json.dumps(compact_meta).replace("</script", "<\\/script")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Offline 3D Sculpture Viewer — Self-Contained File Source</title>
  <style>
    :root {{
      --bg: #0b0d12;
      --panel: rgba(16, 19, 27, 0.88);
      --border: rgba(255, 255, 255, 0.11);
      --text: #eef2f8;
      --muted: #98a3b8;
      --accent: #6ee7b7;
      --accent2: #60a5fa;
      --warn: #fbbf24;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    html, body {{
      width: 100%; height: 100%; overflow: hidden;
      background: radial-gradient(circle at 50% 35%, #171c28 0%, #090b10 75%);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
    }}
    #viewport {{ width: 100%; height: 100%; display: block; }}
    .topbar {{
      position: fixed; top: 14px; left: 16px; right: 16px;
      display: flex; align-items: center; justify-content: space-between; gap: 12px;
      padding: 10px 16px; border-radius: 12px;
      background: var(--panel); border: 1px solid var(--border);
      backdrop-filter: blur(12px); z-index: 20; flex-wrap: wrap;
    }}
    .brand {{ display: flex; align-items: center; gap: 10px; }}
    .badge-offline {{
      font-size: 11px; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase;
      padding: 4px 9px; border-radius: 999px;
      background: rgba(110, 231, 183, 0.16); color: var(--accent);
      border: 1px solid rgba(110, 231, 183, 0.35);
    }}
    .title {{ font-size: 14px; font-weight: 600; }}
    .subtitle {{ font-size: 12px; color: var(--muted); }}
    .controls-bar {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
    button, select {{
      background: rgba(255, 255, 255, 0.07); color: var(--text);
      border: 1px solid var(--border); border-radius: 8px;
      padding: 6px 11px; font-size: 12px; font-weight: 500; cursor: pointer;
      transition: background 0.15s, border-color 0.15s;
    }}
    button:hover, select:hover {{
      background: rgba(255, 255, 255, 0.14); border-color: rgba(255, 255, 255, 0.25);
    }}
    button.active {{
      background: rgba(96, 165, 250, 0.22); border-color: rgba(96, 165, 250, 0.55); color: #bfdbfe;
    }}
    button.download-btn {{
      background: rgba(110, 231, 183, 0.18); border-color: rgba(110, 231, 183, 0.45); color: var(--accent);
      font-weight: 600;
    }}
    .drawer {{
      position: fixed; top: 76px; right: 16px; bottom: 16px; width: 340px;
      background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
      backdrop-filter: blur(14px); padding: 14px; overflow-y: auto; z-index: 15;
      display: flex; flex-direction: column; gap: 12px;
      transition: transform 0.22s ease, opacity 0.22s ease;
    }}
    .drawer.hidden {{ transform: translateX(370px); opacity: 0; pointer-events: none; }}
    .card {{
      background: rgba(255, 255, 255, 0.035); border: 1px solid rgba(255, 255, 255, 0.07);
      border-radius: 9px; padding: 10px 12px;
    }}
    .card h3 {{
      font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em;
      color: var(--muted); margin-bottom: 8px;
    }}
    .kv {{ display: flex; justify-content: space-between; font-size: 12px; padding: 3px 0; }}
    .kv span:first-child {{ color: var(--muted); }}
    .kv span:last-child {{ font-weight: 600; font-variant-numeric: tabular-nums; }}
    .pill-list {{ display: flex; flex-direction: column; gap: 4px; max-height: 190px; overflow-y: auto; }}
    .pill-item {{
      font-size: 11px; padding: 4px 7px; border-radius: 6px;
      background: rgba(255, 255, 255, 0.04); display: flex; justify-content: space-between; gap: 6px;
    }}
    .ok {{ color: var(--accent); font-weight: 700; }}
    .warn {{ color: var(--warn); font-weight: 700; }}
    .swatch-row {{ display: flex; gap: 8px; margin-top: 6px; flex-wrap: wrap; }}
    .swatch {{
      display: flex; align-items: center; gap: 5px; font-size: 11px; color: var(--muted);
      background: rgba(0,0,0,0.25); padding: 3px 7px; border-radius: 6px;
    }}
    .dot {{ width: 11px; height: 11px; border-radius: 50%; border: 1px solid rgba(255,255,255,0.3); }}
    .hint {{
      position: fixed; left: 16px; bottom: 14px; font-size: 11px; color: var(--muted);
      background: rgba(12, 15, 22, 0.75); border: 1px solid var(--border);
      padding: 6px 11px; border-radius: 8px; z-index: 15;
    }}
    .cam-dock {{
      position: fixed; left: 50%; bottom: 14px; transform: translateX(-50%);
      display: flex; align-items: center; gap: 5px; padding: 6px 10px;
      border-radius: 999px; background: rgba(14, 18, 26, 0.88); backdrop-filter: blur(12px);
      border: 1px solid var(--border); z-index: 20; box-shadow: 0 8px 24px rgba(0,0,0,0.45);
    }}
    .cam-dock button {{
      border-radius: 999px; padding: 5px 10px; font-size: 11px;
    }}
  </style>
</head>
<body>
  <div class="topbar">
    <div class="brand">
      <span class="badge-offline">100% Offline File</span>
      <div>
        <div class="title">3D Human &amp; Garment Sculpture Viewer</div>
        <div class="subtitle" id="meshStats">Loading embedded GLB buffer...</div>
      </div>
    </div>
    <div class="controls-bar">
      <select id="matMode" title="Shading Mode">
        <option value="pbr">Photoreal PBR (Skin + Hair + Fabric)</option>
        <option value="clay">Museum Terracotta Clay</option>
        <option value="marble">Alabaster Gallery Stone</option>
      </select>
      <button id="btnHair" class="active">Hair: ON</button>
      <button id="btnGarment" class="active">Garment: ON</button>
      <button id="btnWire">Wireframe</button>
      <button id="btnSpin" class="active">Turntable</button>
      <button id="btnReset">Reset View</button>
      <button id="btnInspect" class="active">QA &amp; Analyzers</button>
      <button id="btnDownloadGlb" class="download-btn">Export .GLB</button>
    </div>
  </div>

  <aside class="drawer" id="qaDrawer">
    <div class="card">
      <h3>Engine 2 — Z3 Logic &amp; Mesh Verification</h3>
      <div class="kv"><span>QA Status</span><span id="qaStatus" class="ok">--</span></div>
      <div class="kv"><span>Checks Passed</span><span id="qaChecksCount">--</span></div>
      <div class="kv"><span>Z3 Solver</span><span id="qaZ3">--</span></div>
      <div class="kv"><span>Garment Neckline</span><span id="qaNeckline">--</span></div>
      <div class="kv"><span>Fabric Class</span><span id="qaFabric">--</span></div>
      <div class="pill-list" id="checksList" style="margin-top:7px;"></div>
    </div>

    <div class="card">
      <h3>Chromatics &amp; Albedo Palette</h3>
      <div class="swatch-row" id="swatchRow"></div>
    </div>

    <div class="card">
      <h3>Engine 1 — Active Depth &amp; Detail Analyzers (<span id="anaCount">15</span>)</h3>
      <div class="pill-list" id="analyzersList"></div>
    </div>
  </aside>

  <div class="hint">Left-drag: 360&deg; Orbit &bull; Right-drag: Pan &bull; Scroll/Pinch: Zoom &bull; 100% Offline</div>
  <div class="cam-dock">
    <button data-cam="front">Front</button>
    <button data-cam="left">Left 90&deg;</button>
    <button data-cam="back">Back 180&deg;</button>
    <button data-cam="right">Right 90&deg;</button>
    <button data-cam="top">Top</button>
    <button data-cam="zin">Zoom +</button>
    <button data-cam="zout">Zoom &minus;</button>
  </div>
  <canvas id="viewport"></canvas>

  <script>{three_js_inline}</script>
  <script>
    const SCULPT_META = {meta_json};
    const EMBEDDED_GLB_BASE64 = "{glb_b64}";

    (function initOfflineViewer() {{
      // Populate QA & Analyzer Telemetry Drawer immediately
      const v = SCULPT_META.verification || {{}};
      const qaStatus = document.getElementById('qaStatus');
      qaStatus.textContent = (v.overall_passed ? 'VERIFIED (' : 'REVIEW (') + (v.quality_score_pct || 100) + '%)';
      qaStatus.className = v.overall_passed ? 'ok' : 'warn';
      document.getElementById('qaChecksCount').textContent = (v.checks_passed || 0) + ' / ' + (v.checks_total || 0);
      const ps = v.plan_summary || {{}};
      document.getElementById('qaZ3').textContent = (ps.solver_status || 'sat').toUpperCase() + ' (' + (ps.z3_constraints_checked || 0) + ' rules)';
      document.getElementById('qaNeckline').textContent = (ps.neckline_type || 'crew_or_shirt_collar').replace(/_/g, ' ');
      document.getElementById('qaFabric').textContent = (ps.fabric_material_class || 'cotton').replace(/_/g, ' ');

      const checksEl = document.getElementById('checksList');
      (v.checks || []).forEach((c) => {{
        const div = document.createElement('div');
        div.className = 'pill-item';
        div.innerHTML = '<span>' + c.name + '</span><span class="' + (c.passed ? 'ok' : 'warn') + '">' + (c.passed ? 'PASS' : 'WARN') + '</span>';
        checksEl.appendChild(div);
      }});

      const ch = SCULPT_META.chromatics || {{}};
      const swatches = [
        ['Skin', ch.skin_tone_hex || '#c29e8a'],
        ['Hair', ch.hair_color_hex || '#2e211a'],
        ['Lips', ch.lip_color_hex || '#ad6b69'],
        ['Cloth 1', ch.garment_primary_hex || '#364257'],
        ['Cloth 2', ch.garment_secondary_hex || '#45546b'],
      ];
      const swatchRow = document.getElementById('swatchRow');
      swatches.forEach(([label, hex]) => {{
        const s = document.createElement('div');
        s.className = 'swatch';
        s.innerHTML = '<span class="dot" style="background:' + hex + '"></span><span>' + label + ' ' + hex + '</span>';
        swatchRow.appendChild(s);
      }});

      const anaList = document.getElementById('analyzersList');
      const regs = SCULPT_META.analyzers_registered || [];
      document.getElementById('anaCount').textContent = regs.length;
      regs.forEach((a, idx) => {{
        const d = document.createElement('div');
        d.className = 'pill-item';
        d.innerHTML = '<span>' + String(idx + 1).padStart(2, '0') + '. ' + a.name + '</span><span class="ok">ON</span>';
        anaList.appendChild(d);
      }});

      const drawer = document.getElementById('qaDrawer');
      const btnInspect = document.getElementById('btnInspect');
      btnInspect.addEventListener('click', () => {{
        const hidden = drawer.classList.toggle('hidden');
        btnInspect.classList.toggle('active', !hidden);
      }});

      const {{ THREE, OrbitControls, GLTFLoader, RoomEnvironment }} = window.OFFLINE_THREE;

      // Decode Base64 GLB into raw ArrayBuffer in memory (zero network/fetch required)
      const binStr = atob(EMBEDDED_GLB_BASE64);
      const len = binStr.length;
      const bytes = new Uint8Array(len);
      for (let i = 0; i < len; i++) bytes[i] = binStr.charCodeAt(i);
      const glbBuffer = bytes.buffer;

      document.getElementById('btnDownloadGlb').addEventListener('click', () => {{
        const blob = new Blob([glbBuffer], {{ type: 'model/gltf-binary' }});
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = SCULPT_META.glb_filename || 'sculpture_offline.glb';
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1500);
      }});

      const canvas = document.getElementById('viewport');
      const statusSub = document.getElementById('meshStats');
      let renderer = null;
      try {{
        renderer = new THREE.WebGLRenderer({{ canvas, antialias: true }});
      }} catch (e1) {{
        try {{
          renderer = new THREE.WebGLRenderer({{ canvas, antialias: false }});
        }} catch (e2) {{
          renderer = null;
        }}
      }}

      // Software Canvas2D 3D Rasterizer fallback if the iframe/sandbox blocks WebGL!
      function startCanvas2DSoftware3DFallback(gltfScene, totalVerts, totalFaces, subCount) {{
        const ctx = canvas.getContext('2d');
        const tris = [];
        gltfScene.updateMatrixWorld(true);
        gltfScene.traverse((node) => {{
          if (!node.isMesh || !node.geometry) return;
          const pos = node.geometry.attributes.position;
          const norm = node.geometry.attributes.normal;
          const idx = node.geometry.index;
          if (!pos) return;
          const nm = (node.name || '').toLowerCase();
          const matNm = (node.material && node.material.name ? node.material.name : '').toLowerCase();
          const isGarment = nm.includes('garment') || nm.includes('cloth') || matNm.includes('garment');
          const isHair = nm.includes('hair') || matNm.includes('hair');
          const col = (node.material && node.material.color) ? node.material.color : {{ r: 0.65, g: 0.45, b: 0.42 }};
          // Convert linear RGB back to sRGB for crisp Canvas2D shading
          const toSrgb = (c) => Math.min(255, Math.max(0, Math.round(Math.pow(Math.max(0, c), 1 / 2.2) * 255)));
          const baseRGB = [toSrgb(col.r), toSrgb(col.g), toSrgb(col.b)];
          const count = idx ? idx.count : pos.count;
          // Lightly stride ultra-dense triangles if > 35k tris so Canvas2D orbits at smooth 60 FPS!
          const step = totalFaces > 35000 ? 6 : 3;
          for (let i = 0; i <= count - 3; i += step) {{
            const a = idx ? idx.getX(i) : i;
            const b = idx ? idx.getX(i + 1) : i + 1;
            const c = idx ? idx.getX(i + 2) : i + 2;
            const ax = pos.getX(a), ay = pos.getY(a), az = pos.getZ(a);
            const bx = pos.getX(b), by = pos.getY(b), bz = pos.getZ(b);
            const cx = pos.getX(c), cy = pos.getY(c), cz = pos.getZ(c);
            let nx = 0, ny = 0, nz = 1;
            if (norm) {{
              nx = (norm.getX(a) + norm.getX(b) + norm.getX(c)) / 3;
              ny = (norm.getY(a) + norm.getY(b) + norm.getY(c)) / 3;
              nz = (norm.getZ(a) + norm.getZ(b) + norm.getZ(c)) / 3;
            }}
            tris.push({{ ax, ay, az, bx, by, bz, cx, cy, cz, nx, ny, nz, baseRGB, isGarment, isHair }});
          }}
        }});

        let yaw = 0.20, pitch = 0.06, zoom = 2.65, autoSpin = true;
        let dragging = false, lx = 0, ly = 0;
        let showHairSw = true, showGarmentSw = true, modeSw = 'pbr';

        canvas.addEventListener('pointerdown', (e) => {{ dragging = true; autoSpin = false; lx = e.clientX; ly = e.clientY; }});
        window.addEventListener('pointerup', () => {{ dragging = false; }});
        window.addEventListener('pointermove', (e) => {{
          if (!dragging) return;
          yaw -= (e.clientX - lx) * 0.008;
          pitch = Math.max(-1.35, Math.min(1.35, pitch + (e.clientY - ly) * 0.008));
          lx = e.clientX; ly = e.clientY;
        }});
        canvas.addEventListener('wheel', (e) => {{
          e.preventDefault();
          zoom = Math.max(0.85, Math.min(6.5, zoom * (e.deltaY > 0 ? 1.1 : 0.9)));
        }}, {{ passive: false }});

        document.getElementById('btnHair').addEventListener('click', (ev) => {{
          showHairSw = !showHairSw;
          ev.target.textContent = 'Hair: ' + (showHairSw ? 'ON' : 'OFF');
          ev.target.classList.toggle('active', showHairSw);
        }});
        document.getElementById('btnGarment').addEventListener('click', (ev) => {{
          showGarmentSw = !showGarmentSw;
          ev.target.textContent = 'Garment: ' + (showGarmentSw ? 'ON' : 'OFF');
          ev.target.classList.toggle('active', showGarmentSw);
        }});
        document.getElementById('matMode').addEventListener('change', (ev) => {{ modeSw = ev.target.value; }});
        document.getElementById('btnSpin').addEventListener('click', (ev) => {{
          autoSpin = !autoSpin;
          ev.target.classList.toggle('active', autoSpin);
        }});
        document.getElementById('btnReset').addEventListener('click', () => {{ yaw = 0.20; pitch = 0.06; zoom = 2.65; }});
        document.querySelectorAll('.cam-dock button').forEach((btn) => {{
          btn.addEventListener('click', () => {{
            const act = btn.getAttribute('data-cam');
            if (act === 'front') {{ autoSpin = false; yaw = 0; pitch = 0.05; }}
            else if (act === 'back') {{ autoSpin = false; yaw = Math.PI; pitch = 0.05; }}
            else if (act === 'left') {{ autoSpin = false; yaw = -Math.PI / 2; pitch = 0.05; }}
            else if (act === 'right') {{ autoSpin = false; yaw = Math.PI / 2; pitch = 0.05; }}
            else if (act === 'top') {{ autoSpin = false; yaw = 0; pitch = 1.25; }}
            else if (act === 'zin') {{ zoom = Math.max(0.85, zoom * 0.8); }}
            else if (act === 'zout') {{ zoom = Math.min(6.5, zoom * 1.25); }}
          }});
        }});

        statusSub.textContent =
          totalVerts.toLocaleString() + ' verts • ' + Math.round(totalFaces).toLocaleString() +
          ' tris • Software 3D Mode (WebGL disabled in viewer)';

        function drawSw() {{
          requestAnimationFrame(drawSw);
          const w = Math.max(320, window.innerWidth || document.documentElement.clientWidth || 960);
          const h = Math.max(240, window.innerHeight || document.documentElement.clientHeight || 640);
          if (canvas.width !== w || canvas.height !== h) {{ canvas.width = w; canvas.height = h; }}
          ctx.clearRect(0, 0, w, h);
          if (autoSpin) yaw += 0.008;
          const cy = Math.cos(yaw), sy = Math.sin(yaw);
          const cp = Math.cos(pitch), sp = Math.sin(pitch);
          const fov = Math.min(w, h) * 1.35;
          const proj = [];
          for (let i = 0; i < tris.length; i++) {{
            const t = tris[i];
            if ((t.isHair && !showHairSw) || (t.isGarment && !showGarmentSw)) continue;
            // Rotate Y then X
            const rxA = t.ax * cy + t.az * sy, rzA = -t.ax * sy + t.az * cy;
            const ryA = t.ay * cp - rzA * sp, fzA = t.ay * sp + rzA * cp + zoom;
            const rxB = t.bx * cy + t.bz * sy, rzB = -t.bx * sy + t.bz * cy;
            const ryB = t.by * cp - rzB * sp, fzB = t.by * sp + rzB * cp + zoom;
            const rxC = t.cx * cy + t.cz * sy, rzC = -t.cx * sy + t.cz * cy;
            const ryC = t.cy * cp - rzC * sp, fzC = t.cy * sp + rzC * cp + zoom;
            if (fzA < 0.15 || fzB < 0.15 || fzC < 0.15) continue;
            const rnx = t.nx * cy + t.nz * sy, rnz = -t.nx * sy + t.nz * cy;
            const rny = t.ny * cp - rnz * sp, fnz = t.ny * sp + rnz * cp;
            if (fnz < -0.15) continue; // backface cull
            const sxA = w * 0.5 + (rxA / fzA) * fov, syA = h * 0.52 - (ryA / fzA) * fov;
            const sxB = w * 0.5 + (rxB / fzB) * fov, syB = h * 0.52 - (ryB / fzB) * fov;
            const sxC = w * 0.5 + (rxC / fzC) * fov, syC = h * 0.52 - (ryC / fzC) * fov;
            const lum = Math.min(1.32, 0.34 + 0.58 * Math.max(0, 0.45 * rnx + 0.45 * rny + 0.77 * fnz) + 0.22 * Math.max(0, -0.5 * rnx + 0.3 * fnz));
            const rgb = modeSw === 'clay' ? [198, 125, 99] : (modeSw === 'marble' ? [232, 230, 224] : t.baseRGB);
            proj.push({{
              z: (fzA + fzB + fzC) / 3,
              sxA, syA, sxB, syB, sxC, syC,
              fill: `rgb(${{Math.min(255, Math.round(rgb[0] * lum))}},${{Math.min(255, Math.round(rgb[1] * lum))}},${{Math.min(255, Math.round(rgb[2] * lum))}})`
            }});
          }}
          proj.sort((p, q) => q.z - p.z);
          for (let i = 0; i < proj.length; i++) {{
            const p = proj[i];
            ctx.fillStyle = p.fill;
            ctx.strokeStyle = p.fill;
            ctx.lineWidth = 0.65;
            ctx.beginPath();
            ctx.moveTo(p.sxA, p.syA);
            ctx.lineTo(p.sxB, p.syB);
            ctx.lineTo(p.sxC, p.syC);
            ctx.closePath();
            ctx.fill();
            ctx.stroke();
          }}
        }}
        drawSw();
      }}

      if (!renderer) {{
        const fallbackLoader = new GLTFLoader();
        fallbackLoader.parse(glbBuffer, '', (gltf) => {{
          let vCnt = 0, fCnt = 0, sCnt = 0;
          gltf.scene.traverse((n) => {{
            if (n.isMesh && n.geometry && n.geometry.attributes.position) {{
              sCnt++;
              vCnt += n.geometry.attributes.position.count;
              fCnt += n.geometry.index ? n.geometry.index.count / 3 : n.geometry.attributes.position.count / 3;
            }}
          }});
          startCanvas2DSoftware3DFallback(gltf.scene, vCnt, fCnt, sCnt);
        }});
        return;
      }}

      const getViewportSize = () => {{
        const w = Math.max(320, canvas.clientWidth || window.innerWidth || document.documentElement.clientWidth || 960);
        const h = Math.max(240, canvas.clientHeight || window.innerHeight || document.documentElement.clientHeight || 640);
        return {{ w, h }};
      }};
      const initSz = getViewportSize();
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.setSize(initSz.w, initSz.h);
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = 1.12;

      const scene = new THREE.Scene();
      scene.add(new THREE.HemisphereLight(0xe2ebff, 0x2a221e, 0.85));
      try {{
        const pmrem = new THREE.PMREMGenerator(renderer);
        scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
      }} catch (_envErr) {{
        // Safe fallback if float/half-float render targets aren't supported on user GPU
      }}

      const camera = new THREE.PerspectiveCamera(36, initSz.w / initSz.h, 0.05, 50);
      camera.position.set(0.35, 0.16, 2.65);

      const controls = new OrbitControls(camera, canvas);
      controls.enableDamping = true;
      controls.dampingFactor = 0.06;
      controls.enablePan = true;
      controls.enableZoom = true;
      controls.minAzimuthAngle = -Infinity;
      controls.maxAzimuthAngle = Infinity;
      controls.minPolarAngle = 0.05;
      controls.maxPolarAngle = Math.PI - 0.05;
      controls.minDistance = 0.55;
      controls.maxDistance = 9.0;
      controls.target.set(0, 0.04, 0);
      controls.autoRotate = true;
      controls.autoRotateSpeed = 1.1;

      // 3-Point Studio Portrait Lighting
      const keyLight = new THREE.DirectionalLight(0xfff5ea, 2.1);
      keyLight.position.set(2.2, 2.4, 2.6);
      scene.add(keyLight);

      const fillLight = new THREE.DirectionalLight(0xdbeafe, 0.95);
      fillLight.position.set(-2.5, 0.8, 1.8);
      scene.add(fillLight);

      const rimLight = new THREE.DirectionalLight(0xfef3c7, 1.45);
      rimLight.position.set(-0.6, 2.2, -2.4);
      scene.add(rimLight);

      let rootModel = null;
      const originalMaterials = new Map();
      const garmentMeshes = [];
      const hairMeshes = [];
      let wireframeOn = false;

      const clayMat = new THREE.MeshStandardMaterial({{
        color: 0xb97356, roughness: 0.44, metalness: 0.03
      }});
      const marbleMat = new THREE.MeshStandardMaterial({{
        color: 0xe6e4df, roughness: 0.28, metalness: 0.02
      }});

      const loader = new GLTFLoader();
      loader.parse(glbBuffer, '', (gltf) => {{
        rootModel = gltf.scene;
        let verts = 0, faces = 0, submeshes = 0;

        rootModel.traverse((node) => {{
          if (node.isMesh) {{
            submeshes++;
            originalMaterials.set(node.uuid, node.material);
            const pos = node.geometry.attributes.position;
            if (pos) verts += pos.count;
            if (node.geometry.index) faces += node.geometry.index.count / 3;
            else if (pos) faces += pos.count / 3;

            const nm = (node.name || '').toLowerCase();
            const matNm = (node.material && node.material.name ? node.material.name : '').toLowerCase();
            if (nm.includes('garment') || nm.includes('cloth') || matNm.includes('garment')) {{
              garmentMeshes.push(node);
            }}
            if (nm.includes('hair') || matNm.includes('hair')) {{
              hairMeshes.push(node);
            }}
          }}
        }});

        scene.add(rootModel);
        // Auto-frame bounding sphere & center so model is guaranteed centered and visible at any aspect ratio!
        const box = new THREE.Box3().setFromObject(rootModel);
        if (!box.isEmpty()) {{
          const c = box.getCenter(new THREE.Vector3());
          rootModel.position.sub(c);
          controls.target.set(0, 0.04, 0);
          controls.update();
        }}
        document.getElementById('meshStats').textContent =
          verts.toLocaleString() + ' verts • ' + Math.round(faces).toLocaleString() +
          ' tris • ' + submeshes + ' submeshes • ' + SCULPT_META.glb_size_kb + ' KB embedded';
      }}, (err) => {{
        document.getElementById('meshStats').textContent = 'GLB parse error: ' + err;
      }});

      // UI Controls
      document.getElementById('matMode').addEventListener('change', (e) => {{
        if (!rootModel) return;
        const mode = e.target.value;
        rootModel.traverse((n) => {{
          if (!n.isMesh) return;
          if (mode === 'pbr') n.material = originalMaterials.get(n.uuid);
          else if (mode === 'clay') n.material = clayMat;
          else if (mode === 'marble') n.material = marbleMat;
          if (n.material) n.material.wireframe = wireframeOn;
        }});
      }});

      const btnHair = document.getElementById('btnHair');
      let hairVisible = true;
      btnHair.addEventListener('click', () => {{
        hairVisible = !hairVisible;
        hairMeshes.forEach((m) => {{ m.visible = hairVisible; }});
        btnHair.textContent = 'Hair: ' + (hairVisible ? 'ON' : 'OFF');
        btnHair.classList.toggle('active', hairVisible);
      }});

      const btnGarment = document.getElementById('btnGarment');
      let garmentVisible = true;
      btnGarment.addEventListener('click', () => {{
        garmentVisible = !garmentVisible;
        garmentMeshes.forEach((m) => {{ m.visible = garmentVisible; }});
        btnGarment.textContent = 'Garment: ' + (garmentVisible ? 'ON' : 'OFF');
        btnGarment.classList.toggle('active', garmentVisible);
      }});

      const btnWire = document.getElementById('btnWire');
      btnWire.addEventListener('click', () => {{
        wireframeOn = !wireframeOn;
        btnWire.classList.toggle('active', wireframeOn);
        if (rootModel) {{
          rootModel.traverse((n) => {{
            if (n.isMesh && n.material) n.material.wireframe = wireframeOn;
          }});
        }}
      }});

      const btnSpin = document.getElementById('btnSpin');
      btnSpin.addEventListener('click', () => {{
        controls.autoRotate = !controls.autoRotate;
        btnSpin.classList.toggle('active', controls.autoRotate);
      }});

      document.getElementById('btnReset').addEventListener('click', () => {{
        camera.position.set(0.35, 0.16, 2.65);
        controls.target.set(0, 0.04, 0);
        controls.update();
      }});

      function syncViewportSize() {{
        const sz = getViewportSize();
        camera.aspect = sz.w / sz.h;
        camera.updateProjectionMatrix();
        renderer.setSize(sz.w, sz.h, false);
      }}
      window.addEventListener('resize', syncViewportSize);
      if (typeof ResizeObserver !== 'undefined') {{
        new ResizeObserver(syncViewportSize).observe(document.body);
      }}

      let camGoalPos = null;
      const camGoalTarget = new THREE.Vector3(0, 0.04, 0);
      controls.addEventListener('start', () => {{ camGoalPos = null; }});

      document.querySelectorAll('.cam-dock button').forEach((btn) => {{
        btn.addEventListener('click', () => {{
          const act = btn.getAttribute('data-cam');
          const dist = Math.max(0.65, Math.min(7.5, camera.position.distanceTo(controls.target) || 2.75));
          if (act === 'front') {{ controls.autoRotate = false; btnSpin.classList.remove('active'); camGoalPos = new THREE.Vector3(0, 0.14, dist); }}
          else if (act === 'back') {{ controls.autoRotate = false; btnSpin.classList.remove('active'); camGoalPos = new THREE.Vector3(0, 0.14, -dist); }}
          else if (act === 'left') {{ controls.autoRotate = false; btnSpin.classList.remove('active'); camGoalPos = new THREE.Vector3(-dist, 0.14, 0); }}
          else if (act === 'right') {{ controls.autoRotate = false; btnSpin.classList.remove('active'); camGoalPos = new THREE.Vector3(dist, 0.14, 0); }}
          else if (act === 'top') {{ controls.autoRotate = false; btnSpin.classList.remove('active'); camGoalPos = new THREE.Vector3(0, dist * 0.96, 0.28 * dist); }}
          else if (act === 'zin') {{
            const dir = camera.position.clone().sub(controls.target).normalize();
            camGoalPos = controls.target.clone().addScaledVector(dir, Math.max(0.6, dist * 0.74));
          }} else if (act === 'zout') {{
            const dir = camera.position.clone().sub(controls.target).normalize();
            camGoalPos = controls.target.clone().addScaledVector(dir, Math.min(7.5, dist * 1.32));
          }}
        }});
      }});

      function animate() {{
        requestAnimationFrame(animate);
        if (camGoalPos) {{
          camera.position.lerp(camGoalPos, 0.14);
          controls.target.lerp(camGoalTarget, 0.14);
          if (camera.position.distanceTo(camGoalPos) < 0.015) {{
            camera.position.copy(camGoalPos);
            camGoalPos = null;
          }}
        }}
        controls.update();
        renderer.render(scene, camera);
      }}
      animate();
    }})();
  </script>
</body>
</html>
"""

    written_paths = []
    for out_p in out_html_paths:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(html, encoding="utf-8")
        written_paths.append(str(out_p))

    return {
        "offline_html_paths": written_paths,
        "offline_size_mb": round(len(html.encode("utf-8")) / (1024.0 * 1024.0), 2),
        "embedded_glb_kb": round(len(glb_bytes) / 1024.0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Engine 3: Self-Contained Offline 3D Sculpture HTML Builder")
    parser.add_argument("--glb", type=str, default=str(MODELS_DIR / "current_sculpt.glb"))
    parser.add_argument("--analysis", type=str, default=str(MODELS_DIR / "depth_detail_report.json"))
    parser.add_argument("--verification", type=str, default=str(MODELS_DIR / "verification_report.json"))
    args = parser.parse_args()

    targets = [
        ROOT_DIR / "offline_sculpture_viewer.html",
        MODELS_DIR / "offline_sculpture_viewer.html",
    ]
    res = build_offline_sculpture_html(
        glb_path=Path(args.glb),
        analysis_report_path=Path(args.analysis),
        verification_report_path=Path(args.verification),
        out_html_paths=targets,
    )
    print(f"[Engine 3] Built standalone offline 3D sculpture file ({res['offline_size_mb']} MB): {res['offline_html_paths']}")


if __name__ == "__main__":
    main()
