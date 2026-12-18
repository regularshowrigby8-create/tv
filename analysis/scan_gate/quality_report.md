# Sculpt quality inspection

Mesh: `studio/public/models/scan_base.obj`
Reference: `analysis/subject_analysis.json` (399 photograph votes across 32 usable photographs)

**Likeness score 37%** — 3 pass / 5 warn / 7 fail over 15 measured features

## Failures (must be rebuilt)

- **eye width / face width** — sculpt 0.179 vs subject 0.211 (-15.1%, too small)
- **eye height / width** — sculpt 0.052 vs subject 0.334 (-84.4%, too small)
- **mouth width / face width** — sculpt 0.319 vs subject 0.370 (-13.8%, too small)
- **lip fullness / mouth width** — sculpt 0.299 vs subject 0.428 (-30.1%, too small)
- **lower lip / mouth width** — sculpt 0.162 vs subject 0.246 (-34.2%, too small)
- **chin / face height** — sculpt 0.248 vs subject 0.146 (+70.0%, too large)
- **nose base to chin / face height** — sculpt 0.427 vs subject 0.360 (+18.5%, too large)

## Warnings

- pupil spacing / face width — -5.0% (0.467 vs 0.492)
- nose width / face width — -10.0% (0.285 vs 0.317)
- nose length / face height — -12.5% (0.291 vs 0.332)
- brow to lid / face height — +12.8% (0.156 vs 0.139)
- brow to nose base / face height — -14.8% (0.380 vs 0.446)

## All features

| feature | subject | sculpt | delta | verdict |
|---|---|---|---|---|
| face height / width | 1.172 | 1.119 | -4.5% | pass |
| pupil spacing / face width | 0.492 | 0.467 | -5.0% | warn |
| eye width / face width | 0.211 | 0.179 | -15.1% | fail |
| eye height / width | 0.334 | 0.052 | -84.4% | fail |
| nose width / face width | 0.317 | 0.285 | -10.0% | warn |
| nose length / face height | 0.332 | 0.291 | -12.5% | warn |
| mouth width / face width | 0.370 | 0.319 | -13.8% | fail |
| lip fullness / mouth width | 0.428 | 0.299 | -30.1% | fail |
| upper lip / mouth width | 0.156 | 0.139 | -11.0% | pass |
| lower lip / mouth width | 0.246 | 0.162 | -34.2% | fail |
| chin / face height | 0.146 | 0.248 | +70.0% | fail |
| jaw width / face width | 0.788 | 0.793 | +0.6% | pass |
| brow to lid / face height | 0.139 | 0.156 | +12.8% | warn |
| nose base to chin / face height | 0.360 | 0.427 | +18.5% | fail |
| brow to nose base / face height | 0.446 | 0.380 | -14.8% | warn |

## Geometry

- verts: 198910
- tris: 394588
- boundary_edges: 3204
- nonmanifold_edges: 0
- degenerate_tris: 68
- symmetry_rms_mm: 6.12
- symmetry_p95_mm: 10.82
- head_verts_per_cm2: 272.47
- head_tris_per_cm2: 540.51
- head_height_mm: 177.5

Detail budget: **541 triangles per cm² of face surface** (a hand-sculpted production head runs 3,000–20,000/cm² after displacement; below ~1,500 a head reads as a mannequin).

