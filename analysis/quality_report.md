# Sculpt quality inspection

Mesh: `studio/public/models/current_sculpt.obj`
Reference: `analysis/subject_analysis.json` (399 photograph votes across 32 usable photographs)

**Likeness score 73%** — 9 pass / 4 warn / 2 fail over 15 measured features

## Failures (must be rebuilt)

- **mouth width / face width** — sculpt 0.325 vs subject 0.370 (-12.3%, too small)
- **chin / face height** — sculpt 0.205 vs subject 0.146 (+40.5%, too large)

## Warnings

- eye width / face width — -11.9% (0.186 vs 0.211)
- nose width / face width — -11.8% (0.279 vs 0.317)
- lip fullness / mouth width — -16.0% (0.360 vs 0.428)
- nose base to chin / face height — +10.3% (0.397 vs 0.360)

## All features

| feature | subject | sculpt | delta | verdict |
|---|---|---|---|---|
| face height / width | 1.172 | 1.105 | -5.8% | pass |
| pupil spacing / face width | 0.492 | 0.467 | -4.9% | pass |
| eye width / face width | 0.211 | 0.186 | -11.9% | warn |
| eye height / width | 0.334 | 0.310 | -7.2% | pass |
| nose width / face width | 0.317 | 0.279 | -11.8% | warn |
| nose length / face height | 0.332 | 0.315 | -5.1% | pass |
| mouth width / face width | 0.370 | 0.325 | -12.3% | fail |
| lip fullness / mouth width | 0.428 | 0.360 | -16.0% | warn |
| upper lip / mouth width | 0.156 | 0.140 | -10.1% | pass |
| lower lip / mouth width | 0.246 | 0.230 | -6.6% | pass |
| chin / face height | 0.146 | 0.205 | +40.5% | fail |
| jaw width / face width | 0.788 | 0.832 | +5.6% | pass |
| brow to lid / face height | 0.139 | 0.124 | -10.8% | pass |
| nose base to chin / face height | 0.360 | 0.397 | +10.3% | warn |
| brow to nose base / face height | 0.446 | 0.418 | -6.3% | pass |

## Geometry

- verts: 170355
- tris: 333213
- boundary_edges: 7282
- nonmanifold_edges: 21
- degenerate_tris: 13
- symmetry_rms_mm: 2.75
- symmetry_p95_mm: 5.04
- head_verts_per_cm2: 86.65
- head_tris_per_cm2: 136.64
- head_height_mm: 224.9

Detail budget: **137 triangles per cm² of face surface** (a hand-sculpted production head runs 3,000–20,000/cm² after displacement; below ~1,500 a head reads as a mannequin).

