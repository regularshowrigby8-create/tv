# Sculpt quality inspection

Mesh: `studio/public/models/fitted_head.obj`
Reference: `analysis/subject_analysis.json` (399 photograph votes across 32 usable photographs)

**Likeness score 47%** — 4 pass / 6 warn / 5 fail over 15 measured features

## Failures (must be rebuilt)

- **pupil spacing / face width** — sculpt 0.388 vs subject 0.492 (-21.2%, too small)
- **eye height / width** — sculpt 0.146 vs subject 0.334 (-56.3%, too small)
- **lip fullness / mouth width** — sculpt 0.325 vs subject 0.428 (-24.1%, too small)
- **upper lip / mouth width** — sculpt 0.110 vs subject 0.156 (-29.7%, too small)
- **chin / face height** — sculpt 0.189 vs subject 0.146 (+29.2%, too large)

## Warnings

- eye width / face width — -10.7% (0.189 vs 0.211)
- nose width / face width — -10.3% (0.284 vs 0.317)
- nose length / face height — -8.4% (0.305 vs 0.332)
- lower lip / mouth width — -13.8% (0.212 vs 0.246)
- nose base to chin / face height — +10.5% (0.398 vs 0.360)
- brow to nose base / face height — -10.7% (0.399 vs 0.446)

## All features

| feature | subject | sculpt | delta | verdict |
|---|---|---|---|---|
| face height / width | 1.172 | 1.139 | -2.9% | pass |
| pupil spacing / face width | 0.492 | 0.388 | -21.2% | fail |
| eye width / face width | 0.211 | 0.189 | -10.7% | warn |
| eye height / width | 0.334 | 0.146 | -56.3% | fail |
| nose width / face width | 0.317 | 0.284 | -10.3% | warn |
| nose length / face height | 0.332 | 0.305 | -8.4% | warn |
| mouth width / face width | 0.370 | 0.365 | -1.4% | pass |
| lip fullness / mouth width | 0.428 | 0.325 | -24.1% | fail |
| upper lip / mouth width | 0.156 | 0.110 | -29.7% | fail |
| lower lip / mouth width | 0.246 | 0.212 | -13.8% | warn |
| chin / face height | 0.146 | 0.189 | +29.2% | fail |
| jaw width / face width | 0.788 | 0.804 | +2.1% | pass |
| brow to lid / face height | 0.139 | 0.152 | +9.9% | pass |
| nose base to chin / face height | 0.360 | 0.398 | +10.5% | warn |
| brow to nose base / face height | 0.446 | 0.399 | -10.7% | warn |

## Geometry

- verts: 194754
- tris: 387721
- boundary_edges: 1827
- nonmanifold_edges: 0
- degenerate_tris: 70
- symmetry_rms_mm: 6.68
- symmetry_p95_mm: 11.81
- head_verts_per_cm2: 333.05
- head_tris_per_cm2: 654.7
- head_height_mm: 127.3

Detail budget: **655 triangles per cm² of face surface** (a hand-sculpted production head runs 3,000–20,000/cm² after displacement; below ~1,500 a head reads as a mannequin).

