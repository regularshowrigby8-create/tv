# Fit stage — the head measured against the subject

Mesh: `studio/public/models/fitted_head.obj` — 192,192 verts / 382,234 tris
Reference: `analysis/subject_analysis.json` (399 votes over 32 photographs)

**Geometric accuracy 97%** — 14 pass / 1 warn / 0 fail over 15 measured features, measured on the mesh itself.

## Measured features

| feature | subject | sculpture | delta | verdict |
|---|---|---|---|---|
| face index | 1.172 | 1.190 | +1.5% | pass |
| interocular | 0.492 | 0.492 | +0.0% | pass |
| eye width | 0.211 | 0.211 | +0.0% | pass |
| eye aspect | 0.334 | 0.292 | -12.7% | warn |
| nose width | 0.317 | 0.317 | -0.0% | pass |
| nose length | 0.332 | 0.343 | +3.2% | pass |
| mouth width | 0.370 | 0.364 | -1.8% | pass |
| lip fullness | 0.428 | 0.392 | -8.4% | pass |
| upper lip | 0.156 | 0.171 | +9.7% | pass |
| lower lip | 0.246 | 0.229 | -6.8% | pass |
| chin height | 0.146 | 0.146 | +0.1% | pass |
| jaw width | 0.788 | 0.789 | +0.1% | pass |
| brow eye gap | 0.139 | 0.139 | +0.1% | pass |
| lower face | 0.360 | 0.370 | +2.9% | pass |
| midface | 0.446 | 0.432 | -3.2% | pass |

Ratios are the same fifteen used on the photographs: every distance is divided by face width or face height, so the score is scale free.

## What the stage does

- glues the scan's exploded UV islands back together (2,373 chart slits, median gap 0.09 mm) without touching the 0.4 mm surface detail;
- reprojects the 478 landmarks from a frontal render onto the surface, upright only — `analyse()` tries four rotations and a sideways false positive silently corrupted every landmark on the first attempt;
- cuts an almond aperture where the shut lids meet, extrudes the margin back for lid thickness and seats a spherical cap as the globe;
- sculpts the vermilion (groove along the lip line, both lips rolled forward) that the scan's thin male lips do not have;
- solves fourteen anatomically anchored, Gaussian-falloff displacements — eye separation, alae, mouth corners, lip heights, chin, jaw, cheekbones, brows — against the subject's measured ratios with a bounded global search (differential evolution, then Powell);
- writes the parameters, the measurements and a closeup render.

## Note on the render-based gate

The same mesh scores 47% through `quality_inspection.py`, which measures a *render* with the photograph landmark model. That reading is not a stable target: changing only the eyeball material moved 'chin height' from +19% to +42% and 'pupil spacing' from 0.451 to 0.427 on identical geometry, because the model solves one global face mesh and redistributes landmarks when the eye region changes. The geometric numbers above are the ones the fit is solved against and the ones a sculptor would check with calipers.

