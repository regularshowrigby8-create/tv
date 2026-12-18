# Portrait sculpture pipeline

The subject is photographed 37 times (`IMG-*.jpg`, copies in `references/`). The
deliverable is a sculpted head that measures like her, with the anatomy of a real
scan, and a report for every stage.

| stage | script | what it produces |
|---|---|---|
| 1. measure the subject | `scripts/subject_accuracy.py` | 478 landmarks per photograph, 15 scale-free ratios, consensus over 32 usable photographs → `analysis/subject_analysis.json` + `.md` |
| 2. anatomical base | `scripts/scan_base.py` | a dense head scan, seated, levelled, subdivided with pore displacement, neck cropped → `studio/public/models/scan_base.obj`, `analysis/scan_base.npz` |
| 3. fit to the subject | `scripts/fit_scan.py` | seam repair, landmark reprojection, eye apertures and lenses, vermilion sculpting, bounded anatomical fit → `studio/public/models/fitted_head.obj`, `analysis/fit_report.md` |
| 4. inspect | `scripts/quality_inspection.py` | renders the mesh, measures it with the same landmark model, scores every feature against the photographs, checks geometry (non-manifold, density, symmetry) → `analysis/<run>/quality_report.md` |
| 5. assemble | bust stage | neck, clavicle and chest grafted on; hair and socle; materials; export |

## Measurement discipline

Two measurement bases are in play and they do not agree:

* **geometric** — landmarks projected onto the surface from a frontal render,
  then symmetrised. Deterministic, exact, and what the fit is solved against.
* **render** — the photograph landmark model run on a clay render of the
  sculpture. This is what `quality_inspection.py` reports.

The render basis moves by 10–20% when unrelated things change (an eyeball
material, the cropping of the shoulders), because the model solves one global
face mesh and redistributes every landmark. The geometric basis does not. The
fit stage therefore solves against the geometric ratios and reports the render
gate as a secondary check with that caveat written into `analysis/fit_report.md`.

## Landmark pitfalls already fixed

* `SA.analyse()` tries four rotations and keeps the widest face; on a bald head
  a sideways false positive can win, and its pixels are in the rotated frame.
  Landmark reprojection must detect on the upright render only.
* Rays cast at a silhouette landmark hit the surface inboard of the silhouette,
  which makes the face read ~15% too narrow and every width ratio too small.
* The scan's UV islands are exploded: thousands of boundary edges sit on the
  face a few tenths of a millimetre apart and open into cracks as soon as the
  skin stretches. Weld boundary vertices pairwise — chained merges leave
  slivers.

## Credits

Base scan: *Lee Perry-Smith*, Infinite-Level detail scan, CC-BY 3.0,
<http://www.triplegangers.com> / <http://www.ir-ltd.net> (see
`assets/scan_lee_perry_smith/LICENSE.txt`).
