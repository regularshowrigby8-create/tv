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
| 5. hair | `scripts/sculpt_hair.py` | a mass over the skull that stops at the hairline and falls beside the face, cut with swept locks, fused into one solid → `studio/public/models/hair.obj` |
| 5b. bust form | `scripts/build_shoulders.py` | shoulders and chest, joined to the neck with no seam, cut and tapered into a foot that stands on the socle → `studio/public/models/shoulders.obj` |
| 6. assemble | `scripts/assemble_bust.py` | head cropped at the neck, joined to the hair, seated on a turned socle with a square plinth, marble and iris materials, GLB + OBJ export → `studio/public/models/current_sculpt.*`, `manifest.json` |
| 7. preview | `scripts/render_preview.py` | three Cycles studio views at 85 mm — front, three-quarter, profile → `analysis/preview/*.png` |

Stages 5–7 are the *making*. Stages 1–4 are the *measuring*, and they are
closed: the fitted head sits at 97% on the geometric basis (see
`analysis/fit_report.md`). What remains open is sculptural, not numerical, and
`analysis/making_state.md` keeps an honest account of it.

## How the bust is built

The scan stops at the base of the neck, so the torso is built, not captured. It
is not a loft of horizontal sections — that shape is a jar, and six attempts at
it produced a lens, an urn, a drum and a mushroom in turn. What works is the
construction a bust actually has:

1. **the measured neck ring**, sampled from the head at 70–78 mm and inset by
   1.5 mm, so the torso's top edge sits *inside* the neck and no seam exists;
2. **a shoulder edge** at azimuth θ that hugs the neck at the sternum and the
   nape (+6 mm) and reaches the acromion at the sides (+100 mm), dropping from
   71 mm at the sternal notch to 25 mm at the shoulder point;
3. **a shoulder surface** swept from the neck ring out to that edge;
4. **a side wall** that opens to the chest plan (300 × 136 mm, superellipse),
   carries the arms to their cut, and tucks into a 30 mm foot.

The cut matters as much as the shoulder: with a tapering foot the mass sits on
the socle; without one it overhangs it like a slab on a stick.

## How the hair is built

The scan is bald, and a portrait of her that is bald is a portrait of someone
else. The hair is therefore carved as geometry: a mass that samples the skull's
radius by azimuth and height, stops at a hairline that is a curve rather than a
texture mask, and falls past the jaw beside the face. Locks are swept along
strands that start at the crown, taper to a point and rise 6–8 mm proud of the
mass. Cap and locks are then fused with a 1.6 mm voxel remesh, because separate
sheets and their open rims read as torn stone rather than as hair.

Two mistakes worth remembering: the sweeps were first written in millimetres
while the rest of the scene was in metres, which produced a hair mass 1 000× the
size of the head; and a per-cell mask on the hairline left a staircase of torn
cells along the brow, which is why the hairline is now a per-column sample.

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

## Rendering the piece

`render_preview.py` takes `--yaws` for a turntable, `--frame head` for
close-ups, and `--light-scale` (the studio was blowing the marble to white at
1.0; 0.26 holds it). The backdrop is a cylinder, not a wall: a wall has to be
placed behind the camera's subject for every yaw, and getting that rotation
wrong puts it through the frame — which is exactly what happened, twice, before
the cylinder made the question disappear.

Light energy is `energy * radius² * 40 * light_scale`, and the area lights are
left unrotated because they sit above the piece and throw downward; adding a
look-at rotation to them turned half the turntable dark.
