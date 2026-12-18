# What was still missing: correspondence (work in progress)

The MakeHuman base does not render with accuracy on its own, and no amount of
morphs fixes that. It is 6,125 vertices of smooth surface with no pores, no lid
creases and no cartilage. The scan has those — 0.39 mm edges — but the wrong
identity. Adding detail to the base, or fitting the base harder, cannot join
them, because there is no *mapping* between the two shapes.

That mapping is the missing stage. `scripts/transfer_shape.py` builds a first
version of it:

1. align the neutral base to the scan (trimmed ICP, scale included);
2. take the base's own displacement `D = fitted - neutral` — smooth and
   low-frequency by construction, since it is a weighted sum of 296 morphs;
3. splat `D` into a voxel grid, smooth it there, interpolate back;
4. add it to the scan.

Detail survives because it is never resampled. Only a smooth field is added.

## State: runs, not yet trustworthy

* alignment reaches a median nearest-neighbour distance of **1.5 mm**;
* the transferred field is smooth, ~18 mm peak for the test morph set;
* but **the ICP scale is wrong** — it converges on 361, which maps the base's
  272 mm head onto 98 mm when the scan's head is 177 mm. ICP shrinks the base to
  sit inside the scan. The field then compensates for a scale error, which is
  why the forehead bands.
* the test weights are arbitrary, not fitted to her measurements.

## What has to happen before this is real

1. **Metric anchor for the scale** instead of ICP: MakeHuman's `joint-l-eye` and
   `joint-r-eye` groups give an interocular distance in model space; the scan's
   apertures give one in scan space (36.2 mm between centres). Set the scale
   from the ratio, and lock it during ICP.
2. **Landmark-constrained non-rigid stage**: after the similarity, run a few
   hundred iterations of Laplacian-regularised nearest-point fitting, so the
   base's brow, nose and jaw land on the scan's rather than near it.
3. **Fit the weights to her**, not by hand: solve the 296 morph weights against
   the 15 measured ratios plus jawline and profile silhouettes extracted from
   her photographs. Then `D` is *her* shape change, and the transfer produces a
   head that is hers on top of a surface that is real.
4. Only then rebuild the eyes (MakeHuman eyeball meshes, CC0), the mouth and the
   hair on the result.

Until step 3, this is machinery with a placeholder for a face.
