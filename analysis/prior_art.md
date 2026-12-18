# Prior art: why their sculpting pipelines work and ours does not

Surveyed via the GitHub API (`gh search repos`, sorted by stars, readmes pulled
from `api.github.com`). The question was not "which is the best project" but
"what mechanism do these have that our pipeline is missing".

## The four families that exist

| family | example | stars | what it actually does |
|---|---|---|---|
| parametric identity models | FLAME, FaceVerse, Deep3DFaceReconstruction, PRNet | 68 / 540 / 2.4k / 5k | fits a **learned shape basis** (PCA over 10k–33k aligned 3D heads) to photographs; identity is a vector of coefficients |
| photogrammetry of real objects | COLMAP, Meshroom, Blender-Addon-Photogrammetry-Importer, Scan the World | 1.4k+ | **measures** an existing sculpture from many calibrated photographs; every pore and curl is observed, none invented |
| generative image→3D | Hunyuan3D-2 / 2.1, TRELLIS, InstantMesh, and small repos like `image-to-3d-bust` | 16k / 14.6k / 4.7k | a diffusion/transformer **generates the whole head** — face, ears, hair — jointly, then remeshes it watertight for printing |
| strand hair | StrandHead, StrandDesigner | 36 / 10 | hair is **curves grown from a scalp mask**, with geometric priors, not a surface offset |

## Why each one works

**Parametric models work because their shape space contains only human heads.**
FLAME is "a lightweight and expressive generic head model learned from over
33,000 accurately aligned 3D scans". FaceVerse is a morphable model built from
2K high-fidelity scans plus 60K RGB-D frames. When you fit either to a
photograph, whatever comes out is a head of the right *kind*, and the
coefficients that differ from the mean are exactly the identity. The failure
mode of "someone else's skull" cannot occur, because there is no single skull —
there is a subspace.

**Photogrammetry works because it observes the object.** Scan the World has
hundreds of museum busts; the curls, the drapery and the chisel marks are all
measured. Nothing is invented, so nothing can be wrong in the way ours is wrong.
Note the consequence: this method requires a *sculpture* to photograph. It cannot
turn photographs of a living person into a bust, because a face is non-rigid, the
hair is not a surface, and the back of the head was never photographed.

**Generative image→3D works because it generates the whole thing at once.**
Hunyuan3D-2.1 "from images to high-fidelity 3D assets with production-ready PBR
material", TRELLIS with structured 3D latents, and the small `image-to-3d-bust`
repos that feed front/left/back images into Hunyuan3D-2mv and export an STL. The
hair is not bolted on: it comes out of the same latent as the face, already
attached, already the right silhouette. That is why those busts read as people
even when they are wrong in detail.

**Strand hair works because hair is curves, not a surface.** StrandHead grows
strands from the scalp under geometric priors; the silhouette, the gaps and the
shadow come from thousands of separate curves. A 2 mm voxel-fused offset shell —
which is what `sculpt_hair.py` builds — has no gaps, no direction and no
overlap, so it reads as a bonnet at every angle. This is a representational
error, not a tuning error.

## What our pipeline does instead, and what that costs

| our stage | what it does | the mechanism we lack |
|---|---|---|
| scan base | imports **one** male laser scan (Lee Perry-Smith, CC-BY) | a shape space. One mesh is not a space; every identity we can express is a warp of one man |
| fit | 14 bounded displacement fields pushed to hit 15 measured ratios | identity coefficients. Displacements can change *proportions* (where the eyes sit, how wide the mouth is) but not *form* (brow ridge, jaw angle, philtrum depth), which is what a face is recognised by |
| gate | 97% on landmark ratios | the ratios are a measuring tape across the surface. A face can measure like her and be shaped like him — which is exactly what we have |
| eyes | two scanned caps (6.8 mm wide) with an iris driven by a dot product against −Y | a 24 mm eyeball with a corneal bulge and an iris texture, lids cut over it. Ours are slivers with no globe behind them |
| hair | offset shell + swept ribs, voxel-fused at 2 mm | strands. No gaps means no hair |
| shoulders | swept superellipse sections keyed to a shoulder-edge table | anatomy; nobody in the survey builds a torso from sections, they scan one or generate one |

## The three routes forward

1. **Fit a parametric head to her photographs** (FLAME or FaceVerse, both
   CC-BY / research-licensed, both have Blender add-ons). Replace the single
   base scan with a fitted identity. This directly fixes the root cause: the
   result is *a head in the space of human heads, shaped by her measurements*,
   and the 15 ratios become fitting constraints rather than a scoreboard. Cost:
   new stage, model download, licence acceptance; the detail from the laser scan
   is lost and has to come back as displacement on top of the fitted identity.
2. **Generate the bust** (Hunyuan3D-2mv from her 32 usable photographs, or
   TRELLIS), then remesh watertight, then apply the marble material. Cost: a
   GPU-capable environment (this sandbox has torch+CUDA but the models are
   multi-GB), and the output is an interpretation rather than a measurement.
   This is what the small `*-to-3d-bust` repos do, and it is why their hair
   looks like hair.
3. **Keep the current head and fix what is broken** — eyes as globes, mouth as
   sculpted geometry, hair as strands. Cheapest, and it will stop looking
   disfigured, but it will not make the piece look like her, because the skull
   underneath is still his.

## What this environment can and cannot reach

Measured, not assumed:

* `torch 2.16.0+cu132`, **`cuda.is_available() == False`**, no `nvidia-smi` —
  CPU only.
* Reachable: `github.com`, `codeload.github.com`, `api.github.com`,
  `registry.npmjs.org`, `pypi.org`.
* **Not reachable:** `flame.is.tue.mpg.de`, `huggingface.co`,
  `drive.google.com`, `raw.githubusercontent.com`.

So routes 1 and 2 are blocked here: FLAME and FaceVerse weights are behind a
licence form and Google Drive, and Hunyuan3D/TRELLIS weights are on HuggingFace;
even if the weights arrived, large generative models do not run on CPU. Anything
requiring LFS is blocked too, since LFS objects come from
`media.githubusercontent.com`.

What remains feasible *without* external weights:

1. **Real eyes** — 24 mm globe, 12 mm corneal bulge, iris texture (the repo
   already carries `brown_eye.png`), lids cut over the globe. Fully doable.
2. **Modelled mouth** — lips as geometry from the photographs' wet-line,
   vermilion-border and stomion profiles, not as displacement. Doable.
3. **Strand hair** — grow curves from a scalp mask, taper and part them, build
   ribbons with gaps, so the silhouette and shadow come from strands. Doable,
   and it is the single biggest visual gain available.
4. **Contour-driven fit** — extend the fit stage from 15 ratios to the *outlines*
   she actually has: jawline and profile silhouettes extracted from her side and
   three-quarter photographs, used as constraints on the same mesh. This is the
   strongest likeness lever available without a shape space, and it is still a
   warp of his skull — an improvement, not a cure.

## Recommendation

Route 1 is the one that addresses the actual complaint. Routes 1 and 3 combine:
fit a parametric identity to her photographs, then carry the laser scan's pore
detail onto it as a displacement, then resolve eyes, mouth and hair properly.
Route 2 is the fastest path to something that *looks* like a finished bust, and
the least honest about her measurements.

None of the three is a tweak to the current stage — routes 1 and 2 are a rebuild
of the base, and route 3 is a rebuild of everything above it. Given the network
and hardware limits above, the order that produces a better piece soonest is:
eyes → mouth → strands → contour-driven fit, with routes 1/2 held open for an
environment that can download the weights and run them on a GPU.
