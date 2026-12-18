# How other people actually run sculpting on GitHub

Follow-up to `prior_art.md`, which asked *why* their work looks right. This one
asks *how they run it* — repository layout, execution model, where the shape
comes from — because that is what we can copy today.

## Pattern A — a parametric base, driven by Python (MakeHuman, MB-Lab)

`makehumancommunity/makehuman` (1.7k★) and `animate1978/MB-Lab` (2.0k★) do not
sculpt a head from nothing, and neither does anyone else who ships faces. They
ship a **neutral base mesh plus a directory of morph targets**, and the
"sculpting" is choosing weights.

What is in the MakeHuman repository, verified by downloading it
(`codeload.github.com/.../zip` → 45 MB, 10 s):

```
makehuman/data/3dobjs/base.obj        19,158 verts, the neutral body, CC0
makehuman/data/targets/head/          28 shapes   (oval, square, age, fat…)
makehuman/data/targets/nose/          43 shapes   (width1/2/3, hump, septum…)
makehuman/data/targets/mouth/         45 shapes   (lip volume, cupid's bow…)
makehuman/data/targets/eyes/          69 shapes   (eyefold, bags, corners…)
makehuman/data/targets/{cheek,chin,forehead,ears,neck,...}
makehuman/data/targets/macrodetails/  age × sex × ancestry
makehuman/data/eyes/high-poly         eyeball meshes
```

**296 face and head morphs**, and every one is a plain-text file:

```
# comment header, then one line per vertex
2143
0 -.004 0 0
2 -.005 0 0
```

An `index dx dy dz`. Deltas, not geometry — so a head is a weighted sum, it
diffs cleanly in git, and it can be fitted by optimisation rather than by hand.
The header says it explicitly: *"This asset was explicitly released as CC0 in
september 2020."*

MB-Lab does the same with `data/`, plus engines we do not have at all:
`HE_scalp_mesh.py` (procedural scalp), `hair_engine.py`, `facerig.py`,
`expressionengine.py`. Its code is GPL-3 — read it, do not copy it into this
repository.

## Pattern B — the repository *is* the asset store

Both projects commit their meshes, targets and textures (72 MB and 220 MB
repos). The consequence is that a checkout is a working pipeline: no download
step, no missing weights, no "works on my machine". GitHub LFS is used only
where a file is too big for git; plain `curl` of the codeload zip gets
everything else, which matters here because LFS objects are not reachable from
this sandbox.

Our repository does the opposite: `sculpt_hair.py` and `assemble_bust.py` bake
results into `current_sculpt.obj` (37 MB) with no parameters retained, so the
piece cannot be re-tuned, only re-run.

## Pattern C — photogrammetry: measure, never invent

COLMAP, Meshroom, `SBCV/Blender-Addon-Photogrammetry-Importer` (1.4k★), Scan the
World. Every millimetre comes from calibrated photographs of a real object. The
execution model is a CLI pipeline: images → sparse → dense → mesh → cleanup,
with the camera database carried alongside. Cannot apply to us: we have
photographs of a person, not of a sculpture.

## Pattern D — generative image→3D: generate the whole head

Hunyuan3D-2 (16k★), Hunyuan3D-2.1 (4.8k★), TRELLIS (14.6k★), InstantMesh
(4.7k★), and small end-to-end repos (`image-to-3d-bust`) that take front/left/
back PNGs, run Hunyuan3D-2mv, and export a printable STL. Execution model: a
CUDA GPU and multi-GB weights from HuggingFace. **Not reachable from this
sandbox** (no GPU, no huggingface.co), and not fast enough on CPU to be useful.

## Pattern E — print-first pipelines

The `*-to-3d-bust` repos treat the mesh as a *manufacturing* artefact: remesh
watertight, check walls, export STL, state the scale. Whatever we build should
end in that state — ours currently ends in a GLB with 1,699 boundary edges and
no print check.

## What we were missing, and what we now have

The gap identified in `prior_art.md` was a *shape space*: FLAME and FaceVerse
have one, we had one man's skull. **MakeHuman's targets are that space, offline,
CC0, and reachable from this sandbox.** `scripts/makehuman_base.py` loads the
base, applies weighted morphs and writes a head:

```
./scripts/run_sculpt_env.sh scripts/makehuman_base.py --assets .cache/makehuman \
    --target caucasian-female-young=1.0 --target head-oval=0.6 \
    --target nose-width1-decr=0.4 --target mouth-lowerlip-volume-incr=0.5 \
    --target chin-height-decr=0.4
```

That is `analysis/preview/makehuman_demo.png`: a clean, anatomically correct
female head, 6,045 verts, produced in under a second. Two bugs on the way there,
both instructive:

* the `.target` deltas are written in MakeHuman's **Y-up** frame while the mesh
  is rotated to Z-up — applying them unrotated shears the head into a spiral;
* `base.obj` contains `g body` **plus** helper and joint groups. Importing it
  with Blender's OBJ importer splits it into objects and renumbers vertices, so
  the target indices no longer align. Parse the file and take `g body`.

## What this changes for the piece

1. **Base**: replace the single laser scan with a MakeHuman head whose 296
   morph weights are *fitted to her 15 measured ratios and her photo
   silhouettes*. The result lives in the space of human heads instead of being a
   warp of one man — which is the root cause of "disfigured".
2. **Detail**: the fitted head is smooth and low-poly (6k). Carry the laser
   scan's 0.39 mm pore detail onto it as a displacement along the normal, which
   is what `scan_base.py`'s detail grid already computes.
3. **Eyes**: MakeHuman ships CC0 eyeball meshes (`data/eyes/high-poly`); use
   them instead of the 6.8 mm slivers.
4. **Hair**: follow MB-Lab's scalp-mesh approach (its own code) — a scalp mask
   grown into strands, not an offset shell.
