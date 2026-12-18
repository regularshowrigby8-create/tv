# State of the piece

*Updated after the hair and assembly stages. This is a working note, not a
completion claim.*

## What exists now

| part | source | state |
|---|---|---|
| head | `fitted_head.obj` | fitted to her measurements — **97%** on the geometric basis, 14 pass / 1 warn / 0 fail (`fit_report.md`) |
| hair | `hair.obj` | blocked in: a mass over the skull with locks swept from the crown, fused at 1.6 mm, stopping at a hairline and falling beside the face |
| socle | `assemble_bust.py` | turned profile, 44 mm foot rising to 33 mm at the top, 88 mm square plinth |
| materials | `assemble_bust.py` | procedural marble (veins glossier than the ground), iris with sclera, pupil and limbal blend |
| export | `current_sculpt.glb` / `.obj` | 264,453 verts / 525,431 faces, bbox −79.8…67.7 × −75.5…81.8 × −22…240.4 mm |

Renders: `analysis/preview/{front,three_quarter,profile}.png`, Cycles, 48
samples, 85 mm lens, key/fill/rim with `--light-scale 0.26`.

## What is still wrong, plainly

1. **The hair is not her hair.** It reads as a heavy bob or hood. She wears long,
   voluminous dark curls parted and swept, falling past the shoulders. The mass
   is also scalloped along the hairline where the fused voxel boundary meets the
   brow, and it swallows the ears.
2. **The face is soft where it should be sharp.** The lids, the vermilion border
   and the alar crease are smeared; at three-quarter the far cheek and the
   jaw-to-neck junction have no plane breaks. The eye apertures read as slits
   rather than as eyes, and the iris sits too deep behind the lid line.
3. **There is still a ridge under the lower lip and chin** left by the lip
   displacement — visible in the front view as a shelf.
4. **The marble reads as plaster.** The vein pattern is too fine to survive at
   this scale, and the roughness range is too narrow to catch a highlight.
5. **The neck-to-socle join is abrupt** — the crop at 86 mm cuts through the
   neck rather than resolving into a classical term.
6. **The shoulders are absent.** The piece is a herm: head and neck on a socle.
   The alternative — shoulders and chest, cut in the classical manner — was
   offered and not yet chosen.

## Honest summary

The measurements are done and documented. The making is at the *blocked-in*
stage: a real bust form now exists with hair, a socle and materials, and it
holds together at three-quarter. It is not yet a finished portrait sculpture,
and items 1, 2 and 3 above are the difference.
