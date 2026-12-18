#!/usr/bin/env python3
"""Compose the review sheet: the three views plus head close-ups, on one page."""
from __future__ import annotations
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
PREV = ROOT / "analysis" / "preview"
OUT = PREV / "review_sheet.png"

BG = (26, 26, 28)
INK = (235, 233, 228)
DIM = (150, 148, 142)


def font(size: int):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def main() -> None:
    full = [("front", PREV / "front.png"), ("three quarter", PREV / "three_quarter.png"),
            ("profile", PREV / "profile.png")]
    heads = [("head, front", PREV / "head" / "front.png"),
             ("head, three quarter", PREV / "head" / "three_quarter.png")]

    fh = 660
    tiles = []
    for _, path in full:
        im = Image.open(path).convert("RGB")
        w = int(im.width * fh / im.height)
        tiles.append(im.resize((w, fh), Image.LANCZOS))
    row1_w = sum(t.width for t in tiles) + 2 * 18

    hh = 470
    htiles = []
    for _, path in heads:
        im = Image.open(path).convert("RGB")
        htiles.append(im.resize((hh, hh), Image.LANCZOS))
    row2_w = sum(t.width for t in htiles) + 18

    pad = 40
    W = max(row1_w, row2_w) + 2 * pad
    H = pad + 34 + fh + 46 + hh + 34 + 150
    sheet = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(sheet)
    d.text((pad, pad - 6), "The piece as built", font=font(30), fill=INK)

    y = pad + 34
    x = pad
    for (label, _), t in zip(full, tiles):
        sheet.paste(t, (x, y))
        d.text((x + 4, y + t.height + 8), label, font=font(20), fill=DIM)
        x += t.width + 18
    y += fh + 46
    x = pad
    for (label, _), t in zip(heads, htiles):
        sheet.paste(t, (x, y))
        d.text((x + 4, y + t.height + 8), label, font=font(20), fill=DIM)
        x += t.width + 18

    cap = ("296,691 verts / 591,559 faces  ·  head 192,184 v at 0.39 mm edges  ·  "
           "hair 91,182 v fused at 2.0 mm  ·  shoulders 8,962 v  ·  471 mm overall (324 mm figure)")
    cap2 = ("blocked in, not finished: eyes read as rings, lips and lids are soft, "
            "the shoulder surface creases, the hair over the shoulders reads as rope")
    ty = H - 132
    for i, line in enumerate((cap, cap2)):
        d.text((pad, ty + i * 34), line, font=font(19),
               fill=INK if i == 0 else DIM)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(OUT)
    print(f"wrote {OUT} ({sheet.width}x{sheet.height})")


if __name__ == "__main__":
    main()
