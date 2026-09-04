"""Draw the Speazy app icon.

    uv run --with pillow py scripts/make_icon.py
    cd shell && npx tauri icon src-tauri/icons/source.png

The second command is what actually fills `shell/src-tauri/icons/`; this only
produces the 1024px source it works from.

Design constraints, in the order they decided things:

* **It has to survive 16px.** The tray is where this is seen most, and at that
  size anything with interior detail turns to mush. So: one silhouette, one
  colour, maximum contrast. No grille lines on the capsule, no wordmark, no
  gradient inside the glyph.
* **It has to work on a light and a dark taskbar.** A coloured tile with a
  white glyph does; a white glyph alone would vanish on light, and a dark one
  would vanish on dark.
* A microphone rather than something cleverer about "speakeasy". The name is
  already oblique; the icon should not be. Whatever a mic loses in wit it wins
  back by being read correctly the first time.

Drawn at 4x and downsampled, because PIL has no antialiased fills -- the arc
and the rounded ends would otherwise be visibly stepped.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

SIZE = 1024
SS = 4  # supersampling factor

# The blue already used for the primary button in the setup window, over a
# deeper shade of itself. Keeping the family means the icon and the UI look
# like one product rather than two.
TOP = (37, 99, 235)
BOTTOM = (29, 58, 138)
GLYPH = (255, 255, 255)


def rounded_tile(draw: ImageDraw.ImageDraw, n: int) -> None:
    """The tile, as a vertical gradient inside a rounded square."""
    radius = int(n * 0.225)  # roughly what Windows uses for app tiles
    mask = Image.new("L", (n, n), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, n - 1, n - 1), radius, fill=255)
    gradient = Image.new("RGB", (1, n))
    for y in range(n):
        t = y / (n - 1)
        gradient.putpixel(
            (0, y),
            tuple(round(TOP[i] + (BOTTOM[i] - TOP[i]) * t) for i in range(3)),
        )
    draw._image.paste(gradient.resize((n, n)), (0, 0), mask)


def microphone(draw: ImageDraw.ImageDraw, n: int) -> None:
    """Capsule, holder, stem, base. Proportions are eyeballed at 16px, not
    derived -- what matters is that the three parts stay separable when the
    gaps are less than a pixel wide."""
    u = n / 1024  # so the numbers below can be read as 1024-space

    # Everything sits 20 units above the geometric centre. The base is the
    # heaviest part, so centring by bounding box leaves the glyph looking low.
    y = -20 * u

    # Capsule. Fully rounded ends: radius is half the width.
    draw.rounded_rectangle(
        (382 * u, 205 * u + y, 642 * u, 600 * u + y), 130 * u, fill=GLYPH
    )

    # Holder: the lower half of a circle, drawn as a thick arc. Pushed out to
    # 268/756 rather than hugging the capsule -- at 16px the gap between the
    # two is well under a pixel, and if they touch the glyph fuses into a blob.
    # Widening it does not change how the icon reads at 128px and is the
    # difference between a microphone and a smudge in the tray.
    draw.arc(
        (268 * u, 330 * u + y, 756 * u, 790 * u + y),
        start=0,
        end=180,
        fill=GLYPH,
        width=int(58 * u),
    )

    # Stem, from the bottom of the arc down to the base.
    draw.rounded_rectangle(
        (485 * u, 752 * u + y, 539 * u, 838 * u + y), 12 * u, fill=GLYPH
    )

    # Base. Wide enough to balance the capsule; without it the glyph looks
    # like it is falling over.
    draw.rounded_rectangle(
        (388 * u, 814 * u + y, 636 * u, 872 * u + y), 29 * u, fill=GLYPH
    )


def main() -> int:
    n = SIZE * SS
    image = Image.new("RGB", (n, n), TOP)
    draw = ImageDraw.Draw(image)
    rounded_tile(draw, n)
    microphone(draw, n)

    # The tile is rounded, so the corners have to be transparent in the output.
    # Building the alpha separately (rather than drawing on RGBA) keeps the
    # gradient paste simple.
    alpha = Image.new("L", (n, n), 0)
    ImageDraw.Draw(alpha).rounded_rectangle(
        (0, 0, n - 1, n - 1), int(n * 0.225), fill=255
    )
    image.putalpha(alpha)

    out = Path(__file__).resolve().parents[1] / "shell" / "src-tauri" / "icons"
    out.mkdir(parents=True, exist_ok=True)
    target = out / "source.png"
    image.resize((SIZE, SIZE), Image.LANCZOS).save(target)
    print(f"-> {target}")

    # A quick look at what the tray actually gets. If the parts of the glyph
    # merge here, the design is wrong regardless of how the 1024 looks.
    for preview in (16, 32):
        small = image.resize((preview, preview), Image.LANCZOS)
        small.save(out / f"preview-{preview}.png")
        print(f"-> {out / f'preview-{preview}.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
