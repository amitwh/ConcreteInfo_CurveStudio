#!/usr/bin/env python3
"""Rebuild the report/brochure TTFs in public/fonts/report from full fonts.

Why: the TTFs shipped before December 2026 were converted from fontsource's
*latin* WOFF2 subsets, which exclude the Greek and math codepoints scientific
copy needs. The brochure's equations print U+2212 (minus), U+03BC (mu),
U+03C3 (sigma) and U+2080 (subscript zero), and the fit report embeds the same
faces for user equations — so both PDFs showed substituted glyphs.

This script instances the official variable fonts at the weights we embed and
subsets them to a charset that covers Latin, Greek, Cyrillic, punctuation,
super/subscripts, currency (including the rupee sign), and the math/arrows/
shapes blocks a scientific report can need. Sources are pinned to exact
google/fonts commits so a rerun is reproducible:

  Inter            ofl/inter/Inter[opsz,wght].ttf
                   @ e1d6480102fed30739fead0faee463101f892c8f
  JetBrains Mono   ofl/jetbrainsmono/JetBrainsMono[wght].ttf
                   @ 2e05c1cf00a6e4f40a4b931600a90881c26e15cd

Both families are SIL OFL; the licence texts already sit next to the outputs
(OFL-Inter.txt, OFL-JetBrainsMono.txt) and the subsetter keeps the full name
table, so the OFL reserved names survive.

Usage:
  python3 build_report_fonts.py [--inter SRC] [--jbmono SRC] [--out DIR]

SRC defaults to the pinned URLs above (downloading with urllib); pass local
paths to reuse downloaded copies. DIR defaults to this app's
public/fonts/report. Requires fontTools (pip install fonttools).
"""

from __future__ import annotations

import argparse
import io
import sys
import urllib.request
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

INTER_URL = (
    "https://raw.githubusercontent.com/google/fonts/"
    "e1d6480102fed30739fead0faee463101f892c8f/ofl/inter/Inter%5Bopsz%2Cwght%5D.ttf"
)
JBMONO_URL = (
    "https://raw.githubusercontent.com/google/fonts/"
    "2e05c1cf00a6e4f40a4b931600a90881c26e15cd/ofl/jetbrainsmono/JetBrainsMono%5Bwght%5D.ttf"
)

# The codepoints a scientific report or the brochure's copy can reach. Blocks:
# basic + Latin-1 + Latin Extended A/B, combining marks, Greek, Cyrillic,
# Latin Extended Additional (Vietnamese), general punctuation, super/subscripts,
# currency (₹ U+20B9 included), letterlike symbols, number forms, arrows,
# mathematical operators, misc technical (⌀ diameter), geometric shapes.
CHARSET = (
    "U+0020-007E,"
    "U+00A0-00FF,"
    "U+0100-024F,"
    "U+0300-036F,"
    "U+0370-03FF,"
    "U+0400-04FF,"
    "U+1E00-1EFF,"
    "U+2000-206F,"
    "U+2070-209F,"
    "U+20A0-20BF,"
    "U+2100-214F,"
    "U+2150-218F,"
    "U+2190-21FF,"
    "U+2200-22FF,"
    "U+2300-23FF,"
    "U+25A0-25FF"
)

# Every face the report/brochure font modules register, with the variable-axis
# pins that produce it. Inter's optical size is pinned to 14 (the text cut).
INTER_FACES = [
    ("Inter-Regular.ttf", {"opsz": 14.0, "wght": 400.0}),
    ("Inter-SemiBold.ttf", {"opsz": 14.0, "wght": 600.0}),
    ("Inter-Bold.ttf", {"opsz": 14.0, "wght": 700.0}),
]
JBMONO_FACES = [("JetBrainsMono-Regular.ttf", {"wght": 400.0})]

# The codepoints that motivated the rebuild; checked in every output face.
MUST_COVER = [0x2212, 0x03BC, 0x03C3, 0x2080]  # − μ σ ₀


def read_bytes(path_or_url: str) -> bytes:
    local = Path(path_or_url)
    if local.exists():
        return local.read_bytes()
    with urllib.request.urlopen(path_or_url) as response:  # noqa: S310 - pinned URLs
        return response.read()


def parse_charset(charset: str) -> set[int]:
    """Expand 'U+0020-007E,U+00B7,…' into a set of codepoints."""
    codepoints: set[int] = set()
    for part in charset.split(","):
        part = part.strip()
        if not part:
            continue
        first, dash, last = part[2:].partition("-")
        if dash:
            codepoints.update(range(int(first, 16), int(last, 16) + 1))
        else:
            codepoints.add(int(first, 16))
    return codepoints


def build_face(source_bytes: bytes, axes: dict[str, float], out_path: Path) -> None:
    """Instance the variable font at the pinned axes, then subset to CHARSET.

    A fresh TTFont is opened from the same bytes for every face because both
    instancing and subsetting mutate the font in place.
    """
    font = TTFont(io.BytesIO(source_bytes))
    instantiateVariableFont(font, axes, inplace=True)

    args = subset.Options()
    args.layout_features = ["*"]
    # Keep every name record (0-31): the OFL requires the licence fields to
    # travel with the font, and the defaults keep only 0-6.
    args.name_IDs = list(range(32))
    subsetter = subset.Subsetter(options=args)
    subsetter.populate(unicodes=parse_charset(CHARSET))
    subsetter.subset(font)
    font.save(out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inter", default=INTER_URL)
    parser.add_argument("--jbmono", default=JBMONO_URL)
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parents[1] / "public" / "fonts" / "report"),
    )
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    inter_bytes = read_bytes(args.inter)
    jbmono_bytes = read_bytes(args.jbmono)
    failed = False

    for name, axes in INTER_FACES + JBMONO_FACES:
        source = inter_bytes if name.startswith("Inter") else jbmono_bytes
        out_path = out_dir / name
        build_face(source, axes, out_path)

        font = TTFont(out_path)
        cmap = font.getBestCmap() or {}
        missing = [f"U+{cp:04X}" for cp in MUST_COVER if cp not in cmap]
        if missing:
            failed = True
        size_kb = out_path.stat().st_size // 1024
        print(
            f"{name}: {font['maxp'].numGlyphs} glyphs, {size_kb} KiB, "
            f"must-cover {'OK' if not missing else 'MISSING ' + ','.join(missing)}"
        )

    if failed:
        print("FAIL: a face is missing required codepoints", file=sys.stderr)
        return 1
    print(f"wrote {len(INTER_FACES) + len(JBMONO_FACES)} faces to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
