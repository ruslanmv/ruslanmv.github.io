#!/usr/bin/env python3
"""Make small WebP thumbnails for the post cards.

The blog list, the homepage and the category pages show one card per post.
Each card used to load the post's full-size teaser image (often 1 MB or more),
so /blog downloaded more than 50 MB. This script writes a 720 px wide WebP copy
of every teaser to assets/images/thumbs/ and lists them in
_data/teaser_thumbs.yml. _includes/archive-single.html uses the thumbnail when
one is listed and falls back to the original image otherwise.

Run it again after adding posts:

    python3 scripts/make_teaser_thumbs.py

Only new or changed images are processed. Needs Pillow (pip install pillow).
"""
from __future__ import annotations

import pathlib
import re
import sys
from urllib.parse import quote, unquote

from PIL import Image, ImageOps

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "assets" / "images" / "thumbs"
DATA_FILE = ROOT / "_data" / "teaser_thumbs.yml"
WIDTH = 720
QUALITY = 72
SOURCES = ["_posts", "_pages"]
TEASER = re.compile(r"^\s+teaser\s*:\s*[\"']?([^\"'\n#]+?)[\"']?\s*$", re.M)


def key_for(path: str) -> str | None:
    """Normalise a teaser path the same way archive-single.html does."""
    path = path.strip()
    if not path or "://" in path:
        return None
    path = path.replace("../", "").replace("./", "").lstrip("/")
    return path


def teasers() -> set[str]:
    found: set[str] = set()
    site_teaser = re.search(r"^teaser\s*:\s*[\"']?([^\"'\n#]+?)[\"']?\s*$",
                            (ROOT / "_config.yml").read_text(encoding="utf-8"), re.M)
    if site_teaser:
        found.add(site_teaser.group(1))
    for folder in SOURCES:
        for f in (ROOT / folder).rglob("*"):
            if f.suffix.lower() not in {".md", ".markdown", ".html"}:
                continue
            text = f.read_text(encoding="utf-8", errors="ignore")
            parts = text.split("---", 2)
            if len(parts) < 3:
                continue
            found.update(m.group(1) for m in TEASER.finditer(parts[1]))
    return found


def make(src: pathlib.Path, dst: pathlib.Path) -> None:
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode not in ("RGB", "RGBA"):
            im = im.convert("RGBA" if "transparency" in im.info else "RGB")
        if im.width > WIDTH:
            im = im.resize((WIDTH, round(im.height * WIDTH / im.width)), Image.LANCZOS)
        dst.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst, "WEBP", quality=QUALITY, method=6)


def main() -> int:
    mapping: dict[str, str] = {}
    made = skipped = missing = 0
    for raw in sorted(teasers()):
        key = key_for(raw)
        if key is None:
            continue
        src = ROOT / unquote(key)
        if not src.is_file():
            missing += 1
            print(f"missing: {raw}", file=sys.stderr)
            continue
        rel = pathlib.Path(unquote(key))
        if rel.parts[:2] == ("assets", "images"):
            rel = pathlib.Path(*rel.parts[2:])
        dst = OUT_DIR / rel.with_suffix(".webp")
        if not dst.is_file() or dst.stat().st_mtime < src.stat().st_mtime:
            try:
                make(src, dst)
                made += 1
            except Exception as exc:  # a broken image keeps its original
                print(f"skipped {raw}: {exc}", file=sys.stderr)
                continue
        else:
            skipped += 1
        if dst.stat().st_size >= src.stat().st_size:
            dst.unlink()  # the original is already small; keep using it
            continue
        mapping[key] = quote("/" + dst.relative_to(ROOT).as_posix())

    lines = ["# Written by scripts/make_teaser_thumbs.py. Do not edit by hand.",
             "# Teaser image (without leading /, ./ or ../) -> small WebP thumbnail."]
    lines += [f'"{k}": "{v}"' for k, v in sorted(mapping.items())]
    DATA_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(mapping)} thumbnails listed ({made} made, {skipped} up to date, {missing} missing)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
