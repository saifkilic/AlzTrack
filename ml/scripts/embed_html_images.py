"""Inline every local <img src="..."> as a data URI, making a report HTML self-contained.

The preview panel serves a single HTML file and cannot fetch sibling images, so reports that
reference local PNGs must embed them. Run in place:

    python ml/scripts/embed_html_images.py ml/reports/project_atlas.html

Re-running is safe: images already embedded as data: URIs are left alone. Keep this script as the
last step after regenerating any figure referenced by a report.
"""
from __future__ import annotations

import base64
import mimetypes
import re
import sys
from pathlib import Path

IMG_SRC = re.compile(r'src="([^"]+)"')


def embed(path: Path) -> tuple[int, list[str]]:
    text = path.read_text(encoding="utf-8")
    embedded, missing = 0, []

    def replace(match: re.Match[str]) -> str:
        nonlocal embedded
        src = match.group(1)
        if src.startswith(("data:", "http://", "https://")):
            return match.group(0)
        image = (path.parent / src).resolve()
        if not image.exists():
            missing.append(src)
            return match.group(0)
        mime = mimetypes.guess_type(image.name)[0] or "image/png"
        payload = base64.b64encode(image.read_bytes()).decode("ascii")
        embedded += 1
        return f'src="data:{mime};base64,{payload}"'

    path.write_text(IMG_SRC.sub(replace, text), encoding="utf-8")
    return embedded, missing


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: embed_html_images.py <report.html>", file=sys.stderr)
        return 2
    target = Path(argv[1])
    if not target.exists():
        print(f"no such file: {target}", file=sys.stderr)
        return 1
    embedded, missing = embed(target)
    print(f"embedded {embedded} image(s) into {target}")
    for name in missing:
        print(f"  missing: {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
