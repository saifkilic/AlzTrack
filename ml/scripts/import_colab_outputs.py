"""Import FastSurfer outputs downloaded from Colab into the project.

    ml/.venv311/Scripts/python.exe ml/scripts/import_colab_outputs.py <fastsurfer_outputs.zip>

Unpacks to ml/data/processed/fastsurfer/<subject>/ (segmentation, orig.mgz, roi_overlay.png),
refusing any archive member that would escape that directory. Re-run
ml/scripts/make_results_gallery.py afterwards: the gallery uses real overlays when they exist
and only falls back to the synthetic phantom when none do.
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path, PurePosixPath

TARGET = Path(__file__).resolve().parents[1] / "data" / "processed" / "fastsurfer"


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__.strip().splitlines()[2], file=sys.stderr)
        return 2
    archive = Path(argv[1])
    if not archive.exists():
        print(f"no such file: {archive}", file=sys.stderr)
        return 1

    TARGET.mkdir(parents=True, exist_ok=True)
    written = 0
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            name = PurePosixPath(member.filename)
            if name.is_absolute() or ".." in name.parts:
                raise SystemExit(f"refusing unsafe archive member: {member.filename}")
            dest = TARGET.joinpath(*name.parts)
            if member.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, dest.open("wb") as out:
                out.write(src.read())
            written += 1

    overlays = sorted(TARGET.glob("*/roi_overlay.png"))
    segs = sorted(TARGET.glob("*/mri/aparc.DKTatlas+aseg.deep*.mgz"))
    print(f"unpacked {written} files into {TARGET}")
    print(f"  {len(segs)} segmentation(s), {len(overlays)} overlay(s)")
    for path in overlays:
        print(f"  overlay: {path.relative_to(TARGET.parents[2])}")
    if overlays:
        print("now run: ml/.venv311/Scripts/python.exe ml/scripts/make_results_gallery.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
