"""Save an uploaded file while enforcing the size cap.

Content-Length can be absent (chunked) or lie, so the limit is enforced again on
the bytes actually written. A partial file is removed on failure.
"""
from __future__ import annotations

from pathlib import Path

CHUNK_BYTES = 1024 * 1024


class UploadTooLarge(Exception):
    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max_bytes
        super().__init__(f"upload exceeds the {max_bytes} byte limit")


def save_upload(source, dest: Path, max_bytes: int, declared_size: int | None = None) -> int:
    """Copy a *synchronous* readable (`UploadFile.file`) to `dest`, returning bytes written.

    `declared_size` is FastAPI's `UploadFile.size` when it is known; it lets an
    oversized upload be refused before anything is read.
    """
    if declared_size is not None and declared_size > max_bytes:
        raise UploadTooLarge(max_bytes)

    dest.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    try:
        with dest.open("wb") as out:
            while chunk := source.read(CHUNK_BYTES):
                written += len(chunk)
                if written > max_bytes:
                    raise UploadTooLarge(max_bytes)
                out.write(chunk)
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    return written
