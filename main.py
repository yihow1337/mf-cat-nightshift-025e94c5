#!/usr/bin/env python3
"""make.fun entry: "A Cat Working the Night Shift at a Convenience Store".

The judged artwork lives in this repository as ``entry.png`` -- a single
1024x1024 PNG, painted by ``tools/render.py`` (Pillow + numpy) at 2048px and
downsampled with LANCZOS.  This program depends on the standard library only:
it copies the committed, pre-rendered PNG to the output directory verbatim, so
the bytes are identical on every run and no rendering happens at judge time.

Output: ``$MAKEFUN_OUTPUT_DIR/entry.png`` (falling back to ``/output``).
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, "entry.png")

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
MAX_BYTES = 1024 * 1024  # the gate's 1 MiB ceiling


def output_dir():
    """Where the gate looks for the image."""
    d = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    return d


def main():
    out_dir = output_dir()
    os.makedirs(out_dir, exist_ok=True)

    with open(SOURCE, "rb") as fh:
        data = fh.read()

    # Fail loudly rather than ship a broken file: the committed artwork must be
    # a real PNG and must fit inside the gate's 1 MiB ceiling.
    if not data.startswith(PNG_MAGIC):
        raise SystemExit("entry.png is not a valid PNG")
    if len(data) > MAX_BYTES:
        raise SystemExit("entry.png is %d bytes, over the 1 MiB gate" % len(data))

    dest = os.path.join(out_dir, "entry.png")
    # Write to a temporary sibling then rename, so the destination only ever
    # appears as the complete file (atomic on the same filesystem).
    tmp = dest + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, dest)

    print("wrote %s (%d bytes)" % (dest, len(data)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
