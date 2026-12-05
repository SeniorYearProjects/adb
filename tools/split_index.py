"""Split index files over the Git LFS size limit into parts.

    python tools/split_index.py index/

A file bigger than --max-bytes becomes <name>.part000, <name>.part001, ...
of equal size (the last one may be shorter) and the original is removed.
Part sizes are multiples of 4096, so no 128-byte neighbour slot or 64-byte
row crosses a part boundary. vec_db.DiskReader reads the parts as one file.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from vec_db import PART_SUFFIX  # noqa: E402

ALIGN = 4096
BLOCK = 64 * 1024 * 1024


def split_file(path, max_bytes):
    size = os.path.getsize(path)
    count = -(-size // max_bytes)
    part = -(-size // count)
    part = -(-part // ALIGN) * ALIGN
    names = []
    with open(path, "rb") as src:
        for i in range(count):
            name = f"{path}{PART_SUFFIX}{i:03d}"
            left = min(part, size - i * part)
            with open(name, "wb") as dst:
                while left > 0:
                    block = src.read(min(BLOCK, left))
                    if not block:
                        raise IOError(f"short read from {path}")
                    dst.write(block)
                    left -= len(block)
            names.append(name)
    if sum(os.path.getsize(n) for n in names) != size:
        raise IOError(f"parts of {path} do not add up to {size} bytes")
    os.remove(path)
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("index_dir")
    parser.add_argument("--max-bytes", type=int, default=1_500_000_000,
                        help="largest file kept whole (GitHub LFS allows 2 GB)")
    args = parser.parse_args()
    for name in sorted(os.listdir(args.index_dir)):
        path = os.path.join(args.index_dir, name)
        if os.path.isfile(path) and PART_SUFFIX not in name and os.path.getsize(path) > args.max_bytes:
            names = split_file(path, args.max_bytes)
            print(f"{name}: {len(names)} parts of {os.path.getsize(names[0]):,} bytes")


if __name__ == "__main__":
    main()
