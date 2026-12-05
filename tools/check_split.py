"""Check that a split index answers exactly like the whole one.

    python tools/check_split.py

Builds the 30k-row demo index, runs queries on the whole files, then splits
every index file (aligned, and at odd offsets so reads cross parts) and
checks that ids, bytes_read and dist_bytes are identical.
"""
import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import vec_db as V  # noqa: E402
from split_index import split_file  # noqa: E402

WIDTHS = (136, 216, 360, 1000, 2400, 9000, 22000)


def split_odd(path, step):
    # parts at a size that is not a multiple of any record size
    data = open(path, "rb").read()
    for i in range(0, -(-len(data) // step)):
        with open(f"{path}{V.PART_SUFFIX}{i:03d}", "wb") as f:
            f.write(data[i * step:(i + 1) * step])
    os.remove(path)


def run(db, queries):
    return [db.retrieve(queries, w, 10) for w in WIDTHS]


def main():
    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "demo_db.dat")
        centers = rng.standard_normal((60, V.DIMENSION))
        rows = centers[rng.integers(0, 60, 30_000)] + 0.3 * rng.standard_normal((30_000, V.DIMENSION))
        rows = (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)
        rows.tofile(path)
        queries = (centers[rng.integers(0, 60, 40)] + 0.3 * rng.standard_normal((40, V.DIMENSION))).astype(np.float32)

        V.VecDB(database_file_path=path, new_db=True)
        index = os.path.join(tmp, "demo_db_index")
        whole = run(V.VecDB(database_file_path=path, new_db=False), queries)

        for label, splitter in (("aligned", lambda p: split_file(p, 100_000)),
                                ("odd", lambda p: split_odd(p, 9_973))):
            copy = os.path.join(tmp, f"split_{label}")
            shutil.copytree(index, copy)
            for name in os.listdir(copy):
                p = os.path.join(copy, name)
                if os.path.getsize(p) > 20_000:
                    splitter(p)
            parts = sum(V.PART_SUFFIX in n for n in os.listdir(copy))
            assert V.index_is_complete(copy, 30_000), label
            got = run(V.VecDB(database_file_path=path, index_file_path=copy, new_db=False), queries)
            assert got == whole, f"{label}: results or counters differ"
            print(f"{label}: {parts} part files, all {len(WIDTHS)} widths identical")

        # index found one folder deeper and in <repo>/index style locations
        nested = os.path.join(tmp, "demo_db_index_dl", "demo_db_index")
        shutil.move(index, nested)
        os.rename(os.path.join(tmp, "demo_db_index_dl"), os.path.join(tmp, "demo_db_index"))
        got = run(V.VecDB(database_file_path=path), queries)
        assert got == whole, "nested folder: results differ"
        print("nested folder: found, identical (no rebuild with new_db=True)")


if __name__ == "__main__":
    main()
