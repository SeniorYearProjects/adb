"""Build the 20M index on the laptop with small batches (low memory) and a
status file. Run from the repo root:

    .venv/bin/python -u tools/build_local_index.py > data/index-build.log 2>&1
"""
import os
import resource
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from threadpoolctl import threadpool_limits  # noqa: E402
import vec_db as V  # noqa: E402
from common import EXPECTED_HASH, ROWS, sha256, now, save_json, check_inputs, check_index, smoke_queries  # noqa: E402

DATA = ROOT / "data"
DATABASE = DATA / "OpenSubtitles_en_20M_emb_64.dat"
INDEX = DATABASE.with_name(DATABASE.stem + "_index")
STATUS = DATA / "index-build-status.json"
PARAMS = {"threads": 1, "knn_chunk": 16384, "chunk_rows": 512, "reverse_range_rows": 500000}


def main():
    started = time.monotonic()
    record = {"state": "verifying_database", "pid": os.getpid(), "database": str(DATABASE),
              "index": str(INDEX), "params": PARAMS, "blas_threads": 4, "started_at": now()}

    def save():
        record["updated_at"] = now()
        record["elapsed_seconds"] = round(time.monotonic() - started, 1)
        save_json(STATUS, record)

    def log(message):
        print(message, flush=True)
        record["last_message"] = message
        save()

    save()
    try:
        if DATABASE.stat().st_size != ROWS * V.ROW_BYTES or sha256(DATABASE) != EXPECTED_HASH:
            raise RuntimeError("database size or sha256 doesn't match the original")
        models = {name: sha256(ROOT / name) for name in (V.STOP_MODEL_FILE, V.NARROW_STOP_FILE)}
        check_inputs(DATA / "index-build-inputs.json",
                     {"database_sha256": EXPECTED_HASH, "params": PARAMS,
                      "source_sha256": sha256(ROOT / "vec_db.py"), "models": models})
        record["state"] = "building"
        log("database ok, starting the local build")
        with threadpool_limits(limits=4, user_api="blas"):
            if not INDEX.exists():
                V.build_index(str(DATABASE), str(INDEX), params=PARAMS, log=log)
            record["state"] = "validating_index"
            save()
            check_index(V, INDEX, models)
            record["smoke_queries"] = smoke_queries(V, DATABASE, INDEX)
        record["state"] = "complete"
        record["index_bytes"] = sum(f.stat().st_size for f in INDEX.iterdir() if f.is_file())
        record["peak_rss_mib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
        save()
        print(record, flush=True)
    except BaseException as error:
        record.update(state="failed", error=f"{type(error).__name__}: {error}")
        save()
        raise


if __name__ == "__main__":
    main()
