"""Fresh parallel build on the AWS box, optionally shuts the instance down
at the end (also when it fails).

    python3 tools/build_aws_index.py --database ... --index ... --workers 12 --shutdown
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_index as parallel  # noqa: E402
from common import EXPECTED_HASH, ROWS, sha256, now, save_json, check_inputs, check_index, smoke_queries  # noqa: E402

V = parallel.vec_db


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True, type=Path)
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--shutdown", action="store_true")
    args = parser.parse_args()
    status = args.index.parent / "build-status.json"
    status.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    record = {"state": "verifying_database", "database": str(args.database), "index": str(args.index),
              "workers": args.workers, "started_at": now()}

    def save():
        record["updated_at"] = now()
        record["elapsed_seconds"] = round(time.monotonic() - started, 1)
        save_json(status, record)

    def log(message):
        print(message, flush=True)
        record["last_message"] = message
        save()

    def wrap(fn, threads, name):
        # BLAS threads per stage + note which stage we're in
        inner = parallel.with_blas_threads(fn, threads)

        def run(*stage_args, **stage_kwargs):
            record["stage"] = name.removeprefix("stage_")
            stage_args[3](f"{record['stage']}: starting")
            return inner(*stage_args, **stage_kwargs)
        return run

    save()
    try:
        if args.database.stat().st_size != ROWS * V.ROW_BYTES or sha256(args.database) != EXPECTED_HASH:
            raise RuntimeError("database size or sha256 doesn't match the original")
        params = {"threads": args.workers, "knn_chunk": 65536, "chunk_rows": 2048,
                  "reverse_range_rows": 1_000_000}
        source = Path(V.__file__).resolve()
        models = {name: sha256(source.parent / name) for name in (V.STOP_MODEL_FILE, V.NARROW_STOP_FILE)}
        check_inputs(args.index.parent / "build-inputs.json",
                     {"database_sha256": EXPECTED_HASH, "params": params,
                      "source_sha256": sha256(source), "models": models})
        parallel.CORES = args.workers
        parallel.patch_vec_db(wrap)
        if args.index.exists():
            raise RuntimeError("output index folder already exists, not replacing it")
        record["state"] = "building"
        log("database ok, starting a fresh parallel build")
        V.build_index(str(args.database), str(args.index), params=params, log=log)
        record["state"] = "validating"
        save()
        check_index(V, args.index, models)
        record["smoke_queries"] = smoke_queries(V, args.database, args.index)
        record["state"] = "complete"
        record["index_bytes"] = sum(p.stat().st_size for p in args.index.iterdir() if p.is_file())
        save()
        print(record, flush=True)
    except BaseException as error:
        record.update(state="failed", error=f"{type(error).__name__}: {error}")
        save()
        raise
    finally:
        if args.shutdown:
            os.sync()
            subprocess.run(["sudo", "shutdown", "-h", "now"], check=False)


if __name__ == "__main__":
    main()
