"""Small helpers shared by the build runners."""
import hashlib
import json
from datetime import datetime, timezone

# sha256 of the original 20M database (OpenSubtitles_en_20M_emb_64.dat)
EXPECTED_HASH = "0112f0ac8292ae7bea224ea7a46c928fcdc59beecb0056eb96d1c8d8e372e3df"
ROWS = 20_000_000


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, record):
    # write to a tmp file first so the status file is never half written
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(path)


def check_inputs(manifest, inputs):
    # refuse to resume a build that was started with other inputs
    if manifest.exists() and json.loads(manifest.read_text()) != inputs:
        raise RuntimeError("build inputs changed since the last run, not resuming")
    manifest.write_text(json.dumps(inputs, indent=2) + "\n")


def check_index(V, index, model_hashes):
    # completeness check (index_is_complete also reads header and meta sizes) + stop model copy check
    if not V.index_is_complete(str(index), ROWS):
        raise RuntimeError("index failed the completeness check")
    for name, digest in model_hashes.items():
        # the narrow stop model is not copied into the index, only its first 16 trees (stop_narrow_small.bin)
        if (index / name).exists() and sha256(index / name) != digest:
            raise RuntimeError(f"stop model copy differs: {name}")


def smoke_queries(V, database, index):
    # 3 database rows as queries at a wide setting
    db = V.VecDB(str(database), str(index), new_db=False)
    out = []
    for row in (100, 1_000_000, 19_000_000):
        ids, reads, comparisons = db.retrieve_one(db.get_one_row(row), 8192)
        if len(ids) != 10 or len(set(ids)) != 10 or not all(0 <= i < ROWS for i in ids):
            raise RuntimeError(f"bad result for row {row}")
        out.append({"query_row": row, "ids": ids, "contains_query_row": row in ids,
                    "bytes_read": reads, "dist_bytes": comparisons})
    return out
