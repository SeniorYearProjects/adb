"""
Where the index is on disk, whether it is complete, and DiskReader: the
only way a query reads the disk (it counts every byte).
"""

import os
from bisect import bisect_right

import numpy as np

from .config import (ADJ_SLOTS_FILE, ADJ_SLOT_BYTES, HEADER_FIELDS, HEADER_FILE, ID_MAP_FILE, INDEX_MAGIC,
                     INT8_FILE, INT8_RESIDUAL_FILE, LFS_POINTER, META_FILE, NAV_CODES_FILE, PART_SUFFIX, REPO_DIR,
                     REPO_INDEX_DIR, RESIDUAL_BYTES, RESIDUAL_FILE, SMALL_STOP_FILE)


# ----------------------------------------------------------------------
# Finding the index
# ----------------------------------------------------------------------
def index_candidates(db_path, index_path=None):
    # Where the index may be: the given path, next to the database, or in the
    # repo next to this file (Git LFS), each also one folder deeper (a
    # downloaded folder often ends up inside a folder of the same name).
    name = os.path.basename(os.path.splitext(db_path)[0]) + "_index"
    here = REPO_DIR
    roots = [os.path.splitext(db_path)[0] + "_index",
             os.path.join(here, REPO_INDEX_DIR), os.path.join(here, name),
             os.path.join(os.getcwd(), REPO_INDEX_DIR), os.path.join(os.getcwd(), name)]
    if index_path:
        roots.insert(0, index_path)
    folders = []
    for root in roots:
        for folder in (root, os.path.join(root, name)):
            if folder not in folders:
                folders.append(folder)
    return folders


def index_is_complete(index_dir, num_records):
    try:
        with open(os.path.join(index_dir, HEADER_FILE), "rb") as f:
            raw = f.read(HEADER_FIELDS * 4)
    except FileNotFoundError:
        return False
    if raw.startswith(LFS_POINTER):
        raise RuntimeError(f"{index_dir} holds Git LFS pointers, not the index files. "
                           f"Run `git lfs install && git lfs pull` in the repo.")
    fields = np.frombuffer(raw, dtype=np.int32)
    if fields.size < HEADER_FIELDS or fields[0] != INDEX_MAGIC or fields[1] != num_records:
        return False
    dim = int(fields[2])
    nav_bytes = int(fields[4]) * int(fields[5]) // 8

    def size(name):
        return file_size(os.path.join(index_dir, name))

    try:
        checks = [
            size(ADJ_SLOTS_FILE) == num_records * ADJ_SLOT_BYTES,
            size(ID_MAP_FILE) == num_records * 4,
            size(INT8_FILE) == num_records * dim,
            size(INT8_RESIDUAL_FILE) == num_records * dim,
            size(NAV_CODES_FILE) == num_records * nav_bytes,
            size(RESIDUAL_FILE) == num_records * RESIDUAL_BYTES,
            size(META_FILE) > 1000,
            size(SMALL_STOP_FILE) > 4,
        ]
    except FileNotFoundError:
        return False
    return all(checks)


def part_names(path):
    names = []
    while os.path.exists(f"{path}{PART_SUFFIX}{len(names):03d}"):
        names.append(f"{path}{PART_SUFFIX}{len(names):03d}")
    return names


def file_size(path):
    # size of a file, or the summed size of its parts if it is split
    if os.path.exists(path):
        return os.path.getsize(path)
    names = part_names(path)
    if not names:
        raise FileNotFoundError(path)
    return sum(os.path.getsize(name) for name in names)


# ----------------------------------------------------------------------
# Disk reads (the only way a query touches the disk)
# ----------------------------------------------------------------------
if hasattr(os, "pread"):
    pread = os.pread
else:
    def pread(fd, nbytes, offset):
        # Windows has no os.pread: seek, then read the same bytes
        os.lseek(fd, offset, os.SEEK_SET)
        return os.read(fd, nbytes)


class DiskReader:
    """Counts every byte a query reads. Made per query and closed after it."""

    def __init__(self):
        self.bytes_read = 0
        self.files = {}

    def open(self, path):
        # (part start offsets, part fds, total size); a whole file is one part
        if path not in self.files:
            names = [path] if os.path.exists(path) else part_names(path)
            if not names:
                raise FileNotFoundError(path)
            starts, fds, size = [], [], 0
            for name in names:
                # O_BINARY only exists (and only matters) on Windows
                fd = os.open(name, os.O_RDONLY | getattr(os, "O_BINARY", 0))
                starts.append(size)
                fds.append(fd)
                size += os.fstat(fd).st_size
            self.files[path] = (starts, fds, size)
        return self.files[path]

    def fd(self, path):
        # the fd of a file that is not split, else None
        _, fds, _ = self.open(path)
        return fds[0] if len(fds) == 1 else None

    def pread(self, path, nbytes, offset):
        # pread on a split file; a read can cross from one part to the next
        starts, fds, size = self.open(path)
        i = bisect_right(starts, offset) - 1
        chunks = []
        while nbytes > 0 and 0 <= i < len(fds):
            end = starts[i + 1] if i + 1 < len(fds) else size
            chunk = pread(fds[i], min(nbytes, end - offset), offset - starts[i])
            if not chunk:
                break
            chunks.append(chunk)
            nbytes -= len(chunk)
            offset += len(chunk)
            if offset >= end:
                i += 1
        return b"".join(chunks)

    def read(self, path, nbytes, offset):
        fd = self.fd(path)
        if fd is not None:
            data = pread(fd, nbytes, offset)
        else:
            data = self.pread(path, nbytes, offset)
        if len(data) != nbytes:
            raise IOError(f"short read from {path} at offset {offset}")
        self.bytes_read += len(data)
        return data

    def read_at(self, path, nbytes, ids, stride, start=0):
        # nbytes at start + u * stride for every u in ids
        fd = self.fd(path)
        if fd is not None:
            data = b"".join([pread(fd, nbytes, start + u * stride) for u in ids])
        else:
            parts = []
            for u in ids:
                parts.append(self.pread(path, nbytes, start + u * stride))
            data = b"".join(parts)
        if len(data) != nbytes * len(ids):
            raise IOError(f"short read from {path}")
        self.bytes_read += len(data)
        return data

    def read_runs(self, path, runs, ids, stride):
        # for every u: each (start, length) run at start + u * stride
        fd = self.fd(path)
        if fd is not None:
            data = b"".join([pread(fd, length, start + u * stride) for u in ids for start, length in runs])
        else:
            parts = []
            for u in ids:
                for start, length in runs:
                    parts.append(self.pread(path, length, start + u * stride))
            data = b"".join(parts)
        total = 0
        for _, length in runs:
            total += length
        if len(data) != total * len(ids):
            raise IOError(f"short read from {path}")
        self.bytes_read += len(data)
        return data

    def read_file(self, path):
        return self.read(path, self.open(path)[2], 0)

    def close(self):
        for _, fds, _ in self.files.values():
            for fd in fds:
                os.close(fd)
        self.files = {}
