"""Independent, generated-only C131 positions storage preflight."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import stat
import tempfile
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

BLOCK = 65536
GIB = 2**30
META = 16384
VOLUME = Path("/private/tmp").resolve()
LAYOUT = ("standard", "standard", "standard", "fullraw") + ("primary",) * 7


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def free(path):
    item = os.statvfs(path)
    return item.f_bavail * item.f_frsize


def check_capacity(charged, estimate, available, pending, full):
    require(charged + META + estimate <= GIB, "role budget")
    require(available >= GIB + pending + META + full, "volume reserve")


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def clone(source, target):
    require(not os.path.lexists(target), "clone target already exists")
    library = ctypes.CDLL(None, use_errno=True)
    require(hasattr(library, "clonefile"), "clonefile unavailable")
    call = library.clonefile
    call.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
    call.restype = ctypes.c_int
    if call(os.fsencode(source), os.fsencode(target), 0):
        error = ctypes.get_errno()
        raise OSError(error, f"clonefile: {os.strerror(error)}")


def identity(path, fd):
    item = path.lstat()
    require(stat.S_ISREG(item.st_mode) and item.st_nlink == 1
            and os.path.samestat(item, os.fstat(fd)), "unsafe path or changed inode")
    return item


def checked_read(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        first = identity(path, fd)
        raw = stream.read()
        last = identity(path, fd)
        require(first.st_size == last.st_size == len(raw)
                and first.st_mtime_ns == last.st_mtime_ns, "changed source")
    return raw, last


def patch_offsets(old, raw):
    offsets = {start for start in range(0, len(raw), BLOCK)
               if old[start:start + BLOCK] != raw[start:start + BLOCK]}
    if len(raw) < len(old):
        offsets.add(len(raw) // BLOCK * BLOCK)
    return sorted(offsets)


def write(target, raw, prior, old, offsets, source_identity):
    flags = os.O_WRONLY | os.O_NOFOLLOW
    if prior is None:
        fd = os.open(target, flags | os.O_CREAT | os.O_EXCL, 0o600)
    else:
        clone(prior, target)
        cloned, target_identity = checked_read(target)
        require(not os.path.samestat(target_identity, source_identity)
                and cloned == old, "incorrect clone")
        fd = os.open(target, flags)
    try:
        current = identity(target, fd)
        if prior is None:
            require(os.write(fd, raw) == len(raw), "short ordinary write")
        else:
            require(os.path.samestat(current, target_identity), "changed clone")
            for offset in offsets:
                chunk = raw[offset:offset + BLOCK]
                if chunk:
                    require(os.pwrite(fd, chunk, offset) == len(chunk), "short patch")
            os.ftruncate(fd, len(raw))
        os.fsync(fd)
        identity(target, fd)
    finally:
        os.close(fd)
    sync_dir(target.parent)
    require(sha(checked_read(target)[0]) == sha(raw), "target SHA mismatch")
    if prior is not None:
        saved, after = checked_read(prior)
        require(os.path.samestat(after, source_identity) and sha(saved) == sha(old),
                "source changed")


class Role:
    def __init__(self, path, pending, emit):
        self.path = path
        self.pending = pending
        self.emit = emit
        self.last = free(path.parent)
        self.observed = 0
        self.estimate = META
        self.logical = 0
        self.rounded = 0
        self.sources = {}
        check_capacity(self.estimate, 0, self.last, pending, 0)
        path.mkdir(mode=0o700)
        sync_dir(path.parent)
        self.measure()

    def measure(self):
        available = free(self.path)
        self.observed += max(0, self.last - available)
        self.last = available

    @property
    def charged(self):
        return max(self.estimate, self.observed)

    def publish(self, name, raw, schema, rows):
        target = self.path / name
        key = (sha(raw[:BLOCK]), schema)
        origin = self.sources.get(key)
        unit = os.statvfs(self.path).f_frsize
        full = (len(raw) + unit - 1) // unit * unit
        prior, old, source_identity, offsets = None, None, None, []
        cost = full
        if origin is not None:
            prior, expected = origin
            old, source_identity = checked_read(prior)
            require(sha(old) == expected, "source SHA mismatch")
            offsets = patch_offsets(old, raw)
            cost = len(offsets) * BLOCK
        self.measure()
        details = dict(role=self.path.name, file=name, rows=rows, logical=len(raw),
                       rounded=full, estimate=cost, sha=sha(raw), prefix=key[0],
                       schema=schema, source=prior.name if prior else None,
                       available=self.last, charged=self.charged)
        self.emit("PLAN", **details)
        check_capacity(self.charged, cost, self.last, self.pending, full)
        write(target, raw, prior, old, offsets, source_identity)
        self.estimate += META + cost
        self.logical += len(raw)
        self.rounded += full
        self.measure()
        require(self.charged <= GIB, "observed role budget")
        require(self.last >= GIB + self.pending, "observed volume reserve")
        self.sources.setdefault(key, (target, details["sha"]))
        self.emit("FILE", role=self.path.name, file=name, charged=self.charged,
                  observed=self.observed, available=self.last)

    def proof(self):
        return dict(role=self.path.name, logical=self.logical, no_clone=self.rounded,
                    estimate=self.estimate, observed=self.observed, charged=self.charged)


def positions(days, profile, seed):
    calendar = pd.bdate_range("2014-01-01", periods=days).values
    bars = 54 * days
    idx = np.arange(17 * bars)
    bar = idx % bars
    day = calendar[bar // 54]
    minute = (600 + bar % 54 * 10).astype("int32")
    stamp = day + minute.astype("timedelta64[m]")
    ticker = np.array([f"S{i}" for i in range(17)], object)[idx // bars]
    frame = dict(ticker=ticker, bar=bar, vremya=stamp, den=day)
    for field in ("open", "high", "low", "close", "volume", "div"):
        rng = np.random.default_rng(int(sha(field.encode())[:8], 16))
        frame[field] = rng.random(len(idx)) + {"open": 2, "high": 3, "close": 2}.get(field, 1)
    frame.update(zapret_div=idx % 301 == 0, i_setki=bar, i_dnya=bar // 54)
    if profile == "fullraw":
        frame.update(minute=minute, decision_time=stamp + np.timedelta64(10, "m"))
    if profile == "primary":
        frame.update(decision_time=stamp + np.timedelta64(10, "m"))
    frame["position"] = np.random.default_rng(seed).integers(2, size=len(idx)).astype(float)
    return pd.DataFrame(frame, copy=False)


def serialize(frame):
    raw = frame.to_parquet(index=False, engine="pyarrow", compression="zstd",
                           compression_level=5, row_group_size=len(frame))
    import pyarrow as pa
    book = pq.ParquetFile(pa.BufferReader(raw))
    schema = tuple(zip(frame.columns, map(str, frame.dtypes)))
    require(book.num_row_groups == 1 and book.metadata.num_rows == len(frame)
            and book.schema_arrow.equals(pa.Schema.from_pandas(frame, preserve_index=False)),
            "Parquet schema, row count or group mismatch")
    return raw, schema


def probe(root, emit):
    role = Role(root / "probe", 2 * GIB, emit)
    first = b"A" * (2 * BLOCK + 17)
    second = first[:BLOCK] + b"B" * (BLOCK + 2)
    role.publish("first.bin", first, (), 0)
    role.publish("second.bin", second, (), 0)
    role.estimate = GIB
    try:
        role.publish("over-limit.bin", second, (), 0)
    except RuntimeError as err:
        require(str(err) == "role budget" and not (role.path / "over-limit.bin").exists(),
                "unexpected negative control")
        emit("GUARD_PASS", reason=str(err))
    else:
        raise RuntimeError("negative control permitted a write")
    shutil.rmtree(role.path)
    sync_dir(root)


def run(days, output):
    start = time.monotonic()
    report = output.open("x", encoding="utf-8")
    root = None
    status = 1

    def emit(event, **details):
        report.write(json.dumps(dict(event=event, **details), ensure_ascii=False) + "\n")
        report.flush()
        os.fsync(report.fileno())

    with report:
        try:
            emit("START", days=days, expected_rows=17 * 54 * days, roles=2,
                 files_per_role=len(LAYOUT), source=sha(Path(__file__).read_bytes()),
                 volume=str(VOLUME), reserve=GIB, role_limit=GIB)
            require(free(VOLUME) >= 3 * GIB + 3 * META, "initial volume reserve")
            root = Path(tempfile.mkdtemp(prefix="c131-positions-", dir=VOLUME))
            emit("WORKSPACE", path=str(root))
            probe(root, emit)
            for i, name in enumerate(("author", "independent")):
                role = Role(root / name, GIB if i == 0 else 0, emit)
                for j, profile in enumerate(LAYOUT):
                    frame = positions(days, profile, 13100 + j + 100 * i)
                    raw, schema = serialize(frame)
                    role.publish(f"{j:02}-{profile}.parquet", raw, schema, len(frame))
                    del raw, frame
                emit("ROLE_DONE", **role.proof())
            status = 0
            emit("POSITIONS_PASS", elapsed=time.monotonic() - start,
                 peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        except (Exception, KeyboardInterrupt) as err:
            emit("STOP", reason=repr(err), elapsed=time.monotonic() - start,
                 retained=str(root) if root else None,
                 peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        finally:
            if status == 0 and root:
                shutil.rmtree(root)
                sync_dir(VOLUME)
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="2088 synthetic business dates")
    parser.add_argument("proof", type=Path, help="new JSONL file in the preflight directory")
    args = parser.parse_args()
    require(args.proof.resolve().parent == Path(__file__).resolve().parent
            and args.proof.suffix == ".jsonl", "proof path outside the preflight directory")
    raise SystemExit(run(2088 if args.full else 10, args.proof))
