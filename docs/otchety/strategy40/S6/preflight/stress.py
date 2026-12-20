"""Measure and physically publish the exact 264-file inventory with expanded positions."""
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import tempfile
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from check import (BLOCK, GIB, META, VOLUME, Role, checked_read, free,
                   require, serialize, sha, sync_dir)
from wave import HERE, SOURCE


def read_proof(proof):
    records = [json.loads(line) for line in proof.read_text().splitlines()]
    require(records[0]["event"] == "START" and records[-1]["event"] == "PASS",
            "expected complete generated proof")
    root = Path(next(r["path"] for r in records if r["event"] == "WORKSPACE"))
    require(root.parent == VOLUME and root.name.startswith("c131-exact-wave-")
            and root.resolve(strict=True) == root, "untrusted fixture root")
    roles = [item for item in records if item["event"] == "ROLE"]
    require([r["role"] for r in roles] == ["author", "independent"], "two local roles")
    return root, roles


def positions_order(path):
    names = tuple("C131:" + key + "-S6" for key in "CTRL REF118 BASE LEFT RIGHT OLD DAY T".split())
    views = ("original_unmasked_standard", "original_cut_standard", "normalized_cut_standard",
             "normalized_cut_fullraw", "primary")
    return names.index(bytes.fromhex(path.parents[1].name.split("_")[1]).decode()), views.index(path.parent.name)


def entries(root, record):
    role = record["role"]
    candidates = []
    ordinary = []
    for path, description in record["files"].items():
        local = Path(path)
        location = root / role / local
        require(not local.is_absolute() and ".." not in local.parts
                and location.resolve(strict=True) == location, "unsafe fixture member")
        if local.name == "positions.parquet":
            candidates.append((local, location, description))
        else:
            ordinary.append((local, location, description))
    candidates.sort(key=lambda x: positions_order(x[0]))
    require(len(candidates) == 11, "positions count")
    return candidates + ordinary


def payload(entry, index, density):
    local, location, description = entry
    original, _ = checked_read(location)
    require(sha(original) == description["sha256"], "fixture SHA mismatch")
    if local.name != "positions.parquet":
        fixed = local.stem == "source_calendar" or "rate" in local.stem
        if density == 1 or local.suffix != ".parquet" or fixed:
            return original, (), 0
        table = pq.ParquetFile(pa.BufferReader(original)).read()
        if table.num_rows < 2:
            return original, (), 0
        count = table.num_rows * density
        rng = np.random.default_rng(20261220 + index)
        permutation = rng.integers(0, table.num_rows, count)
        expanded = table.take(pa.array(permutation))
        sink = pa.BufferOutputStream()
        pq.write_table(expanded, sink, compression="zstd", compression_level=5)
        raw = sink.getvalue().to_pybytes()
        book = pq.ParquetFile(pa.BufferReader(raw))
        require(book.metadata.num_rows == count and book.schema_arrow.equals(table.schema),
                "expanded nonposition schema drift")
        return raw, (), count
    from c131_load import expand
    schema = pq.read_schema(pa.BufferReader(original))
    frame = expand(schema, index < 2, 13100 + index)
    return serialize(frame) + (len(frame),)


def blocks(raw):
    return [sha(raw[i:i + BLOCK]) for i in range(0, len(raw), BLOCK)]


def plan(items, unit, emit, role, density):
    seen = {}
    records = []
    for index, entry in enumerate(items):
        raw, schema, rows = payload(entry, index, density)
        full = (len(raw) + unit - 1) // unit * unit
        estimate = full
        is_position = entry[0].name == "positions.parquet"
        if is_position:
            key = (sha(raw[:BLOCK]), schema)
            current = blocks(raw)
            if key in seen:
                old, previous = seen[key]
                different = {i for i, block in enumerate(current)
                             if i >= len(previous) or previous[i] != block}
                if len(raw) < old:
                    different.add(len(raw) // BLOCK)
                estimate = len(different) * BLOCK
            else:
                seen[key] = (len(raw), current)
        records.append(dict(path=str(entry[0]), rows=rows, position=is_position, logical=len(raw),
                            full=full, cost=estimate + META, sha=sha(raw)))
    charge = META + sum(row["cost"] for row in records)
    actual_nonpos = sum(row["full"] for row in records if not row["position"])
    emit("FORECAST", role=role, candidate=charge, no_clone=META + sum(
        row["full"] + META for row in records), nonpositions=actual_nonpos, density=density, files=len(records),
        rows_expanded_other=sum(row["rows"] for row in records if not row["position"]),
        positions=[row for row in records if row["position"]])
    return records, charge


def run(proof, output, density):
    sys.path.insert(0, str(SOURCE))
    start = time.monotonic()
    stress_root = None
    with output.open("x") as stream:
        def emit(event, **fields):
            stream.write(json.dumps(dict(event=event, **fields), sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

        try:
            root, roles = read_proof(proof)
            emit("START", density=density, exact_proof=sha(proof.read_bytes()), runner=sha(Path(__file__).read_bytes()),
                 expansion=sha((SOURCE / "c131_load.py").read_bytes()))
            unit = os.statvfs(root).f_frsize
            work = []
            for item in roles:
                candidates = entries(root, item)
                records, total = plan(candidates, unit, emit, item["role"], density)
                work.append((item["role"], candidates, records, total))
            require(all(total <= GIB for _, _, _, total in work), "role forecast exceeds limit")
            require(free(VOLUME) >= 3 * GIB + 3 * META, "initial volume reserve")
            stress_root = Path(tempfile.mkdtemp(prefix="c131-stress-wave-", dir=VOLUME))
            emit("WORKSPACE", path=str(stress_root))
            for role_index, (name, candidates, records, total) in enumerate(work):
                pending = GIB if role_index == 0 else 0
                role = Role(stress_root / name, pending, emit)
                remainder = total - META
                require(len(candidates) == len(records), "forecast inventory changed")
                for index, (entry, expected) in enumerate(zip(candidates, records)):
                    role.measure()
                    require(role.charged + remainder <= GIB, "remaining wave exceeds role budget")
                    excess = max(0, expected["full"] + META - expected["cost"])
                    require(role.last >= GIB + pending + remainder + excess,
                            "remaining wave exceeds volume reserve")
                    raw, schema, rows = payload(entry, index, density)
                    require(sha(raw) == expected["sha"] and rows == expected["rows"], "forecast drift")
                    if not expected["position"]:
                        schema = (("opaque exact bytes", str(index)),)
                    role.publish(f"{index:03}-{entry[0].name}", raw, schema, rows)
                    remainder -= expected["cost"]
                require(remainder == 0, "unfinished forecast")
                for index, (entry, expected) in enumerate(zip(candidates, records)):
                    saved, _ = checked_read(role.path / f"{index:03}-{entry[0].name}")
                    require(sha(saved) == expected["sha"], "completed inventory changed")
                emit("ROLE_DONE", **role.proof())
            emit("PASS", elapsed=time.monotonic() - start,
                 peak_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            shutil.rmtree(stress_root)
            sync_dir(VOLUME)
        except (Exception, KeyboardInterrupt) as err:
            emit("STOP", reason=repr(err), retained=str(stress_root) if stress_root else None)
            raise


if __name__ == "__main__":
    require(len(sys.argv) in (3, 4), "usage: stress.py exact-proof.jsonl report.jsonl [dense]")
    require(len(sys.argv) == 3 or sys.argv[3] == "dense", "unknown density")
    proof, output = (Path(arg).resolve() for arg in sys.argv[1:3])
    require(all(p.parent == HERE and p.suffix == ".jsonl" for p in (proof, output)),
            "local proof only")
    run(proof, output, 22 if len(sys.argv) == 4 else 1)
