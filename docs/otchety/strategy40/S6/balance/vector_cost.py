"""Measure standalone vector and APFS delta on the same artificial binary holdings."""
from pathlib import Path
import hashlib
import json
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/"forecast01.jsonl"
EXPECTED = "bb53134bb1941b3f49d2f2c5d7258a56ff696cc8335e0e11986293e4966bdce3"
RAW = 7150608
META = 16384


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def measure(seed,unit):
    position = np.random.default_rng(seed).integers(0,2,RAW,dtype=np.int8).astype(float)
    vector = pd.DataFrame(dict(row=np.arange(RAW,dtype=np.int32),position=position),copy=False)
    blob = vector.to_parquet(index=False,engine="pyarrow",compression="zstd",compression_level=5,
                          use_dictionary=["position"],column_encoding={"row":"DELTA_BINARY_PACKED"})
    stop = 0
    for part in pq.ParquetFile(pa.BufferReader(blob)).iter_batches():
        left,right = part.columns
        if not (np.array_equal(left.to_numpy(),np.arange(stop,stop+len(part))) and
                np.array_equal(right.to_numpy(),position[stop:stop+len(part)])):
            raise ValueError("round trip")
        stop += len(part)
    if stop!=RAW:
        raise ValueError("incomplete")
    return dict(logical=len(blob),sha=sha(blob),cost=META+(len(blob)+unit-1)//unit*unit)


def run(number):
    if not (number.isascii() and len(number)==2 and number.isdecimal()):
        raise ValueError("number")
    unit = os.statvfs(HERE).f_frsize
    with (HERE/("vector_"+number+".jsonl")).open("xb") as file:
        def emit(event,**kwargs):
            file.write((json.dumps(dict(event=event,**kwargs),sort_keys=True,separators=(",",":"))+"\n").encode())
            file.flush()
            os.fsync(file.fileno())
        emit("START",code=sha(Path(__file__).read_bytes()),unit=unit,forecast=EXPECTED,synthetic=True,calls=0)
        try:
            raw = OLD.read_bytes()
            if sha(raw)!=EXPECTED:
                raise ValueError("prior forecast")
            a,b = list(map(json.loads,raw.splitlines()))[1:3]
            data = []
            for x,y in zip(a["entries"],b["entries"]):
                key = x["key"]
                if not key.endswith("/primary/positions"):
                    continue
                if y["key"]!=key or x["rows"]!=y["rows"] or x["rows"]!=RAW or not x["clone"] or not y["clone"]:
                    raise ValueError("keys")
                seed = int(sha(key.encode())[:8],16)
                data.append(dict(key=key,author=x["charge"],independent=y["charge"],**measure(seed,unit)))
            if len(data)!=8:
                raise ValueError("primary books")
            emit("PASS",rows=RAW,entries=data,savings={r:sum(x[r]-x["cost"] for x in data)
                 for r in ("author","independent")})
        except BaseException as e:
            emit("ERROR",message=repr(e))
            raise


if __name__=="__main__":
    import sys
    run(sys.argv[1])
