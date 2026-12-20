"""Reproducible, in-memory S5/S6 comparison. The CLI has no input path or publication mode."""
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
ROLES = ("author", "independent")
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS", "MKL_NUM_THREADS")


def load(strategy):
    if strategy not in ("S5", "S6"):
        raise ValueError("unknown strategy")
    for key in THREADS:
        os.environ[key] = "1"
    base = ROOT / strategy
    sys.path[:0] = [str(base / "conflict"), str(base)] if strategy == "S6" else [str(base)]
    return importlib.import_module("fast" + strategy[-1])


def exact(left, right, path):
    import numpy as np
    import pandas as pd

    if type(left) is not type(right):
        raise AssertionError((path, type(left), type(right)))
    if isinstance(left, pd.DataFrame):
        pd.testing.assert_frame_equal(left, right, check_exact=True, check_dtype=True,
                                      check_index_type=True, check_column_type=True, obj=path)
        for key in left.select_dtypes(include="floating"):
            if left[key].to_numpy().tobytes() != right[key].to_numpy().tobytes():
                raise AssertionError((path, key, "float bits"))
    elif isinstance(left, (float, np.floating, np.ndarray)):
        a, b = np.asarray(left), np.asarray(right)
        if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
            raise AssertionError((path, "numeric bits"))
    elif isinstance(left, (tuple, list, dict)):
        if len(left) != len(right) or isinstance(left, dict) and list(left) != list(right):
            raise AssertionError((path, "keys/order", list(left) if isinstance(left, dict) else len(left)))
        for key in left if isinstance(left, dict) else range(len(left)):
            exact(left[key], right[key], f"{path}/{key}")
    elif left != right:
        raise AssertionError((path, left, right))


def source_hashes(mod):
    files = [Path(m.__file__).resolve() for m in (mod, mod.ref, sys.modules["parallel56"])]
    files.append(Path(__file__).resolve())
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def timed(fn, *args):
    gc.collect()
    start = perf_counter()
    result = fn(*args)
    return result, perf_counter() - start


def run(mod, strategy, role, mode, workers, repeats):
    import numpy as np
    import pandas as pd
    from c102_provenance import digest
    from c104_artifacts import canonical

    pins = source_hashes(mod)
    state, prep = timed(mod.fixture, role, mode)
    market = state.market if strategy == "S5" else state[0].market
    raw = {k: v for k, v in market.items() if k != "klyuch"}
    fingerprint = digest(raw)
    details = dict(strategy=strategy, role=role, mode=mode, workers=workers, setup_s=prep,
                   market_sha256=fingerprint, bars=sum(map(len, market["bary"].values())),
                   books=len(mod.BOOKS), sources=pins, python=platform.python_version(),
                   platform=platform.platform(), cpu_count=os.cpu_count(), numpy=np.__version__,
                   pandas=pd.__version__, threads=1, runs=[])
    for i in range(repeats):
        durations, results = {}, {}
        order = ["baseline", "optimized"] if i % 2 == 0 else ["optimized", "baseline"]
        for name in order:
            args = (state,) if name == "baseline" else (state, workers)
            results[name], durations[name] = timed(getattr(mod, name), *args)
            if digest(raw) != fingerprint or tuple(results[name]) != tuple(mod.BOOKS):
                raise AssertionError("changed market or book inventory")
        exact(results["baseline"], results["optimized"], strategy + "/" + role)
        if i == 0:
            checks = {}
            details["review_s"] = {}
            for name in order:
                checks[name], details["review_s"][name] = timed(mod.criteria, state, results[name], mode)
            exact(checks["baseline"], checks["optimized"], "criteria")
            details["criteria_sha256"] = hashlib.sha256(canonical(checks["baseline"]).encode()).hexdigest()
            books = results["baseline"].values()
            details.update(tables=sum(len(t) for t, _, _ in books),
                           rows=sum(len(df) for t, _, _ in books for df in t.values()),
                           trades=sum(len(t["trades"]) for t, _, _ in books))
        del results
        details["runs"].append(durations)
        print(strategy, role, mode, i + 1, durations, file=sys.stderr, flush=True)
    if pins != source_hashes(mod) or fingerprint != digest(raw):
        raise AssertionError("changed program or inputs")
    typical = {k: median(x[k] for x in details["runs"]) for k in ("baseline", "optimized")}
    details.update(median_s=typical, speedup=typical["baseline"] / typical["optimized"],
                   equal=True, finished=datetime.now(timezone.utc).isoformat())
    return details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("strategy", choices=["S5", "S6"])
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--mode", choices=["matrix", "cash", "positive", "oracle"], default="matrix")
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if (args.strategy, args.mode) in (("S5", "oracle"), ("S6", "positive")):
        parser.error("use positive for S5 or oracle for S6")
    if args.repeats < 1 or not 1 <= args.workers <= 17:
        parser.error("need at least one pair and 1 to 17 processes")
    mod = load(args.strategy)
    for role in (args.role,) if args.role else ROLES:
        row = run(mod, args.strategy, role, args.mode, args.workers, args.repeats)
        print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
