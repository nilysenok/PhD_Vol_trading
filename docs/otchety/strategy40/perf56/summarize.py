"""Check the supplied matrix measurements and recalculate ratios without running any book."""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROLES = ("author", "independent")
VERSIONS = ("baseline", "optimized")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(name):
    rows = [json.loads(line) for line in (HERE / name).read_text().splitlines()]
    result = {(row["strategy"], row["role"]): row for row in rows}
    keys = {(strategy, role) for strategy in ("S5", "S6") for role in ROLES}
    require(len(rows) == 4 and set(result) == keys, f"role coverage in {name}")
    return result


def verify():
    records = read("matrix.jsonl")
    stages = read("stages.jsonl")
    for key, row in records.items():
        strategy, role = key
        require(row["equal"] is True and row["mode"] == "matrix" and row["workers"] == 7, key)
        require(row["books"] == {"S5": 25, "S6": 17}[strategy], key)
        require(row["market_sha256"] == records[strategy, "author"]["market_sha256"], key)
        require(stages[key]["sources"] == row["sources"], key)
        files = {"perf56/benchmark.py", "perf56/parallel56.py", f"perf56/fast{strategy[-1]}.py",
                 "S5/s505/engine.py" if strategy == "S5" else "S6/conflict/source_s605.py"}
        require(set(row["sources"]) == files, key)
        for file in files:
            actual = sha256((HERE.parent / file).read_bytes()).hexdigest()
            require(actual == row["sources"][file], "source changed since measurement: " + file)
        runs = row["runs"]
        require(len(runs) == 3, key)
        for i, times in enumerate(runs):
            require(tuple(times) == (VERSIONS[::-1] if i % 2 else VERSIONS), key)
            require(all(isfinite(t) and t > 0 for t in times.values()), key)
        typical = {v: median(x[v] for x in runs) for v in VERSIONS}
        require(typical == row["median_s"] and row["speedup"] == typical["baseline"] / typical["optimized"], key)
    samples = [json.loads(line) for line in (HERE / "examples.jsonl").read_text().splitlines()]
    expected = {(s, role, mode) for s, other in [("S5", "positive"), ("S6", "oracle")]
                for role in ROLES for mode in ("cash", other)}
    require(len(samples) == 8 and {(r["strategy"], r["role"], r["mode"]) for r in samples} == expected,
            "synthetic cases")
    for row in samples:
        key = row["strategy"], row["role"]
        require(row["equal"] is True and row["books"] == records[key]["books"]
                and row["sources"] == records[key]["sources"], key)
        if row["mode"] == "cash":
            require(row["trades"] == 0, "unexpected trade")
        if row["mode"] == "oracle":
            require(row["trades"] == 17, "expected one trade per branch")
    return records


def show(label, before, after):
    print(f"{label:24} {before:9.3f} {after:9.3f} {before/after:7.2f}×")


if __name__ == "__main__":
    data = verify()
    print("Секунды                       База     Опыт     Отношение")
    for code in ("S5", "S6"):
        rows = [data[code, role] for role in ROLES]
        for item in rows:
            show(code + " " + item["role"], *(item["median_s"][v] for v in VERSIONS))
        show(code + " обе роли", *(sum(r["median_s"][v] for r in rows) for v in VERSIONS))
        show(code + " с проверкой¹", *(sum(r["median_s"][v] + r["review_s"][v]
                                            for r in rows) for v in VERSIONS))
        show(code + " с подготовкой¹", *(sum(r["median_s"][v] + r["review_s"][v] + r["setup_s"]
                                             for r in rows) for v in VERSIONS))
    print("¹ Оценки по сумме этапов. Подготовка и проверка измерены по одному разу.")
