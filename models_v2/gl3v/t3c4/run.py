"""T3, цикл 4: CLI. Неизвестная команда — отказ (rc 2) до любой записи; проверки ничего не пишут.

register <dev|full> [NR2 FS SHR ...] | compute <NR2|FS> <seed> <dev|full> | shr <dev|full> | avg <NR2|FS> <dev|full> | record <dev|full>
--check-reg | --check-sel   (--check-sel: отбор FS и n деревьев NR2 в метаданных рядов)
"""
from __future__ import annotations

import json
import sys
from datetime import datetime

import pandas as pd

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.t3c4 import fit

USAGE = __doc__


def check_reg() -> int:
    """Каждый записанный ряд T3c4.* не старше своей регистрации; ряд без регистрации — отказ."""
    reg = {(r["id"], r["h"]): r for r in reestr.read() if r["kind"] == "reg" and r["id"].startswith("T3c4.")}
    bad = []
    for p in sorted(fit.OUT.glob("T3c4.*.parquet")):
        i, rest = p.name.split(".h", 1)
        r = reg.get((i, rest.split(".")[0]))
        if r is None or p.stat().st_mtime < datetime.fromisoformat(r["time"]).timestamp():
            bad.append(p.name)
    print(f"регистраций T3c4: {len(reg)}; рядов раньше регистрации или без неё: {bad if bad else 0}")
    return 1 if bad else 0


def check_sel() -> int:
    bad, n = [], 0
    for p in sorted(fit.OUT.glob("T3c4.FS*.h1.s4[234].json")):
        m = json.loads(p.read_text())
        for Y, v in m["fs_selected"].items():
            n += 1
            bad += [] if len(v) == fit.FS_K == len(set(v)) else [(p.name, Y)]
    for p in sorted(fit.OUT.glob("T3c4.NR2*.h22.s4[234].json")):
        m = json.loads(p.read_text())
        for s in m["steps"]:
            n += 1
            bad += [] if 1 <= s["n_trees"] <= s["n_max"] else [(p.name, s["year"])]
    print(f"проверено шагов {n}; отклонений: {bad if bad else 0}")
    return 1 if bad else 0


def record(scope: str) -> None:
    yrs = range(2017, 2022) if scope == "dev" else range(2017, 2026)
    sfx = ".full" if scope == "full" else ""
    for st, (a, b, h) in fit.STEP.items():
        i = (b or a) + sfx
        p = fit.OUT / f"{i}.h{h}.s0.parquet"
        if p.exists() and not any(r["kind"] == "res" and r["id"] == i and r["h"] == str(h) for r in reestr.read()):
            L = evalq.align({"x": pd.read_parquet(p)})
            reestr.record(i, float(evalq.d1(L, ["x"], years=yrs)["x"]), h=h)


def main(a: list) -> int:
    n = len(a)
    if a == ["--check-reg"]:
        return check_reg()
    if a == ["--check-sel"]:
        return check_sel()
    if n >= 2 and a[0] == "register" and a[1] in ("dev", "full"):
        fit.register(a[1], tuple(a[2:]) or tuple(fit.STEP))
    elif n == 4 and a[0] == "compute" and a[1] in ("NR2", "FS") and a[2].isdigit() and int(a[2]) in fit.SEEDS and a[3] in ("dev", "full"):
        fit.timed(fit.run_series, a[1], int(a[2]), a[3])
    elif n == 2 and a[0] == "shr" and a[1] in ("dev", "full"):
        fit.run_shr(a[1])
    elif n == 3 and a[0] == "avg" and a[1] in ("NR2", "FS") and a[2] in ("dev", "full"):
        fit.geo_avg(a[1], a[2])
    elif n == 2 and a[0] == "record" and a[1] in ("dev", "full"):
        record(a[1])
    else:
        print(USAGE)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
