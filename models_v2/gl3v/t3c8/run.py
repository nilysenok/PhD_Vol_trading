"""T3, цикл 8: CLI. Неизвестная команда — отказ (rc 2) до любой записи; проверки ничего не пишут.

register <dev|full> [L1 SM LM QO P1 W1 ...] | compute <ступень> <seed> <dev|full> | avg <ступень> <dev|full> | record <dev|full> | --check-card | --check-reg
"""
from __future__ import annotations

import sys
import time
from datetime import datetime

import pandas as pd

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.t3c8 import fit


def check_card() -> int:
    rows = [r for r in reestr.read() if r["id"].startswith("T3c8.") and r["kind"] == "reg"]
    card = [r for r in rows if r["id"] == "T3c8.CARD"]
    if not card:
        print("T3c8.CARD не зарегистрирована; строк T3c8.*:", len(rows))
        return 1 if rows else 0
    bad = [r["id"] for r in rows if r["time"] < card[0]["time"]]
    same = card[0]["params_sha"] == fit.sha_file(fit.CARD)
    print(f"карточка зарегистрирована {card[0]['time']}; sha совпал: {same}; строк T3c8.* раньше карточки: {bad if bad else 0}")
    return 0 if same and not bad else 1


def check_reg() -> int:
    """Каждый записанный ряд T3c8.* не старше своей регистрации; ряд без регистрации — отказ."""
    reg = {(r["id"], r["h"]): r for r in reestr.read() if r["kind"] == "reg" and r["id"].startswith("T3c8.")}
    bad = []
    for p in sorted(fit.OUT.glob("T3c8.*.parquet")):
        i, rest = p.name.split(".h", 1)
        r = reg.get((i, rest.split(".")[0]))
        if r is None or p.stat().st_mtime < datetime.fromisoformat(r["time"]).timestamp():
            bad.append(p.name)
    print(f"регистраций T3c8: {len(reg)}; рядов раньше регистрации или без неё: {bad if bad else 0}")
    return 1 if bad else 0


def record(scope: str) -> None:
    """Строка res (D1 общих ключей) для среднего ряда каждой ступени области; ряд обязан быть на диске раньше строки."""
    sfx = ".full" if scope == "full" else ""
    for st, (a, b, h) in fit.STEP.items():
        p = fit.OUT / f"{b + sfx}.h{h}.s0.parquet"
        done = any(r["kind"] == "res" and r["id"] == b + sfx and r["h"] == str(h) for r in reestr.read())
        if p.exists() and not done:
            reestr.record(b + sfx, float(evalq.d1(evalq.align({"x": pd.read_parquet(p)}), ["x"], years=range(2017, 2022 if scope == "dev" else 2026))["x"]), h=h)


def main(a: list) -> int:
    n = len(a)
    if a == ["--check-card"]:
        return check_card()
    if a == ["--check-reg"]:
        return check_reg()
    if n >= 2 and a[0] == "register" and a[1] in ("dev", "full"):
        fit.register(a[1], tuple(a[2:]) or tuple(fit.STEP))
    elif n == 4 and a[0] == "compute" and a[1] in fit.STEP and a[2].isdigit() and int(a[2]) in fit.SEEDS and a[3] in ("dev", "full"):
        t = time.time()
        fit.run_series(a[1], int(a[2]), a[3])
        print(f"{a[1]} s{a[2]} {a[3]}: {time.time() - t:.0f} с", flush=True)
    elif n == 3 and a[0] == "avg" and a[1] in fit.STEP and a[2] in ("dev", "full"):
        fit.geo_avg(a[1], a[2])
    elif n == 2 and a[0] == "record" and a[1] in ("dev", "full"):
        record(a[1])
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
