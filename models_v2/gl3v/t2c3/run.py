"""T2, цикл 3, h = 1: CLI. register → compute → finish; проверки только читают. Неизвестная команда — отказ (rc 2) до любой записи.

OMP_NUM_THREADS=1 python3 -W ignore -m models_v2.gl3v.t2c3.run register|compute|finish dev|full
python3 -W ignore -m models_v2.gl3v.t2c3.run --check-reg | --check-series dev|full | --check-frozen
"""
from __future__ import annotations

import json
import sys
from datetime import datetime

import numpy as np

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.t2 import store
from models_v2.gl3v.t2c3 import fit

USAGE = "register|compute|finish <dev|full>; --check-reg | --check-series <dev|full> | --check-frozen"


def check_reg() -> int:
    """Карточка в реестре = файл; каждый записанный ряд T2-C3-* не старше своей регистрации; ряд без регистрации — отказ."""
    reg = {r["id"]: r for r in reestr.read() if r["kind"] == "reg" and r["h"] == str(fit.H) and r["id"].startswith("T2-C3-")}
    bad = []
    if "T2-C3-CARD" in reg and reg["T2-C3-CARD"]["params_sha"] != fit._sha(fit.CARD):
        bad.append("карточка изменена после регистрации")
    for i in fit.ENS.values():
        p = store.path(i, fit.H, 0)
        if p.exists() and (i not in reg or p.stat().st_mtime < datetime.fromisoformat(reg[i]["time"]).timestamp()):
            bad.append(p.name)
    print(f"регистраций T2-C3: {len(reg)}; нарушений: {bad if bad else 0}")
    return 1 if bad else 0


def check_series(scope: str) -> int:
    """Ряд пересчитан независимо (exp(среднее ln F) по строкам) и совпал побитно; строго dev; Йенсен по строкам; sha входов = записанным."""
    p = store.path(fit.ENS[scope], fit.H, 0)
    if not p.exists():
        print(f"нет ряда {p.name}")
        return 1
    fr, e = fit.seed_frames(scope), store.load(fit.ENS[scope], fit.H, 0)
    key = lambda d: d.sort_values(["date", "ticker"]).reset_index(drop=True)  # noqa: E731
    lf = np.mean([np.log(key(d)["f"].to_numpy(dtype="float64")) for d in fr.values()], axis=0)
    e = key(e)
    meta = json.loads(store.meta_path(fit.ENS[scope], fit.H).read_text())
    L = evalq.align({**{f"s{s}": d for s, d in fr.items()}, "ens": e})
    jmin = float((L[[f"s{s}" for s in fit.SEEDS]].mean(axis=1) - L["ens"]).min())
    bad = [n for n, ok in (("значения", np.array_equal(e["f"].to_numpy(), np.exp(lf))), ("строки", len(e) == len(next(iter(fr.values())))),
                           ("dev", scope != "dev" or e["date"].dt.year.max() <= 2021), ("входы", meta["inputs_sha"] == fit.inputs_sha(scope)),
                           ("Йенсен", jmin >= -fit.JENSEN_TOL)) if not ok]
    print(f"{scope}: строк {len(e)}, min потеря зёрен − потеря ансамбля {jmin:.3e}; отклонений: {bad if bad else 0}")
    return 1 if bad else 0


def check_frozen() -> int:
    """sha закрытых t2/*.py совпадает с записанным в мета рядов при расчёте."""
    now, bad = fit.closed_sha(), []
    for i in fit.ENS.values():
        mp = store.meta_path(i, fit.H)
        if mp.exists():
            bad += [f"{i}:{k}" for k, v in json.loads(mp.read_text())["closed_sha"].items() if now.get(k) != v]
    print(f"закрытых файлов t2: {len(now)}; изменено после расчёта: {bad if bad else 0}")
    return 1 if bad else 0


def main(a: list) -> int:
    scopes = ("dev", "full")
    if a == ["--check-reg"]:
        return check_reg()
    if a == ["--check-frozen"]:
        return check_frozen()
    if len(a) == 2 and a[0] == "--check-series" and a[1] in scopes:
        return check_series(a[1])
    if len(a) == 2 and a[0] in ("register", "compute", "finish") and a[1] in scopes:
        {"register": fit.register, "compute": fit.compute, "finish": fit.finish}[a[0]](a[1])
        return 0
    print(USAGE)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
