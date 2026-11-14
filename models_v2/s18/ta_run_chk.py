"""Проверки листа TA-REG/RUN (R.G2). Только чтение: sha256 `rck.parquet`, выходов TA/*.parquet, реестра и CHECKPOINT до и после (TA-M10).
`--check`: sha `rck.parquet` = 97d6fff21834f09e…; S-TA1 (боевой путь `ta_core.series`, a ≡ 1) = rck.pi, rck.X1_R, rck.F побитно; d, t_plus, rv = rck;
контроль чувствительности: порченая копия S-TA1 обязана не пройти вложение; имеющиеся выходы TA/{ta,tac,tax,tap}.parquet = пересчёту побитно, колонки COLS, d, t_plus, rv = rck; `ta_reg.check()` пуст."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from models_v2.s18 import ta_core as CORE
from models_v2.s18 import ta_reg as REG
from models_v2.s18 import ta_run as RUN


def _hashes() -> dict:
    ps = [REG.CKPT, REG.TRIALS, RUN.RCK, *sorted(RUN.OUT.glob("*"))]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in ps if p.is_file()}


def _diff(a: pd.DataFrame, b: pd.DataFrame) -> list:
    if list(a.columns) != RUN.COLS or list(b.columns) != RUN.COLS or len(a) != len(b):
        return ["колонки или длина ≠ COLS"]
    return [c for c in RUN.COLS if np.asarray(a[c]).tobytes() != np.asarray(b[c]).tobytes()]


def check() -> list:
    bad = []
    if RUN.rck_sha() != RUN.RCK_SHA16:
        bad.append("sha256 rck.parquet %s ≠ %s (TA-M7)" % (RUN.rck_sha(), RUN.RCK_SHA16))
    bad += ["ta_reg: " + b for b in REG.check()]
    rck, inp = pd.read_parquet(RUN.RCK), CORE.inputs(rv=True)
    ser = CORE.series("TA1", inp["rv"], inp=inp)     # боевой путь (№ 182 в)
    nb = RUN.nest_bad(ser, rck, inp)
    bad += ["TA1: " + b for b in nb]
    print("S-TA1 против rck: строк %d; расхождений %d" % (inp["n"], len(nb)))
    for name, col in (("pi", "pi"), ("F", "F")):     # контроль чувствительности: порча на 1 ulp обязана ловиться
        pert = dict(ser)
        v = np.asarray(ser[name], float).copy()
        v[len(v) // 2] = np.nextafter(v[len(v) // 2], np.inf)
        pert[name] = v
        if not any(b.startswith(name) for b in RUN.nest_bad(pert, rck, inp)):
            bad.append("проверка слепая: порча %s на 1 ulp не ловится вложением" % col)
    for nm, kind in RUN.NAMES.items():
        p = RUN.OUT / ("%s.parquet" % nm)
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        d = _diff(df, RUN.compute(kind, inp))
        bad += ["%s: %s ≠ пересчёту побитно" % (nm, c) for c in d]
        for c in ("d", "t_plus", "rv"):
            a, b = df[c].to_numpy(), rck[c].to_numpy()
            if c != "rv":
                a, b = a.astype("datetime64[ns]"), b.astype("datetime64[ns]")
            if len(a) != len(b) or a.tobytes() != b.tobytes():
                bad.append("%s: %s ≠ rck побитно" % (nm, c))
        print("%s: строк %d; = пересчёту побитно: %s; sha %s" % (nm, len(df), not d, hashlib.sha256(p.read_bytes()).hexdigest()[:16]))
    return bad


def main() -> int:
    before = _hashes()
    bad = check()
    if _hashes() != before:
        bad.append("проверка изменила файлы (TA-M10)")
    print("check %s" % ("ok" if not bad else "FAIL " + "; ".join(bad)))
    return 1 if bad else 0
