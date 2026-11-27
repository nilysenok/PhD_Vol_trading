"""Самопроверка `gjr_close --check-known`: известные ответы профиля слотов, прогноза вперёд и проверок сходимости на синтетике (без данных рынка)."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import gjr_close_fit as F


def _gjr_sim(n: int, w: float, a: float, g: float, b: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z, r, s2 = rng.standard_normal(n), np.empty(n), w / (1 - a - g / 2 - b)
    for i in range(n):
        r[i] = np.sqrt(s2) * z[i]
        s2 = w + (a + g * (r[i] < 0)) * r[i] ** 2 + b * s2
    return r


def _closure_known(ok) -> None:
    """Замыкание кода счёта идёт и по `from ..m7 import x` (Р1-F3, толкование (13)): синтетическое дерево и реальный состав."""
    import tempfile
    from pathlib import Path

    from . import gjr_close_run as R
    with tempfile.TemporaryDirectory() as t:
        pk = Path(t) / "models_v2/gl3v"
        for d, name, src in (("m7", "x.py", ""), ("m7", "z.py", ""), ("m7z", "y.py", "from ..m7 import x\nfrom ..m7.z import q\n")):
            (pk / d).mkdir(parents=True, exist_ok=True)
            (pk / d / name).write_text(src)
        got = {p.name for p in R.closure([pk / "m7z/y.py"])}
    ok(got == {"y.py", "x.py", "z.py"}, "замыкание: `from ..m7 import x` и `from ..m7.z import q` ведут в соседний пакет m7")
    real = {str(p.relative_to(R.spec.ROOT)) for p in R.closure([R.HERE.parent / n for n in R.CALC_FILES])}
    need = {"models_v2/gl3v/m7/gjr.py", "models_v2/gl3v/m7/spec.py", "models_v2/gl3v/common/reestr.py", "models_v2/gl3v/common/data.py",
            "models_v2/gl3v/common/evalq.py"}
    ok(need <= real and not any("gl3v/m7/gjr_close" in p for p in real), f"замыкание кода счёта включает m7/gjr.py, m7/spec.py, common/* ({len(real)} файлов)")


def check_known() -> int:  # xtask: длинная — линейный перечень проверок известного ответа, каждая — одна строка ok()
    fails: list = []

    def ok(cond, msg):
        print(("OK   " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)
    close = lambda a, b: abs(float(a) - float(b)) < 1e-12  # noqa: E731
    tr = pd.DataFrame({"slot": ["A"] * 150 + ["B"] * 150 + ["C"] * 10,
                       "r": [2.0, -2.0] * 75 + [1.0, -1.0] * 75 + [50.0] * 10})
    s = F.profile(tr)
    m2 = float((tr["r"] ** 2).mean())
    ok(close(s["A"], 4 / m2) and close(s["B"], 1 / m2) and close(s["C"], 1.0), "профиль: s = среднее r² слота / среднее r² всех; слот с 10 барами → 1")
    days = pd.date_range("2016-01-01", periods=10)
    bars = pd.concat([pd.DataFrame({"date": days, "slot": F.FIRST}), pd.DataFrame({"date": days[:6], "slot": "10:10"}),
                      pd.DataFrame({"date": days[:4], "slot": "19:05"})])
    ok(F.typical_slots(bars, 2016) == [F.FIRST, "10:10"], "типовые слоты: FIRST и слот с долей дней 0,6 ≥ 0,5; слот с долей 0,4 не входит")
    p = pd.Series({"omega": 0.2, "alpha[1]": 0.0, "gamma[1]": 0.0, "beta[1]": 0.5})
    sk = np.array([1.0, 2.0])  # π = 0,5, V = 0,4, σ²_{N+1} = 1: E = 1; 0,7 (h = 1), 0,55; 0,475 (h = 2)
    ok(close(F.forecast_days(p, [1.0], sk, 1)[0], 1.0 + 2 * 0.7) and close(F.forecast_days(p, [1.0], sk, 2)[0], 0.55 + 2 * 0.475),
       "прогноз вперёд: Σ s_k·(V + π^{j−1}(σ²−V)), h = 1 → 2,4, h = 2 → 1,5 (ручной счёт)")
    ok(abs(F.forecast_days(p, [1.0], sk, 400)[0] - 0.4 * 3.0) < 1e-9, "при большом h прогноз → V·Σ s_k (затухание к безусловному уровню)")
    good = pd.Series({"omega": 1.0, "alpha[1]": 0.1, "gamma[1]": 0.05, "beta[1]": 0.8})
    st = np.array([1.0, 0.1, 0.05, 0.8])
    cases = [("решение = старту", good, st, 0), ("не сошлась", good, st * 1.1, 1), ("параметр на границе", good.where(good.index != "alpha[1]", 0.0), st * 1.1, 0),
             ("π на границе", good.where(good.index != "beta[1]", 0.9995), st * 1.1, 0), ("", good, st * 1.1, 0)]
    for want, par, start, flag in cases:
        ok(F.judge(par, start, 100.0, flag) == want, f"judge → «{want or 'допустимо'}»")
    r = _gjr_sim(20000, 5.0, 0.10, 0.05, 0.80, 7)
    par, att, why = F.fit_checked(r)
    ok(att == 0 and not why and abs(F.gjr.persistence(par) - 0.925) < 0.05, f"подгонка на симулированном GJR (π = 0,925): попытка 0, π = {F.gjr.persistence(par):.3f}")
    try:
        F.fit_checked(np.random.default_rng(3).standard_normal(5000) * 20)
        ok(False, "i.i.d.-шум без ARCH должен дать отказ (α на границе)")
    except F.FitRefusal as e:
        ok("параметр на границе" in str(e) and str(e).count(";") == len(F.STARTS), f"i.i.d.-шум: отказ после {len(F.STARTS) + 1} попыток («{str(e)[:40]}…»)")
    _closure_known(ok)
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ" if not fails else f"ПРОВАЛЕНО: {len(fails)}")
    sys.stdout.flush()
    return 1 if fails else 0
