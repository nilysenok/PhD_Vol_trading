"""Известные ответы листа Р3-GJR на синтетике (`gjr3_report --check-known`): QLIKE, Холм, к2, симметричный фильтр, разложение вклада IRAO."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17, stats

from . import gjr3_k2 as K2
from . import gjr3_sym as S


def _ok(name: str, cond: bool) -> bool:
    print(("ok  " if cond else "FAIL"), name)
    return bool(cond)


def check_known() -> int:
    res = []
    res.append(_ok("QLIKE(rv = f) = 0, QLIKE(rv = 2f) = 1 − ln 2", evalq.qlike(np.array([2.0]), np.array([2.0]))[0] == 0.0
                   and abs(evalq.qlike(np.array([4.0]), np.array([2.0]))[0] - (1 - np.log(2.0))) < 1e-12))
    res.append(_ok("Холм: p = (0,01; 0,04; 0,03), m = 3 → (0,03; 0,06; 0,06); m = 5 → (0,05; 0,12; 0,12)",
                   np.allclose(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06]) and np.allclose(stats.holm([0.01, 0.04, 0.03], 5), [0.05, 0.12, 0.12])))
    rng = np.random.default_rng(1)
    d = pd.bdate_range("2017-01-02", periods=700)
    lv = {t: np.exp(rng.normal(0, 0.4, 700)) * 1e-4 for t in [f"T{i:02d}" for i in range(17)]}
    fr = pd.concat([pd.DataFrame({"date": d, "ticker": t, "rv": v, "f": v}) for t, v in lv.items()], ignore_index=True)
    r = K2.run(fr, (2017, 2018, 2019), 5)
    res.append(_ok("к2: идеальный прогноз → М17 = 0 и p = 1/21", abs(r["m17_real"]) < 1e-12 and abs(r["p"] - 1 / 21) < 1e-12))
    r0 = K2.run(fr.assign(f=1e-4), (2017, 2018, 2019), 5)
    res.append(_ok("к2: постоянный прогноз не меняется при сдвиге → p = 1", abs(r0["p"] - 1.0) < 1e-12))
    p = pd.Series({"omega": 0.05, "alpha[1]": 0.08, "gamma[1]": 0.0, "beta[1]": 0.9})
    x = rng.standard_normal(2500)
    s2 = S.filtered_s2(x, p)
    man = np.empty_like(s2)
    man[0] = s2[0]
    for t in range(1, len(x)):
        man[t] = 0.05 + 0.08 * x[t - 1] ** 2 + 0.9 * man[t - 1]
    res.append(_ok("симметричный фильтр = ручная рекурсия после прогрева", np.allclose(s2[500:], man[500:], rtol=1e-9)))
    T = pd.DataFrame({"a": np.arange(17.0), "b": np.arange(17.0)})
    T.loc[3, "a"] += 5.0
    res.append(_ok("вклад бумаги в М17 = её разность / 17", abs((m17.m17(T)["a"] - m17.m17(T)["b"]) - 5.0 / 17) < 1e-12))
    print("итог:", "OK" if all(res) else "ПРОВАЛ")
    return 0 if all(res) else 1
