"""Р1-C: самопроверка `nn_close --check-known` — известные ответы на синтетике (без реальных рядов). rc 0 — все проверки пройдены."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import m17

from . import nn_close_acc as A
from . import nn_close_tab as T


def _panel(tickers=("AAA",)) -> pd.DataFrame:
    """Панель с 2014-06 по 2020: цель y1 = 1 + (i % 5)/10 (+ сдвиг на бумагу), t⁺ = следующая сессия бумаги."""
    rows = []
    for k, tk in enumerate(tickers):
        d = pd.bdate_range("2014-06-02", "2020-12-31")
        g = pd.DataFrame({"date": d, "ticker": tk, "y1": 1.0 + (np.arange(len(d)) % 5) / 10 + k})
        g["tp1"] = g["date"].shift(-1)
        rows.append(g.iloc[:-1])
    return pd.concat(rows).reset_index(drop=True)


def _expect(g: pd.DataFrame, Y: int, cut_year: int, geo: bool) -> float:
    """Независимый расчёт явным циклом: строки i ≥ 21, y > 0, t⁺ ≤ 31.12.cut_year."""
    lim, v = pd.Timestamp(cut_year, 12, 31), []
    for i in range(21, len(g)):
        if g["y1"].iloc[i] > 0 and g["tp1"].iloc[i] <= lim:
            v.append(g["y1"].iloc[i])
    return float(np.exp(np.mean(np.log(v)))) if geo else float(np.mean(v))


def check_known() -> int:  # xtask: длинная — линейный перечень проверок, каждая — одна строка ok()
    fails: list = []

    def ok(cond, msg):
        print(("OK   " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)
    g = _panel()[lambda x: x["ticker"] == "AAA"].reset_index(drop=True)
    e = {v: _expect(g, 2019, *a) for v, a in (("mean_tr", (2017, False)), ("mean_cl", (2018, False)), ("gmean_tr", (2017, True)))}
    got = {v: T.const_f(g, 1, 2019, v) for v in e}
    ok(all(abs(got[v] - e[v]) < 1e-12 for v in e), f"константа: mean_tr {got['mean_tr']:.6f}, mean_cl {got['mean_cl']:.6f}, gmean_tr {got['gmean_tr']:.6f} совпали с ручным расчётом")
    ok(len({round(v, 9) for v in e.values()}) == 3, "три определения константы различны на этих данных")
    P = _panel(("AAA", "BBB"))
    keys = P[P["date"].dt.year.isin([2018, 2019])][["date", "ticker"]].assign(rv=1.0)
    S = T.const_series(P, keys, 1)
    f = S.groupby(["ticker", S["date"].dt.year])["f"].nunique()
    ok((f == 1).all() and S[S["ticker"] == "BBB"]["f"].mean() > S[S["ticker"] == "AAA"]["f"].mean() + 0.9, "константа: одно число на бумагу и шаг, бумаги различны")
    ok(abs(S[(S["ticker"] == "AAA") & (S["date"].dt.year == 2018)]["f"].iloc[0] - _expect(g, 2018, 2016, False)) < 1e-12, "константа шага 2018 — по парам t⁺ ≤ 2016, не по году шага")
    c = pd.DataFrame({"arch": "x", "tk": "A", "h": 1, "Y": 2019, "best42": [1, 1, 2, 1], "best43": [1, 5, 3, 2], "best44": [1, 3, 4, 1]})
    s = A.shares(c)
    ok((s["seed"], s["all3"], s["any"], s["n_train"]) == (0.5, 0.25, 0.75, 4), "доли приёмки: зёрна 6/12, все три 1/4, хотя бы одно 3/4")
    acc = A.acceptance(c)
    acc = acc[acc["n_train"] > 0]
    ok(len(acc) == 3 and (acc["seed ≤ 5 %"] == "нет").all(), "приёмка: доля 0.5 > 5 % → «нет» (строки без обучений пропущены)")
    z = A.acceptance(pd.DataFrame({"arch": "x", "tk": "A", "h": 1, "Y": 2019, "best42": [2] * 40, "best43": [3] * 40, "best44": [4] * 40}))
    z = z[z["n_train"] > 0]
    ok(len(z) == 3 and (z["any ≤ 5 %"] == "да").all(), "приёмка: нулевая доля → «да»")
    d = pd.bdate_range("2019-01-02", periods=60)
    Ls = pd.DataFrame([(x, f"T{k:02d}", 2019, 1.0, 0.5 + 0.05 * ((i * 7 + k) % 5) / 5) for i, x in enumerate(d) for k in range(17)], columns=["date", "ticker", "year", "base", "alt"])
    t1 = T.dm_rows(Ls, (2019,), 1, [("base", "alt"), ("alt", "base")])
    ok(t1["t_nw"].iloc[0] > 5 and t1["p1"].iloc[0] < 0.01 and t1["t_nw"].iloc[1] < -5 and t1["p1"].iloc[1] > 0.99, "DM: второй ряд лучше → t > 0, p1 мало; обратный порядок → t < 0")
    try:
        T.metrics(Ls[Ls["ticker"] != "T00"], ["alt"], (2019,))
        ok(False, "отказ при 16 бумагах")
    except m17.M17Refusal:
        ok(True, "отказ при 16 бумагах (М17 не считается)")
    ix = pd.MultiIndex.from_frame(Ls[Ls["date"] < d[10]][["date", "ticker"]])
    ok(len(T.restrict(Ls, ix)) == 10 * 17, "restrict: оставлены ровно ключи набора")
    r = A.repro_cache_key()
    ok(r["запусков обучения при EPOCHS = 50"] == 3 and r["новых запусков после EPOCHS = 100"] == 0 and r["путь кэша совпал"] and not r["params_sha совпал"]
       and r["EPOCHS в файле, который взят после смены"] == 50, "дефект ключа кэша воспроизводится (смена EPOCHS не даёт промаха); при исправлении run.py проверка станет красной")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ" if not fails else f"ПРОВАЛЕНО: {len(fails)}")
    return 1 if fails else 0
