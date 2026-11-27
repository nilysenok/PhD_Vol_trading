"""М17 — основная агрегация Ж-312: равновзвешенное среднее по 17 бумагам QLIKE бумаги (среднее дневных потерь за период).

Исходный способ диссертации D1 (среднее годовых pooled QLIKE) и D2 (пул строк) остаются в `evalq` и считаются отдельно; здесь они не
смешиваются с М17 (Д7). Функции принимают широкую таблицу потерь из `evalq.align` (date, ticker, rv, year + столбец QLIKE на ряд);
общий набор ключей внутри бумаги и h обеспечивает `align`. Бумаги не исключаются: меньше 17 — отказ.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

N_TICKERS = 17
CRISES = (("без 2020", "drop", 2020), ("без 2022", "drop", 2022), ("только 2020", "only", 2020), ("только 2022", "only", 2022))


class M17Refusal(Exception):
    """Не 17 бумаг, бумага без строк в окне или нечисловая потеря — М17 не считается."""


def per_ticker(L: pd.DataFrame, names: list, years) -> pd.DataFrame:
    """QLIKE каждой бумаги — среднее дневных потерь бумаги по строкам лет `years`; индекс — бумага, столбцы — ряды."""
    sub = L[L["year"].isin(list(years))]
    if sub[list(names)].isna().any().any() or not np.isfinite(sub[list(names)].to_numpy(dtype=float)).all():
        raise M17Refusal("потеря не конечна: М17 не считается")
    return sub.groupby("ticker")[list(names)].mean()


def m17(T: pd.DataFrame) -> pd.Series:
    """Равновзвешенное среднее по бумагам таблицы `per_ticker`; отказ, если бумаг не ровно 17 (неудобные бумаги не исключать)."""
    if len(T) != N_TICKERS:
        raise M17Refusal(f"бумаг {len(T)} из {N_TICKERS}: М17 не считается")
    if T.isna().any().any():
        raise M17Refusal("у бумаги нет значения: М17 не считается")
    return T.mean(axis=0)


def m17_by_year(L: pd.DataFrame, names: list, years) -> tuple[pd.DataFrame, pd.Series]:
    """М17 по годам: внутри года — QLIKE бумаги, затем среднее по 17. NaN в годе, где бумаг не 17 (отказ), и число бумаг года."""
    rows, cnt = {}, {}
    present = set(L["year"].unique())
    for y in [y for y in years if y in present]:
        T = per_ticker(L, names, [y])
        cnt[y] = len(T)
        try:
            rows[y] = m17(T)
        except M17Refusal:
            rows[y] = pd.Series(np.nan, index=list(names))
    return pd.DataFrame(rows).T, pd.Series(cnt, dtype=int)


def _crisis(L: pd.DataFrame, name: str, years: list) -> dict:
    out = {}
    for label, mode, y in CRISES:
        ys = [x for x in years if x != y] if mode == "drop" else [x for x in years if x == y]
        try:
            out[label] = float(m17(per_ticker(L, [name], ys))[name]) if ys else float("nan")
        except M17Refusal:
            out[label] = float("nan")
    return out


def _loto(q: pd.Series) -> dict:
    """М17 без каждой бумаги (среднее 16 остальных), размах и бумаги крайних значений."""
    s = float(q.sum())
    v = pd.Series({t: (s - float(x)) / (len(q) - 1) for t, x in q.items()})
    return {"min": float(v.min()), "min_ticker": str(v.idxmin()), "max": float(v.max()), "max_ticker": str(v.idxmax()),
            "range": float(v.max() - v.min())}


def robust(L: pd.DataFrame, names: list, years, base: str | None = None, tol: float = 0.0) -> dict:
    """Показатели устойчивости по каждому ряду: М17, медиана, минимум/максимум с бумагой, std (ddof = 1), улучшено/ухудшено/равно
    против столбца `base` (знак разности QLIKE бумаги: база − ряд; > tol — ряд лучше; |разность| ≤ tol — равно, отдельно; по умолчанию tol = 0 —
    точное равенство; таблица М17 задаёт tol, чтобы шум float 1e-13 между идентичными рядами не давал ложных «лучше/хуже»), М17 по годам, LOTO, кризисы."""
    ys = [y for y in years if y in set(L["year"].unique())]
    T = per_ticker(L, names, ys)
    M = m17(T)
    yr, ny = m17_by_year(L, names, ys)
    res = {}
    for n in names:
        q = T[n]
        r = {"years": ys, "n_tickers": len(T), "m17": float(M[n]), "median": float(q.median()), "min": float(q.min()),
             "min_ticker": str(q.idxmin()), "max": float(q.max()), "max_ticker": str(q.idxmax()), "std": float(q.std(ddof=1)),
             "by_year": yr[n], "n_tickers_year": ny, "loto": _loto(q), "crisis": _crisis(L, n, ys)}
        if base is not None and n != base:
            d = T[base] - q
            r.update({"n_impr": int((d > tol).sum()), "n_worse": int((d < -tol).sum()), "n_eq": int((d.abs() <= tol).sum())})
        else:
            r.update({"n_impr": None, "n_worse": None, "n_eq": None})
        res[n] = r
    return res


# ---- известный ответ (`m17_table --check-known`): синтетика 17 бумаг с разным числом наблюдений, ручной расчёт на Fraction ----
def _syn(years):
    """Бумага k, год y: n строк (n зависит от k, y; у T16 в 2020 — одна), потери a + j/100; база b = a + δ_k: δ = +0,1 (k < 10), 0 (k = 10, 11), −0,1."""
    from fractions import Fraction as F
    rows = []
    for k in range(N_TICKERS):
        for yi, y in enumerate(years):
            n = 1 if (k == 16 and y == 2020) else 2 + (k + 2 * yi) % 4
            for j in range(n):
                rows.append((f"T{k:02d}", y, F(1 + (7 * k + 3 * yi) % 11, 10) + F(j, 100), F(1, 10) if k < 10 else (F(0) if k < 12 else F(-1, 10))))
    return rows


def _exact(rows, ys):
    """Независимый ручной расчёт на дробях: Q_k, М17, D2, D1 по годам `ys`."""
    sel = [r for r in rows if r[1] in ys]
    Q = {}
    for t in sorted({r[0] for r in sel}):
        v = [r[2] for r in sel if r[0] == t]
        Q[t] = sum(v) / len(v)
    d1 = sum(sum(r[2] for r in sel if r[1] == y) / sum(1 for r in sel if r[1] == y) for y in ys) / len(ys)
    return Q, sum(Q.values()) / len(Q), sum(r[2] for r in sel) / len(sel), d1


def check_known() -> int:  # xtask: длинная — линейный перечень проверок известного ответа, каждая — одна строка ok()
    """Исполняемая проверка известного ответа: М17 ≠ D2 ≠ D1 вручную, устойчивость, отказы; через `align` на r = 1 и r = e. rc 0 — пройдено."""
    import statistics
    import sys

    from . import evalq
    fails: list = []

    def ok(cond, msg):
        print(("OK   " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)
    close = lambda a, b: abs(float(a) - float(b)) < 1e-12  # noqa: E731
    years = (2019, 2020, 2022)
    rows = _syn(years)
    L = pd.DataFrame({"ticker": [r[0] for r in rows], "year": [r[1] for r in rows], "a": [float(r[2]) for r in rows],
                      "b": [float(r[2] + r[3]) for r in rows]})
    Q, M, D2, D1 = _exact(rows, years)
    M, D2, D1 = float(M), float(D2), float(D1)
    res = robust(L, ["a", "b"], years, base="b")["a"]
    ok(close(res["m17"], M) and close(float(evalq.d2(L, ["a"], years)["a"]), D2) and close(float(evalq.d1(L, ["a"], years)["a"]), D1),
       f"М17 {res['m17']:.6f} / D2 {D2:.6f} / D1 {D1:.6f} совпали с ручным расчётом")
    ok(min(abs(float(M - D2)), abs(float(M - D1)), abs(float(D2 - D1))) > 1e-4, "М17, D2, D1 попарно различны (разное число наблюдений)")
    q = [float(v) for v in Q.values()]
    ok(close(res["median"], statistics.median(q)) and close(res["std"], statistics.stdev(q)) and close(res["min"], min(q)) and close(res["max"], max(q)),
       "медиана, std (ddof = 1), минимум и максимум совпали")
    ok(res["min_ticker"] == min(Q, key=Q.get) and res["max_ticker"] == max(Q, key=Q.get), "имена бумаг минимума и максимума")
    ok((res["n_impr"], res["n_worse"], res["n_eq"]) == (10, 5, 2), f"улучшено/ухудшено/равно {res['n_impr']}/{res['n_worse']}/{res['n_eq']} = 10/5/2")
    L2 = L.assign(b=L["a"] + 1e-13)  # шум float: tol = 0 видит «лучше» у всех 17, tol = 1e-9 — «равно» у всех 17
    r0, r1 = robust(L2, ["a", "b"], years, base="b")["a"], robust(L2, ["a", "b"], years, base="b", tol=1e-9)["a"]
    ok((r0["n_impr"], r0["n_eq"]) == (17, 0) and (r1["n_impr"], r1["n_worse"], r1["n_eq"]) == (0, 0, 17), "допуск равенства: шум 1e-13 — «лучше» при tol = 0, «равно» при tol = 1e-9")
    S = sum(Q.values())
    loto = [float((S - v) / 16) for v in Q.values()]
    ok(close(res["loto"]["min"], min(loto)) and close(res["loto"]["max"], max(loto)) and close(res["loto"]["range"], max(loto) - min(loto)), "LOTO: минимум, максимум, размах")
    exp_c = {"без 2020": (2019, 2022), "без 2022": (2019, 2020), "только 2020": (2020,), "только 2022": (2022,)}
    ok(all(close(res["crisis"][k], _exact(rows, v)[1]) for k, v in exp_c.items()), "кризисы: без 2020, без 2022, только 2020, только 2022")
    ok(all(close(res["by_year"][y], _exact(rows, (y,))[1]) for y in years), "М17 по годам")
    for lab, fn in (("16 бумаг", lambda: m17(per_ticker(L[L["ticker"] != "T16"], ["a"], years))),
                    ("бумаги без строк в окне (2021)", lambda: m17(per_ticker(L, ["a"], (2021,)))),
                    ("нечисловая потеря", lambda: per_ticker(L.assign(a=L["a"].where(L["ticker"] != "T00")), ["a"], years)),
                    ("таблица бумаг: у бумаги нет значения", lambda: m17(per_ticker(L, ["a"], years).assign(a=lambda t: t["a"].where(t.index != "T03"))))):
        try:
            fn()
            ok(False, f"отказ при {lab}")
        except M17Refusal as e:
            ok(True, f"отказ при {lab}: {e}")
    L16 = L[~((L["ticker"] == "T16") & (L["year"] == 2022))]
    yr, ny = m17_by_year(L16, ["a"], years)
    ok(np.isnan(yr.loc[2022, "a"]) and int(ny[2022]) == 16 and not np.isnan(yr.loc[2019, "a"]), "год без одной бумаги: М17 года — NaN (16 бумаг), другие годы считаются")
    # через align: бумага k — (k + 1) строк с r = 1 (потеря 0) и одна с r = e (потеря e − 2): Q_k = (e − 2)/(k + 2)
    e, fr, d0 = float(np.e), [], pd.Timestamp("2019-01-02")
    for k in range(N_TICKERS):
        for j in range(k + 2):
            fr.append((d0 + pd.Timedelta(days=j), f"T{k:02d}", 1.0, 1.0 if j < k + 1 else 1.0 / e))
    A = evalq.align({"m": pd.DataFrame(fr, columns=["date", "ticker", "rv", "f"])})
    Mx = (e - 2) / 17 * sum(1 / (k + 2) for k in range(N_TICKERS))
    D2x = 17 * (e - 2) / sum(k + 2 for k in range(N_TICKERS))
    ok(close(m17(per_ticker(A, ["m"], (2019,)))["m"], Mx) and close(float(evalq.d2(A, ["m"], (2019,))["m"]), D2x) and abs(Mx - D2x) > 1e-3,
       f"через align: М17 {Mx:.6f} ≠ D2 {D2x:.6f}, оба совпали с ручным")
    from . import m17_known_extra  # Р2-B: «без выходных», окно 24.02–24.03.2022, строгий dev, общий набор ключей
    m17_known_extra.known(ok)
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ" if not fails else f"ПРОВАЛЕНО: {len(fails)}")
    sys.stdout.flush()
    return 1 if fails else 0
