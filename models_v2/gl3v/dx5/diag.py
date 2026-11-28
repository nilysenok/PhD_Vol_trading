"""Диагностики Р5-DX: эконометрика против ML по срезам, общие плохие дни, уровень против динамики (смещение PIT), корреляции ошибок.

Срезы по годам, режимам — пул строк (D2-стиль); по бумагам — среднее строк бумаги; М17 — как в `oracle.m17`. Всё — описание «задним числом», не правило.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import oracle as O
from .inputs import ECON, ML, NN

WIN, MIN_PAIRS = 250, 60


def lg(T: pd.DataFrame, n: str) -> np.ndarray:
    """Потеря компонента на ансамбле зёрен (геометрическое среднее прогнозов)."""
    return O.loss(np.log(T["rv"].to_numpy(float)), T[f"lnF_{n}"].to_numpy(float))


def comp_m17(T: pd.DataFrame, names: list) -> pd.DataFrame:
    w = O.row_w(T["ticker"])
    return pd.DataFrame([{"comp": n, "m17_geo": O.m17(lg(T, n), w), "m17_seedmean": O.m17(T[f"L_{n}"].to_numpy(float), w)} for n in names])


def _fam(row: dict, names: list, fam: tuple) -> float:
    v = [row[n] for n in names if n in fam]
    return min(v) if v else float("nan")


def groups(T: pd.DataFrame, names: list) -> pd.DataFrame:
    """Средняя потеря по срезам (год, бумага, σ-режим, режим скачков, 6 режимов), семейства: эконометрика (min), ML (min), нейросети (min)."""
    rows = []
    D = pd.DataFrame({n: lg(T, n) for n in names})
    for gt, col in (("год", "year"), ("бумага", "ticker"), ("σ (0 низкий, 2 высокий)", "sig"), ("скачок вчера (0 нет, 1 да)", "jmp"), ("режим σ×скачок", "reg")):
        for g, idx in D.groupby(T[col].to_numpy()).groups.items():
            r = {n: float(D.loc[idx, n].mean()) for n in names}
            e, m, nn = _fam(r, names, ECON), _fam(r, names, ML), _fam(r, names, NN)
            win = min((("эконометрика", e), ("ML", m), ("нейросеть", nn)), key=lambda t: (np.isnan(t[1]), t[1]))[0]
            rows.append({"срез": gt, "группа": g, "n": len(idx), **{n: r[n] for n in names}, "эконометрика": e, "ML": m, "нейросеть": nn,
                         "эконометрика_против_ML_%": 100 * (1 - e / m) if m > 0 else np.nan, "лучшее_семейство": win})
    return pd.DataFrame(rows)


def bad_days(T: pd.DataFrame, names: list, q: float = 0.9) -> pd.DataFrame:
    """Общие плохие дни: строка плохая для компонента, если его потеря ≥ его же q-квантиля на окне. Доли строк и доля потерь в строках, плохих для всех."""
    D = pd.DataFrame({n: lg(T, n) for n in names})
    B = D.ge(D.quantile(q), axis=1)
    allb = B.all(axis=1)
    tot = D.sum()
    out = [{"компонент": n, "q": q, "доля_плохих_строк_%": 100 * B[n].mean(), "доля_потерь_в_плохих_%": 100 * D.loc[B[n], n].sum() / tot[n],
            "доля_потерь_в_общих_плохих_%": 100 * D.loc[allb, n].sum() / tot[n],
            "P(все плохие при плохом компоненте)_%": 100 * allb[B[n]].mean() if B[n].any() else np.nan} for n in names]
    out.append({"компонент": "все", "q": q, "доля_плохих_строк_%": 100 * allb.mean(), "доля_потерь_в_плохих_%": np.nan,
                "доля_потерь_в_общих_плохих_%": np.nan, "P(все плохие при плохом компоненте)_%": np.nan})
    return pd.DataFrame(out)


def pit_c(d, tp, r, win: int = WIN, min_n: int = MIN_PAIRS, future: bool = False) -> np.ndarray:
    """Смещение уровня на дату d_i одной бумаги: среднее r = rv/F по последним `win` закрытым парам (t⁺_j < d_i); меньше `min_n` пар — 1.
    Строки — в порядке дат бумаги; t⁺ монотонна. future=True — МУТАНТ: окно [i, i+win) включает будущие пары."""
    d, tp, r = np.asarray(d, "datetime64[ns]"), np.asarray(tp, "datetime64[ns]"), np.asarray(r, float)
    cs = np.concatenate([[0.0], np.cumsum(r)])
    n = len(r)
    hi = np.searchsorted(tp, d, side="left")  # число закрытых пар к дате прогноза
    lo = np.maximum(hi - win, 0)
    if future:
        lo, hi = np.arange(n), np.minimum(np.arange(n) + win, n)
    cnt = hi - lo
    return np.where(cnt >= min_n, (cs[hi] - cs[lo]) / np.maximum(cnt, 1), 1.0)


def level_vs_dyn(T: pd.DataFrame, names: list, mask, future: bool = False) -> tuple:
    """Уровень против динамики. Смещение считается по ВСЕМ строкам бумаги (закрытые пары до даты), затем берётся окно `mask`.
    Столбцы: М17 как есть; после PIT-поправки уровня c_pit; после идеальной калибровки год×бумага (знание будущего: потолок «уровня»);
    остаток после неё — динамика + шум. Возвращает (таблица по компонентам, таблица смещения по годам)."""
    w = O.row_w(T.loc[mask, "ticker"])
    lnrv = np.log(T["rv"].to_numpy(float))
    rows, yrs = [], []
    for n in names:
        lnf = T[f"lnF_{n}"].to_numpy(float)
        r = np.exp(lnrv - lnf)
        c = np.ones(len(T))
        for _, idx in T.groupby("ticker").indices.items():
            c[idx] = pit_c(T["date"].to_numpy()[idx], T["tp"].to_numpy()[idx], r[idx], future=future)
        m = np.asarray(mask)
        raw, pit = O.loss(lnrv, lnf)[m], O.loss(lnrv, lnf + np.log(c))[m]
        ty = np.char.add(T.loc[m, "ticker"].to_numpy(str), T.loc[m, "year"].to_numpy(str))
        ideal = O.loss(lnrv[m], lnf[m] + O.level_c(lnrv[m], lnf[m], w, ty))
        e = lnrv[m] - lnf[m]
        dm = lambda x: x - pd.Series(x).groupby(ty).transform("mean").to_numpy()  # noqa: E731
        rows.append({"компонент": n, "М17": O.m17(raw, w), "М17_после_PIT_уровня": O.m17(pit, w), "М17_идеальный_уровень_бумага_год": O.m17(ideal, w),
                     "уровень_PIT_%": 100 * (1 - O.m17(pit, w) / O.m17(raw, w)), "уровень_идеал_%": 100 * (1 - O.m17(ideal, w) / O.m17(raw, w)),
                     "corr_динамики": float(np.corrcoef(dm(lnrv[m]), dm(lnf[m]))[0, 1]), "сред_смещение_ln": float(np.average(e, weights=w))})
        yy = pd.DataFrame({"y": T.loc[m, "year"].to_numpy(), "b": np.log(c[m])}).groupby("y")["b"].mean()
        yrs += [{"компонент": n, "год": int(y), "сред_ln_c_PIT": float(v)} for y, v in yy.items()]
    return pd.DataFrame(rows), pd.DataFrame(yrs)


def corr(T: pd.DataFrame, names: list) -> pd.DataFrame:
    """Корреляции: ошибка e = ln rv − ln F (Пирсон), динамика e без среднего год×бумага, ранги потерь (Спирмен). Длинный формат."""
    lnrv = np.log(T["rv"].to_numpy(float))
    ty = T["ticker"].astype(str) + T["year"].astype(str)
    E = pd.DataFrame({n: lnrv - T[f"lnF_{n}"].to_numpy(float) for n in names})
    Dy = E - E.groupby(ty.to_numpy()).transform("mean")
    Ls = pd.DataFrame({n: lg(T, n) for n in names})
    out = []
    for kind, M, how in (("ошибка e", E, "pearson"), ("динамика e", Dy, "pearson"), ("потери", Ls, "spearman")):
        C = M.corr(method=how)
        out += [{"вид": kind, "a": a, "b": b, "corr": float(C.loc[a, b])} for i, a in enumerate(names) for b in names[i + 1:]]
    return pd.DataFrame(out)
