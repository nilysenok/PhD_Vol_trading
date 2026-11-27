"""T3, цикл 4, h = 22: ступень SHR — PIT-сжатие формы прогноза внутри бумаги (карточка `T3/C4/C4_CARD.md`, гипотеза G2).

F' = c · exp(m_i + b · (ln F − m_i)); m_i — среднее ln F бумаги i по закрытым парам (t⁺ ≤ d); b — наклон регрессии ln RV на ln F
внутри бумаги по закрытым парам, обрезан в [B_LO, 1] (только сжатие); c = mean(RV / exp(m_i + b(ln F − m_i))) по закрытым парам (КЛ3-стиль).
Закрытые пары для даты d — строки ряда с t⁺ ≤ d (правило `KAL/PROTOKOL_KAL.md` разд. 1). Меньше MIN_T закрытых пар у бумаги или меньше
MIN_PAIRS в сумме — прогноз бумаги без изменений (b = 1, c = 1). Ничего не подбирается: B_LO, MIN_T, MIN_PAIRS объявлены в карточке до счёта.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

B_LO, MIN_T, MIN_PAIRS = 0.25, 60, 1020  # 1020 = 17 бумаг × 60


def params(x, z, y, tk, n_t: int):
    """(eligible[n_t], m[n_t], b, c) по закрытым парам: x = ln F, z = ln RV, y = RV, tk — код бумаги."""
    n = np.bincount(tk, minlength=n_t).astype(float)
    ok = n >= MIN_T
    if ok.sum() == 0 or n[ok].sum() < MIN_PAIRS:
        return ok, np.zeros(n_t), 1.0, 1.0
    sx, sz = np.bincount(tk, x, n_t), np.bincount(tk, z, n_t)
    sxx, sxz = np.bincount(tk, x * x, n_t), np.bincount(tk, x * z, n_t)
    nn = np.where(ok, n, 1.0)
    m = sx / nn
    den = float(np.sum(np.where(ok, sxx - sx * sx / nn, 0.0)))
    b = 1.0 if den <= 0 else float(np.clip(np.sum(np.where(ok, sxz - sx * sz / nn, 0.0)) / den, B_LO, 1.0))
    use = ok[tk]
    g = np.exp(m[tk] + b * (x - m[tk]))
    c = float(np.mean(y[use] / g[use]))
    return ok, m, b, c


def shrink(df: pd.DataFrame) -> pd.DataFrame:
    """df: date, ticker, rv, f, tp (дата цели); вход — ряд одного горизонта. Возвращает копию с f' и столбцами b, c (диагностика)."""
    d = df.sort_values(["date", "ticker"]).reset_index(drop=True)
    assert (d["rv"] > 0).all() and (d["f"] > 0).all() and d["tp"].notna().all()
    codes, names = pd.factorize(d["ticker"])
    x, z, y = np.log(d["f"].to_numpy(float)), np.log(d["rv"].to_numpy(float)), d["rv"].to_numpy(float)
    tp = d["tp"].to_numpy("datetime64[ns]")
    order = np.argsort(tp, kind="stable")
    tps = tp[order]
    out, bb, cc = d["f"].to_numpy(float).copy(), np.ones(len(d)), np.ones(len(d))
    dates = d["date"].to_numpy("datetime64[ns]")
    for dt in np.unique(dates):
        rows = np.flatnonzero(dates == dt)
        pos = int(np.searchsorted(tps, dt, side="right"))  # закрыты пары с t⁺ ≤ d
        cl = order[:pos]
        ok, m, b, c = params(x[cl], z[cl], y[cl], codes[cl], len(names))
        use = ok[codes[rows]]
        r = rows[use]
        out[r] = c * np.exp(m[codes[r]] + b * (x[r] - m[codes[r]]))
        bb[r], cc[r] = b, c
    return d.assign(f=out, b=bb, c=cc)
