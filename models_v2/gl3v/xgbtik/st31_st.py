"""Круг 10 (лист К10-Л1): справка `st` — «старая опора честно»: регрессия прежней опоры gp (`st14_har.fit` / `predict`: 1, ln d0, ln w0, ln m0, sn0, v0 с границами v0 и полом; без скачков и без границ прогноза;
вся история; цель — пары с целью до 01.01.y, как `windows.split` final_train без окна), оценённая для года y и применённая ко ВСЕМ строкам года y — на строках обучения и оценки одинаково.
Набор пар — как у ячейки `T18gp_0` (`st12_cell._prep`: строки бумаги с известной целью; цель ln(RV + EPS); fallback — среднее цели обучения; границы v0 — по обучающим строкам). Известный ответ: на строках года Y значения
равны опоре ячейки `T18gp_0` якоря Y (`sverka`: якоря 2017–2021, допуск 1e-10). Меньше MIN_ROWS пригодных строк — строки года без опоры (`net`)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import store
from .consts import CELLS, EPS
from .st14_har import bounds_of, components, fit, predict, usable
from .st31_reg import to_f

NAME = "st"
TOL = 1e-10


def forecast(p: pd.DataFrame, h: int) -> tuple:
    """Ряд справки `st` на все строки панели (отсортирована по бумаге и дате). Столбцы — как у рядов `st31_engine`; pravilo — `st` | `net`."""
    df = p.join(components(p))
    raw = p[f"y{h}"].to_numpy(dtype=float)
    with np.errstate(all="ignore"):
        y = np.log(raw + EPS)
    date, tp, yr, tk = p["date"].to_numpy(), p[f"tp{h}"].to_numpy(), p["date"].dt.year.to_numpy(), p["ticker"].to_numpy()
    f, opora, repl, npar = np.full(len(p), np.nan), np.full(len(p), np.nan), np.zeros(len(p), bool), np.zeros(len(p), int)
    rule = np.full(len(p), "net", dtype=object)
    for t, ix in p.groupby("ticker", sort=False).indices.items():
        sub = ix[np.isfinite(raw[ix])]  # строки бумаги с известной целью (как `_prep`)
        d, ys = df.iloc[sub].reset_index(drop=True), y[sub]
        for Y in np.unique(yr[ix]):
            m = tp[sub] < np.datetime64(pd.Timestamp(int(Y), 1, 1))
            te = ix[yr[ix] == Y]
            if not m.any():
                continue
            fitted = fit(d, ys, m, "gp")
            if fitted[0] is None:
                continue
            with np.errstate(all="ignore"):  # как в `st14_cell._base`: строки с крайними регрессорами дают предупреждения BLAS, значения те же
                z = predict(df.iloc[te], fitted, float(np.mean(ys[m])), bounds_of(d[m]))
            f[te], opora[te], rule[te] = to_f(z), np.log(to_f(z)), NAME
            npar[te] = int(usable(d[m], "o", fitted[1]).sum())
    fr = pd.DataFrame({"ticker": tk, "date": p["date"].to_numpy(), "h": np.int64(h), "f": f, "opora": opora, "repl": repl, "yakor": yr.astype(np.int64),
                       "pravilo": rule.astype(str), "n_par": npar.astype(np.int64)})
    return fr, {}


def sverka(p: pd.DataFrame, fr_by_h: dict, root=CELLS) -> bool:
    """Справка против готовых ячеек `T18gp_0` (якоря 2017–2021): значения yhat ячейки равны `opora` ряда `st` на тех же (бумага, дата); допуск 1e-10. Печатает по h: ячеек, строк, макс. расхождение."""
    ok = True
    for h, fr in fr_by_h.items():
        key = fr.set_index(["ticker", "date"])["opora"]
        worst, rows, cells = 0.0, 0, 0
        for t in sorted(p["ticker"].unique()):
            for Y in range(2017, 2022):
                pq, _ = store.paths("T18gp_0", t, h, Y, root)
                c = pd.read_parquet(pq, columns=["ticker", "date", "yhat"])
                mine = key.reindex(pd.MultiIndex.from_frame(c[["ticker", "date"]])).to_numpy()
                diff = np.abs(mine - c["yhat"].to_numpy())
                worst = max(worst, float(np.nanmax(diff))) if len(diff) else worst
                ok &= bool(np.isfinite(mine).all())
                rows, cells = rows + len(c), cells + 1
        good = ok and worst <= TOL
        print(f"st vs T18gp_0 h{h}: ячеек {cells}, строк {rows}, макс. расхождение {worst:.3e} -> {'ok' if worst <= TOL else 'НЕ СОВПАЛО'}")
        ok = good
    return ok
