"""HARJ-K5: FILTR.csv — замены фильтром корневой формы по горизонтам и годам для выбранной клетки и каждой клетки из A, и М17 full справочно БЕЗ замен там, где ŷ > 0 (чтобы видеть, держится ли
попадание в коридор на фильтре). Это не новая спецификация и не просмотр для выбора: ряд пересчитывается тем же движком, фильтр и правило выбора не меняются; ŷ — прогноз в шкале формы до фильтра.
Строка с ŷ ≤ 0 (или не конечным ŷ) остаётся с заменой: квадрат отрицательного прогноза не является прогнозом."""
from __future__ import annotations

from unittest import mock

import numpy as np
import pandas as pd

from models_v2.gl3v.harj_h1 import metr
from models_v2.gl3v.harj_k3 import k3_dvizhok as D, k3_spec as S3

from . import k5_spec as S


def raw_forecast(p: pd.DataFrame, st, h: int, scope: str) -> tuple:
    """(ряд движка, кадр (ticker, date, yhat) с ŷ до фильтра): движок вызывается как есть, фильтр и подгонка только записывают прогноз."""
    seen, zs = {}, []
    orig_filt, orig_fit = D.filt, D._fit_ticker  # noqa: SLF001

    def filt(z, lo, hi, mean):
        seen["z"] = np.array(z, dtype=float)
        return orig_filt(z, lo, hi, mean)

    def fit(X, yt, tr, te, tk, t, form, a, st_):
        j, z, repl, meta = orig_fit(X, yt, tr, te, tk, t, form, a, st_)
        zs.append(pd.DataFrame({"ticker": tk[j], "date": p["date"].to_numpy()[j], "yhat": seen["z"]}))
        return j, z, repl, meta

    with mock.patch.object(D, "filt", filt), mock.patch.object(D, "_fit_ticker", fit):
        fr, _ = D.forecast(p, st, h, scope)
    return fr, pd.concat(zs, ignore_index=True)


def without_replacements(fr: pd.DataFrame, yhat: pd.DataFrame) -> tuple:
    """Ряд, где замены с ŷ > 0 отменены (f = ŷ²), и число таких строк; замены с ŷ ≤ 0 или не конечным ŷ остаются."""
    m = fr.merge(yhat, on=["ticker", "date"], how="left", validate="one_to_one")
    undo = m["repl"].to_numpy() & np.isfinite(m["yhat"].to_numpy()) & (m["yhat"].to_numpy() > 0)
    out = fr.copy()
    out["f"] = np.where(undo, np.clip(m["yhat"].to_numpy() ** 2, S3.EPS, None), fr["f"].to_numpy())
    return out, int(undo.sum())


def rows(sid: str, role: str, st, p: pd.DataFrame) -> list:
    """Строки FILTR.csv клетки: по горизонту и году — замен (ряд full); итог — замен, из них с ŷ > 0 и ≤ 0, М17 full с фильтром и без замен при ŷ > 0, разность."""
    out = []
    for h in S.HORIZONS:
        fr, yhat = raw_forecast(p, st, h, "full")
        nof, n_pos = without_replacements(fr, yhat)
        by = fr.groupby(pd.to_datetime(fr["date"]).dt.year)["repl"].sum()
        base = {"id": sid, "роль": role, "h": h}
        out += [{**base, "год": y, "замен": int(by.get(y, 0))} for y in S.FULL_YEARS]
        q_f, q_n = metr.m17_of(fr, "full"), metr.m17_of(nof, "full")
        out.append({**base, "год": "итог", "замен": int(fr["repl"].sum()), "из_них_ŷ_больше_0": n_pos, "из_них_ŷ_не_больше_0": int(fr["repl"].sum()) - n_pos,
                    "М17_full_с_фильтром": q_f, "М17_full_без_замен_ŷ>0": q_n, "разность": q_n - q_f})
    return out
