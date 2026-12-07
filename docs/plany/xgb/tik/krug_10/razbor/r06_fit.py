"""Разбор К10: повтор цикла якорей `st31_engine.forecast` с доступом к обучающим парам (диагностика и контрфактуалы «без взгляда в будущее»; пакет не меняется).
`run(name, h, variant)` -> DataFrame по строкам панели: ticker, date, opora (ln-прогноз после границ и замен), repl, а также диагностика регрессоров относительно обучающих пар:
  jmax_tr  — максимум J_t^λ среди обучающих пар регрессии; j0p — J_t^λ строки; out_j0 — J_t^λ строки выше максимума обучающих;
  out_any  — любой из шести скачков строки выше обучающего максимума; zJ — вклад всех членов скачков в ln-прогноз; min_rv, max_rv, mean_ln — статистики цели обучения.
variant — набор через «+»: base — как опора; clip — регрессоры (все столбцы кроме константы) обрезаны диапазоном обучающих пар [min, max] (в т.ч. три ln RV);
 clipJ — обрезаны только шесть скачков; q1 — нижняя граница прогноза = 1-й процентиль цели обучения (вместо минимума), верхняя прежняя; bnd — выход за границу даёт границу, а не среднее ln цели.
Все варианты — только по обучающим парам якоря (никаких данных после даты якоря)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.xgbtik import st25_k14 as K, st31_engine as E, st31_reg as G

JC = slice(4, 10)  # столбцы скачков в X: const, 3 ln RV, 6 скачков


def run(P: pd.DataFrame, name: str, h: int, variant: str = "base", pr=None) -> pd.DataFrame:
    own, win, graph = E.parse(name)
    pr = G.prep(P) if pr is None else pr
    raw = P[f"y{h}"].to_numpy(dtype=float)
    with np.errstate(all="ignore"):
        yln = np.log(raw + G.EPS)
    date, tp, tk, yr = P["date"].to_numpy(), P[f"tp{h}"].to_numpy(), P["ticker"].to_numpy(), P["date"].dt.year.to_numpy()
    base = pr.okw & np.isfinite(raw) & np.isfinite(yln) & ~pd.isna(tp) & ~K.defect_pairs(P, h)
    n = len(P)
    cols = {c: np.full(n, np.nan) for c in ("opora", "jmax_tr", "j0p", "zJ", "min_rv", "max_rv", "mean_ln", "b_J0", "p1_rv", "z", "lo", "hi")}
    repl, out_any, out_j0 = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
    why = np.zeros(n, int)  # 0 — без замены; 1 — непригодная строка / неконечный z; 2 — z ниже нижней границы; 3 — z выше верхней
    groups = list(P.groupby("ticker", sort=False).indices.items())
    for y in np.unique(yr):
        d = pd.Timestamp(int(y), 1, 1)
        m = G.train_mask(date, tp, base, d, graph, win)
        for t, ix in groups:
            te = ix[yr[ix] == y]
            cand = ix[m[ix]]
            if not len(te):
                continue
            f = G.fit(pr, own, raw, yln, cand, ix)
            if f is None:
                continue
            Xtr, _ = G.design_rows(pr, own, f.floor, f.tr)
            X, ok = G.design_rows(pr, own, f.floor, te)
            lo_x, hi_x = Xtr.min(axis=0), Xtr.max(axis=0)
            Xo = X.copy()
            if f.v0b is not None:
                Xo[:, -1] = np.clip(Xo[:, -1], f.v0b[0], f.v0b[1])
            tok = set(variant.split("+"))
            if "clip" in tok:
                Xo[:, 1:] = np.clip(Xo[:, 1:], lo_x[1:], hi_x[1:])
            elif "clipJ" in tok:
                Xo[:, JC] = np.clip(Xo[:, JC], lo_x[JC], hi_x[JC])
            with np.errstate(all="ignore"):
                z = Xo @ f.b
                rmin, rmax, mean_ln = f.stats
                p1 = float(np.percentile(raw[f.tr], 1.0))
                lo = np.log(p1) if "q1" in tok else np.log(rmin)
                hi = np.log(rmax) + np.log(G.K_UP) / G.LAM
                bad = ~ok | ~np.isfinite(z) | (z < lo) | (z > hi)
            # bnd — выход за границу даёт саму границу (а не среднее ln цели); непригодная строка и неконечный z — по-прежнему среднее
            zz = np.where(~ok | ~np.isfinite(z), mean_ln, np.clip(z, lo, hi)) if "bnd" in tok else np.where(bad, mean_ln, z)
            cols["opora"][te] = zz
            cols["z"][te] = z
            cols["lo"][te], cols["hi"][te] = lo, hi
            why[te] = np.where(~ok, 1, np.where(~np.isfinite(z), 1, np.where(z < lo, 2, np.where(z > hi, 3, 0))))
            repl[te] = bad
            cols["jmax_tr"][te] = hi_x[4]
            cols["j0p"][te] = X[:, 4]
            out_j0[te] = X[:, 4] > hi_x[4]
            out_any[te] = (X[:, JC] > hi_x[JC]).any(axis=1)
            cols["zJ"][te] = (X[:, JC] * f.b[JC]).sum(axis=1)
            cols["min_rv"][te], cols["max_rv"][te], cols["mean_ln"][te], cols["p1_rv"][te] = rmin, rmax, mean_ln, p1
            cols["b_J0"][te] = f.b[4]
    out = pd.DataFrame({"ticker": tk, "date": P["date"].to_numpy(), "repl": repl, "out_j0": out_j0, "out_any": out_any, "why": why, **cols})
    return out
