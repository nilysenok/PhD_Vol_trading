"""S-AM-EVAL (`S_AM_SPEC.md`, разд. 6.6): параметры, выбор λ по месяцам. Читает СОХРАНЁННЫЕ ряды `AM/{am,amt,amx,amp}.parquet` (формат `r_walk.assemble`: d, t_plus, …, refit_R, active, lam, w_*, G_*, c, m, n_train, gam_c, gam_p, th_c0, th_p0, th_c1, th_p1 (+ theta_q у AMX)); ничего не обучает и не пишет.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Параметры — без интерпретации (они не называются восстановленными, Ж-268 п. 4).
Публичное API:
- `VARS`, `DAYCOLS` — колонки по дням (не месяца); `PCOLS` — параметры θ; `months(df)`: первая строка каждого месяца переоценки (`refit_R`) среди активных дней.
- `params(frames) -> long(variant, kind, item, key, value)`: месяцы (активных, θ = 0 (λ* = 0), доля θ ≠ 0), число месяцев по λ*, квантили параметров месяцев θ ≠ 0, n_train (медиана).
- `sel(frames) -> DataFrame`: по месяцам: variant + все колонки месяца кроме дневных.
- `diag(frames) -> dict`: строки «показ» DEC: доля месяцев с θ ≠ 0 у каждого ряда и распределение λ*."""
from __future__ import annotations

import numpy as np
import pandas as pd

VARS = ("S-AM", "S-AMT", "S-AMX", "S-AMP")
DAYCOLS = ("d", "t_plus", "rv", "cfg8", "C", "F_fr", "X1_R", "F", "pi", "beta_gap", "refit_date", "active")
PCOLS = ("gam_c", "gam_p", "th_c0", "th_p0", "th_c1", "th_p1", "theta_q")
QS = (0.05, 0.5, 0.95)


def months(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["active"].astype(bool)].groupby("refit_R", sort=True).first().reset_index()


def _row(v, kind, item, key, value) -> dict:
    return dict(variant=v, kind=kind, item=item, key=key, value=value)


def params(frames: dict) -> pd.DataFrame:
    out = []
    for v in VARS:
        m = months(frames[v])
        lam = m["lam"].fillna(0.0)
        nz = m[lam > 0]
        out += [_row(v, "months", "active", "", len(m)), _row(v, "months", "theta_zero", "", int((lam == 0.0).sum())), _row(v, "months", "share_theta_nonzero", "", len(nz) / len(m) if len(m) else float("nan"))]
        out += [_row(v, "lam", "%g" % x, "", int((lam == x).sum())) for x in sorted(lam.unique())]
        out.append(_row(v, "n_train", "median", "", float(np.median(m["n_train"]))))
        for c in [c for c in PCOLS if c in nz.columns and len(nz)]:
            out += [_row(v, "param_q", c, "q%02d" % round(100 * q), float(np.quantile(nz[c], q))) for q in QS]
    return pd.DataFrame(out)


def sel(frames: dict) -> pd.DataFrame:
    out = []
    for v in VARS:
        t = months(frames[v])
        t.insert(0, "variant", v)
        out.append(t.drop(columns=[c for c in DAYCOLS if c in t.columns]))
    return pd.concat(out, ignore_index=True)


def diag(frames: dict) -> dict:
    out = {}
    for v in VARS:
        lam = months(frames[v])["lam"].fillna(0.0)
        out["доля месяцев с θ ≠ 0 (%s)" % v] = float((lam > 0).mean()) if len(lam) else float("nan")
        out["распределение λ*, месяцев (%s)" % v] = "; ".join("%g: %d" % (x, int((lam == x).sum())) for x in sorted(lam.unique()))
    return out
