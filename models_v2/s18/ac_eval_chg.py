"""S-AC-EVAL (`S_AL_SPEC.md` разд. 6.4, 6.6 с заменой AL → AC; `S_AC_SPEC.md` разд. 8.2): фактическая величина изменения прогнозов и доли ничьих / изменённых λ* — чистые функции по массивам; ничего не пишут.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Только описание, критериев не получает.
Публичное API:
- `QS` = (1, 5, 50, 95, 99) %; `SMALL` = 0,01; `ITEMS` — пары (числитель, знаменатель) для ln(F/F): AC/ACT, AC/RCK, ACT/RCK, ACO/RCK, ACP/RCK, AC/ACO.
- `dist(x)`: квантили, с. о. (ddof = 0), среднее, доля |x| > 0,01, n.
- `change(d, frames, act) -> DataFrame(item, scope, key, value)`: ln(F/F) и π − π по D_M, по годам, на активных днях; разложение ln(F_AC/F_ACT) на помесячное среднее (календарный месяц выпуска d) и остаток, доли дисперсии (ddof = 0, складываются в 1).
- `ties(frames) -> DataFrame(variant, item, key, value)`: у каждого ряда доля дней с ничьей (`tie`), доля активных дней с изменённым λ* (λ ≠ λ другой процедуры), распределение λ* по значениям."""
from __future__ import annotations

import numpy as np
import pandas as pd

QS, SMALL = (1, 5, 50, 95, 99), 0.01
ITEMS = (("S-AC", "S-ACT"), ("S-AC", "S-RCK"), ("S-ACT", "S-RCK"), ("S-ACO", "S-RCK"), ("S-ACP", "S-RCK"), ("S-AC", "S-ACO"))
VARS = ("S-AC", "S-ACT", "S-ACP", "S-ACO")


def dist(x) -> dict:
    x = np.asarray(x, float)
    out = {"q%02d" % q: float(np.percentile(x, q)) for q in QS}
    return {**out, "sd": float(x.std()), "mean": float(x.mean()), "share_abs_gt_1pct": float((np.abs(x) > SMALL).mean()), "n": len(x)}


def _scopes(d, act) -> list:
    d = pd.DatetimeIndex(d)
    return [("D_M", np.ones(len(d), bool)), ("active d>=2020-08-03", np.asarray(act, bool))] + [("year %d" % y, d.year == y) for y in sorted(set(d.year))]


def _rows(item, x, d, act) -> list:
    return [dict(item=item, scope=sc, key=k, value=v) for sc, m in _scopes(d, act) for k, v in dist(x[m]).items()]


def split(x, d) -> list:
    """x = ln(F_AC/F_ACT) = помесячное среднее (уровень) + остаток (условная часть); var(x) = var(уровень) + var(остаток), ddof = 0."""
    x, d = np.asarray(x, float), pd.DatetimeIndex(d)
    lvl = pd.Series(x).groupby(d.year.to_numpy() * 100 + d.month.to_numpy()).transform("mean").to_numpy()
    tot, sl, sr = float(np.var(x)), float(np.var(lvl)), float(np.var(x - lvl))
    return [dict(item="split_lnF(AC/ACT)", scope="D_M", key=k, value=v) for k, v in (("var_total", tot), ("var_level", sl), ("var_resid", sr), ("share_level", sl / tot if tot > 0 else np.nan),
                                                                                    ("share_resid", sr / tot if tot > 0 else np.nan), ("share_sum_gap", (sl + sr) / tot - 1.0 if tot > 0 else np.nan))]


def change(d, frames: dict, act) -> pd.DataFrame:
    rows = []
    for a, b in ITEMS:
        rows += _rows("ln(F_%s/F_%s)" % (a, b), np.log(frames[a]["F"].to_numpy(float) / frames[b]["F"].to_numpy(float)), d, act)
    for v in VARS:
        rows += _rows("pi_%s - pi_S-RCK" % v, frames[v]["pi"].to_numpy(float) - frames["S-RCK"]["pi"].to_numpy(float), d, act)
    rows += split(np.log(frames["S-AC"]["F"].to_numpy(float) / frames["S-ACT"]["F"].to_numpy(float)), d)
    return pd.DataFrame(rows)


def ties(frames: dict) -> pd.DataFrame:
    rows = []
    for v in VARS:
        a = frames[v]
        act, lam, lo = a["active"].to_numpy(bool), a["lam"].to_numpy(float), a["lam_other"].to_numpy(float)
        ok = act & np.isfinite(lam) & np.isfinite(lo)
        rows += [dict(variant=v, item="доля дней с ничьей (все даты)", key="share_tie_days", value=float(a["tie"].to_numpy(bool).mean())),
                 dict(variant=v, item="доля дней с ничьей (активные дни)", key="share_tie_active", value=float(a["tie"].to_numpy(bool)[act].mean()) if act.any() else np.nan),
                 dict(variant=v, item="доля активных дней с изменённым λ*", key="share_lam_changed_active", value=float((lam[ok] != lo[ok]).mean()) if ok.any() else np.nan),
                 dict(variant=v, item="активных дней", key="n_active", value=float(act.sum()))]
        vals = lam[act & np.isfinite(lam)]
        rows += [dict(variant=v, item="распределение λ* (активные дни)", key="lam=%g" % g, value=float((vals == g).mean())) for g in sorted(set(vals))]
    return pd.DataFrame(rows)
