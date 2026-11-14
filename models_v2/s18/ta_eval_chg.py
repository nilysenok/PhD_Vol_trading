"""S-TA-EVAL (`S_TA_SPEC.md`, разд. 6.4, Ж-269 п. 6): фактическая величина изменения доверия и прогноза S-TA, S-TAC, S-TAX, S-TAP против S-RCK — чистые функции по массивам; ничего не пишут.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Только описание, критериев не получает.
Публичное API:
- `QS` = (1, 5, 50, 95, 99) %; `SMALL` = 0,01 (доля дней с |·| > 1 %); `VARS` — четыре ряда.
- `dist(x) -> dict`: квантили, с. о. (ddof = 0), среднее, доля |x| > 0,01, n.
- `change(d, s, frames) -> DataFrame(variant, item, scope, key, value)`: для π_v − π_S-RCK и ln(F_v/F_S-RCK): D_M, по годам, по состояниям N (s = 0) и E (s = 1);
  для S-TA — разложение ln(F/F) на помесячное среднее (календарный месяц выпуска d; связь с DX-LVL) и остаток, доли дисперсии (ddof = 0, складываются в 1)."""
from __future__ import annotations

import numpy as np
import pandas as pd

QS, SMALL = (1, 5, 50, 95, 99), 0.01
VARS = ("S-TA", "S-TAC", "S-TAX", "S-TAP")


def dist(x) -> dict:
    x = np.asarray(x, float)
    out = {"q%02d" % q: float(np.percentile(x, q)) for q in QS}
    return {**out, "sd": float(x.std()), "mean": float(x.mean()), "share_abs_gt_1pct": float((np.abs(x) > SMALL).mean()), "n": len(x)}


def _scopes(d, s) -> list:
    d, s = pd.DatetimeIndex(d), np.asarray(s)
    sc = [("D_M", np.ones(len(d), bool))] + [("year %d" % y, d.year == y) for y in sorted(set(d.year))]
    return sc + [("state N (s=0)", s == 0), ("state E (s=1)", s == 1)]


def _rows(v, item, x, d, s) -> list:
    return [dict(variant=v, item=item, scope=sc, key=k, value=val) for sc, m in _scopes(d, s) for k, val in dist(x[m]).items()]


def split(x, d) -> list:
    """x = ln(F_S-TA/F_S-RCK) = помесячное среднее (уровень) + остаток (условная часть); var(x) = var(уровень) + var(остаток), ddof = 0."""
    x, d = np.asarray(x, float), pd.DatetimeIndex(d)
    lvl = pd.Series(x).groupby(d.year.to_numpy() * 100 + d.month.to_numpy()).transform("mean").to_numpy()
    tot, sl, sr = float(np.var(x)), float(np.var(lvl)), float(np.var(x - lvl))
    return [dict(variant="S-TA", item="split_lnF", scope="D_M", key=k, value=v) for k, v in (("var_total", tot), ("var_level", sl), ("var_resid", sr), ("share_level", sl / tot if tot > 0 else np.nan),
                                                                                              ("share_resid", sr / tot if tot > 0 else np.nan), ("share_sum_gap", (sl + sr) / tot - 1.0 if tot > 0 else np.nan))]


def change(d, s, frames: dict) -> pd.DataFrame:
    r, rows = frames["S-RCK"], []
    for v in VARS:
        a = frames[v]
        rows += _rows(v, "pi - pi_S-RCK", a["pi"].to_numpy(float) - r["pi"].to_numpy(float), d, s)
        rows += _rows(v, "ln(F/F_S-RCK)", np.log(a["F"].to_numpy(float) / r["F"].to_numpy(float)), d, s)
    rows += split(np.log(frames["S-TA"]["F"].to_numpy(float) / r["F"].to_numpy(float)), d)
    return pd.DataFrame(rows)
