"""S-AM-EVAL (`S_AM_SPEC.md`, разд. 6.4, Ж-268 п. 5): фактическая величина изменения прогнозов S-AM против S-RCK — чистые функции по массивам; ничего не пишут.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Только описание, критериев не получает.
Публичное API:
- `QS` = (1, 5, 50, 95, 99) %; `SMALL` = 0,01 (доля дней с |·| > 1 %).
- `dist(x) -> dict`: квантили, с. о. (ddof = 0), среднее, доля |x| > 0,01.
- `change(d, F_am, F_rck, C_am, C_rck, pi_am, pi_rck, act, feat) -> DataFrame(item, scope, key, value)`: для ln(F_S-AM/F_S-RCK), ln(C_S-AM/C_S-RCK), π_S-AM − π_S-RCK — распределение на D_M и на активных днях, по годам; разложение ln(F/F) на помесячное среднее (календарный месяц выпуска d; часть уровня) и остаток (условная часть) с долями дисперсии (ddof = 0, доли складываются в 1); распределение длины окон span5 / span22 (сессий) и число дат с усечённым окном 22 на D_M."""
from __future__ import annotations

import numpy as np
import pandas as pd

QS, SMALL = (1, 5, 50, 95, 99), 0.01


def dist(x) -> dict:
    x = np.asarray(x, float)
    out = {"q%02d" % q: float(np.percentile(x, q)) for q in QS}
    return {**out, "sd": float(x.std()), "mean": float(x.mean()), "share_abs_gt_1pct": float((np.abs(x) > SMALL).mean()), "n": len(x)}


def _rows(item, x, d, act) -> list:
    d, out = pd.DatetimeIndex(d), []
    for scope, m in (("D_M", np.ones(len(x), bool)), ("active", np.asarray(act, bool))):
        out += [dict(item=item, scope=scope, key=k, value=v) for k, v in dist(x[m]).items()]
    for y in sorted(set(d.year)):
        out += [dict(item=item, scope="year %d" % y, key=k, value=v) for k, v in dist(x[d.year == y]).items()]
    return out


def split(x, d, act) -> list:
    """x = ln(F_S-AM/F_S-RCK) = помесячное среднее (уровень) + остаток (условная часть); var(x) = var(уровень) + var(остаток), ddof = 0."""
    x, out = np.asarray(x, float), []
    lvl = pd.Series(x).groupby(pd.DatetimeIndex(d).to_period("M").astype(str).to_numpy()).transform("mean").to_numpy()
    for scope, m in (("D_M", np.ones(len(x), bool)), ("active", np.asarray(act, bool))):
        tot = float(np.var(x[m]))
        sl, sr = float(np.var(lvl[m])), float(np.var((x - lvl)[m]))
        out += [dict(item="split_lnF", scope=scope, key=k, value=v) for k, v in (("var_total", tot), ("var_level", sl), ("var_resid", sr), ("share_level", sl / tot if tot > 0 else np.nan),
                                                                                  ("share_resid", sr / tot if tot > 0 else np.nan), ("share_sum_gap", (sl + sr) / tot - 1.0 if tot > 0 else np.nan))]
    return out


def change(d, F_am, F_rck, C_am, C_rck, pi_am, pi_rck, act, feat: pd.DataFrame) -> pd.DataFrame:
    lf = np.log(np.asarray(F_am, float) / np.asarray(F_rck, float))
    lc = np.log(np.asarray(C_am, float) / np.asarray(C_rck, float))
    dp = np.asarray(pi_am, float) - np.asarray(pi_rck, float)
    rows = _rows("ln(F_S-AM/F_S-RCK)", lf, d, act) + _rows("ln(C_S-AM/C_S-RCK)", lc, d, act) + _rows("pi_S-AM - pi_S-RCK", dp, d, act) + split(lf, d, act)
    for c in ("span5", "span22"):
        s = feat[c].to_numpy(float)
        n_nan, s = int((~np.isfinite(s)).sum()), s[np.isfinite(s)]
        rows += [dict(item=c, scope="D_M", key=k, value=float(v)) for k, v in (("q05", np.percentile(s, 5)), ("q50", np.percentile(s, 50)), ("q95", np.percentile(s, 95)), ("mean", s.mean()), ("min", s.min()), ("max", s.max()), ("n_undefined", n_nan))]
    rows.append(dict(item="trunc22", scope="D_M", key="n_dates", value=float(feat["trunc22"].astype(bool).sum())))
    return pd.DataFrame(rows)
