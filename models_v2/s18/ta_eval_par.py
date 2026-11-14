"""S-TA-EVAL (`S_TA_SPEC.md`, разд. 6.4): выбранные α, среднее α_eff по годам, доля месяцев b ≠ 0, ā по годам. Читает СОХРАНЁННЫЕ ряды `TA/{ta,tac,tax,tap}.parquet`; ничего не обучает и не пишет.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Параметры — без интерпретации (они не называются восстановленными).
Публичное API:
- `VARS`; `params(frames) -> long(variant, kind, item, key, value)`: доли дней по сетке α по состояниям (alpha_N, alpha_E), среднее α_eff по годам (дни с новыми парами), у S-TAX — доли месяцев по b и месяцев b ≠ 0,
  у S-TAC — среднее ā по годам и состояниям, у S-TA и S-TAP — среднее a… (a не хранится в выходе: не печатается).
- `diag(frames) -> dict`: строки «показ» DEC: доли дней α = 0,05 у S-TA по состояниям и доля месяцев b ≠ 0 у S-TAX."""
from __future__ import annotations

import numpy as np
import pandas as pd

VARS = ("S-TA", "S-TAC", "S-TAX", "S-TAP")
GRID = (0.01, 0.02, 0.05)


def _row(v, kind, item, key, value) -> dict:
    return dict(variant=v, kind=kind, item=item, key=key, value=value)


def _months_b(a: pd.DataFrame) -> pd.Series:
    d = pd.DatetimeIndex(a["d"])
    return a["b"].groupby(d.year.to_numpy() * 100 + d.month.to_numpy()).first()


def params(frames: dict) -> pd.DataFrame:
    out = []
    for v in VARS:
        a = frames[v]
        y = pd.DatetimeIndex(a["d"]).year.to_numpy()
        for st in ("N", "E"):
            al = a["alpha_" + st].to_numpy(float)
            out += [_row(v, "alpha_days", "state " + st, "%g" % g, float(np.mean(al == g))) for g in GRID]
        ae = a["alpha_eff_mean"].to_numpy(float)
        out += [_row(v, "alpha_eff_mean", "year %d" % k, "", float(np.nanmean(ae[y == k]))) for k in sorted(set(y))]
        if v == "S-TAX":
            mb = _months_b(a)
            out += [_row(v, "b_months", "b = %g" % g, "", int((mb == g).sum())) for g in sorted(mb.unique())] + [_row(v, "b_months", "share b != 0", "", float((mb != 0).mean())), _row(v, "b_months", "months", "", len(mb))]
        if v == "S-TAC":
            out += [_row(v, "abar_mean", "year %d state %s" % (k, st), "", float(a["abar_" + st].to_numpy(float)[y == k].mean())) for k in sorted(set(y)) for st in ("N", "E")]
    return pd.DataFrame(out)


def diag(frames: dict) -> dict:
    a, x = frames["S-TA"], frames["S-TAX"]
    out = {"доля дней α = 0,05 (S-TA, состояние %s)" % st: float(np.mean(a["alpha_" + st].to_numpy(float) == 0.05)) for st in ("N", "E")}
    out["доля месяцев b ≠ 0 (S-TAX)"] = float((_months_b(x) != 0).mean())
    return out
