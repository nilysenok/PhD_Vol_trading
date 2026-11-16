"""W6_DX: распределение дневных разностей d_t = l_ряд − l_база (Ж-283 п. 2). Чистые функции, ничего не пишут.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, диагностика. Минус — ряд лучше (d < 0 — день выигрыша).
`dist_rows(h, b, ls, tp, d)`: строки областей «all» (все даты), «active» (d ≥ 2020-08-03), «year:YYYY» (календарный год t⁺); в каждой — число дней выигрыша / проигрыша / ничьих (d = 0 точно),
доли среди неничейных, средний выигрыш и проигрыш (% QLIKE базы области на день), суммы (п. п. = 100·Σd/(n·Q_b), сумма выигрышей + проигрышей = Δ области, 1e-10), квантили d, вклад 1/5/22 лучших и худших дней."""
from __future__ import annotations

import numpy as np
import pandas as pd

ACTIVE = np.datetime64("2020-08-03")
QS = (1, 5, 25, 50, 75, 95, 99)
KS = (1, 5, 22)


def one(dd: np.ndarray, qb: float) -> dict:
    n = len(dd)
    w, lo = dd < 0, dd > 0
    nn = int(w.sum() + lo.sum())
    s = np.sort(dd)
    r = dict(n=n, wins=int(w.sum()), losses=int(lo.sum()), ties=int((dd == 0).sum()),
             share_win=float(w.sum()) / nn if nn else np.nan, share_loss=float(lo.sum()) / nn if nn else np.nan,
             mean_win_pct=100.0 * float(dd[w].mean()) / qb if w.any() else np.nan, mean_loss_pct=100.0 * float(dd[lo].mean()) / qb if lo.any() else np.nan,
             sum_win_pp=100.0 * float(dd[w].sum()) / (n * qb), sum_loss_pp=100.0 * float(dd[lo].sum()) / (n * qb), delta_pct=100.0 * float(dd.mean()) / qb)
    if abs(r["sum_win_pp"] + r["sum_loss_pp"] - r["delta_pct"]) > 1e-10:
        raise SystemExit("тождество «выигрыши + проигрыши = Δ» нарушено — отказ")
    r.update({"q%02d" % q: float(np.percentile(dd, q)) for q in QS})
    r.update({"best%d_pp" % k: 100.0 * float(s[:k].sum()) / (n * qb) for k in KS})
    r.update({"worst%d_pp" % k: 100.0 * float(s[-k:].sum()) / (n * qb) for k in KS})
    return r


def dist_rows(h: str, b: str, ls: dict, tp, d) -> list:
    dd_all, lb = ls[h] - ls[b], ls[b]
    y = pd.DatetimeIndex(tp).year.to_numpy()
    scopes = [("all", np.ones(len(dd_all), bool))]
    scopes.append(("active", pd.DatetimeIndex(d).to_numpy("datetime64[D]") >= ACTIVE))
    scopes += [("year:%d" % k, y == k) for k in np.unique(y)]
    return [dict(series=h, base=b, scope=sc, **one(dd_all[m], float(lb[m].mean()))) for sc, m in scopes]
