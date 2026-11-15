"""W1 команда D (Ж-274; `docs/otchety/harj_struct/W1/D/CARD.md` разд. 2, 5): вход компоненты C по модели наблюдений двух мер дневной дисперсии.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Читает только склады (без записи): `C/C_sessions.parquet` (c, p, u — `cm_feat.load_c`), `CM/feat.parquet` (seg, j, rv),
`RR/rr_days.parquet` (версия rr-1: rv_star = ĉ·RR1, ĉ по 250 сессиям строго раньше s). Цели t⁺ и прогнозы не читает.
Формулы (сессия s): y1 = ln RV, y2 = ln RR*, e = y2 − y1;
  w_s = clip((V2 − C12)/(V1 + V2 − 2·C12), 0, 1) по ≤ W последним сессиям строго раньше s, где y1, y2 определены (меньше WMIN — w не определён, NaN);
  k_s = 1 там, где эффективный вес = 1 или не определён; иначе k_s = exp((1 − w)·e_s); c, p, u сессии умножаются на k_s; память — `cm_feat.memory` без правок.
Виды (`KINDS`): main — w = w_s; abl — w = 1/2 на сессиях, где w_s определён; ctrl — w = w_s, e_{s−SHIFT} вместо e_s (сдвиг строк индекса без переноса; нет e — k = 1); nest — w ≡ 1 (k ≡ 1,0 ⇒ признаки = feat.parquet).
API: `VERSION = "wd-1"`, `W`, `WMIN`, `SHIFT`, `KINDS`; `load_inputs() -> dict` (index, rv, rv_star, c, p, u, seg, j); `weights(y1, y2) -> w`; `k_of(kind, w, e) -> k`;
`features(kind, inp=None) -> DataFrame` (индекс d; rv, seg, j, w, k и колонки `cm_feat.BASE`). Запуск проверок — `wd_chk.py`."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.s18 import cm_feat as CF
from models_v2.s18 import rr_data as RR

VERSION = "wd-1"
W, WMIN, SHIFT = 250, 120, 252
KINDS = ("main", "abl", "ctrl", "nest")


def load_inputs() -> dict:
    f = pd.read_parquet(CF.FEAT_PATH, columns=["rv", "seg", "j"])
    d, t = RR.load(), CF.load_c()
    idx = pd.DatetimeIndex(f.index)
    if not (idx == pd.DatetimeIndex(d["date"])).all() or not (idx == pd.DatetimeIndex(t.index)).all():
        raise SystemExit("сетки feat, rr_days, C_sessions расходятся")
    if not (f["rv"].to_numpy() == d["rv"].to_numpy()).all() or not (f["rv"].to_numpy() == t["rv"].to_numpy()).all():
        raise SystemExit("RV feat, rr_days, C_sessions не равны побитно")
    k = CF.components(t)
    return dict(index=idx, rv=f["rv"].to_numpy(float), rv_star=d["rv_star"].to_numpy(float), c=k["c"], p=k["p"], u=k["u"],
                seg=f["seg"].to_numpy(), j=f["j"].to_numpy(float))


def weights(y1, y2) -> np.ndarray:
    y1, y2 = np.asarray(y1, float), np.asarray(y2, float)
    ok = np.isfinite(y1) & np.isfinite(y2)
    w = np.full(len(y1), np.nan)
    for s in range(len(y1)):
        idx = np.flatnonzero(ok[:s])[-W:]
        if len(idx) < WMIN:
            continue
        a, b = y1[idx], y2[idx]
        v1, v2, c12 = a.var(ddof=1), b.var(ddof=1), np.cov(a, b, ddof=1)[0, 1]
        den = v1 + v2 - 2.0 * c12
        if not den > 0.0:
            raise SystemExit("сессия %d: var(y1 − y2) = %r — вес не определён (меры совпадают)" % (s, den))
        w[s] = min(max((v2 - c12) / den, 0.0), 1.0)
    return w


def _shift(e: np.ndarray, lag: int = SHIFT) -> np.ndarray:
    out = np.full(len(e), np.nan)
    out[lag:] = e[:len(e) - lag]
    return out


def k_of(kind: str, w, e) -> np.ndarray:
    w, e = np.asarray(w, float), np.asarray(e, float)
    if kind == "nest":
        return np.ones(len(e))
    on = np.isfinite(w)
    if (on & ~np.isfinite(e)).any():
        raise SystemExit("e не определено на сессии с определённым w — подстановки нет")
    if kind == "abl":
        w = np.where(on, 0.5, np.nan)
    elif kind == "ctrl":
        e = _shift(e)
    elif kind != "main":
        raise ValueError(kind)
    act = on & (w < 1.0) & np.isfinite(e)
    k = np.ones(len(e))
    k[act] = np.exp((1.0 - w[act]) * e[act])
    return k


def features(kind: str, inp: dict | None = None) -> pd.DataFrame:
    inp = load_inputs() if inp is None else inp
    y1 = np.log(inp["rv"])
    with np.errstate(divide="ignore", invalid="ignore"):
        y2 = np.log(inp["rv_star"])
    w = weights(y1, y2)
    k = k_of(kind, w, y2 - y1)
    if not (np.isfinite(k).all() and (k > 0).all()):
        raise SystemExit("k нефинитен или ≤ 0")
    mem = CF.memory(inp["c"] * k, inp["p"] * k, inp["u"] * k, inp["seg"], inp["j"])
    head = pd.DataFrame(dict(rv=inp["rv"], seg=inp["seg"], j=inp["j"], w=w, k=k))
    return pd.concat([head, mem], axis=1).set_axis(inp["index"])
