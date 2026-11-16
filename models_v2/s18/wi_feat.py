"""W2-I: признаки факторного пилота (карточка `docs/otchety/harj_struct/W2/I/CARD.md`, разд. «Гибрид», «Признаки и варианты»).
Статус: DEVELOPMENT / HISTORICAL. Цели t⁺ не читаются как цели: только склад W1-A (бары ≤ d 18:40) и `CM/feat.parquet` (сессии ≤ d). Чужие модули — только импорт.
- Внутридневное состояние y (вид "dyn" склада W1-A, `wa_data.y_of`), маска W1-A `ok` (три вида конечны) — тем же кодом, что `wa_walk.feats`.
- Медленное состояние HAR-J s_d = ln(c_m + p_m + u_m)_d (месячная компонента, 22 строки сегмента, `hv2_dec.wmean` в `cm_feat.memory`).
- s^L_d = s сессии на `SHIFT` = 252 сессии раньше d по последовательности сессий с конечным s (без переноса; NaN, если раньше нет 252 конечных).
- Столбцы варианта `CELLS[k]` из ("y", "s", "ys", "ysL"); `zmat(F, Y, T, cols)` — ỹ, s̃, s̃^L = `z_model.ztil` по статистике строк T (ddof 0, clip ±3), произведения — из уже обрезанных.
API: `SHIFT`, `CELLS`, `FEAT`, `slow(feat) -> ndarray`, `shift_finite(s, k) -> ndarray`, `pair_feats(st, feat, x) -> dict`, `zmat(F, Y, T, cols) -> ndarray (n, len(cols))`, `n_clip(F, Y, T, cols)`."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from models_v2.s18 import wa_data as WD
from models_v2.s18 import wa_model as WM

SHIFT = 252
FEAT = WD.ROOT / "data/regen/harj_struct/CM/feat.parquet"
CELLS = {"d": ("y",), "s": ("s",), "a": ("y", "s"), "i": ("y", "s", "ys"), "c": ("y", "s", "ysL")}


def feat_sha(path=FEAT) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def slow(feat: pd.DataFrame) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log((feat["c_m"] + feat["p_m"] + feat["u_m"]).to_numpy(float))


def shift_finite(s: np.ndarray, k: int = SHIFT) -> np.ndarray:
    s = np.asarray(s, float)
    out, fin = np.full(len(s), np.nan), np.flatnonzero(np.isfinite(s))
    if k <= 0:
        raise ValueError("shift_finite: k ≥ 1 (сдвиг 0 — не контроль)")
    out[fin[k:]] = s[fin[:-k]]
    return out


def pair_feats(st: pd.DataFrame, feat: pd.DataFrame, x: pd.DataFrame) -> dict:
    """-> {"s": s пар, "sL": s^L пар, Y: {"y": y пар, "ok": маска}} для Y ∈ `wa_data.YEARS`; позиции — строки x (пары D_M)."""
    pos = pd.DatetimeIndex(st["date"]).get_indexer(pd.DatetimeIndex(x["d"]))
    j = pd.DatetimeIndex(feat.index).get_indexer(pd.DatetimeIndex(x["d"]))
    if (pos < 0).any() or (j < 0).any():
        raise SystemExit("wi_feat: день d пары вне склада W1-A или сетки feat")
    s_all = slow(feat)
    out = {"s": s_all[j], "sL": shift_finite(s_all)[j]}
    for Y in WD.YEARS:
        y = {k: WD.y_of(st, k, Y)[pos] for k in WD.KINDS}
        ok = np.all([np.isfinite(y[k]) for k in WD.KINDS], axis=0) & np.isfinite(out["s"]) & np.isfinite(out["sL"])
        out[Y] = dict(y=y["dyn"], ok=ok)
    return out


def _z(v, T):
    return WM.ztil(v, *WM.std_stats(v, T))


PARTS = {"y": ("y",), "s": ("s",), "ys": ("y", "s"), "ysL": ("y", "sL")}


def _need(cols) -> list:
    return sorted({k for c in cols for k in PARTS[c]})


def zmat(F: dict, Y: int, T, cols) -> np.ndarray:
    base = {"y": F[Y]["y"], "s": F["s"], "sL": F["sL"]}
    zt = {k: _z(base[k], T) for k in _need(cols)}
    out = []
    for c in cols:
        p = PARTS[c]
        out.append(zt[p[0]] if len(p) == 1 else zt[p[0]] * zt[p[1]])
    return np.column_stack(out).astype(np.float64)


def n_clip(F: dict, Y: int, T, cols) -> dict:
    """Доля |z| > CLIP до обрезки по строкам T — для отчёта (риск 1 карточки)."""
    base, T = {"y": F[Y]["y"], "s": F["s"], "sL": F["sL"]}, np.asarray(T)
    return {k: float((np.abs(WM.ztil_raw(base[k][T], *WM.std_stats(base[k], T))) > WM.ZM.CLIP).mean()) for k in _need(cols)}
