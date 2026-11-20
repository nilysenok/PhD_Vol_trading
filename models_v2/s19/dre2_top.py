"""E4b / К7 (`SPEC_E2_E4.md` разд. 3): верхние звенья цепочки DRe на продлённом кадре — склад K, W8-U1/W9-U1n, склад wdr, DRe/DRr.
Статус: DEVELOPMENT (лист E4b). Замороженные `walk`/`assemble`/`build_prep` вызываются импортом без правки; копии загрузчиков (зашиты путь, sha, длина 2198) сверяются с оригиналом побитно.
Выходы — только в память: запись делает бегун после всех проверок (№ 174). Цены новых дат здесь не читаются сами: бары даёт `src.bars("SBER", cut)` (обрезка d 18:40 — в источнике).

Публичное API (`"v": "dre2-top-1"`):
- `k1_target_series(k1) -> Series` — σ̂² K1 по `target_date` (колонки `target_date`, `sigma2`; дубль — отказ);
- `k_store_at(cut, src, k1_target, arch=None) -> dict(wk_data.ARR)` — копия `wk_data.build` с K1 аргументом; архивная часть сверяется с `arch` и берётся из него (R-ARX);
- `k_frame(rck, st) -> dict` — копия `wk_walk.build` без проверки длины 2198 (строка выпуска — последняя);
- `w9_at(rck, st, wa1) -> (w8, w9)` — `wu_walk` (wu1) и `wx_walk` (wx1n), свойство уровня `ws_walk._prop_bad` = [];
- `wdr_store_at(cut, src, arch=None) -> dict(wdr_data.ARR)` — архивные сессии из `arch`, новые через `wdr_data.build_prep(sessions=…)`;
- `dr_frame(rck, w9, st) -> dict` — копия `wdr_walk.frame` без путей и sha; `dr_at(var, rck, w9, st) -> DataFrame` (var ∈ wdre, wdrr).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2 import daily as D
from models_v2.s18 import wa_data as WA
from models_v2.s18 import wdr_data as WDD
from models_v2.s18 import wdr_walk as WDW
from models_v2.s18 import wk_data as WKD
from models_v2.s18 import wk_walk as WK
from models_v2.s18 import ws_walk as SW
from models_v2.s18 import wu_walk as UW
from models_v2.s18 import wx_walk as WX
from models_v2.s19.dre2_io import Refusal

VERSION = "dre2-top-1"
DR_VARS = ("wdre", "wdrr")
_NS = "datetime64[ns]"


def k1_target_series(k1: pd.DataFrame) -> pd.Series:
    """σ̂² K1 по дню цели: колонки `target_date`, `sigma2` (схема `data/fwd/models/k1.parquet`); дубль target_date — отказ."""
    if k1["target_date"].duplicated().any():
        raise Refusal("k1: дубль target_date — отказ")
    return pd.Series(k1["sigma2"].to_numpy(float), index=pd.DatetimeIndex(k1["target_date"]))


def _same(a, b) -> bool:
    return np.ascontiguousarray(np.asarray(a)).tobytes() == np.ascontiguousarray(np.asarray(b)).tobytes()


def _arx(st: dict, arch: dict, keys) -> int:
    """R-ARX: общий префикс сессий склада = архиву побитно по каждому ключу; иначе отказ. -> длина префикса."""
    sd, ad = pd.DatetimeIndex(st["dates"]), pd.DatetimeIndex(arch["dates"])
    n = min(len(sd), len(ad))
    if not _same(sd[:n].to_numpy(_NS), ad[:n].to_numpy(_NS)):
        raise Refusal("склад ≠ архиву: список сессий общего префикса различается — отказ")
    bad = [k for k in keys if not _same(np.asarray(st[k])[:n], np.asarray(arch[k])[:n])]
    if bad:
        raise Refusal("склад ≠ архиву побитно по ключам %s — отказ" % bad)
    return n


def _k_build(bars: pd.DataFrame, index_days, k1: pd.Series) -> dict:
    """Копия `wk_data.build`: единственное отличие — K1 по `target_date` аргументом (оригинал читает зашитые файлы)."""
    dd, _ = D.build_daily(bars, index_days)
    t = WA.bars_table(bars, dd)
    days = pd.DatetimeIndex(dd.index)
    y, pr, _ = WA._grid(t, days)
    pbar, flat = WA.profile(y, pr)
    K = dd["n_bars"].to_numpy(int)
    if not np.array_equal(pr.sum(1), K):
        raise Refusal("wk: число присутствующих слотов ≠ n_bars")
    m = np.where(pr, K[:, None] * pbar / pbar.sum(1)[:, None], 0.0)
    rv = dd["rv"].to_numpy(float)
    rel = np.max(np.abs(y.sum(1) / rv - 1.0))
    if not rel <= WKD.TOL:
        raise Refusal("wk: Σ y ≠ RV (%.2e)" % rel)
    kk = k1.reindex(days).to_numpy(float)
    rvp = np.r_[np.nan, rv[:-1]]
    with np.errstate(divide="ignore", invalid="ignore"):
        z1, z1n = np.log(rv / kk), np.log(rv / rvp)
    z2, z3 = WKD.features(y, pr, m, K)
    fin = lambda a: np.where(np.isfinite(a), a, np.nan)  # noqa: E731
    return dict(dates=days.to_numpy(_NS), rv=rv, K=K, k1=kk, rvp=rvp, z1=fin(z1), z1n=fin(z1n), z2=fin(z2), z3=fin(z3), n_flat=flat.sum(1))


def k_store_at(cut, src, k1_target: pd.Series, arch: dict | None = None) -> dict:
    """Склад K `wk-1` на срезе cut: -> dict ключей `wk_data.ARR` (`dates` — DatetimeIndex, как у `wk_data.load`). arch — сохранённый склад: префикс сверяется побитно и берётся из него."""
    st = _k_build(src.bars("SBER", cut), src.index_days(cut), k1_target)
    if arch is not None:
        n = _arx(st, arch, [k for k in WKD.ARR if k != "dates"])
        st = {k: (st[k] if k == "dates" else np.concatenate([np.asarray(arch[k])[:n], np.asarray(st[k])[n:]])) for k in WKD.ARR}
    st["dates"] = pd.DatetimeIndex(st["dates"])
    return st


def k_frame(rck: pd.DataFrame, st: dict) -> dict:
    """Копия `wk_walk.build`: кадр W3-K над S-RCK. Без проверки len = `WFD.N_D` (кадр продлён); t⁺ возрастает, d < t⁺, F⁰ > 0, rv > 0 (у строки выпуска — заглушка Д4) — как в оригинале."""
    x = rck[["d", "t_plus", "rv", "F"]].reset_index(drop=True)
    d, tp = pd.DatetimeIndex(x["d"]), pd.DatetimeIndex(x["t_plus"])
    if not (tp.is_monotonic_increasing and tp.is_unique and (d < tp).all()):
        raise Refusal("rck: t⁺ не возрастает или d ≥ t⁺ — отказ")
    pos = st["dates"].get_indexer(d)
    if (pos < 0).any():
        raise Refusal("склад wk: нет сессии для %d дат d — отказ" % int((pos < 0).sum()))
    zs = np.column_stack([st[c] for c in WKD.ZCOLS])
    src = pos - WK.SHIFT
    sh = np.full((len(x), 3), np.nan)
    sh[src >= 0] = zs[src[src >= 0]]
    Z = dict(main=zs[pos], har=np.column_stack([st["z1n"], st["z2"], st["z3"]])[pos], shift=sh)
    mask = ~np.isfinite(Z["main"]).all(1)
    masks = {k: mask | ~np.isfinite(z).all(1) for k, z in Z.items()}
    F0 = x["F"].to_numpy(float)
    if not (np.isfinite(F0).all() and (F0 > 0).all() and (x["rv"].to_numpy(float) > 0).all()):
        raise Refusal("F⁰ или RV не конечны / ≤ 0 (ε = ln RV/F⁰ не определено) — отказ")
    return dict(x=x, d=d.to_numpy(_NS), tp=tp.to_numpy(_NS), rv=x["rv"].to_numpy(float), F0=F0, Z=Z, mask=mask, masks=masks,
                pos=pos.astype(int), src=src.astype(int), sdates=st["dates"].to_numpy(_NS))


def _same_pairs(a: pd.DataFrame, b: pd.DataFrame, nm: str) -> None:
    if len(a) != len(b) or not (_same(a["d"].to_numpy(_NS), b["d"].to_numpy(_NS)) and _same(a["t_plus"].to_numpy(_NS), b["t_plus"].to_numpy(_NS))):
        raise Refusal("%s: d, t_plus ≠ кадру rck побитно — отказ" % nm)


def w9_at(rck: pd.DataFrame, st: dict, wa1: pd.DataFrame, lnT: np.ndarray | None = None) -> tuple:
    """(W8-U1, W9-U1n) на кадре rck (строка выпуска — последняя) над опорой F_A = wa1["F"]. W6-Q2 вариантами wu1 / wx1n не используется: lnT = NaN (гейт инвариантности; параметр — только для него)."""
    _same_pairs(rck, wa1, "W1-A1")
    Dk = k_frame(rck, st)
    FA = wa1["F"].to_numpy(float)
    if not (np.isfinite(FA).all() and (FA > 0).all()):
        raise Refusal("F_A не конечен или ≤ 0 — отказ (подстановок нет, Д4)")
    Dw = UW.over_a(Dk, FA, np.full(len(FA), np.nan) if lnT is None else lnT)
    p8 = UW.walk(Dw, "wu1")
    w8 = UW.assemble(Dw, "wu1", p8)
    p9 = WX.walk(Dw, "wx1n", src=p8)       # b̂ — из этого же прохода W8-U1 (на архиве равен сохранённому побитно, `wx_walk.run`)
    bad = SW._prop_bad(Dw, p9) + WX.const_bad(p9, WX._lnA(p8, len(Dw["d"])), Dw["masks"]["main"])
    if bad:
        raise Refusal("W9-U1n: свойство уровня нарушено: %s" % "; ".join(bad[:5]))
    return w8, WX.assemble(Dw, "wx1n", p9)


def wdr_store_at(cut, src, arch: dict | None = None) -> dict:
    """Склад `wdr-1` на срезе cut. Архивные сессии (общий префикс с arch) — из arch (D, E, se, u, dr, er), rv и K сверяются побитно; новые — `build_prep(p, sessions=…)` (поток `default_rng([TAG, ordinal])`)."""
    p = WDD.prepare(src.bars("SBER", cut), src.index_days(cut))
    n, m = len(p["days"]), 0
    if arch is not None:
        sd, ad = p["days"], pd.DatetimeIndex(arch["dates"])
        m = min(n, len(ad))
        if not _same(sd[:m].to_numpy(_NS), ad[:m].to_numpy(_NS)) or not (_same(p["rv"][:m], np.asarray(arch["rv"])[:m]) and _same(p["K"][:m], np.asarray(arch["K"])[:m])):
            raise Refusal("wdr: сессии, RV или K архива склада ≠ барам — отказ")
    st = WDD.build_prep(p, sessions=range(m, n))
    for k in ("D", "E", "se", "u", "dr", "er"):
        if m:
            st[k][:m] = np.asarray(arch[k])[:m]
    st["dates"] = pd.DatetimeIndex(st["dates"])
    return st


def dr_frame(rck: pd.DataFrame, w9: pd.DataFrame, st: dict) -> dict:
    """Копия `wdr_walk.frame` без зашитых путей, sha и длины: даты и цель — rck; F⁰ := W9 (d, t_plus, F); FR — S-RCK; Z[key] — признак сессии d склада; маска — нет конечного x у любого из трёх."""
    x = rck[["d", "t_plus", "rv", "F"]].reset_index(drop=True)
    _same_pairs(x, w9, "W9-U1n")
    d, tp = x["d"].to_numpy(_NS), x["t_plus"].to_numpy(_NS)
    F0 = w9["F"].to_numpy(float)
    if not (np.isfinite(F0).all() and (F0 > 0).all()):
        raise Refusal("W9 не конечен или ≤ 0 — отказ (подстановок нет, Д4)")
    pos = pd.DatetimeIndex(st["dates"]).get_indexer(pd.DatetimeIndex(x["d"]))
    if (pos < 0).any():
        raise Refusal("склад wdr: нет сессии для %d дат d — отказ" % int((pos < 0).sum()))
    Z = {k: np.asarray(st[k], float)[pos][:, None] for k in WDW.KEYS}
    mask = ~np.isfinite(np.column_stack([Z[k] for k in WDW.KEYS])).all(1)
    return dict(x=x, d=d, tp=tp, rv=x["rv"].to_numpy(float), F0=F0, FR=x["F"].to_numpy(float), Z=Z, mask=mask, pos=pos)


def dr_at(var: str, rck: pd.DataFrame, w9: pd.DataFrame, st: dict) -> pd.DataFrame:
    """W15-DRe (`wdre`) или W15-DRr (`wdrr`) на кадре; свойство уровня `_prop_bad` = [] — иначе отказ."""
    if var not in DR_VARS:
        raise Refusal("вариант %r ∉ %s" % (var, DR_VARS))
    Dd = dr_frame(rck, w9, st)
    parts = WDW.walk(Dd, var)
    bad = SW._prop_bad(Dd, parts)
    if bad:
        raise Refusal("%s: свойство уровня нарушено: %s" % (var, "; ".join(bad[:5])))
    return WDW.assemble(Dd, var, parts)
