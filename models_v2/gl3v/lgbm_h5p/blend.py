"""H5-61: смесь ln GF175 с ln прогноза h1 (`H1-5.OBA`), вес a — PIT по закрытым парам; кадры «смесь PIT» (КЛ1 → срез). Чистые функции над кадрами, кроме `load_h1`.

Ряд h1 — dev-ансамбль версии (`lgbm_h1f.devcmp.saved_dev`, только dev-файлы h1a / h1b): строка (d, бумага) = прогноз RV(d+1), сделанный на d (входы ≤ d). Подключение — по столбцу date (день d),
не по t⁺ и не со сдвигом. Вес: для каждой даты d сетка a ∈ GRID, для каждого a — КЛ1 PIT над смесью; a(d) = аргмин суммы QLIKE закрытых пар (t⁺ ≤ d, все бумаги); ничья — меньшее;
< 60 пар — 0 (правило `lgbm_h5a.layer.slice_stage`). Строка без прогноза h1 — смесь = GF175.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq
from models_v2.gl3v.common.data import TICKERS
from models_v2.gl3v.lgbm_h1a import walk
from models_v2.gl3v.lgbm_h1b import run as h1run
from models_v2.gl3v.lgbm_h1f import devcmp, spec as H1S
from models_v2.gl3v.lgbm_h22a import layers as Ly
from models_v2.gl3v.lgbm_h5a import dev as HD, frames as HF, layer as HL, read as HR
from models_v2.gl3v.lgbm_h5b import spec as S5

GRID = Ly.GW  # 0; 0,125; …; 1 (сетка карточки H5-61)
CAND = "H1-5.OBA"


def h1_paths() -> list:
    """Файлы dev-рядов версии, из которых собирается ансамбль (для журнала чтений)."""
    c = H1S.CANDS[CAND]
    return [walk.series_path(c.chain, s) for s in H1S.SEEDS] + [h1run.path(c.tr, s, es) for s in H1S.SEEDS for es in (False, True)]


def load_h1(log: list | None = None) -> dict:
    """{зерно: date, ticker, f1} — dev-ансамбль H1-5.OBA; дата или t⁺ позже границы dev — отказ."""
    for p in h1_paths():
        (log if log is not None else []).append({"file": str(p), "bound": f"date ≤ {S5.CUT.date()}", "rows": -1})
    out = {}
    for s, x in devcmp.saved_dev(H1S.CANDS[CAND])["ens"].items():
        x = x.copy()
        x["date"] = pd.to_datetime(x["date"])
        if x["date"].max() > S5.CUT or ("tp" in x and pd.to_datetime(x["tp"]).max() > S5.CUT):
            raise SystemExit(f"отказ: ряд h1 зерна {s} содержит дату или t⁺ позже {S5.CUT.date()}")
        out[int(s)] = x[["date", "ticker", "f"]].rename(columns={"f": "f1"})
    return out


def ln_h1(keys: pd.DataFrame, h1: pd.DataFrame, shift: int = 0, lead: int = 0) -> np.ndarray:
    """ln F_h1 строк (date, ticker): прогноз h1 на ту же дату d (shift = 1 — контроль: h1 соседней бумаги той же даты; lead — МУТАНТ проверки: значение h1 за lead сессий вперёд). Нет строки — NaN."""
    W = h1.pivot(index="date", columns="ticker", values="f1").reindex(columns=list(TICKERS))
    if len(W) == 0:
        return np.full(len(keys), np.nan)
    if lead:
        W = W.shift(-lead)
    i = W.index.get_indexer(keys["date"])
    j = (np.array([TICKERS.index(t) for t in keys["ticker"]]) + shift) % len(TICKERS)
    x = np.where(i >= 0, W.to_numpy()[np.maximum(i, 0), j], np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(x)


def mix_f(f: np.ndarray, l1: np.ndarray, a: float) -> np.ndarray:
    """exp((1 − a)·ln f + a·ln F_h1); строки без h1 — f."""
    lf, ok = np.log(f), np.isfinite(l1)
    return np.exp(np.where(ok, (1.0 - a) * lf + a * np.where(ok, l1, 0.0), lf))


def pit_choose(fr: pd.DataFrame, cand: dict, grid=GRID, close_by_date: bool = False) -> tuple:
    """(F, a) по строкам кадра fr (date, rv, tp): cand — {a: F(a)}; a(d) — PIT (закрытые пары t⁺ ≤ d). close_by_date — МУТАНТ проверки утечки (пара закрыта по дате d)."""
    d = fr["date"].to_numpy("datetime64[ns]")
    tp = d if close_by_date else pd.to_datetime(fr["tp"]).to_numpy("datetime64[ns]")
    y = fr["rv"].to_numpy(float)
    ok = np.isfinite(y) & (y > 0)
    pr, y1 = Ly.Pairs(d, tp, y), np.where(ok, y, 1.0)
    C = np.column_stack([pr.csum(np.where(ok, evalq.qlike(y1, cand[a]), 0.0)) for a in grid])
    n = pr.csum(ok.astype(float))
    idx = np.where(n >= Ly.MINP, np.argmin(C, axis=1), 0)
    F = np.choose(idx, [cand[a] for a in grid])
    return F, np.asarray(grid, float)[idx]


def mix_frames(base_raw: list, h1: dict, P: pd.DataFrame, A: pd.DataFrame, shift: int = 0, grid=GRID) -> tuple:
    """(кадры зёрен «смесь PIT» со столбцами F (КЛ1 над смесью с a(d)), a, m252, G (срез), w, npairs; число строк без h1 по зёрнам)."""
    out, missing = [], []
    for s, d in zip(S5.SEEDS, base_raw):
        l1 = ln_h1(d, h1[s], shift)
        missing.append(int((~np.isfinite(l1)).sum()))
        fr = {a: HF.seed_frame(d[["date", "ticker", "rv"]].assign(f=mix_f(d["f"].to_numpy(float), l1, a)), P) for a in grid}
        F, a = pit_choose(fr[grid[0]], {k: v["F"].to_numpy(float) for k, v in fr.items()}, grid)
        out.append(HL.attach(HR.guard_frame(fr[grid[0]].assign(F=F, a=a), S5.CUT, False, f"зерно {s}"), A))
    return HD.staged(out), missing
