"""В13-H5R4: общий уровень даты над `H5-7.SREZ` (h5). Только чтение; обучений нет.

База круга — ряд H5-7 диагностики круга 2: GF175 × КЛ1 PIT → срез к m252 (`gipotezy_h5_r2/diag/r2lib.py`, импорт без правки).
Уровень рынка — только панель 17 бумаг: M_t = среднее по бумагам ln RV дня t (rv > 0); долгий уровень LM_W(d) = среднее M_t за W сессий рынка по день d
включительно (не меньше min(W, 126)). Общий уровень даты L_d = среднее по бумагам ln G (G — прогноз H5-7); «затишье» Z_d = L_d − LM_W(d);
отклонение D_d = Z_d − Z̄_d, Z̄_d — среднее Z по датам ряда ≤ d (≥ 20 дат, иначе D = 0). Всё известно на d: RV ≤ d, прогнозы дат ≤ d.
Параметр ступени — PIT по QLIKE закрытых пар t⁺ ≤ d того же зерна (как `r2lib.pit`), меньше 60 пар — «выкл».
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "gipotezy_h5_r2" / "diag"))
import r2lib as R  # noqa: E402
import r2score as S  # noqa: E402
from r2lib import K, Ly  # noqa: E402

W_MAIN, W_NEIGH = 252, (66, 504)  # окно долгого уровня рынка: основное и соседи (только устойчивость)
MIN_ZB = 20  # минимум дат в Z̄
GW = Ly.GW  # сетка w усадки: 0; 0,125; …; 1
GD = (np.inf, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05, 0.0)  # сетка δ пола уровня (inf — выкл)
LAG = 252  # контроль «сдвиг»: D даты на 252 даты ряда раньше
NPERM = 19  # контроль «перестановка»: D переставлено между датами внутри года, зёрна 1…19
COVID = (pd.Timestamp("2020-02-01"), pd.Timestamp("2020-04-30"))  # t⁺ в 2020-02…04


# ---- уровень рынка и отклонение уровня даты ------------------------------------------------------------------------------------------------
def market(P: pd.DataFrame, W: int, lead: int = 0) -> pd.Series:
    """LM_W(d) по датам панели. lead = 1 — МУТАНТ проверки утечки (окно кончается днём d + 1)."""
    q = P[P["rv"] > 0]
    M = np.log(q["rv"]).groupby(q["date"]).mean().sort_index()
    if lead:
        M = M.shift(-lead)
    return M.rolling(W, min_periods=min(W, 126)).mean()


def level_dev(fr: pd.DataFrame, col: str, LM: pd.Series | None, frozen: bool = False) -> dict:
    """По датам кадра: L, Z, Z̄, D (D по строкам — 'Dr'). LM = None — «свой уровень»: Z = L (справочно). frozen — Z̄ после 2018-12-31 = значение на 2018-12-31."""
    dt = Ly.Dates(fr["date"].to_numpy())
    ud = np.unique(fr["date"].to_numpy())
    L = np.bincount(dt.codes, np.log(fr[col].to_numpy(float))) / np.bincount(dt.codes)
    Z = L.copy() if LM is None else L - LM.reindex(pd.DatetimeIndex(ud)).to_numpy(float)
    ok = np.isfinite(Z)
    cn = np.cumsum(ok)
    zb = np.cumsum(np.where(ok, Z, 0.0)) / np.maximum(cn, 1)
    zb[cn < MIN_ZB] = np.nan
    if frozen:
        k = int(np.searchsorted(ud, np.datetime64(K.D_STAR, "ns"), side="right")) - 1
        zb[k + 1:] = zb[k]
    D = Z - zb
    D[~np.isfinite(D)] = 0.0
    return {"ud": ud, "codes": dt.codes, "L": L, "Z": Z, "Zb": zb, "D": D, "Dr": D[dt.codes]}


def shift_dates(D: np.ndarray, lag: int = LAG) -> np.ndarray:
    out = np.zeros_like(D)
    out[lag:] = D[:-lag]
    return out


def perm_dates(D: np.ndarray, ud: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yr = pd.DatetimeIndex(ud).year.to_numpy()
    idx = np.arange(len(D))
    for y in np.unique(yr):
        m = np.flatnonzero(yr == y)
        idx[m] = rng.permutation(m)
    return D[idx]


# ---- ступени -------------------------------------------------------------------------------------------------------------------------------
def shrink(G, w, D):
    """H5-15: ln G' = ln G − w·D (усадка уровня даты к долгому уровню рынка + обычный зазор)."""
    w = np.broadcast_to(np.asarray(w, float), G.shape)
    return np.where(w == 0, G, G * np.exp(-w * D))


def floor_lvl(G, d, D):
    """H5-16: пол уровня даты: D' = max(D, −δ), т. е. ln G' = ln G + max(0, −δ − D); δ = inf — выкл."""
    lift = np.maximum(0.0, -np.asarray(d, float) - D)
    return np.where(lift > 0, G * np.exp(lift), G)


def asym(G, w, D):
    """H5-17: усадка только в затишье: ln G' = ln G − w·min(D, 0)."""
    w = np.broadcast_to(np.asarray(w, float), G.shape)
    return np.where((w == 0) | (D >= 0), G, G * np.exp(-w * np.minimum(D, 0.0)))


STAGES = {"H5-15": (shrink, GW, 0.0), "H5-16": (floor_lvl, GD, np.inf), "H5-17": (asym, GW, 0.0)}


def pit(cx: R.Cx, make, grid, default) -> np.ndarray:
    """Как `r2lib.pit`, но «выкл» по умолчанию задаётся (у пола — inf); ничья — первое значение сетки (выкл)."""
    C = np.column_stack([cx.pr.csum(np.where(cx.ok, R.evalq.qlike(cx.y1, make(v)), 0.0)) for v in grid])
    return np.where(cx.npairs >= Ly.MINP, np.asarray(grid, float)[np.argmin(C, axis=1)], default)


def apply(name: str, cx: R.Cx, G: np.ndarray, D: np.ndarray) -> tuple:
    fn, grid, off = STAGES[name]
    p = pit(cx, lambda v: fn(G, v, D), grid, off)
    return fn(G, p, D), p


# ---- кадры ---------------------------------------------------------------------------------------------------------------------------------
def load() -> dict:
    """Данные круга 2 + база круга: кадры, где F = прогноз H5-7 (dev PIT и замороженный протокол); F0 — GF175 (для воспроизведения)."""
    D = R.load()
    g, _ = R.run_frames(D["dev"], R.STAGES["H5-7"])
    gz, _ = R.run_frames(D["fz"], R.STAGES["H5-7"], frozen=True)
    keep = ["date", "ticker", "rv", "tp", "f", "F"]
    D["base"] = [fr[keep].rename(columns={"F": "F0"}).assign(F=x["G"].to_numpy()) for fr, x in zip(D["dev"], g)]
    D["basez"] = [fr[keep + ["part"]].rename(columns={"F": "F0"}).assign(F=x["G"].to_numpy()) for fr, x in zip(D["fz"], gz)]
    D["LM"] = {W: market(D["P"], W) for W in (W_MAIN,) + W_NEIGH}
    return D


def run(frames: list, name: str, LM: pd.Series | None, frozen: bool = False, close_by_d: bool = False, ctrl: str | None = None,
        perm_seed: int = 0, guard: bool = True) -> tuple:
    """Ступень над F (= H5-7) каждого зерна: (кадры с G, параметры). ctrl: None | 'сдвиг' | 'перестановка'."""
    out, par = [], []
    for fr in frames:
        if guard and not frozen:
            K.guard(fr)
        cx = R.Cx(fr, frozen=frozen, close_by_d=close_by_d)
        lv = level_dev(fr, "F", LM, frozen=frozen)
        Dd = lv["D"]
        if ctrl == "сдвиг":
            Dd = shift_dates(Dd)
        elif ctrl == "перестановка":
            Dd = perm_dates(Dd, lv["ud"], perm_seed)
        G, p = apply(name, cx, fr["F"].to_numpy(float), Dd[lv["codes"]])
        out.append(fr.assign(G=G))
        par.append({"p1": p, "Zb": lv["Zb"][lv["codes"]]})
    return out, par


# ---- метрики сверх r2score -----------------------------------------------------------------------------------------------------------------
def eff_masked(base: list, cand: list, drop) -> float:
    """Эффект М17 без строк drop(L) (L — кадр потерь K.losses)."""
    Lb, Lc = K.losses(base, "F"), K.losses(cand, "G")
    m = ~np.asarray(drop(Lb))
    return S.eff(K.m17(Lc[m]), K.m17(Lb[m]))


def covid(L: pd.DataFrame) -> np.ndarray:
    tp = pd.to_datetime(L["tp"])
    return ((tp >= COVID[0]) & (tp <= COVID[1])).to_numpy()


def extra(base: list, cand: list) -> dict:
    """Эффект вне 2020-02…04 (t⁺), вне хвоста 2019 и 2020-02…04 вместе; уровень: средний ln G'/G; среднее RV/прогноз до и после
    (по строкам, отношение — exp среднего по зёрнам ln; при QLIKE оптимальный общий множитель = среднее RV/прогноз — мерка того, что ещё взял бы КЛ1)."""
    Lb, Lc = K.losses(base, "F"), K.losses(cand, "G")
    lr = np.concatenate([np.log(c["G"].to_numpy() / c["F"].to_numpy()) for c in cand])
    return {"эффект вне t⁺ 2020-02…04, %": eff_masked(base, cand, covid),
            "эффект вне хвоста 2019 и 2020-02…04, %": eff_masked(base, cand, lambda L: covid(L) | R.tail_mask(L)),
            "ср. ln G'/G (все строки)": float(lr.mean()),
            "ср. RV/прогноз до": float(np.mean(np.exp(Lb["e"]))), "ср. RV/прогноз после": float(np.mean(np.exp(Lc["e"])))}
