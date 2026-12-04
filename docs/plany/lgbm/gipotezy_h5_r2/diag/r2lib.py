"""В12-H5R2: данные, якоря и слои уровня по бумаге над GF175 (h5). Только чтение; обучений нет.

База и чтение — `gipotezy_h5/diag/h5lib.py` (импорт без правки): dev t⁺ ≤ 2021-12-31 (отказ `guard`), КЛ1 PIT, ряды теста 2019 с замороженным КЛ1.
Слои — функции `lgbm_h22a.layers` (xs, floor, Pairs, Dates; импорт без правки), якоря m/g — `lgbm_h22a.anchors.roll_anchors`.
PIT-выбор параметра — как `layers.pit` (минимум суммы QLIKE закрытых пар t⁺ ≤ d, ничья — меньшее значение, меньше 60 пар — 0),
но строки с RV ≤ 0 в сумму пар не входят (их QLIKE не определён; в кадрах h5 они остаются, у h22 кадр их отбрасывал).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "gipotezy_h5" / "diag"))
import h5lib as K  # noqa: E402  (вставляет корень копии в sys.path)
from models_v2.gl3v.common import evalq  # noqa: E402
from models_v2.gl3v.common.data import TICKERS  # noqa: E402
from models_v2.gl3v.kal import pit as KP  # noqa: E402
from models_v2.gl3v.lgbm_h22a import anchors as A  # noqa: E402
from models_v2.gl3v.lgbm_h22a import layers as Ly  # noqa: E402
from models_v2.gl3v.lgbm_t19 import calib  # noqa: E402

GA = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0)  # сетка α памяти всплеска (PORYADOK.md, до счёта)
LAG = 252  # контроль «сдвиг»: якорь своей бумаги на 252 сессии раньше
ANCH = ("m252", "m504", "g504", "g252", "mx22", "mx66")
TAIL_FROM = pd.Timestamp("2019-12-31")  # хвост 2019 года: d в 2019, t⁺ в 2020


# ---- якоря ---------------------------------------------------------------------------------------------------------------------------------
def anchor_frame(P: pd.DataFrame, lead: int = 0) -> pd.DataFrame:
    """Якоря по сессиям своей бумаги, окно заканчивается днём d: m252, m504 (среднее RV, ≥ 126), g504, g252 (геом. среднее, ≥ 126),
    mx22, mx66 (максимум RV, полное окно); *_s — то же на LAG сессий раньше (контроль «сдвиг»); *_n — у соседней бумаги (цикл. сдвиг списка на 1).
    lead = 1 — МУТАНТ проверки утечки (окно якоря заканчивается днём d + 1)."""
    Q = P[["date", "ticker", "rv"]].sort_values(["ticker", "date"]).reset_index(drop=True)
    if lead:
        Q["rv"] = Q.groupby("ticker", sort=False)["rv"].shift(-lead)
    a1 = A.roll_anchors(Q, 252, 504).rename(columns={"am": "m252", "ag": "g504"})
    a2 = A.roll_anchors(Q, 504, 252).rename(columns={"am": "m504", "ag": "g252"})
    X = a1.merge(a2[["date", "ticker", "m504", "g252"]], on=["date", "ticker"], how="left", validate="one_to_one")
    X = X.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = X.groupby("ticker", sort=False)["rv"]
    X["mx22"] = g.transform(lambda s: s.rolling(22, min_periods=22).max())
    X["mx66"] = g.transform(lambda s: s.rolling(66, min_periods=66).max())
    gg = X.groupby("ticker", sort=False)
    for c in ANCH:
        X[c + "_s"] = gg[c].shift(LAG)
    j = (np.array([TICKERS.index(t) for t in X["ticker"]]) + 1) % len(TICKERS)
    for c in ANCH:
        W = X.pivot(index="date", columns="ticker", values=c).reindex(columns=list(TICKERS))
        X[c + "_n"] = W.to_numpy()[W.index.get_indexer(X["date"]), j]
    return X.drop(columns="rv")


def attach(fr: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """Кадр ряда + якоря дня d (порядок строк кадра сохраняется)."""
    out = fr.merge(X, on=["date", "ticker"], how="left", validate="one_to_one")
    assert (out["date"].to_numpy() == fr["date"].to_numpy()).all()
    return out


# ---- закрытые пары и PIT -------------------------------------------------------------------------------------------------------------------
class Cx:
    """Закрытые пары кадра (t⁺ ≤ d), номера дат. frozen — даты закрытия обрезаны сверху 2018-12-31 (`calib.frozen_pairs`);
    close_by_d — МУТАНТ проверки утечки (пара считается закрытой по дате d, а не по t⁺)."""

    def __init__(self, fr: pd.DataFrame, frozen: bool = False, close_by_d: bool = False):
        d = fr["date"].to_numpy("datetime64[ns]")
        tp = d if close_by_d else pd.to_datetime(fr["tp"]).to_numpy("datetime64[ns]")
        y = fr["rv"].to_numpy(float)
        self.ok = np.isfinite(y) & (y > 0)
        self.pr = calib.frozen_pairs(d, tp, y) if frozen else Ly.Pairs(d, tp, y)
        self.npairs = self.pr.csum(self.ok.astype(float))
        self.y1 = np.where(self.ok, y, 1.0)
        self.dt = Ly.Dates(d)


def pit(cx: Cx, make, grid) -> np.ndarray:
    C = np.column_stack([cx.pr.csum(np.where(cx.ok, evalq.qlike(cx.y1, make(v)), 0.0)) for v in grid])
    return np.where(cx.npairs >= Ly.MINP, np.asarray(grid, float)[np.argmin(C, axis=1)], 0.0)


def floor_st(cx: Cx, F: np.ndarray, g: np.ndarray, grid=Ly.GK) -> tuple:
    k = pit(cx, lambda v: Ly.floor(F, v, g), grid)
    return Ly.floor(F, k, g), k


def slice_st(cx: Cx, F: np.ndarray, la: np.ndarray, grid=Ly.GW) -> tuple:
    w = pit(cx, lambda v: Ly.xs(F, la, v, cx.dt), grid)
    return Ly.xs(F, la, w, cx.dt), w


def _ln(x) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(np.asarray(x, float))


# ---- ступени, контроли, соседи -------------------------------------------------------------------------------------------------------------
def _floor(col, grid=Ly.GK):
    def run(cx, fr, F):
        G, k = floor_st(cx, F, fr[col].to_numpy(float), grid)
        return G, {"p1": k}
    return run


def _slice(col):
    def run(cx, fr, F):
        la = np.zeros(len(F)) if col == "flat" else _ln(fr[col])
        G, w = slice_st(cx, F, la)
        return G, {"p1": w}
    return run


def _slice_floor(cm, cg):
    def run(cx, fr, F):
        S, w = slice_st(cx, F, _ln(fr[cm]))
        G, k = floor_st(cx, S, fr[cg].to_numpy(float))
        return G, {"p1": w, "p2": k}
    return run


STAGES = {"H5-6": _floor("g504"), "H5-7": _slice("m252"), "H5-8": _slice_floor("m252", "g504"),
          "H5-9.22": _floor("mx22", GA), "H5-9.66": _floor("mx66", GA)}
CONTROLS = {"H5-6": {"перестановка": _floor("g504_n"), "сдвиг": _floor("g504_s")},
            "H5-7": {"перестановка": _slice("m252_n"), "сдвиг": _slice("m252_s"), "без якоря": _slice("flat")},
            "H5-8": {"перестановка": _slice_floor("m252_n", "g504_n"), "сдвиг": _slice_floor("m252_s", "g504_s")},
            "H5-9.22": {"перестановка": _floor("mx22_n", GA), "сдвиг": _floor("mx22_s", GA)},
            "H5-9.66": {"перестановка": _floor("mx66_n", GA), "сдвиг": _floor("mx66_s", GA)}}
NEIGH = {"H5-6": {"g252": _floor("g252")}, "H5-7": {"m504": _slice("m504")},
         "H5-8": {"m504·g504": _slice_floor("m504", "g504"), "m252·g252": _slice_floor("m252", "g252"), "m504·g252": _slice_floor("m504", "g252")}}
ANCHOR_OF = {"H5-6": ("g504",), "H5-7": ("m252",), "H5-8": ("m252", "g504"), "H5-9.22": ("mx22",), "H5-9.66": ("mx66",), "H5-6r": ("g504",)}


def floor_before_kl1(cx: Cx, fr: pd.DataFrame, past: pd.DataFrame | None = None) -> tuple:
    """H5-6r (справочно): f′ = max(f, κ·g504), затем КЛ1 заново на f′; κ PIT по QLIKE калиброванного f′. past — пул замороженного протокола:
    тогда строки кадра с датой > 2018-12-31 получают КЛ1, замороженный по пулу (`calib.frozen_factor`), прочие — PIT по пулу."""
    f, g = fr["f"].to_numpy(float), fr["g504"].to_numpy(float)
    keys = fr[["date", "ticker", "rv", "tp"]]
    cand = []
    for v in Ly.GK:
        fp = Ly.floor(f, v, g)
        if past is None:
            c = KP.factor(keys.assign(f=fp)[["date", "ticker", "rv", "f", "tp"]], "KL1")
        else:
            hist = (fr["date"] <= K.D_STAR).to_numpy()
            pool = keys[hist].assign(f=fp[hist])[["date", "ticker", "rv", "f", "tp"]].reset_index(drop=True)
            c = np.where(hist, 1.0, calib.frozen_factor(pool))
            c[hist] = KP.factor(pool, "KL1")
        cand.append(fp * c)
    k = pit(cx, lambda v: cand[Ly.GK.index(v)], Ly.GK)
    G = np.choose(np.searchsorted(np.asarray(Ly.GK), k), cand)
    return G, {"p1": k}


# ---- кадры ---------------------------------------------------------------------------------------------------------------------------------
def load() -> dict:
    """Панель (≤ 2021-12-31), якоря, кадры dev по зёрнам, кадры замороженного протокола (пул 2017–2018 + 2019, по дате и бумаге) по зёрнам."""
    P = K.panel()
    X = anchor_frame(P)
    dev = [attach(f, X) for f in K.dev_frames(P)]
    test, past, cs = K.t19_frames()
    fz = []
    for t, p in zip(test, past):
        m = t.merge(P[["date", "ticker", "y"]], on=["date", "ticker"], how="left", validate="one_to_one")
        assert np.allclose(m["rv"], m["y"], rtol=1e-12), "факт теста ≠ RV панели в t⁺"
        z = pd.concat([p.assign(part="pul"), t.assign(part="test")], ignore_index=True)
        z = z.sort_values(["date", "ticker"], kind="stable").reset_index(drop=True)
        fz.append(attach(z, X))
    return {"P": P, "X": X, "dev": dev, "fz": fz, "c_frozen": cs}


def tail_mask(fr: pd.DataFrame) -> np.ndarray:
    """85 строк хвоста 2019 года: d в 2019 году, t⁺ в 2020 году."""
    return ((fr["date"].dt.year == 2019) & (pd.to_datetime(fr["tp"]) > TAIL_FROM)).to_numpy()


def run_frames(frames: list, fn, frozen: bool = False, close_by_d: bool = False, guard: bool = True) -> tuple:
    """Ступень fn над F каждого зерна: (кадры с G, параметры по зёрнам)."""
    out, par = [], []
    for fr in frames:
        if guard and not frozen:
            K.guard(fr)
        cx = Cx(fr, frozen=frozen, close_by_d=close_by_d)
        G, p = fn(cx, fr, fr["F"].to_numpy(float))
        out.append(fr.assign(G=G))
        par.append(p)
    return out, par


def run_r(frames: list, frozen: bool = False) -> tuple:
    out, par = [], []
    for fr in frames:
        if not frozen:
            K.guard(fr)
        cx = Cx(fr, frozen=frozen)
        G, p = floor_before_kl1(cx, fr, past=fr if frozen else None)
        out.append(fr.assign(G=G))
        par.append(p)
    return out, par
