"""В17-H5T: PIT-слои над `H5-7.SREZ` (PORYADOK.md, раздел «Слои»). Обучений нет.

Оценка — на последней сессии каждого месяца m по строкам зерна с t⁺ ≤ m и RV > 0; строки d получают оценку max m ≤ d.
Замороженный протокол: строки 2019 года — одна оценка по строкам пула с t⁺ ≤ 2018-12-31; строки пула — без поправки (не оцениваются).
Усадка: коэффициент × max(0; 1 − 4/t²), t — кластеры по блокам 22 сессий (номер даты кадра // 22). Меньше 120 дат в выборке — 0.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gipotezy_h5_r2" / "diag"))
import r2lib as R  # noqa: E402
from r2lib import K  # noqa: E402
from models_v2.gl3v.common.data import TICKERS  # noqa: E402

MIN_DATES, BLOCK, TCRIT2 = 120, 22, 4.0
NT = len(TICKERS)


def shrink(b: np.ndarray, t: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(np.isfinite(t) & (t != 0), np.maximum(0.0, 1.0 - TCRIT2 / t ** 2), 0.0)
    return np.where(np.isfinite(b), b * k, 0.0)


def ols_cluster(y: np.ndarray, X: np.ndarray, cl: np.ndarray) -> tuple:
    """МНК без константы и t с кластерами cl: (b, t)."""
    A = X.T @ X
    if np.linalg.matrix_rank(A) < X.shape[1]:
        return np.zeros(X.shape[1]), np.zeros(X.shape[1])
    Ai = np.linalg.inv(A)
    b = Ai @ (X.T @ y)
    u = y - X @ b
    _, inv = np.unique(cl, return_inverse=True)
    S = np.zeros((inv.max() + 1, X.shape[1]))
    np.add.at(S, inv, X * u[:, None])
    V = Ai @ (S.T @ S) @ Ai
    with np.errstate(divide="ignore", invalid="ignore"):
        t = b / np.sqrt(np.diag(V))
    return b, t


def mean_cluster(y: np.ndarray, cl: np.ndarray) -> tuple:
    """(среднее, t с кластерами cl)."""
    if len(y) == 0:
        return 0.0, 0.0
    c = y.mean()
    _, inv = np.unique(cl, return_inverse=True)
    s = np.bincount(inv, y - c)
    se = np.sqrt((s ** 2).sum()) / len(y)
    return float(c), float(c / se) if se > 0 else 0.0


class Frame:
    """Кадр зерна: date, ticker, rv, tp, F (= `H5-7.SREZ`), part (замороженный). close_by_d — МУТАНТ (пара закрыта по d)."""

    def __init__(self, fr: pd.DataFrame, frozen: bool = False, close_by_d: bool = False):
        self.fr = fr
        self.d = fr["date"].to_numpy("datetime64[ns]")
        self.tp = self.d if close_by_d else pd.to_datetime(fr["tp"]).to_numpy("datetime64[ns]")
        rv = fr["rv"].to_numpy(float)
        self.ok = np.isfinite(rv) & (rv > 0)
        self.e = np.where(self.ok, np.log(np.where(self.ok, rv, 1.0) / fr["F"].to_numpy(float)), np.nan)
        u, self.code = np.unique(self.d, return_inverse=True)
        self.block = self.code // BLOCK
        self.tick = np.array([TICKERS.index(t) for t in fr["ticker"]])
        self.frozen = frozen
        if frozen:
            test = (fr["part"] == "test").to_numpy()
            self.samples = [(fr["part"].eq("pul").to_numpy() & (self.tp <= np.datetime64(K.D_STAR)), test)]
        else:
            ym = pd.DatetimeIndex(u).to_period("M")
            me = u[np.r_[ym[1:] != ym[:-1], True]]
            idx = np.searchsorted(me, self.d, side="right") - 1  # номер оценки строки: последний m ≤ d
            self.samples = [(self.tp <= m, idx == i) for i, m in enumerate(me)]

    def etilde(self, s: np.ndarray) -> np.ndarray:
        """e минус среднее e по строкам выборки той же даты."""
        c = self.code[s]
        k = self.code.max() + 1
        m = np.bincount(c, self.e[s], minlength=k) / np.maximum(np.bincount(c, minlength=k), 1)
        return self.e[s] - m[c]


def _enough(fm: Frame, s: np.ndarray) -> bool:
    return len(np.unique(fm.code[s])) >= MIN_DATES


def feat_corr(fm: Frame, Z: np.ndarray) -> tuple:
    """Признаковый слой: поправка ln строки = Σ b_j z̃_j; Z — n × k (NaN — нет поправки). Контроли — та же функция на столбцах zn_ / zs_."""
    corr = np.zeros(len(fm.fr))
    par = np.zeros((len(fm.fr), Z.shape[1]))
    Zf = np.nan_to_num(Z, nan=0.0)
    for s0, apply in fm.samples:
        s = s0 & fm.ok & np.isfinite(Z).all(axis=1)
        if not apply.any() or not _enough(fm, s):
            continue
        b, t = ols_cluster(fm.etilde(s), Z[s], fm.block[s])
        bs = shrink(b, t)
        corr[apply] = Zf[apply] @ bs
        par[apply] = bs
    return corr, par


def tick_params(fm: Frame, s: np.ndarray, group: bool) -> np.ndarray:
    """Поправка по бумаге (H5-30) или по группе склонных к всплескам (H5-31): вектор 17."""
    et, tk, bl = fm.etilde(s), fm.tick[s], fm.block[s]
    c = np.zeros(NT)
    if not group:
        for i in range(NT):
            m = tk == i
            c[i] = shrink(*map(np.atleast_1d, mean_cluster(et[m], bl[m])))[0]
        return c
    share = np.array([(fm.e[s][tk == i] > 1.0).mean() if (tk == i).any() else np.nan for i in range(NT)])
    grp = share >= np.nanmedian(share)
    for gval in (True, False):
        m = grp[tk] == gval
        c[grp == gval] = shrink(*map(np.atleast_1d, mean_cluster(et[m], bl[m])))[0]
    return c


def tick_corr(fm: Frame, group: bool, neighbor: bool = False, lag: int = 0) -> tuple:
    """Поправка c_i − среднее c по бумагам даты. neighbor — контроль «чужая бумага» (c соседа по циклическому сдвигу);
    lag — контроль «сдвиг»: оценка на lag месячных точек раньше (12 ≈ 252 сессии)."""
    est = []
    for s0, apply in fm.samples:
        s = s0 & fm.ok
        est.append(tick_params(fm, s, group) if apply.any() and _enough(fm, s) else np.zeros(NT))
    corr = np.zeros(len(fm.fr))
    par = np.zeros(len(fm.fr))
    j = (fm.tick + 1) % NT if neighbor else fm.tick
    for i, (_, apply) in enumerate(fm.samples):
        k = i - lag
        c = est[k] if k >= 0 else np.zeros(NT)
        corr[apply] = c[j[apply]]
        par[apply] = c[fm.tick[apply]]
    m = np.bincount(fm.code, corr) / np.bincount(fm.code)  # вычесть среднее по бумагам даты (уровень даты не меняется)
    return corr - m[fm.code], par


def base_frames(G7: list, Zt: pd.DataFrame) -> list:
    """Кадры зёрен: F := G ступени H5-7 (база), признаки z̃ и контроли дня d (порядок строк кадра сохраняется)."""
    out = []
    for g in G7:
        b = g.drop(columns=["F"]).rename(columns={"G": "F"})
        m = b.merge(Zt, on=["date", "ticker"], how="left", validate="one_to_one")
        assert (m["date"].to_numpy() == b["date"].to_numpy()).all()
        out.append(m)
    return out


def run(frames: list, kind: str, cols: list | None = None, frozen: bool = False, close_by_d: bool = False, neighbor: bool = False,
        lag: int = 0) -> tuple:
    """Слой над каждым зерном: (кадры с G = F · exp(поправка), параметры по зёрнам). kind: feat | tick | group."""
    out, par = [], []
    for fr in frames:
        if not frozen:
            K.guard(fr)
        fm = Frame(fr, frozen=frozen, close_by_d=close_by_d)
        if kind == "feat":
            corr, p = feat_corr(fm, fr[cols].to_numpy(float))
        else:
            corr, p = tick_corr(fm, kind == "group", neighbor=neighbor, lag=lag)
        out.append(fr.assign(G=fr["F"].to_numpy(float) * np.exp(corr)))
        par.append(p)
    return out, par


def h57(D: dict) -> tuple:
    """`H5-7.SREZ` на dev и в замороженном протоколе (r2lib без правки)."""
    G7, _ = R.run_frames(D["dev"], R.STAGES["H5-7"])
    G7z, _ = R.run_frames(D["fz"], R.STAGES["H5-7"], frozen=True)
    return G7, G7z
