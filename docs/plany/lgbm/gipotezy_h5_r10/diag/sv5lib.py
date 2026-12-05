"""В19-SV5: слои и заменители для диагностики h5 (PORYADOK.md, до счёта). Только чтение; обучений бустинга нет.

База и чтение — `gipotezy_h5_r2/diag/r2lib.py` и `gipotezy_h5/diag/h5lib.py` (импорт без правки): dev t⁺ ≤ 2021-12-31 (отказ `guard`),
КЛ1 PIT, срез H5-7, ряды теста 2019 с замороженными КЛ1 и w. Ряды h1 — `lgbm_h1f.devcmp.saved_dev` (dev-файлы h1a/BOTH, h1b/BOTHTR).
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
from models_v2.gl3v.common.data import TICKERS  # noqa: E402
from models_v2.gl3v.kal import pit as KP  # noqa: E402

N0 = 252  # усадка дисперсии бумаги к общей (H5-60, до счёта)
GA = tuple(np.round(np.arange(0, 1.0001, 0.125), 3))  # сетка a (H5-61, до счёта)
EPS = 1e-10
# ↺ дефект IRAO (консолидация 2015-01-20, PARY.csv ветки gl3-v-harj; правило PRAVILO — вне обучения): строки IRAO с d в окне ниже
# не входят в обучение заменителя (окно покрывает все 23 пары h5 и окна цели t+1…t+7 и регрессоров 22 сессии)
DEFECT = ("IRAO", pd.Timestamp("2014-12-01"), pd.Timestamp("2015-02-28"))


# ---- общие --------------------------------------------------------------------------------------------------------------------------------
def kl_vec(fr: pd.DataFrame, f: np.ndarray, variant: str = "KL1") -> np.ndarray:
    """Калибровка PIT (`kal.pit.factor`, как в версии) для прогноза f на строках кадра."""
    return f * KP.factor(fr[["date", "ticker", "rv"]].assign(f=f, tp=fr["tp"].to_numpy()), variant)


def kl1_vec(fr: pd.DataFrame, f: np.ndarray) -> np.ndarray:
    return kl_vec(fr, f, "KL1")


def slice57(fr: pd.DataFrame, F: np.ndarray, frozen: bool = False) -> np.ndarray:
    """Срез H5-7 (w PIT, якорь m252) над калиброванным F."""
    if not frozen:
        K.guard(fr)
    cx = R.Cx(fr, frozen=frozen)
    G, _ = R.STAGES["H5-7"](cx, fr, np.asarray(F, float))
    return G


# ---- D1 / H5-60: Йенсен по бумаге ---------------------------------------------------------------------------------------------------------
def _var_from(n: np.ndarray, s: np.ndarray) -> np.ndarray:
    nn = np.maximum(n, 2).astype(float)
    return np.maximum((s[:, 1] - s[:, 0] ** 2 / nn) / (nn - 1.0), 0.0)


def stock_var(fr: pd.DataFrame, f: np.ndarray) -> tuple:
    """(V[дата, бумага], N[дата, бумага], v[дата], n[дата], даты): дисперсия e = ln(RV/f) закрытых пар (t⁺ ≤ d) по бумаге и по всем."""
    q = fr[["date", "ticker", "rv", "tp"]].assign(f=f)
    du = np.unique(q["date"].to_numpy("datetime64[ns]"))
    n, s = KP._closed([q], KP._x1, du)
    V, N = np.full((len(du), len(TICKERS)), np.nan), np.zeros((len(du), len(TICKERS)))
    for j, t in enumerate(TICKERS):
        qi = q[q["ticker"] == t]
        if len(qi):
            ni, si = KP._closed([qi], KP._x1, du)
            V[:, j], N[:, j] = _var_from(ni, si), ni
    return V, N, _var_from(n, s), n, du


def kl1_stock(fr: pd.DataFrame, n0: float = N0, shift: int = 0) -> np.ndarray:
    """F = f·exp(v_i*/2); v_i* = (n_i v_i + n0 v)/(n_i + n0); n_i < 60 → v; n < 60 → множитель 1 (как КЛ1). shift = 1 — контроль: v соседней бумаги."""
    f = fr["f"].to_numpy(float)
    V, N, v, n, du = stock_var(fr, f)
    i = np.searchsorted(du, fr["date"].to_numpy("datetime64[ns]"))
    j = (np.array([TICKERS.index(t) for t in fr["ticker"]]) + shift) % len(TICKERS)
    vi, ni, vv, nn = V[i, j], N[i, j], v[i], n[i]
    vs = np.where(ni >= KP.MIN_PAIRS, (ni * np.nan_to_num(vi) + n0 * vv) / (ni + n0), vv)
    return f * np.where(nn >= KP.MIN_PAIRS, np.exp(vs / 2.0), 1.0)


def kl4(fr: pd.DataFrame) -> np.ndarray:
    f = fr["f"].to_numpy(float)
    return f * KP.factor(fr[["date", "ticker", "rv", "f", "tp"]], "KL4")


# ---- D2 / H5-61: h1 внутри h5 -------------------------------------------------------------------------------------------------------------
def h1_series() -> dict:
    """{зерно: date, ticker, f1} — dev-ансамбль H1-5.OBA (прогноз RV(d+1), сделанный на d)."""
    from models_v2.gl3v.lgbm_h1f import devcmp, spec
    d = devcmp.saved_dev(spec.CANDS["H1-5.OBA"])["ens"]
    out = {}
    for s, x in d.items():
        x = x[["date", "ticker", "f"]].rename(columns={"f": "f1"}).copy()
        x["date"] = pd.to_datetime(x["date"])
        assert x["date"].max() <= K.CUT
        out[int(s)] = x
    return out


def attach_h1(fr: pd.DataFrame, h1: pd.DataFrame, shift: int = 0) -> np.ndarray:
    """ln F_h1 строки (d, бумага); shift = 1 — контроль: h1 соседней бумаги той же даты. Нет строки — NaN."""
    W = h1.pivot(index="date", columns="ticker", values="f1").reindex(columns=list(TICKERS))
    i = W.index.get_indexer(fr["date"])
    j = (np.array([TICKERS.index(t) for t in fr["ticker"]]) + shift) % len(TICKERS)
    x = np.where(i >= 0, W.to_numpy()[np.maximum(i, 0), j], np.nan)
    return np.log(x)


def mix_cands(fr: pd.DataFrame, l1: np.ndarray) -> dict:
    """{a: F(a)} — КЛ1 PIT над exp((1 − a) ln f + a ln F_h1); строки без h1 — a = 0."""
    lf = np.log(fr["f"].to_numpy(float))
    ok = np.isfinite(l1)
    return {a: kl1_vec(fr, np.exp(np.where(ok, (1 - a) * lf + a * np.where(ok, l1, 0.0), lf))) for a in GA}


def mix_pit(fr: pd.DataFrame, cand: dict) -> tuple:
    cx = R.Cx(fr)
    a = R.pit(cx, lambda v: cand[v], GA)
    F = np.choose(np.searchsorted(np.asarray(GA), a), [cand[v] for v in GA])
    return F, a


# ---- D3 / D4: линейный заменитель (HAR по всем бумагам, переобучение каждый год) ------------------------------------------------------------
def har_panel(P: pd.DataFrame) -> pd.DataFrame:
    """date, ticker, rv, l1, l5, l22, rv_k (RV(t+k), k = 1…7), te_k (дата t+k) — только панель ≤ 2021-12-31."""
    Q = P[["date", "ticker", "rv"]].sort_values(["ticker", "date"]).reset_index(drop=True)
    g = Q.groupby("ticker", sort=False)["rv"]
    Q["l1"] = np.log(Q["rv"] + EPS)
    Q["l5"] = np.log(g.transform(lambda s: s.rolling(5, min_periods=5).mean()) + EPS)
    Q["l22"] = np.log(g.transform(lambda s: s.rolling(22, min_periods=22).mean()) + EPS)
    gd = Q.groupby("ticker", sort=False)["date"]
    for k in range(1, 8):
        Q[f"rv_{k}"] = g.shift(-k)
        Q[f"te_{k}"] = gd.shift(-k)
    return Q


# окно цели (k_от, k_до, свёртка): A — ln RV(t+5); B, C — ln среднего RV (до счёта);
# Bg — среднее ln RV(t+3…t+7) (↺ добавлено после первого счёта: у B и C ln среднего уже на шкале среднего, КЛ1 сверху даёт двойной Йенсен)
TARGETS = {"A": (5, 5, "ln_mean"), "B": (3, 7, "ln_mean"), "C": (1, 5, "ln_mean"), "Bg": (3, 7, "mean_ln")}


def _design(Q: pd.DataFrame) -> np.ndarray:
    D = (Q["ticker"].to_numpy()[:, None] == np.array(TICKERS)[None, :]).astype(float)
    return np.column_stack([D, Q[["l1", "l5", "l22"]].to_numpy(float)])


def _gamma(X: np.ndarray, y: np.ndarray, b0: np.ndarray, it: int = 100) -> np.ndarray:
    """Гамма-GLM с лог-связью: минимум Σ (y/μ + ln μ) — оптимум QLIKE. Ньютон с наблюдаемым гессианом X'diag(y/μ)X и линейным поиском.
    Первая версия (оценка Фишера с X'X) расходилась на тяжёлом хвосте y/μ — своя ошибка, исправлена до выводов."""
    def obj(b):
        z = X @ b
        return float(np.sum(y * np.exp(-z) + z))
    b, f0 = b0.copy(), obj(b0)
    for _ in range(it):
        r = y * np.exp(-(X @ b))
        g = X.T @ (1.0 - r)
        Hm = (X * r[:, None]).T @ X
        step = np.linalg.solve(Hm + 1e-9 * np.eye(len(b)), g)
        t = 1.0
        while t > 1e-8 and obj(b - t * step) > f0:
            t /= 2.0
        b = b - t * step
        f1 = obj(b)
        if abs(f0 - f1) < 1e-12 * max(1.0, abs(f0)):
            break
        f0 = f1
    return b


def har_forecasts(Q: pd.DataFrame, keys: pd.DataFrame, drop_defect: bool = True) -> dict:
    """{ряд: f на ключах keys (date, ticker)}; ряды TARGETS (МНК по цели) и G (гамма-GLM по RV(t+5)); год Y обучается по парам
    с концом окна цели ≤ 31.12.(Y−1) и полными окнами l22; строки дефекта IRAO (DEFECT) вне обучения, если drop_defect."""
    X_all = _design(Q)
    key = pd.MultiIndex.from_frame(keys[["date", "ticker"]])
    pos = pd.Series(np.arange(len(Q)), index=pd.MultiIndex.from_frame(Q[["date", "ticker"]])).reindex(key).to_numpy()
    assert not np.isnan(pos).any()
    pos = pos.astype(int)
    yr = keys["date"].dt.year.to_numpy()
    out = {k: np.full(len(keys), np.nan) for k in (*TARGETS, "G")}
    base = np.isfinite(X_all).all(axis=1)
    if drop_defect:
        base &= ~((Q["ticker"] == DEFECT[0]) & (Q["date"] >= DEFECT[1]) & (Q["date"] <= DEFECT[2])).to_numpy()
    for Y in np.unique(yr):
        lim = np.datetime64(pd.Timestamp(Y - 1, 12, 31), "ns")
        rows = pos[yr == Y]
        for name, (k0, k1, how) in TARGETS.items():
            end = Q[f"te_{k1}"].to_numpy("datetime64[ns]")
            m = base & ~np.isnat(end) & (end <= lim)
            R_ = np.column_stack([Q[f"rv_{k}"].to_numpy(float) for k in range(k0, k1 + 1)])
            tgt = np.log(R_.mean(axis=1) + EPS) if how == "ln_mean" else np.log(R_ + EPS).mean(axis=1)
            b = np.linalg.lstsq(X_all[m], tgt[m], rcond=None)[0]
            out[name][yr == Y] = np.exp(X_all[rows] @ b)
            if name == "A":
                y5 = Q["rv_5"].to_numpy(float)
                mg = m & (y5 > 0)
                b0 = b.copy()
                b0[: len(TICKERS)] += np.log(np.mean(y5[mg] / np.exp(X_all[mg] @ b)))
                out["G"][yr == Y] = np.exp(X_all[rows] @ _gamma(X_all[mg], y5[mg], b0))
    return out


def gamma_selftest() -> float:
    """Известный ответ: y ~ Gamma(2, μ/2), ln μ = −1 + 0,5x; возвращает max |Δb|."""
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(20000), rng.normal(size=20000)])
    bt = np.array([-1.0, 0.5])
    y = rng.gamma(2.0, np.exp(X @ bt) / 2.0)
    return float(np.max(np.abs(_gamma(X, y, np.zeros(2)) - bt)))


def year_oracle(frames: list, col: str) -> pd.DataFrame:
    """Описательно (оракул по году, не PIT): лучший постоянный множитель уровня ряда в каждом году dev и выигрыш от него."""
    rows = []
    for y in (2017, 2018, 2019, 2020, 2021):
        T = [f[f["date"].dt.year == y].reset_index(drop=True) for f in frames]
        m0 = K.m17(K.losses(T, col))
        best = (m0, 1.0)
        for c in np.exp(np.linspace(-0.6, 0.6, 121)):
            best = min(best, (K.m17(K.losses([t.assign(H=t[col] * c) for t in T], "H")), c))
        rows.append({"год d": y, "М17 года": m0, "лучший множитель (оракул)": best[1], "М17 с ним": best[0], "выигрыш, %": 100 * (1 - best[0] / m0)})
    return pd.DataFrame(rows)
