"""Общие средства тестов лестницы HAR-J h = 5 (`models_v2/gl3v/harj_h5`): синтетическая панель, независимый оракул прогноза (pandas + numpy.linalg.lstsq, без `harj_h5` и без `upr11`),
поддельная лестница с заданными М17 по ступеням и окнам (оркестрация: допуск, обход, выбор, выходы). Реальных данных и реального реестра здесь нет."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.harj_h5 import ladder as LD, spec as S

TK = [f"T{i:02d}" for i in range(17)]


def synth_panel(tickers=4, start="2014-06-02", end="2019-12-31", seed=7, spike=None, tail="2020-02-15") -> pd.DataFrame:
    """Панель шкалы О: date, ticker, rv, jump, jump_annualized, jump_lag*; rv — лог-AR(1), J — доля RV (18 % нулей). Цели — `data._add_targets` (как в `data.load`) ДО обрезки по `end`.
    spike = (тикер, дата, множитель): всплеск RV на 3 дня — чтобы линейный прогноз в уровнях вышел за границы целей обучения."""
    days, out = pd.bdate_range(start, tail), []
    for i, t in enumerate(TK[:tickers]):
        rng = np.random.default_rng(seed + i)
        z = np.zeros(len(days))
        for j in range(1, len(days)):
            z[j] = 0.9 * z[j - 1] + rng.normal(0, 0.35)
        rv = 1e-4 * np.exp(z)
        if spike and spike[0] == t:
            k = int(np.searchsorted(days, pd.Timestamp(spike[1])))
            rv[k:k + 3] *= spike[2]
        jump = np.where(rng.random(len(days)) < 0.18, 0.0, rv * rng.uniform(0.02, 0.3, len(days)))
        d = pd.DataFrame({"date": days, "ticker": t, "rv": rv, "jump": jump})
        for c, s in (("jump_annualized", 0), ("jump_lag1", 1), ("jump_lag5", 5), ("jump_lag22", 22)):
            d[c] = d["jump"].shift(s).fillna(0.0) if s else d["jump"] * 15.8
        out.append(d)
    p = pd.concat(out, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    p = data._add_targets(p)
    return p[p["date"] <= pd.Timestamp(end)].reset_index(drop=True)


def _lg(a):
    return np.log(np.clip(a, 1e-10, None))


def oracle(p: pd.DataFrame, forma: str, het: str, rv: str, sig: bool, k: int, years, h: int = 5) -> pd.DataFrame:
    """Независимый прогноз: окна по бумаге (rolling 5, 22 кончаются днём t), цель RV_{t+h}, якорь a = 2017 + k·⌊(y − 2017)/k⌋ (y ≥ 2017), обучение — пары с годом даты < a − 1 и полными окнами,
    МНК numpy.linalg.lstsq (пул — один свободный член, fe — по бумаге). Фильтр уровней / корня: [min, max] цели обучения якоря, замена средним. Возвращает date, ticker, f, repl, s2."""
    q = p.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = q.groupby("ticker", sort=False)["rv"]
    d, w, m = q["rv"], g.transform(lambda s: s.rolling(5).mean()), g.transform(lambda s: s.rolling(22).mean())
    y = q[f"y{h}"]  # цель — столбец панели (RV дня t + h, посчитан до обрезки хвоста, как в `data.load`)
    ok =d.notna() & w.notna() & m.notna()
    J = q["jump"]
    if forma == "ln":
        cols = [_lg(d), _lg(w), _lg(m)] if rv == "dwm" else [_lg(d), _lg(w) + _lg(m)] if rv == "d_wm" else [_lg(d) + _lg(w) + _lg(m)]
        X, tgt = np.column_stack(cols + [_lg(J)]), lambda v: np.log(v + 1e-10)
    else:
        f = np.sqrt if forma == "sqrt" else (lambda v: v)
        X, tgt = np.column_stack([f(d), f(w), f(m), f(J)]), (np.sqrt if forma == "sqrt" else (lambda v: v))
    year, rows = q["date"].dt.year.to_numpy(), []
    for yy in years:
        a = yy if yy < 2017 else 2017 + k * ((min(yy, 2025) - 2017) // k)
        tr = ((year < a - 1) & ok & y.notna()).to_numpy()
        te = ((year == yy) & ok & y.notna()).to_numpy()
        if not te.any():
            continue
        yt, tk_tr = tgt(y.to_numpy()[tr]), q["ticker"].to_numpy()[tr]
        ts = np.unique(tk_tr)

        def design(M, tk):
            return np.hstack([M, (tk[:, None] == ts[None, :]).astype(float)]) if het == "fe" else np.hstack([M, np.ones((len(M), 1))])
        coef, *_ = np.linalg.lstsq(design(X[tr], tk_tr), yt, rcond=None)
        res = yt - design(X[tr], tk_tr) @ coef
        n_par = X.shape[1] + (len(ts) if het == "fe" else 1)
        s2 = float((res ** 2).sum() / (len(yt) - n_par)) if sig else 0.0
        z = design(X[te], q["ticker"].to_numpy()[te]) @ coef
        if forma == "ln":
            f_, repl = np.exp(z + s2 / 2), np.zeros(te.sum(), bool)
        else:
            bad = (z < yt.min()) | (z > yt.max())
            z = np.where(bad, yt.mean(), z)
            f_, repl = (z if forma == "lvl" else z ** 2), bad
        rows.append(pd.DataFrame({"date": q["date"].to_numpy()[te], "ticker": q["ticker"].to_numpy()[te], "f": f_, "repl": repl, "s2": s2}))
    return pd.concat(rows, ignore_index=True)


# ---- поддельная лестница ------------------------------------------------------------------------------------------------------------------------------------------
def qlike_const_factor(q: float) -> float:
    """Множитель f = rv·c, при котором QLIKE каждой строки = q (r = 1/c: r − ln r − 1 = q, r < 1)."""
    lo, hi = 1e-9, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mid - np.log(mid) - 1.0 > q else (lo, mid)
    return 1.0 / ((lo + hi) / 2)


def const_frame(q: float, window: str, tick=17) -> pd.DataFrame:
    """Кадр 2017–2021 (dev) или 2017–2025 (full): rv = 1e-4, f = rv·c, QLIKE строки = q ⇒ М17 окна = q точно; столбцы date, ticker, rv, f, tp, repl."""
    days = pd.bdate_range("2017-01-02", "2021-12-31" if window == "dev" else "2025-12-30")
    d = pd.DataFrame({"date": np.tile(days, tick), "ticker": np.repeat(TK[:tick], len(days))})
    return d.assign(rv=1e-4, f=1e-4 * qlike_const_factor(q), tp=d["date"] + pd.Timedelta(days=7), repl=False)


class FakeLadder(LD.Ladder):
    """Ступени с заданными М17 (dev, full); порядок открытия full пишется в `opened`, а у каждого вызова full помечается, был ли уже записан VYBOR.md."""

    def __init__(self, q: dict, vybor_path=None) -> None:
        super().__init__()
        self.q, self.opened, self.vybor_path = q, [], vybor_path

    def final(self, st, window):
        if window == "full":
            self.opened.append((st.n, bool(self.vybor_path and self.vybor_path.exists())))
        return const_frame(self.q[st.n][window == "full"], window)
