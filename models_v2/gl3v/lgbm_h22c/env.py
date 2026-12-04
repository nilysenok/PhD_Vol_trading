"""Среда счёта: кадр dev (из `lgbm_h22a.load`), закрытые пары, рыночные ряды, календарные коэффициенты и операции слоёв над рядами."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import layers as Ly, load, stages
from models_v2.gl3v.lgbm_h22c import cal, market, sloi as L

T3 = load.T3
EQ_REL = T3 + "T3c11.EQ22.h22.s{}.parquet"


def gmix(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
    """Геометрическое среднее с весом w на b; w = 0 — a без изменения (побитно), w = 1 — b."""
    if w == 0.0:
        return np.array(a, float)
    if w == 1.0:
        return np.array(b, float)
    return np.exp((1 - w) * np.log(a) + w * np.log(b))


class Env:
    """D — кадр dev; C — контекст слоёв H22A (якоря, номера дат); pr — закрытые пары (t⁺ ≤ d) для слоёв H22C."""

    def __init__(self, root, log: list | None = None, P: pd.DataFrame | None = None, eq: bool = True):
        self.log = [] if log is None else log
        P = load.read_panel(root, self.log) if P is None else P
        self.D = D = load.build_frame(root, self.log, P)
        self.C = stages.Ctx(D)
        self.pr = L.pairs(D["date"].to_numpy("datetime64[ns]"), D["tp"].to_numpy("datetime64[ns]"), D["rv"].to_numpy())
        self.X = market.market(P)
        self.dates_u = np.unique(D["date"].to_numpy("datetime64[ns]"))
        self.codes, self.k = self.C.dt.codes, self.C.dt.k
        self.days, self.exp = cal.read_calendar(root, self.log)
        self.tcat = cal.target_cats(self.days, self.exp, self.dates_u)
        M = cal.coef_matrix(self.X, self.exp, self.dates_u)
        self.coef = cal.coef_by_date(M, self.tcat)[self.codes]
        self.coef_perm = cal.coef_by_date(M, self.tcat, cal.permutation())[self.codes]
        self.eq = {s: load.geo(root, [EQ_REL.format(s)], D, self.log) for s in load.SEEDS} if eq else {}

    def rows_of(self, s: pd.Series, fill=np.nan) -> np.ndarray:
        """Ряд по рыночной дате → строки кадра."""
        return s.reindex(pd.DatetimeIndex(self.dates_u), fill_value=fill).to_numpy()[self.codes]

    def s3(self, f: np.ndarray) -> np.ndarray:
        """Слои H22A «срез → пол» над рядом f; параметры PIT — на самом ряде."""
        s2, _ = Ly.slice_pit(self.C.pr, self.C.dt, f, self.C.la)
        return Ly.floor_pit(self.C.pr, s2, self.C.g)[0]

    def cap(self, f: np.ndarray, shift: int = 0, always: bool = False, k: float = market.K, mem: int = market.MEM, lev: str = "L504") -> tuple:
        """Потолок H22-8 (β PIT). shift — контроль режима, always — контроль «без условия режима»."""
        on = np.ones(len(f), bool) if always else self.rows_of(market.fade_mask(self.X, k, mem, shift), False).astype(bool)
        return L.cap_pit(self.pr, f, self.codes, self.k, on, self.rows_of(self.X[lev]))

    def cal(self, f: np.ndarray, gamma: float | None = None, perm: bool = False) -> tuple:
        """Календарь H22-9: γ фиксированная или PIT из (0; 0,5; 1); perm — контроль «переставленные категории»."""
        coef = self.coef_perm if perm else self.coef
        if gamma is None:
            return L.calendar_pit(self.pr, f, coef)
        return L.calendar(f, coef, gamma), np.full(len(f), gamma)

    def layers4(self, s3: np.ndarray, use_cal: bool = True, gamma: float | None = None, **cap_kw) -> np.ndarray:
        """Порядок слоёв H22-10: потолок, затем календарь (если use_cal)."""
        x = self.cap(s3, **cap_kw)[0]
        return self.cal(x, gamma)[0] if use_cal else x

    def level_ctrl(self, pre: np.ndarray) -> np.ndarray:
        """F3 · exp(среднее по датам СТРОГО раньше d от среднего по бумагам ln(pre / F3)); до 22 прошлых дат — F3 без сдвига. Цель не используется."""
        f3 = self.D["f3"].to_numpy()
        g = pd.Series(np.log(pre / f3)).groupby(self.D["date"].to_numpy()).mean().sort_index()
        c = g.expanding().mean().shift(1).where(np.arange(len(g)) >= 22, 0.0)
        return L.shift_ln(f3, c.to_numpy()[self.codes])

    def sub_eff(self, f: np.ndarray, base: np.ndarray, mask: np.ndarray) -> float:
        """Эффект М17 к базе на части строк (mask), %."""
        D = self.D
        q = pd.DataFrame({"t": D["ticker"], "c": _ql(D["rv"], f), "b": _ql(D["rv"], base)})[mask]
        g = q.groupby("t")[["c", "b"]].mean()
        return float(100 * (1 - g["c"].mean() / g["b"].mean()))


def _ql(y, f) -> np.ndarray:
    r = np.asarray(y, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0
