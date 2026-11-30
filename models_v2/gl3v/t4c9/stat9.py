"""Р7-K9, K9-4: правило принятия R1 (а)–(е) цикла 9 и проверка упрощения (42). Решение — по М17 dev (толкование (34)), показатели `t4c2/rule.py` без изменений, кроме двух поправок ARH9 разд. 8:
(г) — ОДНА методика DM по STAT_CARD: ряд D_t = Σ_i (потеря_b − потеря_a)/(N·n_i), лаг Ньюи–Уэста h − 1 + ⌈4(T/100)^{2/9}⌉, ядро Бартлетта, поправка HLN, одностороннее H1 «a лучше», t Стьюдента
(`stat.core.dm_from_d`); прежняя методика (`stats.dm`, лаг max(h − 1, 1), N(0,1)) печатается рядом как справочная (`p_old`) и в решение не входит; (е) — по ТОЧКЕ: ступень лучше каждого контроля по М17
(DM против контроля печатается и даёт пометку «механизм — время» при p < 0,10, в решение (е) не входит). (д) «зерно 42»: рядов зёрен нет (прогнозы детерминированы), (д) ≡ М17_alt ≤ М17_base.
Годы активности (Н4): год активен, если ступень отличается от базы хотя бы в одной строке года; (б) по активным годам печатается рядом, решает прежнее (б)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17 as M17, stats
from models_v2.gl3v.stat import core
from models_v2.gl3v.t4 import c1_data as D
from models_v2.gl3v.t4c2 import rule as R

ADV_MIN, YEARS_BETTER, YEAR_WORST, TICK_BETTER, P_MAX = R.ADV_MIN, R.YEARS_BETTER, R.YEAR_WORST, R.TICK_BETTER, R.P_MAX
LOSS_MAX, UPPER_MAX = 0.5, 1.0                  # правило (42), проценты


def d_series(L: pd.DataFrame, base: str, alt: str, n_tickers: int | None = None) -> np.ndarray:
    """D_t по STAT_CARD: Σ_i (потеря_base − потеря_alt)/(N·n_i) по датам (N — число бумаг; для 17 бумаг совпадает с `stat.core.d_series`)."""
    nt = L["ticker"].nunique() if n_tickers is None else n_tickers
    n = L.groupby("ticker")[base].transform("size").to_numpy(float)
    z = (L[base].to_numpy(float) - L[alt].to_numpy(float)) / (nt * n)
    return pd.Series(z, index=L["date"].to_numpy()).groupby(level=0).sum().sort_index().to_numpy()


def dm_card(L: pd.DataFrame, base: str, alt: str, h: int) -> dict:
    """DM alt против base по STAT_CARD на строках L (dev-годы): p1 (одностороннее «alt лучше»), dm_hln, T, лаг."""
    return core.dm_from_d(d_series(L, base, alt), h)


def active_years(key: pd.DataFrame, base, alt) -> list:
    """Годы (по дате прогноза), где ступень отличается от базы хотя бы в одной строке."""
    diff = np.abs(np.asarray(alt, float) - np.asarray(base, float)) > 1e-12
    yrs = pd.to_datetime(key["date"]).dt.year.to_numpy()
    return sorted(int(y) for y in np.unique(yrs[diff]))


def r1(key, h: int, base, alt, ctls: dict | None = None, strict: bool = True) -> dict:
    """R1 (а)–(е): alt против base; ctls — {имя: ln контроля}. Решение — по М17 dev."""
    ctls = ctls or {}
    L = R._L(key, {"B": base, "X": alt, **{f"C_{k}": v for k, v in ctls.items()}})
    names = ["B", "X"] + [f"C_{k}" for k in ctls]
    mm, d1 = R.m17_dev(L, names, strict), evalq.d1(L, names, D.DEV_YEARS)
    yr = R.m17_years(L, ["B", "X"], strict)
    T = M17.per_ticker(L, ["B", "X"], D.DEV_YEARS)
    dm = dm_card(L, "B", "X", h)
    out = dict(m17_base=float(mm["B"]), m17_alt=float(mm["X"]), d1_base=float(d1["B"]), d1_alt=float(d1["X"]), adv=float(1 - mm["X"] / mm["B"]),
               years_better=int((yr["X"] < yr["B"]).sum()), year_worst=float((yr["X"] / yr["B"] - 1).max()), tickers_better=int((T["X"] < T["B"]).sum()),
               p_dm=float(dm["p1"]), dm_hln=float(dm["dm_hln"]), T=int(dm["T"]), lag=int(dm["lag"]), p_old=float(stats.dm(L, "B", "X", h)["nw"]["p1"]),
               years_rel={int(y): float(yr.loc[y, "X"] / yr.loc[y, "B"] - 1) for y in yr.index})
    act = [y for y in active_years(key, base, alt) if y in yr.index]
    out["active_years"] = act
    out["years_better_active"] = int(sum(yr.loc[y, "X"] < yr.loc[y, "B"] for y in act))
    out["year_worst_active"] = float(max((yr.loc[y, "X"] / yr.loc[y, "B"] - 1 for y in act), default=float("nan")))
    out["a"] = out["adv"] >= ADV_MIN
    out["b"] = out["years_better"] >= YEARS_BETTER and out["year_worst"] <= YEAR_WORST
    out["c"] = out["tickers_better"] >= TICK_BETTER
    out["d"] = out["p_dm"] < P_MAX
    out["e42"] = bool(mm["X"] <= mm["B"])
    ctl_ok, det = True, {}
    for k in ctls:
        pc = dm_card(L, f"C_{k}", "X", h)["p1"]
        ok = bool(mm["X"] <= mm[f"C_{k}"])                                         # (е) по точке; DM против контроля — печать и пометка механизма
        det[k] = dict(m17=float(mm[f"C_{k}"]), d1=float(d1[f"C_{k}"]), p=float(pc), ok=ok, time=bool(pc < P_MAX), adv=float(1 - mm["X"] / mm[f"C_{k}"]))
        ctl_ok &= ok
    out["ctl"], out["f_ctl"] = det, ctl_ok
    out["base_pass"] = bool(out["a"] and out["b"] and out["c"] and out["d"] and out["e42"])
    out["pass"] = bool(out["base_pass"] and ctl_ok)
    out["reason"] = R.reasons(out)
    return out


def compare(key, h: int, base, alt) -> dict:
    """Справочное сравнение двух рядов (не R1): М17, преимущество (плюс — alt лучше), p DM по STAT_CARD."""
    L = R._L(key, {"B": base, "X": alt})
    m = R.m17_dev(L, ["B", "X"], True)
    return dict(m17_base=float(m["B"]), m17_alt=float(m["X"]), adv=float(1 - m["X"] / m["B"]), p_dm=float(dm_card(L, "B", "X", h)["p1"]))


def simplify(key, h: int, exact, simple) -> dict:
    """Правило (42): потеря М17 простой версии к точной и верхняя граница 90 % (блочный бутстрап пула), проценты."""
    L = R._L(key, {"B": exact, "X": simple})
    m = R.m17_dev(L, ["B", "X"], True)
    loss = 100 * (float(m["X"]) / float(m["B"]) - 1)
    up = -stats.boot_ci(L, "X", "B", h)["rel_lo90"]
    return dict(loss_pct=float(loss), upper90_pct=float(up), **{"pass": bool(loss <= LOSS_MAX and up <= UPPER_MAX)})
