"""T1 цикл 7: счёт dev (3 варианта + контроли CL, CU), правило принятия, full выбранного (карточка `T1/C7/C7_CARD.md`)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import m17
from models_v2.gl3v.common.m17_table import WINDOWS
from models_v2.gl3v.kal import evalu
from models_v2.gl3v.t1s import s_calc
from . import c7_calc as C, c7_spec as S

P_PERM_MAX = 0.10
TIE = evalu.TIE


def run(p: pd.DataFrame, scope: str, s: float | None = None, lag: int | None = None) -> tuple:
    """(кадр ряда, коэффициенты по шагам)."""
    fr = C.base_forecast(p, scope, s, lag)
    return s_calc.frame(fr), fr.attrs["coef"]


def m17_window(base: pd.DataFrame, alt: pd.DataFrame, w: str) -> float:
    L = evalu.window(evalu.pair_L([base], [alt]), S.H, w)
    return float(m17.m17(m17.per_ticker(L, ["a"], WINDOWS[w]))["a"])


def draws(p: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """Контроль CU: М17 dev при сдвинутых отклонениях (20 реализаций на вариант; сетка — различные даты dev-панели)."""
    lg, rows = C.lags(int(p["date"].nunique())), []
    for v in S.VARIANTS:
        for j, lag in enumerate(lg):
            rows.append({"variant": v, "draw": j, "lag": int(lag), "M17": m17_window(base, run(p, "dev", S.S_OF[v], int(lag))[0], "dev")})
    return pd.DataFrame(rows)


def decide_rows(rows: list, dr: pd.DataFrame) -> list:
    """Три условия карточки (разд. 3) и выбор; `rows` — строки вариантов с результатом `evalu.check`, `dr` — реализации CU."""
    cl = next(r for r in rows if r["variant"] == "CL")["M17"]
    for r in (r for r in rows if r["variant"] != "CL"):
        x = dr[dr["variant"] == r["variant"]]["M17"].to_numpy()
        k = int((x <= r["M17"]).sum())
        r |= {"M17_CL": cl, "ctrl_min": x.min(), "ctrl_median": float(np.median(x)), "ctrl_max": x.max(), "k_le": k, "p_perm": (1 + k) / (len(x) + 1)}
        r |= {"ok24": evalu.accepted(r), "beats_CL": r["M17"] < cl, "perm_ok": r["p_perm"] < P_PERM_MAX}
        r["accepted"] = bool(r["ok24"] and r["beats_CL"] and r["perm_ok"])
    ok = {r["variant"]: r for r in rows if r.get("accepted")}
    best = min((r["M17"] for r in ok.values()), default=None)
    pick = next((v for v in S.VARIANTS if v in ok and ok[v]["M17"] <= best * (1 + TIE / 100)), None)
    for r in rows:
        r["selected"] = r["variant"] == pick
    return rows


def _tabs(base: pd.DataFrame, alts: dict, w: str) -> tuple:
    """(строки check, М17 по годам, QLIKE по бумагам) для рядов `alts` против B0."""
    rows, yrs, tick = [], [], []
    for v, a in alts.items():
        L = evalu.pair_L([base], [a])
        rows.append({"variant": v, "s": S.S_OF.get(v, float("nan"))} | evalu.check(L, S.H, w))
        Lw = evalu.window(L, S.H, w)
        yr, _ = m17.m17_by_year(Lw, ["a", "b"], WINDOWS[w])
        yrs += [{"variant": v, "year": int(y), "M17": yr.loc[y, "a"], "M17_B0": yr.loc[y, "b"]} for y in yr.index]
        T = m17.per_ticker(Lw, ["a", "b"], WINDOWS[w])
        tick += [{"variant": v, "ticker": t, "qlike": T.loc[t, "a"], "qlike_B0": T.loc[t, "b"]} for t in T.index]
    return rows, yrs, tick


def build_dev() -> tuple:
    """(таблицы {имя: DataFrame}, ряды {вариант: кадр}, решение)."""
    p = s_calc.panel("dev")
    base, c0 = run(p, "dev")
    alts, coefs = {}, [{"variant": "B0", **c} for c in c0]
    for v in S.VARIANTS:
        alts[v], c = run(p, "dev", S.S_OF[v])
        coefs += [{"variant": v, **x} for x in c]
    alts["CL"] = C.level_control(base)
    rows, yrs, tick = _tabs(base, alts, "dev")
    dr = draws(p, base)
    rows = decide_rows(rows, dr)
    sel = next((r["variant"] for r in rows if r.get("selected")), None)
    co = pd.DataFrame(coefs).assign(sum=lambda d: d["beta_d"] + d["beta_w"] + d["beta_m"])
    T = {"dev_variants.csv": pd.DataFrame(rows), "dev_draws.csv": dr, "dev_years.csv": pd.DataFrame(yrs), "dev_tick.csv": pd.DataFrame(tick), "dev_coef.csv": co}
    dec = {"selected": sel, "accepted": [r["variant"] for r in rows if r.get("accepted")], "n_dates_grid": int(p["date"].nunique()), "seed": S.SEED}
    return T, alts | {"B0": base}, dec


def build_full(sel: str) -> tuple:
    """(таблицы, ряды) full выбранного варианта и контроля CL; шаги до 2025 включительно."""
    p = s_calc.panel("full")
    base, c0 = run(p, "full")
    a, c = run(p, "full", S.S_OF[sel])
    alts = {sel: a, "CL": C.level_control(base)}
    rows, yrs, tick = _tabs(base, alts, "full")
    co = pd.DataFrame([{"variant": "B0", **x} for x in c0] + [{"variant": sel, **x} for x in c])
    T = {"full_variants.csv": pd.DataFrame(rows), "full_years.csv": pd.DataFrame(yrs), "full_tick.csv": pd.DataFrame(tick), "full_coef.csv": co}
    return T, alts | {"B0": base}
