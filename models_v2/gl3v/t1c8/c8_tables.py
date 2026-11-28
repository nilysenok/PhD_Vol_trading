"""T1 цикл 8: счёт dev (6 вариантов + контроли CL, CU), правило принятия, full принятых (карточка `T1/C8/C8_CARD.md`)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import m17
from models_v2.gl3v.common.m17_table import WINDOWS
from models_v2.gl3v.kal import evalu, pit
from models_v2.gl3v.t1s import s_calc
from . import c8_calc as C, c8_level as LV, c8_spec as S

P_PERM_MAX = 0.10
TIE = evalu.TIE


def level_of(base: pd.DataFrame, v: str) -> tuple:
    """(ряд ступени (а), множитель) для варианта A1/A2."""
    c = LV.factor(base, S.A_KIND[v])
    return base.assign(f=base["f"].to_numpy(float) * c, c=c), c


def run_variant(p: pd.DataFrame, base: pd.DataFrame, scope: str, v: str) -> tuple:
    """(кадр ряда варианта, коэффициенты по шагам или пусто)."""
    if v in S.A_KIND:
        return level_of(base, v)[0], []
    fr = C.base_forecast(p, scope, S.EXTRA[v], None, S.WINDOW_YEARS.get(v))
    return s_calc.frame(fr), fr.attrs["coef"]


def level_control(base: pd.DataFrame) -> pd.DataFrame:
    """CL: ряд B0 × общая c по закрытым парам (КЛ3)."""
    c = pit.factor(base, "KL3")
    return base.assign(f=base["f"].to_numpy(float) * c, c=c)


def m17_dev(base: pd.DataFrame, alt: pd.DataFrame) -> float:
    L = evalu.window(evalu.pair_L([base], [alt]), S.H, "dev")
    return float(m17.m17(m17.per_ticker(L, ["a"], WINDOWS["dev"]))["a"])


def draws(p: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """Контроль CU: М17 dev при разрушенной привязке ко времени (20 реализаций на вариант)."""
    lg, rows = C.lags(int(p["date"].nunique())), []
    for v in S.VARIANTS:
        c = LV.factor(base, S.A_KIND[v]) if v in S.A_KIND else None
        for j, lag in enumerate(lg):
            alt = LV.shifted(base, c, int(lag)) if c is not None else s_calc.frame(C.base_forecast(p, "dev", S.EXTRA[v], int(lag), S.WINDOW_YEARS.get(v)))
            rows.append({"variant": v, "draw": j, "lag": int(lag), "M17": m17_dev(base, alt)})
    return pd.DataFrame(rows)


def decide_rows(rows: list, dr: pd.DataFrame) -> list:
    """Условия карточки (разд. 3) и выбор; `rows` — строки с результатом `evalu.check`, `dr` — реализации CU."""
    by = {r["variant"]: r for r in rows}
    for r in (r for r in rows if r["variant"] != "CL"):
        x = dr[dr["variant"] == r["variant"]]["M17"].to_numpy()
        k = int((x <= r["M17"]).sum())
        r |= {"M17_CL": by["CL"]["M17"], "ctrl_min": x.min(), "ctrl_median": float(np.median(x)), "ctrl_max": x.max(), "k_le": k, "p_perm": (1 + k) / (len(x) + 1)}
        r |= {"ok24": evalu.accepted(r), "beats_CL": r["M17"] < by["CL"]["M17"], "perm_ok": r["p_perm"] < P_PERM_MAX}
        r["abl_ok"] = bool(r["M17"] < by["V2"]["M17"]) if r["variant"] == "G1" else True
        r["accepted"] = bool(r["ok24"] and r["beats_CL"] and r["perm_ok"] and r["abl_ok"])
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
        rows.append({"variant": v} | evalu.check(L, S.H, w))
        Lw = evalu.window(L, S.H, w)
        yr, _ = m17.m17_by_year(Lw, ["a", "b"], WINDOWS[w])
        yrs += [{"variant": v, "year": int(y), "M17": yr.loc[y, "a"], "M17_B0": yr.loc[y, "b"]} for y in yr.index]
        T = m17.per_ticker(Lw, ["a", "b"], WINDOWS[w])
        tick += [{"variant": v, "ticker": t, "qlike": T.loc[t, "a"], "qlike_B0": T.loc[t, "b"]} for t in T.index]
        if w == "full":
            ys = tuple(y for y in WINDOWS[w] if y != 2022)
            rows[-1] |= {"M17_no2022": float(m17.m17(m17.per_ticker(Lw, ["a"], ys))["a"]), "M17_B0_no2022": float(m17.m17(m17.per_ticker(Lw, ["b"], ys))["b"])}
    return rows, yrs, tick


def _coef(parts: list) -> pd.DataFrame:
    return pd.DataFrame([{"variant": v} | c for v, cs in parts for c in cs])


def build_dev() -> tuple:
    """(таблицы {имя: DataFrame}, ряды {вариант: кадр}, решение)."""
    p = s_calc.panel("dev")
    fr0 = C.base_forecast(p, "dev")
    base = s_calc.frame(fr0)
    alts, parts = {}, [("B0", fr0.attrs["coef"])]
    for v in S.VARIANTS:
        alts[v], c = run_variant(p, base, "dev", v)
        parts.append((v, c))
    alts["CL"] = level_control(base)
    rows, yrs, tick = _tabs(base, alts, "dev")
    dr = draws(p, base)
    rows = decide_rows(rows, dr)
    T = {"dev_variants.csv": pd.DataFrame(rows), "dev_draws.csv": dr, "dev_years.csv": pd.DataFrame(yrs), "dev_tick.csv": pd.DataFrame(tick), "dev_coef.csv": _coef(parts)}
    dec = {"selected": next((r["variant"] for r in rows if r.get("selected")), None), "accepted": [r["variant"] for r in rows if r.get("accepted")],
           "n_dates_grid": int(p["date"].nunique()), "seed": S.SEED}
    return T, alts | {"B0": base}, dec


def build_full(sels: list) -> tuple:
    """(таблицы, ряды) full принятых вариантов и контроля CL; шаги до 2025 включительно."""
    p = s_calc.panel("full")
    fr0 = C.base_forecast(p, "full")
    base = s_calc.frame(fr0)
    alts, parts = {}, [("B0", fr0.attrs["coef"])]
    for v in sels:
        alts[v], c = run_variant(p, base, "full", v)
        parts.append((v, c))
    alts["CL"] = level_control(base)
    rows, yrs, tick = _tabs(base, alts, "full")
    T = {"full_variants.csv": pd.DataFrame(rows), "full_years.csv": pd.DataFrame(yrs), "full_tick.csv": pd.DataFrame(tick), "full_coef.csv": _coef(parts)}
    return T, alts | {"B0": base}
