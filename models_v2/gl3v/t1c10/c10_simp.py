"""T1 цикл 10: упрощение по (42) — J1a/J1b против B0 (h = 22) и K1/E1/Z.K1E1 против точной (h = 5): выбор КЛ только на dev, решение, устойчивость, строки full (карточка, разд. 6–8)."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.common import m17
from models_v2.gl3v.common.m17_table import WINDOWS
from models_v2.gl3v.kal import evalu
from models_v2.gl3v.stat import boot, core
from models_v2.gl3v.t1s import s_tables as TB
from models_v2.gl3v.t1s2 import s2_calc as C2

from . import c10_spec as S

calibrate = C2.calibrate


def exact(h: int, window: str, b0: pd.DataFrame | None) -> list:
    """Кадры базы (42): h = 22 — B0 (FINAL, КЛ0; переданный кадр), h = 5 — точная (FINAL + КЛ1, `FIX_h5.json`)."""
    return [b0] if h == S.H22 else TB.exact_frames(h, window)


def pick_kl(base: pd.DataFrame, h: int, kls: tuple) -> tuple:
    """Выбор КЛ по (24)/(37) на собственном ряде; только dev: кадр с целью позже 31.12.2021 — отказ (мутант «КЛ по full» не проходит)."""
    if pd.to_datetime(base["tp"]).max() > S.DEV_END:
        raise ValueError("выбор КЛ — только на dev (t⁺ ≤ 31.12.2021)")
    return C2.select(base, h, kls)


def decide(sel: pd.DataFrame, base: list, h: int) -> dict:
    """(42) `stat.boot.ni_upper`: ряд sel против base на dev; принятие — оба условия."""
    L = core.pair_losses([sel], base, h, "dev")
    core.require_years(L, "dev")
    r = boot.ni_upper([], [], h, "dev", S.B_NI, L=L)
    return {"n_rows": len(L), "m17_simple": r["m17_simple"], "m17_exact": r["m17_exact"], "loss_pct": r["loss_pct"], "upper90_pct": r["upper90_pct"],
            "cond_a": r["cond_a"], "cond_b": r["cond_b"], "passed": r["accepted"]}


def stability(sel: pd.DataFrame, base: list, h: int, window: str = "dev") -> dict:
    """Годы и бумаги, где ряд не хуже базы: графа рядом, порога нет."""
    L = core.pair_losses([sel], base, h, window)
    yr, _ = m17.m17_by_year(L, ["a", "b"], WINDOWS[window])
    tk = m17.per_ticker(L, ["a", "b"], WINDOWS[window])
    return {"years_ok": int((yr["a"] <= yr["b"]).sum()), "n_years": len(yr), "tickers_ok": int((tk["a"] <= tk["b"]).sum()), "n_tickers": len(tk)}


def info24(sel: pd.DataFrame, base: list, h: int) -> dict:
    """Справочно: показатели (24) ряда против базы (снижение %, лет лучше, p DM); решения не определяют."""
    r = evalu.check(evalu.pair_L(base, [sel]), h, "dev")
    return {"rel24_pct": r["rel_pct"], "years_better": r["years_better"], "dm_p1": r["dm_p1"]}


def step_row(name: str, h: int, kl: str, sel: pd.DataFrame, base: list, params: int, comps: int, **extra) -> dict:
    return {"cand": name, "h": h, "selected_kl": kl, "params": params, "components": comps, **decide(sel, base, h), **stability(sel, base, h), **info24(sel, base, h), **extra}


def years_ticks(sel: pd.DataFrame, base: list, h: int) -> tuple:
    L = core.pair_losses([sel], base, h, "dev")
    yr, _ = m17.m17_by_year(L, ["a", "b"], WINDOWS["dev"])
    tk = m17.per_ticker(L, ["a", "b"], WINDOWS["dev"])
    return ([{"year": int(y), "m17": float(yr.loc[y, "a"]), "m17_base": float(yr.loc[y, "b"])} for y in yr.index],
            [{"ticker": t, "qlike": float(tk.loc[t, "a"]), "qlike_base": float(tk.loc[t, "b"])} for t in tk.index])


def full_row(name: str, h: int, kl: str, sel: pd.DataFrame, base: list) -> tuple:
    """full принятого (просмотр, потолок): строка, годы, бумаги."""
    L = core.pair_losses([sel], base, h, "full")
    core.require_years(L, "full")
    d = core.dm_m17([], [], h, "full", L=L)
    row = {"cand": name, "h": h, "kl": kl, "m17_full": d["m17_a"], "m17_base_full": d["m17_b"], "rel_pct": d["rel_pct"], "goal": S.GOAL[h], "goal_met": d["m17_a"] <= S.GOAL[h],
           "dm_p1": d["p1"], "n_rows": d["n_rows"]}
    yr, _ = m17.m17_by_year(L, ["a", "b"], WINDOWS["full"])
    tk = m17.per_ticker(L, ["a", "b"], WINDOWS["full"])
    ye = yr["a"].lt(yr["b"]) | yr["a"].eq(yr["b"])
    row |= {"years_ok": int(ye.sum()), "n_years": len(yr), "tickers_ok": int((tk["a"] <= tk["b"]).sum()), "n_tickers": len(tk)}
    return (row, [{"cand": name, "h": h, "year": int(y), "m17": float(yr.loc[y, "a"]), "m17_base": float(yr.loc[y, "b"])} for y in yr.index],
            [{"cand": name, "h": h, "ticker": t, "qlike": float(tk.loc[t, "a"]), "qlike_base": float(tk.loc[t, "b"])} for t in tk.index])
