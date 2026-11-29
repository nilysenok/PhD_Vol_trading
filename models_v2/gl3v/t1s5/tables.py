"""T1S5: решение (42) через `stat.ni_upper` против точной (FINAL + КЛ1, (59)); справочно — против R1 + КЛ1; устойчивость по годам и бумагам; контроли. Чистые функции от кадров."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.common import m17
from models_v2.gl3v.common.m17_table import WINDOWS
from models_v2.gl3v.stat import core
from models_v2.gl3v.t1s import s_tables as TB
from models_v2.gl3v.t1s2 import s2_tables as T2
from models_v2.gl3v.t1s4 import s4_tables as T4

from . import spec as S


def r1_frames(kl: str) -> list:
    """Ряд R1 из S4 (читается, не пересчитывается): kl = KL0 | KL1."""
    return [pd.read_parquet(S.r1_path(kl))]


def decide_vs(sel: pd.DataFrame, base: list) -> dict:
    return T4.decide_vs(sel, base, S.H)


def step_row(name: str, comps: tuple, sp: S.Spec, kl: str, sel: pd.DataFrame) -> dict:
    """Строка версии: (42) против точной; справочно против R1 + КЛ1; устойчивость; сложность (43)."""
    ref = decide_vs(sel, r1_frames("KL1"))
    return {"cand": name, "id": S.series_id(name), "comps": "+".join(comps), "h": S.H, "selected_kl": kl, "params": S.n_params(sp, kl), "components": S.n_components(sp, kl),
            "slopes": S.n_slopes(sp), "jump": S.has_jump(sp.regs), "het": sp.het, "refit_k": sp.k, "refits": S.refits(sp.k), "sig": sp.sig, "wm": sp.wm,
            **decide_vs(sel, TB.exact_frames(S.H, "dev")), **T2.stability(sel, S.H, "dev"),
            "r1_loss_pct": ref["loss_pct"], "r1_upper90_pct": ref["upper90_pct"], "r1_passed": ref["passed"]}


def years_ticks(sel: pd.DataFrame) -> tuple:
    """М17 по годам dev и QLIKE по бумагам: версия и точная (FINAL + КЛ1)."""
    L = core.pair_losses([sel], TB.exact_frames(S.H, "dev"), S.H, "dev")
    yr, _ = m17.m17_by_year(L, ["a", "b"], WINDOWS["dev"])
    tk = m17.per_ticker(L, ["a", "b"], WINDOWS["dev"])
    return ([{"year": int(y), "m17": float(yr.loc[y, "a"]), "m17_exact": float(yr.loc[y, "b"])} for y in yr.index],
            [{"ticker": t, "qlike": float(tk.loc[t, "a"]), "qlike_exact": float(tk.loc[t, "b"])} for t in tk.index])


def position_row(label: str, frames: list) -> dict:
    """Положение ряда рядом с K1: М17 dev и потеря против точной (без решения)."""
    return {"cand": label, **{k: v for k, v in decide_vs(frames[0], TB.exact_frames(S.H, "dev")).items() if k in ("m17_simple", "loss_pct", "upper90_pct")}}


def control_row(sid: str) -> dict:
    """HAR-RV (без скачков): контроль, не замена (Ж-317 п. 2); (42) против точной по сохранённому ряду FIX."""
    return T4.control_row(S.H, sid)


def full_row(name: str, kl: str, sel: pd.DataFrame) -> tuple:
    r, y, t = T2.full_row(name, S.H, kl, sel)
    return r, y, t
