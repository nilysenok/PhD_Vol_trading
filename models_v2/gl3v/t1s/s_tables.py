"""T1S: решение по (42) через `stat` и строки таблиц лестницы (карточка `T1/S/S_CARD.md`, разд. 3, 5). Чистые функции от кадров рядов."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.common import m17
from models_v2.gl3v.common.m17_table import WINDOWS
from models_v2.gl3v.stat import boot, core, series as SS

from . import s_spec as S


def exact_frames(h: int, window: str) -> list:
    """Кадры точной версии (FINAL + КЛ1, `FIX_h*.json`) окна dev | full; ряды читаются, обучения нет."""
    return SS.version_frames(SS.find_version(h, *S.EXACT), window)


def s0_frames(h: int, window: str) -> list:
    return SS.version_frames(SS.find_version(h, S.S0[h], "KL1"), window)


def loss_pct(a: list, b: list, h: int, window: str = "dev") -> float:
    """Потеря М17 простой (a) против b в %, на общих строках окна; > 0 — a хуже."""
    L = core.pair_losses(a, b, h, window)
    q = m17.m17(m17.per_ticker(L, ["a", "b"], sorted(L["year"].unique())))
    return 100.0 * (float(q["a"]) / float(q["b"]) - 1.0)


def decide(sel: pd.DataFrame, h: int) -> dict:
    """Правило (42) `stat.ni_upper`: выбранный ряд ступени против точной на dev. Принятие — оба условия (а) и (б)."""
    ex = exact_frames(h, "dev")
    L = core.pair_losses([sel], ex, h, "dev")
    core.require_years(L, "dev")
    r = boot.ni_upper([], [], h, "dev", S.B_NI, L=L)
    return {"n_rows": len(L), "m17_simple": r["m17_simple"], "m17_exact": r["m17_exact"], "loss_pct": r["loss_pct"], "upper90_pct": r["upper90_pct"],
            "cond_a": r["cond_a"], "cond_b": r["cond_b"], "passed": r["accepted"], "B": r["B"], "seed": boot.SEED}


def ladder_step(cand: str, h: int, kl: str, sel: pd.DataFrame, prev: list, secs: float) -> dict:
    """Строка решения ступени: правило (42), потеря против предыдущей принятой (справочно) и сложность (43)."""
    return {"cand": cand, "h": h, "selected_kl": kl, "params": S.n_params(cand, kl), "slopes": S.NSLOPE[S.KINDS[cand][0]], **decide(sel, h),
            "loss_vs_prev_pct": loss_pct([sel], prev, h), "seconds": secs}


def full_row(cand: str, h: int, kl: str, sel: pd.DataFrame) -> tuple:
    """full простейшей прошедшей: М17 против точной и цели; таблицы по годам и бумагам (просмотр — потолок)."""
    L = core.pair_losses([sel], exact_frames(h, "full"), h, "full")
    core.require_years(L, "full")
    d = core.dm_m17([], [], h, "full", L=L)
    row = {"cand": cand, "h": h, "kl": kl, "m17_full": d["m17_a"], "m17_exact_full": d["m17_b"], "rel_pct": d["rel_pct"], "goal": S.GOALS[h],
           "goal_met": d["m17_a"] <= S.GOALS[h], "dm_p1": d["p1"], "n_rows": d["n_rows"]}
    yr, _ = m17.m17_by_year(L, ["a", "b"], WINDOWS["full"])
    tk = m17.per_ticker(L, ["a", "b"], WINDOWS["full"])
    years = [{"cand": cand, "h": h, "year": int(y), "m17": yr.loc[y, "a"], "m17_exact": yr.loc[y, "b"]} for y in yr.index]
    ticks = [{"cand": cand, "h": h, "ticker": t, "qlike": tk.loc[t, "a"], "qlike_exact": tk.loc[t, "b"]} for t in tk.index]
    return row, years, ticks
