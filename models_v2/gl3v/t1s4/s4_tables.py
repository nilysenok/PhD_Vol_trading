"""T1S4: решение (42) через `stat.ni_upper` против точной (FINAL + КЛ1) того же h (толкование (59)); справочная потеря против HAR-RV; устойчивость; full. Чистые функции от кадров."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.stat import boot, core, series as SS
from models_v2.gl3v.t1s import s_tables as TB
from models_v2.gl3v.t1s2 import s2_tables as T2

from . import s4_spec as S


def control_frames(h: int, sid: str, window: str = "dev") -> list:
    """Кадры контроля HAR-RV (ряд FIX, КЛ1): читаются, обучения нет."""
    return SS.version_frames(SS.find_version(h, sid, "KL1"), window)


def decide_vs(sel: pd.DataFrame | list, base: list, h: int) -> dict:
    """Правило (42) `stat.ni_upper`: ряд sel против base на dev. Принятие — оба условия (а) и (б)."""
    L = core.pair_losses(sel if isinstance(sel, list) else [sel], base, h, "dev")
    core.require_years(L, "dev")
    r = boot.ni_upper([], [], h, "dev", TB.S.B_NI, L=L)
    return {"n_rows": len(L), "m17_simple": r["m17_simple"], "m17_exact": r["m17_exact"], "loss_pct": r["loss_pct"], "upper90_pct": r["upper90_pct"],
            "cond_a": r["cond_a"], "cond_b": r["cond_b"], "passed": r["accepted"]}


def step_row(name: str, comps: tuple, h: int, sp: S.Spec, kl: str, sel: pd.DataFrame) -> dict:
    """Строка кандидата: (42) против точной; устойчивость; сложность (43); потеря против HAR-RV (справочно, > 0 — HAR-RV лучше)."""
    return {"cand": name, "comps": "+".join(comps), "h": h, "selected_kl": kl, "params": S.n_params(sp, kl), "components": S.n_components(sp, kl),
            "slopes": len(sp.regs), "jump": S.has_jump(sp.regs), "het": sp.het, "refit_k": sp.k, "refits": S.refits(sp.k), **decide_vs(sel, TB.exact_frames(h, "dev"), h),
            **T2.stability(sel, h, "dev"), "loss_vs_harrv_pct": TB.loss_pct([sel], control_frames(h, S.CONTROL_MAIN[h]), h)}


def control_row(h: int, sid: str) -> dict:
    """Контроль «без скачков»: (42) против точной по сохранённому ряду FIX; регистрации нет; в рекомендацию не входит."""
    v = SS.find_version(h, sid, "KL1")
    return {"cand": sid, "h": h, "selected_kl": "KL1", "params": S.CONTROL_PARAMS[sid], "jump": False, "m17_full": v["numbers"]["m17_full"], **decide_vs(control_frames(h, sid), TB.exact_frames(h, "dev"), h)}


def exact_numbers(h: int) -> dict:
    v = SS.find_version(h, *S.EXACT)
    return {"series_id": S.FINAL_ID, "m17_dev": v["numbers"]["m17_dev"], "m17_full": v["numbers"]["m17_full"]}


def full_row(name: str, h: int, kl: str, sel: pd.DataFrame) -> tuple:
    return T2.full_row(name, h, kl, sel)
