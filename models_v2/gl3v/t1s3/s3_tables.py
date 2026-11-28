"""T1S3: решение (42) через `stat.ni_upper` против точной (толкование (59)) и справочно против S1; вклад компонента; устойчивость; full. Чистые функции от кадров рядов."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.stat import boot, core, series as SS
from models_v2.gl3v.t1s import s_tables as TB
from models_v2.gl3v.t1s2 import s2_tables as T2

from . import s3_spec as S


def frames_of(series_id: str, window: str = "dev") -> list:
    """Кадры версии FIX (КЛ1) h = 1: S1, K6x0 — читаются, обучения нет."""
    return SS.version_frames(SS.find_version(S.H, series_id, "KL1"), window)


def decide_vs(sel: pd.DataFrame | list, base: list) -> dict:
    """Правило (42) `stat.ni_upper`: ряд sel («простая») против base («точная») на dev. Принятие — оба условия (а) и (б)."""
    L = core.pair_losses(sel if isinstance(sel, list) else [sel], base, S.H, "dev")
    core.require_years(L, "dev")
    r = boot.ni_upper([], [], S.H, "dev", TB.S.B_NI, L=L)
    return {"n_rows": len(L), "m17_simple": r["m17_simple"], "m17_exact": r["m17_exact"], "loss_pct": r["loss_pct"], "upper90_pct": r["upper90_pct"],
            "cond_a": r["cond_a"], "cond_b": r["cond_b"], "passed": r["accepted"]}


def step_row(name: str, comps: tuple, sp: S.Spec, kl: str, sel: pd.DataFrame, secs: float) -> dict:
    """Строка кандидата: (42) против точной; справочно против S1 (та же функция); устойчивость; сложность (43)."""
    main = decide_vs(sel, TB.exact_frames(S.H, "dev"))
    vs1 = decide_vs(sel, frames_of(S.S1_ID))
    return {"cand": name, "comps": "+".join(comps), "h": S.H, "selected_kl": kl, "params": S.n_params(sp, kl), "components": S.n_components(sp, kl),
            "slopes": len(sp.regs), "refit_k": sp.k, "refits": 9, **main, **T2.stability(sel, S.H, "dev"),
            "loss_vs_s1_pct": vs1["loss_pct"], "upper90_vs_s1_pct": vs1["upper90_pct"], "seconds": secs}


def control_row() -> dict:
    """Контроль «без скачков» (K6x0 + КЛ1, ряд FIX): (42) против точной пересчитывается по сохранённому ряду (сверка с `STAT/NI_FIX.csv`); регистрации нет."""
    return {"cand": "Ak", "comps": "", "h": S.H, "selected_kl": "KL1", "params": 3 + 17 + 1, "components": 3 + 1 + 1, "slopes": 3, "refit_k": 1, "refits": 9,
            **decide_vs(frames_of(S.K6_ID), TB.exact_frames(S.H, "dev")), "seconds": 0.0}


def s1_vs_candidate(sel: pd.DataFrame) -> dict:
    """(42) для S1 против кандидата как «точной»: допустима ли S1 вместо кандидата (нужен ли компонент кандидата сверх S1)."""
    return decide_vs(frames_of(S.S1_ID), [sel])


def full_row(name: str, kl: str, sel: pd.DataFrame) -> tuple:
    r, y, t = T2.full_row(name, S.H, kl, sel)
    return r, y, t
