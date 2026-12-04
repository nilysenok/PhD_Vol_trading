"""Кадры ступеней лестницы XG5 с калибровкой варианта (К0 — ряд как есть, К1 — КЛ1 по закрытым парам), ссылки (база K2, точная D1) и строки таблицы решения.
Ряды только читаются (`stat.series.read_frame`: строки позже 2025 не материализуются). Калибровка — `t2s4.sel.final_frames` (КЛ1 из `kal.calc`, PIT); у ступени и базы — каждая своя КЛ (база — КЛ1 по манифесту версии).
"""
from __future__ import annotations

import json

from models_v2.gl3v.t2s4 import sel
from models_v2.gl3v.upr8 import evalr as E, spec as U

from . import decide, spec as S


def files(step_id: str, window: str) -> list:
    """Файлы по зёрнам: [[dev]] для dev, [[dev, add]] для full; I4, I5 — ряды UPR8 (add I4 — наш, `compute_i4_add`)."""
    st, out = S.STEPS[step_id], []
    for s in st.seeds:
        if st.existing:
            dev = U.series_path("XG5", step_id, "dev", s)
            add = U.series_path("XG5", step_id, "add", s) if step_id == "I5" else S.series_path(step_id, "add", s)
        else:
            dev, add = S.series_path(step_id, "dev", s), S.series_path(step_id, "add", s)
        out.append([dev] if window == "dev" else [dev, add])
    return out


def final(step_id: str, variant: str, window: str) -> list:
    raw = sel.raw_frames(files(step_id, window), S.H)
    return sel.final_frames(raw, S.KL_OF[variant], S.rid(step_id, variant), S.H)


def refs(window: str) -> dict:
    return {"K2": E.ref_frames("XG5", "base", window), "D1": E.ref_frames("XG5", "exact", window)}


def present_everywhere(step_id: str, names: tuple) -> bool:
    """Среди входов каждой модели каждого зерна (по мета ряда dev: имена и выбранные столбцы) есть хотя бы один вход из `names`."""
    st = S.STEPS[step_id]
    if not st.existing:
        return any(c in names for c in st.cols)
    ok = []
    for s in st.seeds:
        m = json.loads(U.series_path("XG5", step_id, "dev", s).with_suffix(".json").read_text())
        feats = m["features_all"]
        ok += [any(feats[i] in names for i in mod["cols"]) for mod in m["models"]]
    return bool(ok) and all(ok)


def jump_everywhere(step_id: str, strict: bool = False) -> bool:
    """Компонента скачков на каждой модели: семейство jump* (strict — точный вход `jump`)."""
    return present_everywhere(step_id, (S.JUMP,) if strict else S.JUMP_FAMILY)


def dev_row(step_id: str, variant: str, ref: dict) -> dict:
    """Строка dev: М17, устойчивость против K2 (основной счёт В2) и против D1 (справочно, В3)."""
    st, fin = S.STEPS[step_id], final(step_id, variant, "dev")
    mk, md = decide.measures(decide.loss_table(fin, ref["K2"], "dev")), decide.measures(decide.loss_table(fin, ref["D1"], "dev"))
    return {"step": step_id, "variant": variant, "id": S.rid(step_id, variant), "n_inputs": len(st.cols), "L": 2 * (st.fixed or st.cap), "E": S.key(st, 0)[2], "refit": st.refit, "seeds": len(st.seeds),
            "d": int(present_everywhere(step_id, ("rv_d0",))), "w": int(present_everywhere(step_id, ("rv_w0",))), "m": int(present_everywhere(step_id, ("rv_m0",))),
            "J": int(jump_everywhere(step_id)), "J_strict": int(jump_everywhere(step_id, True)), "m17_dev": decide.own_m17(fin, "dev"), "m17_full": None,
            "admitted": bool(jump_everywhere(step_id)), **mk, "d1": md}


def add_full(row: dict, ref: dict) -> dict:
    """Дописывает М17 full (ворота): ряд dev + add; ступени между собой по full не сравниваются."""
    fin = final(row["step"], row["variant"], "full")
    decide.loss_table(fin, ref["K2"], "full")  # окно full покрыто целиком, ключи совпадают с базой
    return {**row, "m17_full": decide.own_m17(fin, "full")}
