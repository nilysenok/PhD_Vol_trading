"""T3C10H22: решение ступени Y1 — R2 против `T3c3.NOES` (3 парных зерна), каждая сторона со своей КЛ по (24) на своём ряде; запись один раз в `C10H22_DECISIONS.json`.

База — NOES с КЛ, выбранной тем же кодом на её собственном ряде (ожидается КЛ0, как у F3; факт сверяется в отчёте). Выбор — только dev; full — оценка принятой (70).
Регистрация обязана быть раньше расчёта и раньше решения.
"""
from __future__ import annotations

import json

import numpy as np

from models_v2.gl3v.t2s4 import reg, sel
from models_v2.gl3v.t3c10h22 import cal, spec as S

BASE_FILES = [S.OUT / f"{S.BASE_ID}.h{S.H}.s{s}.parquet" for s in S.SEEDS]
BASE_FULL_FILES = [S.OUT / f"{S.BASE_FULL_ID}.h{S.H}.s{s}.parquet" for s in S.SEEDS]


def load() -> list:
    return reg.load_decisions(S.DECISIONS)


def decision() -> dict | None:
    d = load()
    return d[0] if d else None


def accepted() -> bool:
    d = decision()
    return bool(d and d["accepted"])


def pick_of() -> str:
    return decision()["pick"]


def status() -> str:
    """«к счёту» | «принята» | «не принята»."""
    d = decision()
    return "к счёту" if d is None else ("принята" if d["accepted"] else "не принята")


def base_raw() -> list:
    return cal.read(BASE_FILES)


def raw_of(scope: str = "dev") -> list:
    return cal.read(S.files(scope))


def fin_of(scope: str = "dev") -> list:
    return cal.final_frames(raw_of(scope), pick_of(), S.label())


def decide() -> dict:
    """Решение Y1: состояние «к счёту», регистрация пар и готовый ряд dev; запись один раз."""
    if status() != "к счёту":
        raise SystemExit(f"{S.ID}: решение уже записано — ничего не записано")
    need = [S.label()] + [f"{S.label()}.{v}" for v in S.CALS]
    miss = [i for i in need if i not in reg.have(S.H)]
    if miss or not all(p.exists() for p in S.files("dev")):
        raise SystemExit(f"{S.ID}: не зарегистрировано {miss} или нет ряда — ничего не записано")
    raw, braw = raw_of(), base_raw()
    rows, pick = cal.rows_dev(raw, S.label())
    brows, bpick = cal.rows_dev(braw, S.BASE_ID)
    cand, base = cal.final_frames(raw, pick, S.label()), cal.final_frames(braw, bpick, S.BASE_ID)
    m, ok = cal.r2(base, cand)
    d = {"id": S.ID, "cfg": S.cfg_y1().__dict__, "pick": pick, "cal_rows": rows, "base_pick": bpick, "base_cal_rows": brows, "r2": m, "accepted": ok,
         "dev": sel.m17_pair(raw, cand, S.H, "dev"), "base_dev": sel.m17_pair(braw, base, S.H, "dev"),
         "series_sha": reg.sha_files(S.files("dev")), "base_sha": reg.sha_files(BASE_FILES)}
    reg.save_decision(S.DECISIONS, d)
    return d


def models(scope: str = "dev") -> list:
    """Сведения о моделях ряда: по записи на (зерно, шаг)."""
    return [dict(m, seed=s) for s in S.SEEDS if S.meta_path(scope, s).exists() for m in json.loads(S.meta_path(scope, s).read_text())["steps"]]


def complexity(scope: str = "dev") -> dict:
    """(43): число деревьев и листьев моделей (зерно 42, последний шаг), среднее по шагам, входы, зёрна, время обучения."""
    md = models(scope)
    last = max(m["year"] for m in md)
    m0 = [m for m in md if m["year"] == last and m["seed"] == 42][0]
    return {"year": last, "leaves_last": m0["leaves"], "trees_last": m0["n_trees"], "leaves_mean": float(np.mean([m["leaves"] for m in md])), "trees_mean": float(np.mean([m["n_trees"] for m in md])),
            "n_fit_last": m0["n_fit"], "n_models": len(md), "fit_sec": float(np.median([m["fit_sec"] for m in md]))}
