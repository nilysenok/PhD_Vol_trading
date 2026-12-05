"""Строки приёма листа: «сама» (КЛ1 → срез над рядом ступени) и «½ с GF175» (геометрическое среднее сырых прогнозов B0 и ступени того же зерна, затем КЛ1 → срез).

Судья — `lgbm_h5b.judge` (импорт без правки): метрики, условия (i)–(vii), контроль. База сравнения — `H5-7.SREZ` из B0 (без исключения IRAO); справочно — к B0X.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5b import judge
from models_v2.gl3v.lgbm_h5c import fit

ROWS = ("сама", "½ с GF175")


def ens_raw(base: list, cand: list) -> list:
    """Сырые ряды ансамбля по зёрнам: f = √(f_B0 · f_кандидата) (равные веса, не подбираются); ключи рядов обязаны совпасть."""
    out = []
    for b, c in zip(base, cand):
        if not (len(b) == len(c) and (b["date"].to_numpy() == c["date"].to_numpy()).all() and (b["ticker"].to_numpy() == c["ticker"].to_numpy()).all()):
            raise ValueError("ключи рядов ансамбля различаются")
        out.append(b.assign(f=np.sqrt(b["f"].to_numpy(float) * c["f"].to_numpy(float))))
    return out


def raw_row(cfg_id: str, row: str, paths, base_raw: list | None = None) -> list:
    """Сырые ряды зёрен строки: ступень сама или её ансамбль с B0."""
    cand = fit.load_raw(cfg_id, paths)[0]
    return cand if row == ROWS[0] else ens_raw(base_raw or fit.load_raw("B0", paths)[0], cand)


def frames(raw: list, P, A) -> list:
    return judge.staged_frames(raw, P, A)


def holm(p: dict) -> dict:
    """Поправка Холма: {гипотеза: скорректированное p}; пустое p (ряды равны) — 1."""
    ps = sorted(((1.0 if v != v else v), k) for k, v in p.items())
    out, run = {}, 0.0
    for i, (v, k) in enumerate(ps):
        run = max(run, min(1.0, (len(ps) - i) * v))
        out[k] = run
    return out


def reference(base: list, ref: list, name: str) -> dict:
    """Справочная строка (B0X, HAR): М17 dev под КЛ1 и под срезом; эффект к `H5-7.SREZ` и к B0 под КЛ1 (без вердикта)."""
    b, c = judge.seed_pairs(base, ref)
    m = judge.metrics(b, c)
    return {"строка": name, "М17 dev КЛ1": judge.m17(judge.losses(ref, "F")), "М17 dev срез": m["М17 dev"], "эффект к H5-7, %": m["эффект dev, %"],
            "эффект КЛ1 к GF175, %": judge.eff(judge.m17(judge.losses(ref, "F")), judge.m17(judge.losses(base, "F"))), "лет лучше из 5": m["лет лучше из 5"], "бумаг лучше из 17": m["бумаг лучше из 17"]}


def verdict_row(base: list, cand: list, ctrl: list, base_x: list) -> tuple:
    """(метрики, условия, вердикт, эффект контроля, эффект к B0X): cand, ctrl, base_x — кадры зёрен после `judge.staged_frames`."""
    b, c = judge.seed_pairs(base, cand)
    m = judge.metrics(b, c)
    ce = judge.control_effect(base, ctrl)
    cond = judge.conditions(m, {"контроль": ce})
    bx, cx = judge.seed_pairs(base_x, cand)
    return m, cond, judge.verdict(cond), ce, judge.metrics(bx, cx)["эффект dev, %"]


def accepted_rows(tbl: pd.DataFrame) -> list:
    """[(ступень, строка)] принятых по записанной таблице вердиктов."""
    return [(r["ступень"], r["строка"]) for _, r in tbl.iterrows() if r["вердикт"] == "принята"]
