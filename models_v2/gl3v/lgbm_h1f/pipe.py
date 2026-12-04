"""Шаги обучения кандидата: цепочка «+ признаки» (RG4 + K1p) и TR-версия (`t3c10.fit.fit_step` + K1p), ансамбль ½ + ½ по парам зёрен.

Те же закрытые функции, что у листов H1A / H1B: `t3.c2core.fit_one`, `t3.eng.make_split`, `t3c10.fit.fit_step`, `t3.post.apply_k`, `lgbm_h1a.walk.split_problems`,
`lgbm_h1b.tr.split_problems`, `lgbm_h1b.calib.final`, `lgbm_h1b.tables.ensemble`. Новое — только обход произвольных лет (в H1A / H1B годы ограничены 2017–2021 охраной dev)
и спецификация full (`t3c5.fit.hp_ext`: HP шагов ≥ 2022 — медиана 2018–2021, как у F2f full). Шаг Y использует пары с t⁺ ≤ 31.12.(Y−1) (проверки границ — те же функции).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h1a import guard
from models_v2.gl3v.lgbm_h1a import walk as w1a
from models_v2.gl3v.lgbm_h1b import calib, tables
from models_v2.gl3v.lgbm_h1b import tr as w1b
from models_v2.gl3v.lgbm_h1f.spec import SEEDS, Cand
from models_v2.gl3v.t3 import c2core, eng, post
from models_v2.gl3v.t3c5 import fit as f5
from models_v2.gl3v.t3c10 import fit as t3fit


def spec_full() -> dict:
    """Спецификация `T3c5.RG4f` / F2f full: `chain_h1.json` + HP шагов 2022…2026 (медиана 2018–2021). Для шагов ≤ 2021 равна dev-спецификации."""
    return f5.hp_ext(w1a.spec())


def matrix(c: Cand, inp: tuple, F: pd.DataFrame) -> np.ndarray:
    """Матрица 234 + признаки кандидата; подключение по дате d строки (не t⁺)."""
    return w1a.build_matrix(inp, F, list(c.names))


def chain(inp: tuple, X2: np.ndarray, sp: dict, seed: int, threads: int, years: tuple) -> tuple:
    """(прогноз теста с K1p, мета): как `lgbm_h1a.walk.fit_steps`, годы произвольные, ES-блок — год Y−1."""
    pr, _, y, off, valid, _ = inp
    parts = []
    for Y in years:
        fit, es, test, _ = eng.make_split(pr, Y, sp)
        bad = w1a.split_problems(pr, fit, es, test, Y)
        if bad:
            raise guard.DevError(f"шаг {Y}: {bad}")
        parts.append(c2core.fit_one(pr, X2, y, off, valid, Y, {**sp, "hp": {"n_jobs": threads}}, 1, seed))
    fc = pd.concat([q["test"] for q in parts], ignore_index=True)
    es_df = pd.concat([q["es"] for q in parts], ignore_index=True)
    return post.apply_k("K1p", fc, es_df), [q["meta"] for q in parts]


def tr(inp: tuple, X2: np.ndarray, sp: dict, seed: int, threads: int, years: tuple) -> tuple:
    """(прогноз теста без поправки с t⁺, прогноз ES-блока, мета): как `lgbm_h1b.tr.fit_steps`, годы произвольные."""
    pr, _, y, _, _, _ = inp
    sp = {**sp, "hp": {**sp["hp"], "n_jobs": threads}}
    parts = []
    for Y in years:
        fit, es, test, ref = eng.make_split(pr, Y, sp)
        bad = w1b.split_problems(pr, fit, es, ref, test, Y)
        if bad:
            raise guard.DevError(f"шаг {Y}: {bad}")
        parts.append(t3fit.fit_step(pr, X2, y, Y, sp, seed, True))
    fc = pd.concat([q["test"] for q in parts], ignore_index=True)
    es_df = pd.concat([q["es"] for q in parts], ignore_index=True)
    fc = fc.merge(pr[["date", "ticker", "tp"]], on=["date", "ticker"], how="left", validate="one_to_one")
    return fc, es_df, [q["meta"] for q in parts]


def run(c: Cand, inp: tuple, F: pd.DataFrame, sp: dict, years: tuple, threads: int = 3, seeds: tuple = SEEDS) -> dict:
    """Все ряды кандидата по зёрнам: chain (K1p), tr_raw, tr_es, tr_k1p, ens (½ ln chain + ½ ln tr_k1p), meta. Каждое — {seed: кадр}."""
    X2 = matrix(c, inp, F)
    out = {k: {} for k in ("chain", "tr_raw", "tr_es")}
    out["meta"] = {}
    for s in seeds:
        out["chain"][s], m1 = chain(inp, X2, sp, s, threads, years)
        out["tr_raw"][s], out["tr_es"][s], m2 = tr(inp, X2, sp, s, threads, years)
        out["meta"][s] = {"chain": m1, "tr": m2}
    out.update(combine(out["chain"], out["tr_raw"], out["tr_es"]))
    return out


def combine(chain_d: dict, raw: dict, es: dict) -> dict:
    """TR с поправкой K1p (`calib.final`) и ансамбль по парам зёрен (`tables.ensemble`)."""
    ss = sorted(raw)
    if ss != [42, 43, 44]:
        raise ValueError("ансамбль — ровно три зерна 42, 43, 44")
    k1p = calib.final([raw[s] for s in ss], [es[s] for s in ss], "K1p")
    return {"tr_k1p": k1p, "ens": tables.ensemble({s: chain_d[s] for s in ss}, k1p)}
