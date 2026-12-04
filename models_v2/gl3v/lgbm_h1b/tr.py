"""TR (год Y−1 в обучении) для h1, dev: шаг — `t3c10.fit.fit_step` (импорт, без правки), матрица признаков — своя (базовые 234 + новые столбцы).

Что именно делает TR (`t3c10/fit.py`): первая модель — обучение t⁺ ≤ 31.12.(Y−2), блок остановки — год Y−1, patience 50 (стр. 59–60); n* = best_iteration (стр. 61);
финальная модель — все пары t⁺ ≤ 31.12.(Y−1), ровно n* деревьев, без остановки (стр. 65–69); прогноз теста — финальной, прогноз ES-блока (вход K1p) — первой (стр. 72–73).
Число деревьев и поправка уровня определяются без пар года Y (№ 99, 100, 101). Здесь — проверка границ и обход шагов 2017–2021.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h1a import guard
from models_v2.gl3v.lgbm_h1a import walk as w1a
from models_v2.gl3v.t3 import eng
from models_v2.gl3v.t3c10 import fit as t3fit


def split_problems(pr: pd.DataFrame, fit, es, ref, test, Y: int) -> list:
    """Границы шага TR: блок остановки не в первой модели (№ 99); пары по t⁺, а не по d (№ 142, эмбарго 1 сессия h = 1, № 228);
    финальная модель — все закрытые пары и ни одной пары года Y (№ 100)."""
    bad, tp, dt = [], pr["tp"], pr["date"]
    cut = pd.Timestamp(Y - 1, 12, 31)
    if set(fit) & set(es):
        bad.append("ES-блок в обучении первой модели (№ 99)")
    if len(fit) and tp[fit].max() > pd.Timestamp(Y - 2, 12, 31):
        bad.append("первая модель: пара с t⁺ позже 31.12.(Y−2) (№ 142)")
    if len(ref) == 0 or tp[ref].max() > cut or dt[ref].max() >= pd.Timestamp(Y, 1, 1):
        bad.append("финальная модель: пара года Y или с t⁺ > 31.12.(Y−1) в обучении (№ 99, 142)")
    if len(ref) and set(ref) & set(test):
        bad.append("тест в обучении финальной модели")
    if not set(es) <= set(ref) or len(ref) != int((tp <= cut).sum()):
        bad.append("финальная модель без части закрытых пар (№ 100)")
    if dt[test].min() < pd.Timestamp(Y, 1, 1) or dt[test].max() > pd.Timestamp(Y, 12, 31):
        bad.append("тест вне года Y")
    return bad


def fit_steps(inp, X2: np.ndarray, seed: int, threads: int, years=guard.YEARS) -> tuple:
    """(прогноз теста с t⁺, прогноз ES-блока, мета шагов): шаги только 2017–2021; без поправки уровня (она — `calib`)."""
    pr, _, y, _, _, _ = inp
    sp = w1a.spec()
    sp = {**sp, "hp": {**sp["hp"], "n_jobs": threads}}
    parts = []
    for Y in guard.check_years(years):
        fit, es, test, ref = eng.make_split(pr, Y, sp)
        bad = split_problems(pr, fit, es, ref, test, Y)
        if bad:
            raise guard.DevError(f"шаг {Y}: {bad}")
        parts.append(t3fit.fit_step(pr, X2, y, Y, sp, seed, True))
    fc = pd.concat([q["test"] for q in parts], ignore_index=True)
    es_df = pd.concat([q["es"] for q in parts], ignore_index=True)
    fc = fc.merge(pr[["date", "ticker", "tp"]], on=["date", "ticker"], how="left", validate="one_to_one")
    guard.check_dates(fc, ("date", "tp"))
    return fc, es_df, [q["meta"] for q in parts]
