"""П3-K1U: входы устойчивости K1s — ряды базы гибрида (PIN), строгий слой K1s (`t4k1s`), точные версии самостоятельных моделей (манифест FIX). Читает, ничего не пишет; модели не переобучаются.
Окно dev: t⁺ ≤ 2021-12-31; full: 2017–2025 (просмотр). Данные ≥ 2026-03-02 не читаются (панель full кончается раньше)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from models_v2.gl3v.t4c5 import events as EV
from models_v2.gl3v.t4k1 import inp
from models_v2.gl3v.t4k1s import calc as KC
from models_v2.gl3v.t4k1u import calc as C, spec as S


@lru_cache(maxsize=4)
def load(h: int, scope: str) -> dict:
    """key (date, ticker, tp, y, lb0), g2 (слой K1s), lb0, модели {имя: список рядов f по зёрнам}, календари бумаг, индекс ключа."""
    inp.pin_check(tuple(f for b, f, _ in inp.BASES[h] if b == inp.base_ids(h, "main")[0]))
    main = inp.base_ids(h, "main")[0]
    key = inp.base_key(h, main, scope)
    X = KC.scope_inputs(scope)
    g2 = EV.g2_rows(key[["date", "ticker", "tp"]].reset_index(drop=True), X["strict"], X["close"])
    models = {n: inp.model_frames(h, n, key, scope)[0] for n in S.MODELS}
    return dict(h=h, scope=scope, key=key, g2=g2, lb0=key["lb0"].to_numpy(float), models=models, cal_t=X["cal_t"], ix=C.Index(key), n_rows=int((g2 > 0).sum()), n_events=len(X["strict"]))


def strongest(d: dict) -> str:
    """Сильнейшая самостоятельная — наименьший М17 без K1s (по этому окну), как `t4k1.calc.strongest`."""
    key = d["key"]
    return min(S.MODELS, key=lambda n: inp.seed_m17(key, d["models"][n]))


def pair_tables(d: dict, g2=None) -> dict:
    """Таблицы потерь: A (гибрид + слой против гибрида) и B[модель] (гибрид + слой против модели + слой) при слое g2 (по умолчанию факт)."""
    g2 = d["g2"] if g2 is None else g2
    key, y, base = d["key"], d["key"]["y"].to_numpy(float), np.exp(d["lb0"])
    qh0, qh1 = C.loss(y, [base], 0.0), C.loss(y, [base], g2)
    out = {"A": C.table(key, qh1, qh0)}
    for n, fs in d["models"].items():
        out["B." + n] = C.table(key, qh1, C.loss(y, fs, g2))
    return out
