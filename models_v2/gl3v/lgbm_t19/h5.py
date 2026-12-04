"""h5 (UPR8.LG5.GF175): LightGBM, 15 собственных признаков, 175 деревьев без остановки, переобучение раз в 2 года, калибровка КЛ1.

Модель шага 2019 — якорь 2019 (`t3s3.fit.model_year`): обучение по `eng.make_split` (esy = 2): пары с t⁺ ≤ 2016-12-31, блок 2017–2018 в обучение не входит, остановки нет.
Пул КЛ1 — прогнозы якоря 2017 за 2017–2018 (пары с t⁺ ≤ 2018-12-31); множитель замораживается на 2018-12-31 (`calib.frozen_factor`) и применяется ко всему 2019 году.
Функции — `upr8.gbm.lgb_fit_model`, `t3s4.fit.sel_idx`, `t3.eng.matrix/_pred/make_split`, `t3s2.spec.spec_of`; спецификация читается с `--data-root`
(в этой копии нет файла `T3-FULL.h5.s42.json`, который проверяет `t3c5.fit.spec_of`; проверка читает его из корня входов).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_t19 import calib, cut
from models_v2.gl3v.t3 import eng
from models_v2.gl3v.t3c5 import fit as f5
from models_v2.gl3v.t3s2 import spec as S2
from models_v2.gl3v.t3s3 import fit as f3
from models_v2.gl3v.t3s4 import fit as lf
from models_v2.gl3v.upr8 import gbm

ID, GOAL, TRAIN_END = "UPR8.LG5.GF175", 0.372, pd.Timestamp("2017-12-31")
CFG = gbm.LCfg(175, "fit", 2, "F15", cut.SEEDS)
ANCHORS = {2017: (2017, 2018), 2019: (2019,)}  # якорь модели → годы теста, которые он прогнозирует
OUT = Path(__file__).resolve().parents[3] / "data/regen/gl3v_lgbm/t19"


def spec_of(ext: Path = cut.EXT) -> dict:
    """Спецификация GF175 (общие HP, esy 2); проверка `T3-FULL` читается из `ext`, а не из этой копии."""
    old = f5.OUT
    f5.OUT = Path(ext) / "data/regen/gl3v/T3"
    try:
        spec, names, R = S2.spec_of(f3.STATE)
    finally:
        f5.OUT = old
    assert R == CFG.refit and names is None
    return {**spec, "hp": {**spec["hp"]}}


def prepare(ext: Path = cut.EXT, log: list | None = None) -> tuple:
    """(spec, pr, Xs, y, cols): пары и матрица h5 с предикатом даты, 15 признаков группы F15."""
    spec = spec_of(ext)
    with cut.source(ext) as sh:
        pr, X, y, cols = eng.matrix(lf.H, spec["feat"], "dev")
    if log is not None:
        log.extend(sh.calls)
    cut.check_pairs(pr, "пары h5")
    cut.check_n_test(pr, "пары h5")
    idx = lf.sel_idx(cols, CFG.cols)
    return spec, pr, X[:, idx], y, [cols[i] for i in idx]


def anchor_problems(pr: pd.DataFrame, spec: dict, A: int) -> list:
    """Обучение якоря A: пары с t⁺ ≤ 2017-12-31 (2014–2017); блок остановки не в обучении."""
    fit, es, _, _ = eng.make_split(pr, A, spec)
    bad = []
    if len(fit) and (pr.loc[fit, "tp"].max() > TRAIN_END or pr.loc[fit, "date"].max() > TRAIN_END):
        bad.append(f"якорь {A}: обучение содержит пару 2018–2019 года")
    if set(fit) & set(es):
        bad.append(f"якорь {A}: блок остановки в обучении")
    return bad


def train_seed(seed: int, ext: Path = cut.EXT, out: Path = OUT, prep: tuple | None = None, log: list | None = None) -> str:
    """Якоря 2017 и 2019 одного зерна → сырой прогноз (date, ticker, rv, f, tp, year) за 2017–2019. Готовый файл не пересчитывается."""
    pq = out / f"{ID}.t19.s{seed}.parquet"
    if pq.exists():
        return "cached"
    spec, pr, Xs, y, _ = prep or prepare(ext, log)
    parts, meta = [], []
    for A, years in ANCHORS.items():
        bad = anchor_problems(pr, spec, A)
        if bad:
            raise RuntimeError(f"протокол T19: {bad}")
        m, sc, n_fit = gbm.lgb_fit_model(pr, Xs, y, A, spec, seed, CFG)
        for Y in years:
            te = pr.index[pr["date"].dt.year == Y].to_numpy()
            parts.append(pr.loc[te, ["date", "ticker", "tp"]].assign(rv=pr.loc[te, "y"].to_numpy(), f=eng._pred(m, Xs[:, sc], te), year=Y))
        meta.append({"anchor": A, "n_fit": n_fit, "n_trees": int(m.booster_.num_trees())})
    df = pd.concat(parts, ignore_index=True)
    cut.check_pairs(df, "ряд h5")
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(pq.with_suffix(".tmp"))
    pq.with_suffix(".tmp").replace(pq)
    pq.with_suffix(".json").write_text(json.dumps({"seed": seed, "limit": str(cut.LIMIT.date()), "models": meta}, indent=1))
    return "done"


def load_raw(out: Path = OUT) -> dict:
    return {s: pd.read_parquet(out / f"{ID}.t19.s{s}.parquet") for s in cut.SEEDS}


def calibrated(raw: dict, frozen: bool = True) -> dict:
    """Кадры 2019 по зёрнам с КЛ1: заморожено на 2018-12-31 (пул 2017–2018) либо PIT общего конвейера (размороженный известный ответ)."""
    out = {}
    for s, df in raw.items():
        f19 = df[df["year"] == cut.Y_TEST].reset_index(drop=True)
        if frozen:
            c = calib.frozen_factor(df[df["year"] < cut.Y_TEST])
            out[s] = calib.apply_frozen(f19, c)[["date", "ticker", "rv", "f"]]
        else:
            k = calib.pit_factors(df.sort_values(["date", "ticker"]).reset_index(drop=True))
            full = df.sort_values(["date", "ticker"]).reset_index(drop=True).assign(f=lambda d: d["f"].to_numpy(float) * k)
            out[s] = full[full["year"] == cut.Y_TEST][["date", "ticker", "rv", "f"]].reset_index(drop=True)
    return out


def factor_of(raw: dict) -> dict:
    """Замороженный множитель КЛ1 по зёрнам (для отчёта)."""
    return {s: calib.frozen_factor(df[df["year"] < cut.Y_TEST]) for s, df in raw.items()}
