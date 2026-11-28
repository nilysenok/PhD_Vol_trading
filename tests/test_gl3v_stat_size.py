"""Р4-STAT: размер DM-теста на синтетике с известным нулевым эффектом (толкование (45)): iid ≈ 5 %, перекрытие MA(h − 1) — с лагом (45) близко к 5 %."""
import numpy as np
import pandas as pd

from models_v2.gl3v.stat import core

ALPHA = 0.05


def size_iid(reps=1500, T=500, h=1, seed=0):
    rng = np.random.default_rng(seed)
    return float(np.mean([core.dm_from_d(rng.normal(0.0, 1.0, T), h)["p1"] < ALPHA for _ in range(reps)]))


def size_overlap(reps=800, T=1000, h=22, seed=1):
    """D_t — скользящая сумма h iid-шумов (перекрытие горизонтов): автокорреляция до лага h − 1, среднее 0."""
    rng = np.random.default_rng(seed)
    k, hits = np.ones(h), 0
    for _ in range(reps):
        D = np.convolve(rng.normal(size=T + h - 1), k, "valid")
        hits += core.dm_from_d(D, h)["p1"] < ALPHA
    return hits / reps


def size_pair_level(reps=400, seed=2):
    """Через ряд потерь пары (17 бумаг × 200 дат, разные n_i): a и b одной природы — эффекта нет."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-02", periods=200)
    hits = 0
    for _ in range(reps):
        rows = []
        for k in range(17):
            ds = dates if k % 2 else dates[: 200 - 7 * k]
            rows.append(pd.DataFrame({"date": ds, "ticker": f"T{k:02d}", "a": rng.exponential(1.0, len(ds)), "b": rng.exponential(1.0, len(ds))}))
        L = pd.concat(rows, ignore_index=True)
        hits += core.dm_from_d(core.d_series(L).to_numpy(), 1)["p1"] < ALPHA
    return hits / reps


def test_iid_size_near_five_percent():
    assert 0.035 <= size_iid() <= 0.065


def test_iid_size_near_five_percent_h22_formula_lag():
    assert 0.03 <= size_iid(h=22, T=1000, reps=1000, seed=5) <= 0.075


def test_overlap_h22_size_controlled_with_formula_lag():
    assert 0.03 <= size_overlap() <= 0.09


def test_pair_level_size():
    assert 0.02 <= size_pair_level() <= 0.085
