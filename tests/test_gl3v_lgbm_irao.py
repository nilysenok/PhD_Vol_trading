"""Тесты листа В16-IRAO. Синтетика — всегда; тесты на настоящих артефактах dev (`data/regen/gl3v_lgbm/irao/`, данные в data-root) — с skipif, если файлов нет.
Мутанты — подмена: инвариант обязан упасть (`MUTANT-CAUGHT`). В сеть тесты не ходят. Причина (в `OTCHET_V16_IRAO.md`): шаг 2020 h22 неустойчив к составу обучающих строк из-за внешних признаков —
не из-за IRAO; тест воспроизводит её на синтетике (разброс прогноза по случайным исключениям 23 строк: с внешними уровнями ≥ 5× больше, чем без) и на настоящих рядах (23 собственных признака — разброса нет).
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lgbm_h22t import reglam as rg
from models_v2.gl3v.lgbm_irao import variants as V

ROOT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")
OUT = Path(__file__).resolve().parents[1] / "data/regen/gl3v_lgbm/irao"
DOC = Path(__file__).resolve().parents[1] / "docs/plany/lgbm/irao"
need_art = pytest.mark.skipif(not (OUT / "probe").exists() or not (DOC / "DRAWS_ansambl.csv").exists(), reason="нет артефактов листа")
need_root = pytest.mark.skipif(not ROOT.exists(), reason="нет data-root")


def panel(n=400, k=23):
    """Синтетическая панель: 2 бумаги по n строк, цель t⁺ = дата + 22; помечены k строк «дефекта» (одна — с датой цели-дефекта)."""
    d = pd.DataFrame({"ticker": ["AAA"] * n + ["BBB"] * n, "date": list(pd.bdate_range("2015-03-02", periods=n)) * 2})
    d["tp"] = d["date"] + pd.offsets.BDay(22)
    excl = np.zeros(len(d), bool)
    excl[100:100 + k] = True
    d.loc[100, "date"] = V.DEF_TARGET
    return d, excl


def test_drop_defect_removes_exactly_the_flagged_rows():
    pr, excl = panel()
    fit = np.arange(len(pr))
    out = rg.drop_defect(fit, excl)
    assert len(fit) - len(out) == 23 and not excl[out].any() and np.array_equal(out, fit[~excl])
    with pytest.raises(AssertionError):  # MUTANT-CAUGHT: сдвиг индекса маски на 1
        shifted = rg.drop_defect(fit, np.roll(excl, 1))
        assert np.array_equal(shifted, out)


def test_variants_parts_and_random_pool():
    pr, excl = panel()
    X, y, cols = np.zeros((len(pr), 3)), np.zeros(len(pr)), ["rv", "rv_q", "x"]
    fit = np.arange(len(pr))
    c, _ = V.rows_of("C", pr, X, y, cols, excl, fit)
    d, _ = V.rows_of("D", pr, X, y, cols, excl, fit)
    assert len(c) == 1 and len(d) == 22 and set(c) | set(d) == set(np.where(excl)[0])  # C и D — части B
    r1, _ = V.rows_of("R3", pr, X, y, cols, excl, fit)
    r2, _ = V.rows_of("R3", pr, X, y, cols, excl, fit)
    assert np.array_equal(r1, r2) and len(set(r1)) == 23 and not excl[r1].any() and (pr["tp"].to_numpy()[r1] <= V.POOL_TP).all()
    assert len(V.rows_of("S1", pr, X, y, cols, excl, fit)[0]) == 1
    with pytest.raises(AssertionError):  # MUTANT-CAUGHT: пул включает задетые строки
        bad = np.random.default_rng(10003).choice(fit, 23, replace=False)
        assert not excl[bad].any() and (pr["tp"].to_numpy()[bad] <= V.POOL_TP).all()


def _spread(n_ext: int, seed: int, draws: int = 8) -> float:
    """Разброс среднего прогноза на тесте по случайным исключениям 23 строк (модель: параметры F3 по смыслу, 100 деревьев); n_ext — число внешних «уровней» (случайные блуждания)."""
    rng = np.random.default_rng(seed)
    n, nt = 3000, 500
    own = rng.normal(size=(n + nt, 3))
    y = 0.8 * own[:, 0] + 0.3 * own[:, 1] + rng.normal(0, 0.5, n + nt)
    X = np.column_stack([own] + ([np.cumsum(rng.normal(size=(n + nt, n_ext)), axis=0)] if n_ext else []))
    means = []
    for k in range(draws):
        keep = np.setdiff1d(np.arange(n), np.random.default_rng(100 + k).choice(n, 23, replace=False))
        m = lgb.LGBMRegressor(n_estimators=100, learning_rate=0.1, num_leaves=31, min_child_samples=58, min_split_gain=0.09, colsample_bytree=0.98, n_jobs=1, verbose=-1, random_state=42,
                              deterministic=True, force_row_wise=True).fit(X[:n][keep], y[:n][keep])
        means.append(float(m.predict(X[n:]).mean()))
    return float(np.std(means))


def test_cause_synthetic_external_levels_make_fit_unstable():
    for seed in range(3):
        own, ext = _spread(0, seed), _spread(60, seed)
        assert ext >= 5 * own, (seed, own, ext)
    with pytest.raises(AssertionError):  # MUTANT-CAUGHT: «внешние» признаки заменены пустым набором — инвариант неустойчивости падает
        assert _spread(0, 0) >= 5 * _spread(0, 0)


@need_art
def test_real_random_exclusions_spread_only_with_external_features():
    """Настоящие ряды dev, шаг 2020, зерно 42: у полного набора (234) M17 года по 16 случайным исключениям 23 строк разбросан (sd > 0,08); у 23 собственных — sd < 0,02; IRAO внутри размаха."""
    def m17(v):
        return json.loads((OUT / "probe" / f"{v}.s42.y2020.json").read_text())["m17_year"]
    full = np.array([m17(f"R{k}") for k in range(16)])
    own = np.array([m17(f"O_R{k}") for k in range(16)])
    assert full.std() > 0.08 and own.std() < 0.02 and full.min() < m17("B") < full.max()
    assert abs(m17("O_B") / m17("O_A") - 1) < 0.02  # без внешних признаков исключение IRAO ничего не меняет (+0,7 %)
    with pytest.raises(AssertionError):  # MUTANT-CAUGHT: разброс собственных взят от полного набора
        assert own.std() < 0.02 and full.std() < 0.02


@need_art
def test_real_ensemble_effect_irao_is_not_special():
    """Эффект на ансамбль ENS.K (подмена шага 2020, три зерна F3 и MON): IRAO попадает в тот же режим, что 7 из 16 случайных наборов; A — ровно 0."""
    d = pd.read_csv(DOC / "DRAWS_ansambl.csv")
    d = d[d["заменено"] == "F3 и MON"].set_index("вариант")["эффект_%"]
    rnd = d[[i for i in d.index if i.startswith("R")]]
    assert d["A"] == 0.0 and len(rnd) == 16
    assert (rnd < -10).sum() >= 5 and abs(d["B"] - rnd[rnd < -10].mean()) < 2.0 and (rnd > -3).sum() >= 5
    with pytest.raises(AssertionError):  # MUTANT-CAUGHT: эффект IRAO искажён до значения вне режимов
        assert abs((d["B"] - 7.0) - rnd[rnd < -10].mean()) < 2.0


@need_art
@need_root
def test_known_answer_2020_and_tree_count_is_not_the_cause():
    """Известный ответ: свой шаг 2020 (зерно 42, F3) = сохранённому NOES побитно; Г1′: A, обрезанная до числа деревьев B, остаётся той же (|Δ M17| < 0,5 %)."""
    from models_v2.gl3v.lgbm_h22a import load
    from models_v2.gl3v.lgbm_h22n import known
    from models_v2.gl3v.lgbm_h22t import rjady
    from models_v2.gl3v.lgbm_irao import probe as P
    pr, X, y, cols, excl = rjady.world(ROOT)
    a = P.fit_model(pr, X, y, cols, 2020, 42)
    mine = pr.loc[a["test"], ["date", "ticker"]].assign(rv=pr.loc[a["test"], "y"].to_numpy(), f=P.f_of(a["raw"]))
    saved = load.read_series(ROOT, load.T3 + "T3c3.NOES.h22.s42.parquet")
    d, keys_ok, bit = known.diff(mine, saved[saved["date"].dt.year == 2020])
    assert keys_ok and bit and d == 0.0
    nb = json.loads((OUT / "probe" / "B.s42.y2020.json").read_text())["n_trees"]
    cut = P.m17(pr, a["test"], a["m"].predict(X[a["test"]], num_iteration=nb))
    assert nb < a["n_trees"] and abs(cut / P.m17(pr, a["test"], a["raw"]) - 1) < 0.005
    with pytest.raises(AssertionError):  # MUTANT-CAUGHT: обрезка до 5 деревьев меняет качество — инвариант обязан упасть
        assert abs(P.m17(pr, a["test"], a["m"].predict(X[a["test"]], num_iteration=5)) / P.m17(pr, a["test"], a["raw"]) - 1) < 0.005


@need_root
def test_real_application_of_exclusion_is_exact():
    """Г6 на настоящих данных: на каждом из 5 шагов выкинуто ровно 23 строки fit (ни одной в блоке Y−1 и тесте), остальное побитно; ключи = PARY."""
    from models_v2.gl3v.lgbm_h22t import rjady
    from models_v2.gl3v.lgbm_irao import static
    w = rjady.world(ROOT)
    t = static.application(ROOT, w)
    assert (t["разность"] == 23).all() and (t["пар_в_fit"] == 23).all() and (t["пар_в_блоке_Y-1"] == 0).all() and (t["пар_в_тесте"] == 0).all()
    assert t["порядок_и_индексы_прочих_равны"].all() and t["X_прочих_побитно"].all() and t["y_прочих_побитно"].all()
    assert (t["n_fit_всего"] == t["n_fit_NOES_json"]).all() and (t["n_fit_без_пар"] == t["n_fit_F3x_json"]).all()
    assert static.keys_vs_pary(w) == {"в_панели": 23, "в_PARY": 23, "совпало_полностью": 23, "только_одна_сторона": 0}
