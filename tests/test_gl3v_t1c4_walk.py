"""T1 цикл 4 (лист Р3-T1H): общий скользящий контроль `c4_walk` — вложение B0 побитно, PIT κ, цель H2, контроль C2.
Мутации: цель обучения H2 с yc от дня t (не t+1…t+h); κ по всем парам вместо обучающих; ряд, записанный другим кодом. Реальная dev-панель, без сети."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.t1 import engine
from models_v2.gl3v.t1c4 import c4_engine, c4_feat, c4_spec as S, c4_walk


@pytest.fixture(scope="module")
def p():
    return engine.panel("dev")


def test_walk_b0_equals_cycle2_series_bitwise(p):
    """Вложение: walk с X8 и целью O воспроизводит ряд T1-C2-B0 (lnf) побитно, те же строки."""
    X, ok = c4_feat.base(p)
    fr = c4_walk.walk(X, ok, p, S.H, "dev", S.B0, "O")
    ref = pd.read_parquet(engine.OUT / f"{S.REF}_h{S.H}.parquet")
    assert len(fr) == len(ref) and (fr["date"].to_numpy() == ref["date"].to_numpy()).all() and (fr["ticker"].to_numpy() == ref["ticker"].to_numpy()).all()
    assert np.array_equal(fr["lnf"].to_numpy(), ref["lnf"].to_numpy())


def test_h2_differs_from_b0_only_by_target(p):
    """H2 на тех же X8: прогноз отличается от B0 (цель другая), строки те же."""
    X, ok = c4_feat.build(p, "H2")
    a = c4_walk.walk(X, ok, p, S.H, "dev", S.B0, "C")
    b = c4_walk.walk(X, ok, p, S.H, "dev", S.B0, "O")
    assert (a["date"].to_numpy() == b["date"].to_numpy()).all() and not np.array_equal(a["lnf"].to_numpy(), b["lnf"].to_numpy())


def _tamper_targets(p: pd.DataFrame, since: str) -> pd.DataFrame:
    q = p.copy()
    m = q["date"] >= pd.Timestamp(since)
    for c in ("y22", "yc22"):
        q.loc[m, c] = q.loc[m, c] * 5.0 + 0.01
    return q


def test_kappa_uses_only_training_pairs(p):
    """κ шага Y не меняется от целей дат ≥ 01.01.(Y−1) (правило diss: обучение — год даты < Y − 1); у шага Y + 1 меняется."""
    _, ok = c4_feat.base(p)
    k0 = c4_walk.kappa_steps(p, S.H, "dev", S.B0, ok)
    k1 = c4_walk.kappa_steps(_tamper_targets(p, "2018-01-01"), S.H, "dev", S.B0, ok)
    assert k0[2019] == k1[2019] and k0[2020] != k1[2020]


def test_kappa_mutation_over_all_pairs_is_caught(p):
    """Мутант: κ по всем парам (включая тест) — реагирует на цели 2018+ уже на шаге 2019 → проверка PIT его ловит."""
    pr = data.pairs(p, S.H)
    def all_pairs(q):
        pr_ = data.pairs(q, S.H)
        return float(np.mean(np.log(pr_["yc22"] + 1e-10) - np.log(pr_["y"] + 1e-10)))
    assert all_pairs(p) != all_pairs(_tamper_targets(p, "2018-01-01")) and len(pr) > 0


def test_c2_level_control_is_b0_plus_kappa(p):
    """C2 = B0 + κ шага: разность lnf C2 и T1-C2-B0 равна κ(step), одна константа на шаг."""
    fr = c4_engine.level_control(p, "dev")
    ref = pd.read_parquet(engine.OUT / f"{S.REF}_h{S.H}.parquet")
    diff = fr["lnf"].to_numpy() - ref["lnf"].to_numpy()
    g = pd.Series(diff).groupby(fr["step"].to_numpy())
    assert (g.max() - g.min()).max() < 1e-12
    _, ok = c4_feat.base(p)
    kap = c4_walk.kappa_steps(p, S.H, "dev", S.B0, ok)
    assert all(abs(g.mean()[y] - kap[y]) < 1e-12 for y in kap)


def test_h2_target_is_forward_window_not_current_day(p):
    """yc22 строки t = среднее RV за [t+1, t+22]: известный ответ на одной бумаге; мутант (окно с днём t) отличается."""
    g = p[p["ticker"] == "SBER"].reset_index(drop=True)
    i = 400
    want = g["rv"].iloc[i + 1:i + 23].mean()
    assert np.isclose(g["yc22"].iloc[i], want)
    assert not np.isclose(g["rv"].iloc[i:i + 22].mean(), want)
