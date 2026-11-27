"""T1c3 (HAR-C), Д4: подстановка RV = 0 (последний положительный) в признаках — так же, как у FINAL (B0). Раскрытие — C3_CARD_ADD2.md."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t1 import engine, feat
from models_v2.gl3v.t1c2 import c2_spec
from models_v2.gl3v.t1c2 import c2_feat
from models_v2.gl3v.t1c3 import c3_feat

HARC = {**c2_spec.B0, "jump": "harc"}
FINAL = {**c2_spec.B0, "jump": "none"}  # B0 без блока скачков: те же столбцы ln RV, d0


def synth(zero_at: int = 40, n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(5)
    rv = np.exp(rng.normal(-8, 0.4, n))
    rv[zero_at] = 0.0
    J = rv * 0.2 * rng.random(n)
    return pd.DataFrame({"ticker": "A", "date": pd.bdate_range("2020-01-06", periods=n), "rv": rv, "jump": J})


def rows_changed(build_fn, cfg, p, no_subst) -> int:
    """Число строк признаков, зависящих от подстановки: сравнение с рядом, где rv_pos — тождество."""
    X, _ = build_fn(p, cfg)
    orig = feat.rv_pos
    feat.rv_pos = no_subst
    try:
        X0, _ = build_fn(p, cfg)
    finally:
        feat.rv_pos = orig
    return int((np.abs(X - X0).max(axis=1) > 1e-12).sum())


def identity(p):
    return p["rv"], int((p["rv"] <= 0).sum())


def test_synth_zero_row_substituted_like_final():
    p = synth()
    X, _ = c3_feat.build(p, HARC)
    Xf, _ = c2_feat.build(p, FINAL)
    last_pos = p["rv"].iloc[39]
    # на нулевой строке J = 0: подставленный RV − J = подставленный RV, ln C_d совпадает с ln RV_d FINAL
    assert p["rv"].iloc[40] == 0.0 and p["jump"].iloc[40] == 0.0
    assert np.isclose(Xf[40, 0], np.log(last_pos))
    assert np.isclose(X[40, 0], np.log(last_pos))
    assert X[40, 0] > -20, "ln C_d нулевой строки не должен быть сентинелом ln(1e-10)"
    # строки, зависящие от подстановки, у HAR-C и FINAL совпадают: сама + окна 5 и 22 (до 22 строк вперёд)
    a = rows_changed(c3_feat.build, HARC, p, identity)
    b = rows_changed(c2_feat.build, FINAL, p, identity)
    assert a == b == 22


def test_mutation_no_substitution_is_caught(monkeypatch):
    p = synth()
    monkeypatch.setattr(feat, "rv_pos", identity)
    X, _ = c3_feat.build(p, HARC)
    assert not X[40, 0] > -20, "мутант без подстановки обязан дать ln C_d = ln(1e-10) на нулевой строке"


@pytest.mark.parametrize("scope,n_bad,n_rows", [("dev", 0, 0), ("full", 4, 88)])
def test_real_panel_same_rows_as_final(scope, n_bad, n_rows):
    p = engine.panel(scope)
    assert feat.rv_pos(p)[1] == n_bad
    a = rows_changed(c3_feat.build, HARC, p, identity)
    b = rows_changed(c2_feat.build, FINAL, p, identity)
    assert a == b == n_rows


def test_dev_features_do_not_depend_on_substitution():
    """Dev побитно не зависит от rv_pos: подмена на тождество не меняет матрицу HAR-C."""
    p = engine.panel("dev")
    X, ok = c3_feat.build(p, HARC)
    orig = feat.rv_pos
    feat.rv_pos = identity
    try:
        X0, ok0 = c3_feat.build(p, HARC)
    finally:
        feat.rv_pos = orig
    assert np.array_equal(X, X0) and np.array_equal(ok, ok0)
