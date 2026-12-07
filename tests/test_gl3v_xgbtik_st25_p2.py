"""st25_p2 / st25_ryad: вариант П2 «K14+» (12 параметров: sn0 и v0 с границами обучающих пар), API рядов (запись, загрузка с проверкой sha256), команды."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.xgbtik import st25_k14 as K, st25_p2 as P2, st25_ryad as R, st25_synt as S
from models_v2.gl3v.xgbtik.st12_har import components

P = S.synthetic_panel()


def test_p2_has_twelve_parameters_and_p1_ten():
    _, i1 = R.build(P, "p1", 5)
    _, i2 = R.build(P, "p2", 5)
    assert {len(v["coef"]) for v in i1.values()} == {10} and {len(v["coef"]) for v in i2.values()} == {12} == {P2.N_PARAM}


def test_p2_same_rules_different_forecast():
    f1, _ = R.build(P, "p1", 22)
    f2, _ = R.build(P, "p2", 22)
    for c in ("pravilo", "n_par", "yakor"):
        assert (f1[c] == f2[c]).all()
    ok = f1["f"].notna()
    assert (f1["f"][ok] != f2["f"][ok]).any() and f2["f"].notna().equals(ok)


def test_extra_columns_follow_components_and_fallbacks():
    q = P.copy()
    q.loc[5, "rv"] = 0.0
    q.loc[6, "rsv_neg"] = np.nan
    q.loc[7, "volume"] = 0.0
    e = P2.extra(q)
    c = components(q)
    assert np.isfinite(e).all() and e.shape == (len(q), 2)
    np.testing.assert_array_equal(e, c[["sn0", "v0"]].to_numpy())
    assert e[5, 0] == 0.5 and e[6, 0] == 0.5 and e[7, 1] == 0.0  # rv ≤ 0 / пропуск / нулевой объём → запасные значения 0,5 / 0


def test_v0_clipped_to_training_bounds_of_this_regression_at_prediction():
    X = np.column_stack([np.linspace(0, 1, 6), np.array([0.0, 1.0, 2.0, 3.0, 40.0, -30.0])])
    b = np.array([1.0, 0.5, 0.0])
    stats = (-1e9, 1e9, 0.0)
    z, _ = K.predict(X, b, np.array([4, 5]), stats, clip_col=(1, 0.0, 3.0))
    np.testing.assert_allclose(z, [X[4, 0] + 0.5 * 3.0, X[5, 0] + 0.5 * 0.0])  # 40 → 3, −30 → 0
    z0, _ = K.predict(X, b, np.array([4, 5]), stats)
    assert z0[0] != z[0]  # без границ (мутант) прогноз другой


def test_fit_year_bounds_come_from_training_rows_only():
    rng = np.random.default_rng(3)
    X = np.column_stack([rng.uniform(0.1, 1, (200, 2)), rng.uniform(-1, 1, 200)])
    X[150:, 2] = 99.0  # строки вне обучения не влияют на границы
    yt = rng.uniform(0.1, 1, 200)
    b, st, cc = K._fit_year(X, yt, np.arange(150), np.arange(200), 2)
    assert cc == (2, float(X[:150, 2].min()), float(X[:150, 2].max())) and st == (yt[:150].min(), yt[:150].max(), yt[:150].mean())
    assert K._fit_year(X, yt, np.arange(99), np.arange(200), None) is None  # меньше 100 пар — регрессии нет


def test_p2_zero_volume_tape_still_gives_finite_opora():
    q = P.copy()
    q["volume"] = 0.0
    fr, _ = R.build(q, "p2", 1)
    assert np.isfinite(fr.loc[fr["pravilo"] != "net", "opora"]).all()


def test_api_write_load_check_and_sha_guard(tmp_path):
    panel = S.synthetic_panel(end="2019-12-31")
    out = R.write_all(panel, tmp_path)
    assert len(out) == 6 and all(len(s) == 64 for *_, s in out)
    fr = R.load_opora("p2", 5, tmp_path)
    assert list(fr.columns) == ["ticker", "date", "h", "f", "opora", "repl", "yakor", "pravilo", "n_par"] and (fr["h"] == 5).all()
    assert R.check_all(panel, tmp_path)
    f = R.path("p1", 1, tmp_path)
    t = pd.read_parquet(f)
    t.loc[t.index[-1], "f"] = 123.0
    t.to_parquet(f, index=False)
    with pytest.raises(ValueError):  # подмена файла при прежней sha256
        R.load_opora("p1", 1, tmp_path)
    assert not R.check_all(panel, tmp_path)
    with pytest.raises(FileNotFoundError):
        R.load_opora("p1", 5, tmp_path / "net")


def test_panel_guard_rejects_unsorted_and_late_rows():
    q = P.iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError):
        R.check_panel(q)
    late = P.copy()
    late.loc[0, "date"] = pd.Timestamp("2026-01-05")
    with pytest.raises(ValueError):
        R.check_panel(late)


def test_j_components_api_matches_design_columns():
    jc = K.j_components(P)
    assert list(jc.columns) == ["j0", "j5", "j6", "j8", "j10", "j12"] == list(K.JCOLS)
