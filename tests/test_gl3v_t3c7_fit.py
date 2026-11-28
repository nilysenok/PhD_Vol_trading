"""T3, цикл 7: известные ответы ограничений и весов, вложение в `T3c3.NOES`, PIT fit-части, подмены (с мутациями)."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.t3 import eng
from models_v2.gl3v.t3c3 import fit as f3
from models_v2.gl3v.t3c7 import fit


def _toy(n=1200, seed=3):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2014-01-01", periods=n)
    pr = pd.DataFrame({"date": d, "tp": d + pd.Timedelta(days=1), "ticker": "X", "y": np.exp(rng.normal(0.0, 0.5, n))})
    return pr, rng.normal(size=(n, 3))


def _spec():
    return eng.mk(split="P", esy=1, ntrees=[15], hp={"num_leaves": 4, "min_child_samples": 20, "subsample": 1.0, "subsample_freq": 0, "colsample_bytree": 1.0})


def _capture(monkeypatch, step: str) -> dict:
    got = {}
    real = lgb.LGBMRegressor

    class Spy(real):
        def fit(self, X, y, **kw):
            got["params"], got["w"] = self.get_params(), kw.get("sample_weight")
            return super().fit(X, y, **kw)

    monkeypatch.setattr(fit.lgb, "LGBMRegressor", Spy)
    pr, X = _toy()
    Y = int(pr["date"].dt.year.max())
    fit.fit_noes(pr, X, np.log(pr["y"].to_numpy()), Y, _spec(), 42, ["rv", "rv_m", "x"], step)
    return got


def test_mono_vector_known_answer_and_mutation_all_zero_or_wrong_columns():
    cols = data.feature_names("diss")
    v = fit.mono_vector(cols)
    assert len(v) == len(cols) == 234 and sum(v) == 7
    assert [c for c, m in zip(cols, v) if m] == [c for c in cols if c in fit.MONO]
    assert fit.mono_vector(["a", "rv", "rv_m", "b"]) == [0, 1, 1, 0]


def test_mono_is_passed_only_for_mon_and_weights_only_for_wd(monkeypatch):
    g = _capture(monkeypatch, "MON")
    assert g["params"]["monotone_constraints"] == [1, 1, 0] and g["w"] is None
    g = _capture(monkeypatch, "WD")
    assert g["w"] is not None and not g["params"].get("monotone_constraints")
    g = _capture(monkeypatch, "LV")
    assert g["w"] is None and not g["params"].get("monotone_constraints")


def test_lightgbm_with_our_vector_is_monotone_on_nonmonotone_truth():
    rng = np.random.default_rng(5)
    x = rng.uniform(-3, 3, 4000)
    X = np.column_stack([x, rng.normal(size=4000)])
    y = np.sin(2 * x) + 0.3 * rng.normal(size=4000)
    grid = np.column_stack([np.linspace(-3, 3, 200), np.zeros(200)])
    mono = lgb.LGBMRegressor(n_estimators=60, num_leaves=8, verbose=-1, monotone_constraints=fit.mono_vector(["rv", "z"])).fit(X, y).predict(grid)
    free = lgb.LGBMRegressor(n_estimators=60, num_leaves=8, verbose=-1).fit(X, y).predict(grid)
    assert (np.diff(mono) >= -1e-12).all() and (np.diff(free) < -1e-3).any()  # мутация «без ограничения» немонотонна


def test_age_weights_known_answer_and_only_the_past():
    d = pd.Series(pd.to_datetime(["2020-01-01", "2020-01-01", "2020-01-01"]) - pd.to_timedelta([0, 730, 1460], unit="D"))
    w = fit.age_weights(d.sort_values(ignore_index=True, ascending=False))
    assert np.allclose(w, [1.0, 0.5, 0.25])
    dates = pd.Series(pd.bdate_range("2015-01-01", periods=300))
    w2 = fit.age_weights(dates)
    assert (np.diff(w2) >= 0).all() and w2[-1] == 1.0  # вес не убывает к последней дате fit-части (мутация «возраст от будущего» убывает)


def test_spec_lv_changes_only_leaves():
    base = f3.noes_spec()
    assert fit.spec_of("MON") == fit.spec_of("WD") == fit.spec_of("S10") == base
    lv = fit.spec_of("LV")
    assert lv["hp"]["num_leaves"] == 46 and {k: v for k, v in lv.items() if k != "hp"} == {k: v for k, v in base.items() if k != "hp"}
    assert len({fit.key_of(s, "dev") for s in fit.STEP}) == 4  # ключи ступеней различны


def test_s10_seed_outside_declared_is_refused_before_any_write():
    with pytest.raises(SystemExit):
        fit.run_series("WD", 45, "dev")
    with pytest.raises(SystemExit):
        fit.run_series("S10", 42, "dev")


@pytest.mark.slow
def test_s10_replicates_noes_bitwise_and_fit_part_ends_before_test_year():
    """Вложение: без изменений спецификации ступень S10 при зерне 42 даёт ряд `T3c3.NOES` побитно; fit-часть шага 2019 кончается t⁺ ≤ 31.12.2017."""
    fc, steps, nf = fit.forecast("S10", 42, "dev", years=[2019])
    ref = pd.read_parquet(fit.OUT / "T3c3.NOES.h22.s42.parquet")
    ref = ref[ref["date"].dt.year == 2019].sort_values(["date", "ticker"], ignore_index=True)
    got = fc.sort_values(["date", "ticker"], ignore_index=True)
    assert nf == 234 and np.array_equal(got["f"].to_numpy(), ref["f"].to_numpy())
    assert steps[0]["max_tp_fit"] <= "2017-12-31" and steps[0]["max_date_fit"] <= "2017-12-31"
