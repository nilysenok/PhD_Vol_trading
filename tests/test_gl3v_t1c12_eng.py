"""T1 цикл 12 (HAR-J h22 + собственный прогноз h5): вложение побитно, известный ответ модели h5, PIT (прогнозы не видят будущего), мутанты ловятся. Синтетика; реальные данные не читаются."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.t1 import engine
from models_v2.gl3v.t1c10 import c10_eng as E10, c10_feat as F10
from models_v2.gl3v.t1c12 import eng as E, spec as S
from models_v2.gl3v.t1s3 import s3_calc as C3
from tests.gl3v_t1c10_helpers import equal_until, mutant, perturbed, synth


def _fr(p, v, scope="dev", **kw):
    return E.forecast(p, v, scope, **kw)


def test_a1_with_zero_h5_equals_j1b_bitwise():
    p = synth()
    a = _fr(p, "A1", zero_g5=True)
    b = E10.forecast22(p, *F10.build22(p, "J1b"), "dev")
    assert len(a) == len(b) > 0 and np.array_equal(a["lnf"].to_numpy(), b["lnf"].to_numpy())


def test_h5_feature_known_answer_independent_within_ols():
    p = synth(gamma_s=0.0)
    X5, ok5 = C3.x_of(p, S.REGS5)
    pr5, pr22, tk = data.pairs(p, 5), data.pairs(p, 22), p["ticker"].to_numpy()
    tr = pr22.index[(pr22["date"].dt.year < 2018) & ok5[pr22.index]].to_numpy()
    te = pr22.index[pr22["date"].dt.year == 2019].to_numpy()
    g_tr, g_te, _ = E.h5_feature(pr5, X5, ok5, tk, tr, te)
    y = np.log(pr5.loc[tr, "y"].to_numpy() + 1e-10)
    Xc = pd.DataFrame(X5[tr]).groupby(tk[tr]).transform(lambda s: s - s.mean()).to_numpy()
    yc = pd.Series(y).groupby(tk[tr]).transform(lambda s: s - s.mean()).to_numpy()
    b = np.linalg.lstsq(Xc, yc, rcond=None)[0]
    a = {t: y[tk[tr] == t].mean() - X5[tr][tk[tr] == t].mean(0) @ b for t in np.unique(tk[tr])}
    ref_te = X5[te] @ b + np.array([a[t] for t in tk[te]])
    assert np.allclose(g_te, ref_te, rtol=1e-8, atol=1e-10) and len(g_tr) == len(tr)


def test_mutant_h5_trained_on_other_horizon_target_is_caught():
    p = synth()
    X5, ok5 = C3.x_of(p, S.REGS5)
    pr5, pr22, tk = data.pairs(p, 5), data.pairs(p, 22), p["ticker"].to_numpy()
    tr = pr22.index[(pr22["date"].dt.year < 2018) & ok5[pr22.index]].to_numpy()
    te = pr22.index[pr22["date"].dt.year == 2019].to_numpy()
    good = E.h5_feature(pr5, X5, ok5, tk, tr, te)[1]
    bad = mutant(E.h5_feature, 'pr5.loc[tr5, "y"]', 'pr5.loc[tr5, "rv"]')(pr5, X5, ok5, tk, tr, te)[1]
    assert not np.allclose(good, bad, rtol=1e-6)


@pytest.mark.parametrize("v", ["A1", "A2"])
def test_forecasts_do_not_see_future_and_control_is_sensitive(v):
    p = synth()
    a, b = (_fr(x, v) for x in (p, perturbed(p, 2019)))
    assert equal_until(a, b, 2018) and not equal_until(a, b, 2020)


def test_mutant_h5_of_day_d_plus_1_is_caught(monkeypatch):
    p = synth()
    bad = mutant(E.h5_feature, "g_te = fit.predict(mod, X5[te], tk[te])", "g_te = fit.predict(mod, np.roll(X5, -1, axis=0)[te], tk[te])")
    monkeypatch.setattr(E, "h5_feature", bad)
    a, b = (_fr(x, "A1") for x in (p, perturbed(p, 2019)))
    assert not equal_until(a, b, 2018)


def test_mutant_h5_trained_on_unclosed_pairs_is_caught(monkeypatch):
    p = synth()
    bad = mutant(E.h5_feature, "tr5 = tr[np.isin(tr, pr5.index.to_numpy())]", "tr5 = pr5.index.to_numpy()")
    monkeypatch.setattr(E, "h5_feature", bad)
    a, b = (_fr(x, "A1") for x in (p, perturbed(p, 2019)))
    assert not equal_until(a, b, 2018)


def test_embargo_assertion_fires_when_training_includes_year_y_minus_1(monkeypatch):
    """Мутант «эмбарго 1 вместо h» (№ 228): обучение включает год Y−1, пары декабря имеют t⁺ в году теста — утверждение шага падает."""
    p = synth()
    real = engine._train_idx
    wide = lambda cfg, st, pr, y, yr: (pr.index[pr["date"].dt.year <= yr - 1].to_numpy(), real(cfg, st, pr, y, yr)[1])  # noqa: E731
    monkeypatch.setattr(engine, "_train_idx", wide)
    with pytest.raises(AssertionError):
        _fr(p, "A1")


def test_training_pairs_are_years_before_y_minus_1_and_closed():
    p = synth()
    X, ok = F10.build22(p, "J1b")
    pr = data.pairs(p, 22)
    for y in range(2017, 2022):
        from models_v2.gl3v.common import wf
        st = wf.split(pr, y, 0, F10.CFG["rule"], F10.CFG["freq"], F10.CFG["window"], 0)
        tr, _ = engine._train_idx(F10.CFG, st, pr, None, y)
        assert (pr.loc[tr, "date"].dt.year < y - 1).all() and pr.loc[tr, "tp"].max() < pr.loc[st.test, "date"].min()


def test_a2_uses_only_h5_index_and_a1_keeps_jump_share():
    p = synth()
    a1, a2 = _fr(p, "A1"), _fr(p, "A2")
    assert len(a1.attrs["coef"][0]) - 3 >= 5 and "b4" in a1.attrs["coef"][0] and "b1" not in a2.attrs["coef"][0]  # A1: четыре столбца J1b (в т. ч. доля скачка) плюс h5; A2: один
    X, _ = F10.build22(p, "J1b")
    assert X.shape[1] == 4 and np.any(X[:, 3] != 0)
