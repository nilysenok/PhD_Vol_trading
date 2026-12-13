"""T3C14: наборы признаков (23 / 15 / все), соединение g без сдвига (известный ответ), шаг против независимого эталона (в т. ч. TR), вложение, PIT рядов g, контроль к2.
Мутации карточки: «признак h5 дня d+1», «эмбарго по дате пары» (№ 228), «ES-блок в обучении» (№ 99), «год Y в обучении TR», «без последних пар» (№ 100), «n деревьев ≠ best_iteration».
Синтетика; реальные матрицы и ряды только читаются; боевой реестр не пишется (№ 222 (г))."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.t3 import eng
from models_v2.gl3v.t3c12 import fit as f12, spec as S12
from models_v2.gl3v.t3c14 import fit as F, spec as S
from tests.gl3v_t3c14_helpers import COLS, caught, expected_extra, mutant, oracle, oracle_refit, patch_own, patch_params, spec1, world14

Y, SEED = 2020, 3  # 31.12.2018 — понедельник: граница обучения по дате пары и по t⁺ различаются на одну строку
ES1 = "fit(Xs[fit], y[fit], eval_set=[(Xs[es], y[es])]"


@pytest.fixture()
def w(monkeypatch):
    patch_params(monkeypatch, n=300)
    patch_own(monkeypatch)
    monkeypatch.setattr(F, "spec_of", lambda scope="dev": spec1())  # синтетика: гиперпараметры — из `patch_params`, не из `chain_h1.json`
    return world14()


def step(mod, w, cfg, **kw):
    (pr, X, y, *_), g = w
    if cfg.extra:
        pr, X, cols = F.attach(pr, X, COLS, cfg.extra, g)
    else:
        cols = COLS
    return mod.fit_step(pr, X, y, Y, spec1(), SEED, cfg, cols, **kw), pr, X, y, cols


def check(mod, w, cfg, **kw):
    r, pr, X, y, cols = step(mod, w, cfg, **kw)
    idx = S.own_names(cols, cfg.feats)
    o = oracle_refit(pr, X, y, Y, spec1(), SEED, idx) if cfg.refit else oracle(pr, X, y, Y, spec1(), SEED, 1, idx)
    assert np.array_equal(r["test"]["f"].to_numpy(), o["f"]), "прогноз теста ≠ эталону"
    assert np.array_equal(r["es"]["f_es"].to_numpy(), o["f_es"]), "ES-прогноз ≠ эталону"
    assert r["meta"]["n_features"] == len(idx)


CFGS = [S.Cfg("all", (), False, S.SEEDS), S.Cfg("own", (), False, S.SEEDS), S.Cfg("own15", (), False, S.SEEDS), S.Cfg("all", ("g5",), False, S.SEEDS), S.Cfg("all", ("g22",), False, S.SEEDS),
        S.Cfg("all", ("g5", "g22"), False, S.SEEDS), S.Cfg("own", (), True, S.SEEDS), S.Cfg("all", ("g5",), True, S.SEEDS)]


@pytest.mark.parametrize("cfg", CFGS, ids=lambda c: f"{c.feats}-{'+'.join(c.extra) or 'no'}-{'TR' if c.refit else 'ES'}")
def test_honest_step_equals_independent_oracle(w, cfg):
    check(F, w, cfg)


def test_stage_configs_match_card_table():
    assert [S.cfg_of(k).feats for k in S.ORDER] == ["own", "own15", "all", "all", "all", "own", "own15", "all", "all", "all"]
    assert [S.cfg_of(k).extra for k in S.ORDER] == [(), (), ("g5",), ("g22",), ("g5", "g22"), (), (), ("g5",), ("g22",), ("g5", "g22")]
    assert [S.cfg_of(k).refit for k in S.ORDER] == [False] * 5 + [True] * 5
    assert {S.STAGES[k][3] for k in S.ORDER if k.startswith("TR")} == set(S.SOURCES) and all(S.STAGES[S.STAGES[k][3]][:2] == S.STAGES[k][:2] for k in S.ORDER if k.startswith("TR"))


def test_own_sets_are_23_and_the_15_inputs_of_h5_s1_and_mutation_caught():
    cols = data.feature_names("diss")
    idx23, idx15 = S.own_names(cols, "own"), S.own_names(cols, "own15")
    assert len(idx23) == 23 and {cols[i] for i in idx23} == set(data.OWN_FEATURES)
    assert len(idx15) == 15 and {cols[i] for i in idx15} == set(S.OWN15) and set(idx15) < set(idx23) and len(S.own_names(cols, "all")) == 234
    from models_v2.gl3v.t3s4 import fit as s4
    assert set(data.OWN_FEATURES) - set(s4.DROP["F15"]) == set(S.OWN15), "15 входов не совпали с `T3S4` F15"

    def chk(mod):
        assert len(mod.own_names(cols, "own15")) == 15

    m = mutant("spec", ('"jump_lag22")\nN_OWN', '"jump_lag22_x")\nN_OWN'), tag="own15_name")
    assert not caught(chk, S) and caught(chk, m)


def test_attach_known_answer_no_shift_and_nan_before_series(w):
    (pr, X, y, *_), g = w
    for extra in (("g5",), ("g22",), ("g5", "g22")):
        pr2, X2, cols2 = F.attach(pr, X, COLS, extra, g)
        assert cols2 == COLS + list(extra) and np.array_equal(X2[:, :len(COLS)], X)
        assert np.array_equal(X2[:, len(COLS):], expected_extra(pr, g, extra), equal_nan=True) and np.isnan(X2[pr["date"] < "2016-01-01", len(COLS)]).all()
        assert (pr2.index == pr.index).all() and np.array_equal(pr2["g5" if "g5" in extra else "g22"].to_numpy(), X2[:, len(COLS)], equal_nan=True)


def test_mutation_feature_of_day_d_plus_1_is_caught_by_known_answer(w):
    (pr, X, y, *_), g = w
    m = mutant("fit", ('m = pr[["date", "ticker"]].merge(g, on=["date", "ticker"], how="left")',
                       'm = pr[["date", "ticker"]].merge(g.assign(date=g["date"] - pd.Timedelta(days=1)), on=["date", "ticker"], how="left")'), tag="d_plus_1")

    def chk(mod):
        assert np.array_equal(mod.attach(pr, X, COLS, ("g5",), g)[1][:, -1], expected_extra(pr, g, ("g5",))[:, 0], equal_nan=True)

    assert not caught(chk, F) and caught(chk, m)


def test_attach_refuses_duplicate_keys(w):
    (pr, X, y, *_), g = w
    with pytest.raises(AssertionError):
        F.attach(pr, X, COLS, ("g5",), pd.concat([g, g.iloc[:1]], ignore_index=True))


def test_mutation_embargo_by_pair_date_instead_of_tplus_caught_n228(w):
    cfg = S.Cfg("all", ("g5",), False, S.SEEDS)
    m = mutant("fit", (ES1, "fit(Xs[np.flatnonzero((pr['date'] <= cut2).to_numpy())], y[np.flatnonzero((pr['date'] <= cut2).to_numpy())], eval_set=[(Xs[es], y[es])]"), tag="emb_date")
    assert caught(check, m, w, cfg) and not caught(check, F, w, cfg)


def test_mutation_es_block_in_training_caught_n99(w):
    cfg = S.Cfg("all", ("g22",), False, S.SEEDS)
    m = mutant("fit", (ES1, "fit(Xs[np.union1d(fit, es)], y[np.union1d(fit, es)], eval_set=[(Xs[es], y[es])]"), tag="esblock")
    assert caught(check, m, w, cfg) and not caught(check, F, w, cfg)


def test_mutations_refit_year_y_dropped_last_pairs_and_wrong_tree_count_caught(w):
    cfg = S.Cfg("all", ("g5",), True, S.SEEDS)
    fin = ".fit(Xs[ref], y[ref])"
    ms = {"yearY": (fin, ".fit(Xs[np.flatnonzero((pr['date'].dt.year <= Y).to_numpy())], y[np.flatnonzero((pr['date'].dt.year <= Y).to_numpy())])"),
          "no_last": (fin, ".fit(Xs[ref[:-252]], y[ref[:-252]])"), "trees": ("max(1, bi))).fit(", "max(1, bi) + 1)).fit(")}
    assert not caught(check, F, w, cfg)
    for tag, rep in ms.items():
        assert caught(check, mutant("fit", rep, tag=tag), w, cfg), tag


def test_refit_differs_from_first_model_and_es_forecast_is_first_model(w):
    cfg_es, cfg_tr = S.Cfg("own", (), False, S.SEEDS), S.Cfg("own", (), True, S.SEEDS)
    a, b = step(F, w, cfg_es)[0], step(F, w, cfg_tr)[0]
    assert not np.array_equal(a["test"]["f"].to_numpy(), b["test"]["f"].to_numpy()) and np.array_equal(a["es"]["f_es"].to_numpy(), b["es"]["f_es"].to_numpy())
    assert b["meta"]["n_ref"] > b["meta"]["n_fit"] and b["meta"]["n_trees"] == max(1, b["meta"]["best_iteration"])


def test_nest_without_extra_equals_base_step_bitwise_and_extra_changes_forecast(w):
    (pr, X, y, *_), g = w
    base = f12.fit_step(pr, X, y, Y, spec1(), SEED, S12.Cfg(1, "all", S.SEEDS), COLS)
    nest = F.fit_step(pr, X, y, Y, spec1(), SEED, S.Cfg("all", (), False, S.SEEDS), COLS)
    assert np.array_equal(base["test"]["f"].to_numpy(), nest["test"]["f"].to_numpy()) and np.array_equal(base["es"]["f_es"].to_numpy(), nest["es"]["f_es"].to_numpy())
    assert not np.array_equal(base["test"]["f"].to_numpy(), step(F, w, S.Cfg("all", ("g5",), False, S.SEEDS))[0]["test"]["f"].to_numpy())


@pytest.mark.parametrize("extra", [("g5",), ("g22",), ("g5", "g22")])
def test_forecast_of_year_does_not_see_g_after_year_and_is_sensitive_inside(w, extra):
    mat, g = w
    cfg = S.Cfg("all", extra, False, S.SEEDS)
    f0 = F.forecast(cfg, SEED, "dev", years=(Y,), mat=mat, g=g)[0]["f"].to_numpy()

    def f_with(mask):
        gg = g.copy()
        for c in extra:
            gg[c] = np.where(mask(gg["date"]), gg[c] + 5.0, gg[c])
        return F.forecast(cfg, SEED, "dev", years=(Y,), mat=mat, g=gg)[0]["f"].to_numpy()

    assert np.array_equal(f0, f_with(lambda d: d >= f"{Y + 1}-01-01")), "g после года Y видно в прогнозе года Y"
    assert not np.array_equal(f0, f_with(lambda d: d.dt.year == Y)), "g года Y не влияет на прогноз года Y (проверка чувствительности)"


def test_control_k2_permutes_only_extra_or_set_columns_within_ticker(w):
    (pr, X, y, *_), g = w
    _, X2, _ = F.attach(pr, X, COLS, ("g5",), g, perm=SEED)
    _, X1, _ = F.attach(pr, X, COLS, ("g5",), g)
    assert np.array_equal(X2[:, :len(COLS)], X) and not np.array_equal(X2[:, -1], X1[:, -1], equal_nan=True)
    for t in pr["ticker"].unique():
        ix = (pr["ticker"] == t).to_numpy()
        assert np.array_equal(np.sort(X2[ix, -1]), np.sort(X1[ix, -1]), equal_nan=True)
    cfg = S.Cfg("own", (), False, S.SEEDS)
    p = F.forecast(cfg, SEED, "dev", years=(Y,), mat=w[0], perm=SEED)[0]["f"].to_numpy()
    assert not np.array_equal(p, F.forecast(cfg, SEED, "dev", years=(Y,), mat=w[0])[0]["f"].to_numpy())


def test_steps_assertions_refuse_wide_fit_and_year_y_pairs(w, monkeypatch):
    real = eng.make_split
    cfg = S.Cfg("all", ("g5",), False, S.SEEDS)
    monkeypatch.setattr(eng, "make_split", lambda pr, y, sp: (pr.index[pr["date"].dt.year <= y - 1].to_numpy(),) + tuple(real(pr, y, sp)[1:]))
    with pytest.raises(AssertionError):
        F.forecast(cfg, SEED, "dev", years=(Y,), mat=w[0], g=w[1])
    monkeypatch.setattr(eng, "make_split", lambda pr, y, sp: (lambda f, e, t, r: (f, f[:5], t, r))(*real(pr, y, sp)))
    with pytest.raises(AssertionError):
        F.forecast(cfg, SEED, "dev", years=(Y,), mat=w[0], g=w[1])
