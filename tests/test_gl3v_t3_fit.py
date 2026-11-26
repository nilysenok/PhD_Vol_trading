"""T3-T: dart без ES (S0), best_iteration от блока ES, дообучение n = best_iteration, QLIKE-метрика ES, PIT прогноза,
S1a(eng) = S1a(core) побитно. Настоящий LightGBM, 1 поток, маленькие данные (`patch_params`)."""
from __future__ import annotations

import math

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from tests.gl3v_t3_helpers import caught, mutant, patch_params, real, shuffle_targets, world

E, C, S = real("eng"), real("core"), real("stage")
H, Y = 5, 2019


def test_s0_spec_is_dart_one_seed_and_s1a_is_gbdt():
    op, seeds, rule, solo, _ = S.CFGS["S0"]
    assert op(E.mk())["boost"] == "dart" and seeds == (42,) and rule is None
    assert S.CFGS["S1a"][0](E.mk())["boost"] == "gbdt" and S.CFGS["S1a"][1] == (42, 43, 44)
    assert C.make_params(1, "dart", 7)["boosting_type"] == "dart" and C.make_params(1, "gbdt", 7)["boosting_type"] == "gbdt"


def test_dart_builds_all_trees_es_has_no_effect(monkeypatch):
    patch_params(monkeypatch, n=40)
    m = E.fit_one(*world(H, signal=1.0)[:3], Y, E.mk(boost="dart"), H, 42)["meta"]
    assert m["n_trees"] == 40 and m["best_iteration"] == 0, "dart: ES не должна сработать (MT3-06)"
    assert any("dart" in x.lower() for x in m["warnings"]), f"предупреждение библиотеки о dart не записано: {m['warnings']}"


def test_gbdt_stops_early_on_noise_known_minimum(monkeypatch):
    """Чистый шум: минимум ES-ошибки у первого дерева; gbdt остановлен задолго до потолка (в отличие от dart)."""
    patch_params(monkeypatch, n=300)
    m = E.fit_one(*world(H, signal=0.0)[:3], Y, E.mk(boost="gbdt"), H, 42)["meta"]
    assert 0 < m["best_iteration"] <= 3 and m["n_trees"] == m["best_iteration"] < 300, m
    assert not m["warnings"]


def _bi(mod, w, **kw):
    return mod.fit_one(*w[:3], Y, mod.mk(**kw), H, 42)["meta"]["best_iteration"]


def check_bi_from_es(mod, monkeypatch):
    """best_iteration обязан зависеть от блока ES (год Y−1) и не зависеть от целей теста (год Y)."""
    w = world(H, signal=1.0)
    yr = w[0]["date"].dt.year
    base = _bi(mod, w)
    assert base > 1
    assert _bi(mod, shuffle_targets(w, yr == Y)) == base, "best_iteration зависит от целей теста (ES по тесту)"
    assert _bi(mod, shuffle_targets(w, yr == Y - 1)) != base, "best_iteration не зависит от блока ES"


def test_best_iteration_from_es_block_not_test(monkeypatch):
    patch_params(monkeypatch, n=300)
    check_bi_from_es(E, monkeypatch)


def test_mutant_es_on_test_caught(monkeypatch):
    patch_params(monkeypatch, n=300)
    mod = mutant("eng", ("eval_set=[(X[es], y[es])]", "eval_set=[(X[test], y[test])]"), tag="es_on_test")
    assert caught(check_bi_from_es, mod, monkeypatch)


def test_forecast_pit_future_does_not_change_past(monkeypatch):
    """MT3-14: цели года ≥ Y (D) и пары с t⁺ ≥ 1.1.Y (P) не влияют на прогноз теста года Y; X теста — единственный вход."""
    patch_params(monkeypatch, n=40)
    w = world(H)
    pr = w[0]
    for kind, mask in (("D", pr["date"].dt.year >= Y), ("P", pr["tp"] >= pd.Timestamp(Y, 1, 1))):
        spec = E.mk(split=kind)
        a = E.fit_one(*w[:3], Y, spec, H, 42)["test"]["f"].to_numpy()
        b = E.fit_one(*shuffle_targets(w, mask)[:3], Y, spec, H, 42)["test"]["f"].to_numpy()
        assert np.array_equal(a, b), f"{kind}: будущее меняет прогноз"
    mut = mutant("eng", ("fit, es = st.train, st.val", "fit, es = pr.index[pr['date'].dt.year <= Y].to_numpy(), st.val"), tag="fit_with_Y")
    spec = mut.mk()
    a = mut.fit_one(*w[:3], Y, spec, H, 42)["test"]["f"].to_numpy()
    b = mut.fit_one(*shuffle_targets(w, pr["date"].dt.year >= Y)[:3], Y, spec, H, 42)["test"]["f"].to_numpy()
    assert not np.array_equal(a, b), "мутант (год Y в fit) должен ловиться подменой целей"


def test_refit_n_equals_best_iteration_and_pairs_to_end_of_Y_minus_1(monkeypatch):
    patch_params(monkeypatch, n=300)
    rec = []

    class Spy(lgb.LGBMRegressor):
        def fit(self, X, y, **kw):
            rec.append((self.n_estimators, len(X), "eval_set" in kw))
            return super().fit(X, y, **kw)

    monkeypatch.setattr(lgb, "LGBMRegressor", Spy)
    w = world(H)
    pr = w[0]
    n_ref = int((pr["tp"] <= pd.Timestamp(Y - 1, 12, 31)).sum())
    for refit in (1.0, 1.1):
        rec.clear()
        m = E.fit_one(*w[:3], Y, E.mk(split="P", refit=refit), H, 42)["meta"]
        bi = m["best_iteration"]
        n_exp = max(1, math.ceil(refit * bi - 1e-9))
        assert m["refit_n"] == n_exp and len(rec) == 2
        assert rec[1] == (n_exp, n_ref, False), f"refit {refit}: {rec[1]} вместо {(n_exp, n_ref, False)} (MT3-09)"
        assert rec[0][2], "первое обучение — с ES"


def test_mutant_refit_with_ceiling_caught(monkeypatch):
    patch_params(monkeypatch, n=300)
    mod = mutant("eng", ("p2 = _params(spec, h, seed, Y, n)", "p2 = _params(spec, h, seed, Y)"), tag="refit_ceiling")
    w = world(H)
    m = mod.fit_one(*w[:3], Y, mod.mk(split="P", refit=1.0), H, 42)["meta"]
    assert m["refit_n"] != 300 and m["best_iteration"] != 300  # n в meta — рассчитанное; проверка — через число деревьев ниже
    rec = []

    class Spy(lgb.LGBMRegressor):
        def fit(self, X, y, **kw):
            rec.append(self.n_estimators)
            return super().fit(X, y, **kw)

    monkeypatch.setattr(lgb, "LGBMRegressor", Spy)
    mod.fit_one(*w[:3], Y, mod.mk(split="P", refit=1.0), H, 42)
    assert rec[1] == 300 != m["refit_n"], "мутант: дообучение на потолке — различимо числом деревьев"


def test_es_residuals_come_from_model_without_refit(monkeypatch):
    """MT3-08: f_es — прогноз модели без дообучения (иначе остатки K в выборке)."""
    patch_params(monkeypatch, n=300)
    w = world(H)

    def check(mod):
        a = mod.fit_one(*w[:3], Y, mod.mk(split="P"), H, 42)
        b = mod.fit_one(*w[:3], Y, mod.mk(split="P", refit=1.0), H, 42)
        assert np.array_equal(a["es"]["f_es"].to_numpy(), b["es"]["f_es"].to_numpy()), "ES-прогноз зависит от дообучения"
        assert not np.array_equal(a["test"]["f"].to_numpy(), b["test"]["f"].to_numpy())

    check(E)
    mod = mutant("eng", ('f_te, extra["refit_n"] = _pred(m2, X, test), n', 'f_te, extra["refit_n"] = _pred(m2, X, test), n\n        f_es = _pred(m2, X, es)'),
                 tag="es_after_refit")
    assert caught(check, mod)


def test_qlike_eval_known_answer_and_sign():
    name, v, hib = E.qlike_eval(np.log([2.0]), np.log([1.0]))  # r = 2: 2 − ln 2 − 1
    assert name == "qlike" and hib is False and v == pytest.approx(1 - math.log(2), abs=1e-12)
    assert E.qlike_eval(np.log([0.5]), np.log([1.0]))[1] == pytest.approx(0.5 + math.log(2) - 1, abs=1e-12)
    assert E.qlike_eval(np.zeros(3), np.zeros(3))[1] == 0.0
    mutants = {"sign": ("np.mean(np.exp(d) - d - 1.0)", "np.mean(np.exp(-d) - d - 1.0)"),
               "no_exp": ("np.mean(np.exp(d) - d - 1.0)", "np.mean(d - 1.0)"),
               "higher_better": ("float(np.mean(np.exp(d) - d - 1.0)), False", "float(np.mean(np.exp(d) - d - 1.0)), True")}
    for tag, rep in mutants.items():
        mod = mutant("eng", rep, tag=f"qlike_{tag}")
        assert caught(lambda: _chk_q(mod)), tag


def _chk_q(mod):
    n, v, hib = mod.qlike_eval(np.log([2.0]), np.log([1.0]))
    assert v == pytest.approx(1 - math.log(2), abs=1e-12) and hib is False


def test_s1b_qlike_es_picks_minimum_not_maximum(monkeypatch):
    patch_params(monkeypatch, n=300)
    w = world(H)
    m = E.fit_one(*w[:3], Y, E.mk(metric="qlike"), H, 42)["meta"]
    assert 0 < m["best_iteration"] < 300
    mod = mutant("eng", ("float(np.mean(np.exp(d) - d - 1.0)), False", "float(np.mean(np.exp(d) - d - 1.0)), True"), tag="s1b_hib")
    assert mod.fit_one(*w[:3], Y, mod.mk(metric="qlike"), H, 42)["meta"]["best_iteration"] != m["best_iteration"]


def test_engine_s1a_and_s0_equal_core_bitwise(monkeypatch):
    """Утверждение stage.py: S1a eng побитно равен прежнему core (D-деление); то же для S0 (dart)."""
    patch_params(monkeypatch, n=40)
    w = world(H)
    monkeypatch.setattr(C, "prepare", lambda h: w)
    monkeypatch.setattr(E, "matrix", lambda h, feat: w)
    for boost in ("gbdt", "dart"):
        a = C.run_config("x", H, boost, 42, years=(2019, 2020), save=False)["fc"]
        b = E.run("x", E.mk(boost=boost), H, 42, years=(2019, 2020), save=False)["fc"]
        assert np.array_equal(a["f"].to_numpy(), b["f"].to_numpy()) and (a["date"].to_numpy() == b["date"].to_numpy()).all()


def test_config_problems_dead_bagging_and_lhs_points_are_consistent():
    """MT3-05: subsample < 1 при subsample_freq = 0 — мёртвый параметр; точки S4 всегда с bagging_freq = 1."""
    s4 = real("s4")
    assert C.config_problems({"subsample": 0.9}) and C.config_problems({"subsample": 0.9, "subsample_freq": 0})
    assert not C.config_problems({"subsample": 0.9, "subsample_freq": 1}) and not C.config_problems({"subsample": 1.0})
    assert C.config_problems(C.make_params(1, "gbdt", 42)), "json диссертации: бэггинг мёртвый (карточка, разд. 1.1 п. 3)"
    for v in ("S4a", "S4s"):
        for hp in s4.lhs(v):
            assert not C.config_problems({**C.make_params(1, "gbdt", 42), **hp}), (v, hp)
    mod = mutant("s4", ('p["subsample_freq"] = 1', 'p["subsample_freq"] = 0'), tag="lhs_freq0")
    assert caught(lambda: [_no_prob(C, hp) for hp in mod.lhs("S4a")])


def _no_prob(C, hp):
    assert not C.config_problems({**C.make_params(1, "gbdt", 42), **hp})
