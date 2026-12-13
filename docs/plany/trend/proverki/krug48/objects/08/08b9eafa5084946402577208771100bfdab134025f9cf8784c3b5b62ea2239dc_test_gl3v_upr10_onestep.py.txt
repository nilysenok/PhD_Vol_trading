"""UPR10 (Р11-TU10, Ж-325): настоящий `lad.one_step` на синтетике с известным ответом (без `fake_step`), границы решения, тип важности `gain`, записанное решение L8 h1.
Закрывает пробелы VERIFY_UPR10 п. 5: мутанты «мера деревья выпала из (43)», «аргументы сравнения переставлены», «важность split вместо gain». Тест не пишет в боевой реестр."""
from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.upr10 import evalr as E, gbm, lad, spec as S


def cmp(passed=True, tk=17, yr=5, crisis=0.0):
    return {"passed": passed, "loss_pct": 0.1, "upper90_pct": 0.3, "m17_cand": 0.5,
            "stab": {"tickers_ok": tk, "years_ok": yr, "n_tickers": 17, "n_years": 5}, "crisis": {S.GATE_WINDOW: crisis}}


@pytest.fixture
def step_env(monkeypatch):
    """Настоящий one_step; подменены только счёт (cand_dev), проверка регистрации, compare и запись в реестр."""
    rec: list = []
    calls: list = []
    monkeypatch.setattr(reestr, "register", lambda *a, **k: (_ for _ in ()).throw(AssertionError("боевой реестр")))
    monkeypatch.setattr(reestr, "record", lambda *a, **k: rec.append((a, k)))
    monkeypatch.setattr(lad, "need_registered", lambda cell, k: None)

    def setup(cx, compare=None):
        monkeypatch.setattr(lad, "cand_dev", lambda cell, k, ks: {"cfg": S.BASE[cell], "fin": "CAND", "cx": cx, "files": []})

        def cmpf(fin, ref, h):
            calls.append((fin, ref, h))
            return compare(fin, ref, h) if compare else cmp()
        monkeypatch.setattr(E, "compare", cmpf)
    return setup, calls, rec


BCX = {"kl": "KL0", "features": 100.0, "leaves": 100.0, "trees": 100.0, "fit_sec": 1.0, "pred_sec": 0.1}


def cx(features=100.0, leaves=100.0, trees=100.0):
    return {"features": features, "leaves": leaves, "trees": trees, "n_models": 5, "fit_sec": 0.5, "pred_sec": 0.1}


def test_one_step_known_answer_accept(step_env):
    setup, calls, rec = step_env
    setup(cx(features=50.0, leaves=80.0, trees=100.0))
    r = lad.one_step("LG1", "I117", ["I117"], "BASE", BCX)
    assert r["cuts_pct"] == {"features": 50.0, "leaves": pytest.approx(20.0), "trees": 0.0}  # знак: сокращение положительно (база − кандидат)
    assert r["verdict"]["accepted"] and r["m17_dev"] == 0.5 and len(rec) == 1
    assert calls == [("CAND", "BASE", 1)]  # (42): кандидат первым, база второй, h клетки


def test_one_step_compare_argument_order_decides_sign(step_env):
    """Мутант `compare(base, cand)`: потеря перевёрнута — эталон «кандидат хуже базы» обязан дать отказ (42)."""
    setup, calls, _ = step_env
    setup(cx(features=50.0), lambda fin, ref, h: cmp(passed=(fin == "CAND" and ref == "BASE")))
    assert lad.one_step("LG1", "I117", ["I117"], "BASE", BCX)["verdict"]["accepted"]
    setup(cx(features=50.0), lambda fin, ref, h: cmp(passed=(fin == "BASE" and ref == "CAND")))
    r = lad.one_step("LG1", "I117", ["I117"], "BASE", BCX)
    assert not r["verdict"]["accepted"] and any("(42)" in w for w in r["verdict"]["why"])


def test_one_step_trees_growth_rejects_and_mutant_measures_accepts(step_env, monkeypatch):
    """L8-подобный вход: листья −25 %, деревья +6 %. Честно — отказ по (43); мутант MEASURES без «trees» принял бы."""
    setup, _, _ = step_env
    setup(cx(leaves=75.0, trees=106.0))
    r = lad.one_step("LG1", "L8", ["L8"], "BASE", BCX)
    assert lad.MEASURES == ("features", "leaves", "trees")
    assert not r["verdict"]["accepted"] and any("сокращения" in w for w in r["verdict"]["why"])
    assert r["cuts_pct"]["trees"] == pytest.approx(-6.0)
    monkeypatch.setattr(lad, "MEASURES", ("features", "leaves"))
    assert lad.one_step("LG1", "L8", ["L8"], "BASE", BCX)["verdict"]["accepted"]  # доказывает, что тест различает мутанта


def test_one_step_cut_sign_mutant(step_env):
    """Мутант `cut_pct(base, new)`: кандидат с ростом листьев выглядел бы сокращением."""
    setup, _, _ = step_env
    setup(cx(leaves=125.0))
    r = lad.one_step("LG1", "L8", ["L8"], "BASE", BCX)
    assert r["cuts_pct"]["leaves"] == pytest.approx(-25.0) and not r["verdict"]["accepted"]


def test_one_step_ignores_time_and_foreign_keys(step_env):
    setup, _, _ = step_env
    c = cx(features=50.0)
    c["fit_sec"] = 99.0  # время — справочно, в (43) не входит
    setup(c)
    r = lad.one_step("LG1", "I117", ["I117"], "BASE", BCX)
    assert set(r["cuts_pct"]) == {"features", "leaves", "trees"} and r["verdict"]["accepted"]


# ---- границы -----------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kw, ok", [({"tk": 14}, True), ({"tk": 13}, False), ({"yr": 4}, True), ({"yr": 3}, False)])
def test_boundary_tickers_and_years(kw, ok):
    assert E.verdict(cmp(**kw), None, {"features": 25.0})["accepted"] is ok


@pytest.mark.parametrize("cuts, ok", [({"features": 10.0}, True), ({"features": 9.99}, False),
                                       ({"features": 30.0, "trees": -2.0}, True), ({"features": 30.0, "trees": -2.01}, False)])
def test_boundary_cut_exactly_10_and_growth_exactly_2(cuts, ok):
    assert E.verdict(cmp(), None, cuts)["accepted"] is ok


def test_boundary_constants():
    assert (S.MIN_TICKERS, S.MIN_YEARS, S.MIN_CUT_PCT, S.GROW_TOL_PCT) == (14, 4, 10.0, 2.0)


# ---- тип важности ------------------------------------------------------------------------------------------------------------------------------------------------
def _model():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1500, 4))
    X[:, 0] = (rng.random(1500) < 0.5).astype(float)
    y = 5.0 * X[:, 0] + 0.15 * X[:, 1] + rng.normal(scale=0.3, size=1500)
    return lgb.LGBMRegressor(n_estimators=15, num_leaves=15, learning_rate=0.3, n_jobs=2, verbose=-1, random_state=1).fit(X, y)


def test_importance_is_gain_and_ranks_differ_from_split():
    m = _model()
    gain = m.booster_.feature_importance(importance_type="gain")
    split = m.booster_.feature_importance(importance_type="split")
    assert int(np.argmax(gain)) == 0 and int(np.argmax(split)) != 0  # ранги различаются: сильный вход редко делит, шумные — часто
    np.testing.assert_array_equal(gbm.importance(m), gain)
    assert not np.array_equal(gbm.importance(m), split)
    assert list(gbm.top_k(gbm.importance(m), 1)) == [0]
    assert list(gbm.top_k(split, 1)) != [0]  # мутант split выбрал бы другой вход


def test_importance_requests_gain_type():
    seen = []

    class B:
        def feature_importance(self, importance_type="split"):
            seen.append(importance_type)
            return np.zeros(3)

    class M:
        booster_ = B()
    gbm.importance(M())
    assert seen == ["gain"]


# ---- записанное решение ------------------------------------------------------------------------------------------------------------------------------------------
def test_recorded_l8_h1_rejected_by_trees_measure():
    d = json.loads(lad.dec_path("LG1").read_text())
    s = next(x for x in d["steps"] if x["id"] == S.rid("LG1", "L8"))
    assert not s["verdict"]["accepted"] and len(s["verdict"]["why"]) == 1 and "сокращения" in s["verdict"]["why"][0]
    c = s["cuts_pct"]
    assert c["leaves"] >= S.MIN_CUT_PCT and c["trees"] < -S.GROW_TOL_PCT  # листья сократились, деревья выросли > 2 %
    assert not E.real_cut(c)
    assert E.real_cut({m: v for m, v in c.items() if m != "trees"})  # без меры «деревья» ступень была бы принята
    assert s["vs_base"]["stab"]["tickers_ok"] >= S.MIN_TICKERS and s["vs_base"]["stab"]["years_ok"] >= S.MIN_YEARS and s["vs_base"]["passed"]
    assert "trees" in s["cuts_pct"] and "trees" in lad.MEASURES
