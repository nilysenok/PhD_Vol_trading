"""T3-T: S4 (переподбор HP внутри шага): внутренние фолды без года Y и 2022+ (MT3-10), PIT выбора, LHS-сетка известным
ответом, S4b — медиана выборов шагов < Y (MT3-11), регистрация поиска. Реальные HP/ряды не читаются (синтетика, tmp)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import qmc

from tests.gl3v_t3_helpers import caught, mutant, patch_params, real, reg_ids, reg_shim, shuffle_targets, use_world, world

E, S, S4 = real("eng"), real("stage"), real("s4")
H = 5


def _setup(monkeypatch, w, kind=None):
    patch_params(monkeypatch, n=25)
    use_world(monkeypatch, E, w)
    monkeypatch.setattr(S, "chain_get", lambda h: {"spec": E.mk(), "base_cfg": S.S1A, "k": kind, "accepted": []})


def _search(mod, Y, w, monkeypatch, spy=None):
    _setup(monkeypatch, w)
    if spy is not None:
        orig = E.fit_one
        monkeypatch.setattr(E, "fit_one", lambda pr, X, y, V, *a, **k: (spy.append(V), orig(pr, X, y, V, *a, **k))[1])
    return mod.search(H, "S4a", Y, n=4, save=False)


def check_pit_and_folds(mod, monkeypatch):
    """Фолды V ∈ {Y−1, Y−2}; пары с t⁺ ≥ 1.1.Y (в том числе весь год Y и 2022+) не влияют на выбор HP."""
    w = world(H)
    pr = w[0]
    for Y in (2018, 2019, 2021):
        spy = []
        a = _search(mod, Y, w, monkeypatch, spy)
        want = {2018: {2017}, 2019: {2018, 2017}, 2021: {2020, 2019}}[Y]
        assert set(spy) == want, f"Y={Y}: фолды {sorted(set(spy))} вместо {sorted(want)}"
        assert a["folds"] == sorted(want, reverse=True)
        b = _search(mod, Y, shuffle_targets(w, pr["tp"] >= pd.Timestamp(Y, 1, 1)), monkeypatch)
        assert a["winner"] == b["winner"] and a["winner_crit"] == b["winner_crit"], f"Y={Y}: будущее (t⁺ ≥ 1.1.Y) меняет выбор HP"
        assert np.array_equal(a["round1_qlike"], b["round1_qlike"])
    return True


def test_s4_folds_and_pit_honest(monkeypatch):
    assert check_pit_and_folds(S4, monkeypatch)


S4_MUT = {
    "score_without_tp_mask": ('(pr.loc[te.index, "tp"] <= pd.Timestamp(Y - 1, 12, 31)).to_numpy()', "np.ones(len(te), bool)"),
    "folds_include_Y": ("for V in (Y - 1, Y - 2) if V >= 2017", "for V in (Y, Y - 1) if V >= 2017"),
    "single_fold_Y_minus_1_shifted": ("for V in (Y - 1, Y - 2) if V >= 2017", "for V in (Y + 1, Y) if V >= 2017"),
}


@pytest.mark.parametrize("tag", sorted(S4_MUT))
def test_s4_mutant_caught(tag, monkeypatch):
    mod = mutant("s4", S4_MUT[tag], tag=tag)
    assert caught(check_pit_and_folds, mod, monkeypatch), f"мутант {tag} не пойман"


def test_s4_year2021_never_reads_2021_pairs_for_fit(monkeypatch):
    """Y = 2021 (последний dev-шаг): ни один fit/ES внутреннего фолда не содержит год 2021 и t⁺ ≥ 1.1.2021 (граница dev)."""
    w = world(H)
    seen = []
    orig = E.make_split

    def spy(pr, V, spec):
        fit, es, test, ref = orig(pr, V, spec)
        seen.append((V, pr.loc[fit, "date"].max(), pr.loc[es, "date"].max(), pr.loc[es, "tp"].max()))
        return fit, es, test, ref

    monkeypatch.setattr(E, "make_split", spy)
    _search(S4, 2021, w, monkeypatch)
    assert seen and all(f < pd.Timestamp(2021, 1, 1) and e < pd.Timestamp(2021, 1, 1) for _, f, e, _ in seen)
    assert all(V <= 2020 for V, *_ in seen)


def test_lhs_grid_known_answer():
    for var, n, d in (("S4a", 100, 7), ("S4s", 60, 7)):
        pts = S4.lhs(var)
        assert len(pts) == n == S4.N_LHS[var] and pts == S4.lhs(var), "сетка не воспроизводима (seed 42)"
        u = qmc.LatinHypercube(d=d, seed=42).random(n)
        ax = S4.AXES[var]
        for j, (k, (lo, hi, sc, isint)) in enumerate(ax.items()):
            v = np.array([p[k] for p in pts], float)
            assert v.min() >= (lo - 0.5 if isint else lo) and v.max() <= (hi + 0.5 if isint else hi), (var, k)
            x0 = np.exp(np.log(lo) + u[0, j] * (np.log(hi) - np.log(lo))) if sc == "log" else lo + u[0, j] * (hi - lo)
            assert pts[0][k] == (int(round(x0)) if isint else pytest.approx(x0)), (var, k)
            assert len(set(np.floor(u[:, j] * n))) == n, "не латинский гиперкуб"
        assert all(p["subsample_freq"] == 1 for p in pts)
    assert S4.KEEP == {"S4a": 25, "S4s": 15}
    for mut_tag, rep in {"seed": ("seed=42", "seed=43"), "log_to_lin": ('sc == "log"', 'sc == "lin"')}.items():
        m = mutant("s4", rep, tag=f"lhs_{mut_tag}")
        assert m.lhs("S4a") != S4.lhs("S4a")


def test_crit_known_answer():
    assert S4.crit([1.0, 3.0]) == pytest.approx(2.0 + 0.25 * 1.0) and S4.crit([2.0, 2.0]) == 2.0
    assert S4.crit([1.0, 2.0, 6.0]) == pytest.approx(3.0 + 0.25 * 3.0)
    m = mutant("s4", ("a.mean() + 0.25 * (a.max() - a.mean())", "a.mean() + 0.5 * (a.max() - a.mean())"), tag="crit_025")
    assert caught(lambda: _crit(m))


def _crit(m):
    assert m.crit([1.0, 3.0]) == pytest.approx(2.25)


def _write_choices(doc, h=1):
    hp = lambda nl, mc, lr, ff, ss, rl: {"num_leaves": nl, "min_child_samples": mc, "learning_rate": lr, "colsample_bytree": ff,
                                         "subsample": ss, "reg_alpha": 0.1, "reg_lambda": rl, "subsample_freq": 1}
    wins = {2018: hp(10, 10, 0.02, 0.5, 0.5, 1.0), 2019: hp(40, 40, 0.08, 0.9, 0.9, 4.0), 2020: hp(90, 20, 0.04, 0.7, 0.7, 2.0),
            2021: hp(5, 200, 0.2, 0.4, 0.6, 0.1)}
    for Y, w in wins.items():
        (doc / f"S4_h{h}_S4a_Y{Y}.json").write_text(json.dumps({"winner": w}))
    return wins


def check_s4b(mod, doc):
    mod.stage.DOC = doc
    wins = _write_choices(doc)
    ch = mod.choices(1, "S4b")
    assert ch[2018] == wins[2018], "Y = 2018: выбор S4a"
    assert ch[2019] == pytest.approx(wins[2018]), "Y = 2019: медиана одного выбора (шага 2018)"
    # 2020 — медиана {2018, 2019}: лог-шкала num_leaves → √(10·40) = 20; линейная ff → (0,5 + 0,9)/2 = 0,7
    assert ch[2020]["num_leaves"] == 20 and ch[2020]["colsample_bytree"] == pytest.approx(0.7) and ch[2020]["learning_rate"] == pytest.approx(np.sqrt(0.02 * 0.08))
    assert ch[2021]["num_leaves"] == 40 and ch[2021]["min_child_samples"] == 20 and ch[2021]["colsample_bytree"] == pytest.approx(0.7)
    assert ch[2021]["subsample_freq"] == 1 and isinstance(ch[2021]["num_leaves"], int)
    _write_choices(doc)
    (doc / "S4_h1_S4a_Y2020.json").write_text(json.dumps({"winner": {**wins[2020], "num_leaves": 250, "colsample_bytree": 1.0}}))
    ch2 = mod.choices(1, "S4b")
    assert ch2[2018] == ch[2018] and ch2[2019] == ch[2019] and ch2[2020] == ch[2020], "S4b шага Y зависит от выбора шагов ≥ Y (MT3-11)"
    assert ch2[2021] != ch[2021], "S4b шага 2021 обязан учитывать выбор шага 2020"
    return True


def test_s4b_median_of_previous_steps(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "DOC", S.DOC)
    assert check_s4b(S4, tmp_path)
    muts = {"includes_current_step": ("med_hp([ch[v] for v in range(2018, Y)])", "med_hp([ch[v] for v in range(2018, Y + 1)])"),
            "colsample_log": ('("num_leaves", "min_child_samples", "learning_rate", "reg_alpha", "reg_lambda")',
                              '("num_leaves", "min_child_samples", "learning_rate", "reg_alpha", "reg_lambda", "colsample_bytree")'),
            "num_leaves_linear": ('("num_leaves", "min_child_samples", "learning_rate", "reg_alpha", "reg_lambda")',
                                  '("min_child_samples", "learning_rate", "reg_alpha", "reg_lambda")'),
            "mean_not_median": ("m = float(np.exp(np.median(np.log(v))))", "m = float(np.exp(np.mean(np.log(v))))")}
    for tag, rep in muts.items():
        d = tmp_path / tag
        d.mkdir()
        assert caught(check_s4b, mutant("s4", rep, tag=f"s4b_{tag}"), d), f"{tag} не пойман"


def test_search_registered_before_and_only_once(tmp_path, monkeypatch):
    shim, reg = reg_shim(tmp_path)
    monkeypatch.setattr(S, "reestr", shim)
    monkeypatch.setattr(S4, "reestr", shim)
    monkeypatch.setattr(S, "chain_get", lambda h: {"spec": E.mk(), "base_cfg": S.S1A, "k": None, "accepted": []})
    for _ in range(2):
        S4.register_search(1, "S4a")
    assert reg_ids(reg) == {"T3.S4a"} and len([r for r in shim.read() if r["kind"] == "reg"]) == 1
