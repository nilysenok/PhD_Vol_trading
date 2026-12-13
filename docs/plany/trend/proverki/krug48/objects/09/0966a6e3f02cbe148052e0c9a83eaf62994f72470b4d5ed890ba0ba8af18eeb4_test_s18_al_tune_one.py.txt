"""AL-TUNE-T, тестировщик: мера e в `al_tune.one` и мутанты AL-M17, AL-M5 (S_AL_SPEC разд. 5.4, 8; GATES_AL N.G1, N.G3).
`one` вызван без обучения: `al_world.ctx` отдаёт название ряда, `al_rule.walk2` — построенные таблицы (старая и новая процедуры; ряды AM, AMT) с заранее известными F и F_fr, `n1_check` — пусто.
Ответ считается здесь независимо: e_o = mean_{активные}[F*/F − ln(F*/F) − 1] против F* ТОГО ЖЕ сценария (не против Y), на уровне F (не F_fr); Q = mean ℓ(Y, F). Контроль силы (№ 184): F, F_fr, F*(mem), F*(int),
F*(null), Y различаются, маска активных не полна — любая из подмен меняет число. Мутанты (копии модуля в tmp, `H.mutant`): против Y; против F* «mem» при сценарии int/null; F_fr вместо F; без маски активных;
проверочный набор вместо настроечного (шпион `iv_syn.noise` видит иной сид). Реальная RV не читается, ничего не пишется (класс № 145)."""
import ast

import numpy as np
import pandas as pd
import pytest

import test_s18_al_h as H
import test_s18_al_tune_h as TH

N = 2198
_c: dict = {}


@pytest.fixture(scope="module", autouse=True)
def _env():
    yield
    TH.reset()


def frames(kind: str, fs: np.ndarray) -> dict:
    i, k = np.arange(N), 0.0 if kind == "AM" else 0.9
    act = i < 1700
    out = {}
    for proc, a in (("old", 0.15), ("new", 0.08)):
        F = np.exp(0.9 * np.log(fs) + 0.12) * (1.0 + a * np.sin(i / 7.0 + k + (0.5 if proc == "new" else 0.0)))
        out[proc] = pd.DataFrame(dict(active=act, refit_R=i // 22, tie=(i % 5 == 0) & act, lam=0.01, gam_c=0.5, gam_p=0.4, F=F, F_fr=F * 1.3 * (1.0 + 0.05 * np.cos(i / 3.0))))
    return out


def stub(monkeypatch, mod, scen: str):
    from models_v2.s18 import al_rule, al_world
    fs = np.exp(al_world.lnF_star(scen))
    monkeypatch.setattr(al_world, "ctx", lambda kind, y: kind)
    monkeypatch.setattr(al_rule, "walk2", lambda kind: frames(kind, fs))
    monkeypatch.setattr(mod, "n1_check", lambda o, n: ([], 1, 0, 0))
    return fs


def expect(scen: str, r: int) -> dict:
    from models_v2.s18 import al_world
    fs, y = np.exp(al_world.lnF_star(scen)), al_world.y_of(scen, "tune", r)
    out = {}
    for kind in TH.KINDS:
        for proc, df in frames(kind, fs).items():
            m = df["active"].to_numpy(bool)
            out["e.%s.%s" % (kind, proc)] = float(TH.ell_ref(fs[m], df["F"].to_numpy()[m]).mean())
            out["efr.%s.%s" % (kind, proc)] = float(TH.ell_ref(fs[m], df["F_fr"].to_numpy()[m]).mean())
            out["q.%s.%s" % (kind, proc)] = float(TH.ell_ref(y[m], df["F"].to_numpy()[m]).mean())
    return out


def holds(mod, monkeypatch, scen: str, r: int = 3):
    stub(monkeypatch, mod, scen)
    got = mod.one((scen, r))["f"]
    for k, v in expect(scen, r).items():
        assert got[k] == pytest.approx(v, rel=1e-10, abs=0), (scen, k)


@pytest.mark.parametrize("scen", ["mem", "int", "null"])
def test_e_efr_q_equal_independent_formula_for_each_scenario(monkeypatch, scen):
    holds(TH.T(), monkeypatch, scen)


def test_control_of_strength_measures_and_scenarios_differ():
    from models_v2.s18 import al_world
    a, b, c = (np.exp(al_world.lnF_star(s)) for s in TH.SCENS)
    assert not (np.allclose(a, b) or np.allclose(b, c) or np.allclose(a, c))
    e = {s: expect(s, 3) for s in TH.SCENS}
    assert len({round(e[s]["e.AM.new"], 12) for s in TH.SCENS}) == 3 and e["mem"]["e.AM.new"] != e["mem"]["efr.AM.new"] != e["mem"]["q.AM.new"]


def test_one_returns_scen_r_bad_and_only_the_tune_seed(monkeypatch):
    from models_v2.s18 import iv_syn
    stub(monkeypatch, TH.T(), "int")
    seen, orig = [], iv_syn.noise
    monkeypatch.setattr(iv_syn, "noise", lambda rng, n, kind="cal": (seen.append([int(v) for v in rng.bit_generator.seed_seq.entropy]), orig(rng, n, kind))[1])
    o = TH.T().one(("int", 5))
    assert (o["scen"], o["r"], o["bad"]) == ("int", 5, [])
    assert seen == [[20261114, 270, 1, 5]]


M17 = [("against Y", [("RL.ell(fs[m], np.log(df[col].to_numpy())[m])", "RL.ell(y[m], np.log(df[col].to_numpy())[m])", 1)], "mem"),
       ("F* of mem in any scenario", [("fs, f, bad = np.exp(AW.lnF_star(scen)), {}, []", 'fs, f, bad = np.exp(AW.lnF_star("mem")), {}, []', 1)], "int"),
       ("no active mask", [('m = df["active"].to_numpy(bool)', "m = np.ones(len(df), bool)", 1)], "mem")]


@pytest.mark.parametrize("name,edits,scen", M17, ids=["vs_Y", "other_scenario", "no_mask"])
def test_m17_mutants_are_caught(monkeypatch, tmp_path, name, edits, scen):
    with H.mutant("tune", edits, tmp_path) as m:
        with pytest.raises(AssertionError):
            holds(m, monkeypatch, scen)


def test_m17_f_fr_instead_of_f_is_caught(monkeypatch, tmp_path):
    old = 'for nm_, col in (("e", "F"), ("efr", "F_fr")):'
    with H.mutant("tune", [(old, 'for nm_, col in (("e", "F_fr"), ("efr", "F")):', 1)], tmp_path) as m:
        with pytest.raises(AssertionError):
            holds(m, monkeypatch, "mem")


def test_m5_validation_set_seed_instead_of_tune_is_caught_by_spy(monkeypatch, tmp_path):
    def seen_seeds(mod):
        from models_v2.s18 import iv_syn
        seen, orig = [], iv_syn.noise
        stub(monkeypatch, mod, "mem")
        monkeypatch.setattr(iv_syn, "noise", lambda rng, n, kind="cal": (seen.append([int(v) for v in rng.bit_generator.seed_seq.entropy]), orig(rng, n, kind))[1])
        mod.one(("mem", 2))
        return seen
    assert seen_seeds(TH.T()) == [[20261114, 270, 1, 2]]
    with H.mutant("tune", [('AW.y_of(scen, "tune", r)', 'AW.y_of(scen, "valid", r)', 1)], tmp_path) as m:
        assert seen_seeds(m) == [[20261114, 270, 2, 2]]


def refs_valid(src: str) -> bool:
    tree = ast.parse(src)
    names = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)} | {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    return bool(names & {"valid", "SEEDS"})


def test_ast_al_tune_does_not_reference_validation_set_and_scanner_catches_mutants():
    src = H.source("tune")
    assert not refs_valid(src)
    assert refs_valid(src.replace('AW.y_of(scen, "tune", r)', 'AW.y_of(scen, "valid", r)'))
    assert refs_valid(src.replace("AW.y_of(scen, ", "AW.y_of(scen, AW.SEEDS[1] and ").replace('"tune"', "AW.SEEDS"))
