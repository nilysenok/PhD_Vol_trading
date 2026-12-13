"""AL-SYN-T, тестировщик: повтор `al_syn.one` — мера e и путь прохода, мутанты AL-M17, AL-M14, AL-M5 (S_AL_SPEC разд. 5.4, 5.6, 8; GATES_AL Y.G2).
`one` вызван без обучения: `al_world.ctx` отдаёт метку (ряд, сумма Y), `al_rule.walk2` — построенные таблицы старой и новой процедур с заранее известными F и F_fr, `al_tune.n1_check` — пусто.
Ответ считается здесь независимо: e_o = mean_{активные}[F*/F − ln(F*/F) − 1] против F* ТОГО ЖЕ сценария (не против Y), на уровне F (не F_fr); q = mean ℓ(Y, F); qfr — на F_fr.
Контроль силы (№ 184): F, F_fr, F*(mem), F*(int), F*(null), Y различаются, маска активных не полна — любая подмена меняет число. Мутанты (копии модуля, `H.mutant`): против Y; против F* «mem» при другом сценарии;
F_fr вместо F; без маски активных; проверочный набор заменён настроечным; walk2 не вызывается (проход мимо `al_rule.walk2`). Реальная RV не читается, ничего не пишется (класс № 145)."""
import numpy as np
import pandas as pd
import pytest

import test_s18_al_h as H
import test_s18_al_syn_h as SH

N = 2198


@pytest.fixture(scope="module", autouse=True)
def _env():
    yield
    SH.reset()


def frames(label, scen):
    kind, ys = label
    i, k = np.arange(N), {"AM": 0.0, "AMT": 0.9, "AMP": 0.4}[kind]
    act = i < 1700
    out = {}
    for proc, a in (("old", 0.15), ("new", 0.08)):
        F = np.exp(0.12 + 0.2 * np.sin(i / 11.0)) * (1.0 + a * np.sin(i / 7.0 + k + (0.5 if proc == "new" else 0.0)) + 1e-3 * (ys % 7.0))
        out[proc] = pd.DataFrame(dict(active=act, refit_R=i // 22, tie=(i % 5 == 0) & act, lam=0.01, gam_c=0.5, gam_p=0.4, F=F, F_fr=F * 1.3 * (1.0 + 0.05 * np.cos(i / 3.0))))
    return out


def stub(monkeypatch, S, scen, calls=None):
    from models_v2.s18 import al_rule, al_tune, al_world
    al_world.world()                                    # кэш мира строится реальным ctx ДО подмены
    monkeypatch.setattr(al_world, "ctx", lambda kind, y: (kind, float(np.sum(y))))

    def walk2(label, positions=None):
        if calls is not None:
            calls.append(label[0])
        return frames(label, scen)
    monkeypatch.setattr(al_rule, "walk2", walk2)
    monkeypatch.setattr(al_tune, "n1_check", lambda o, n: ([], 1, 0, 0))


def expect(scen, r):
    from models_v2.s18 import al_world
    fs, y = np.exp(al_world.lnF_star(scen)), al_world.y_of(scen, "valid", r)
    out = {}
    for kind in SH.KINDS[scen]:
        for proc, df in frames((kind, float(np.sum(y))), scen).items():
            m = df["active"].to_numpy(bool)
            F, Ffr = df["F"].to_numpy()[m], df["F_fr"].to_numpy()[m]
            out.update({"e.%s.%s" % (kind, proc): SH.ell_ref(fs[m], F).mean(), "efr.%s.%s" % (kind, proc): SH.ell_ref(fs[m], Ffr).mean(),
                        "q.%s.%s" % (kind, proc): SH.ell_ref(y[m], F).mean(), "qfr.%s.%s" % (kind, proc): SH.ell_ref(y[m], Ffr).mean()})
    return out


def holds(S, monkeypatch, scen, r=3):
    stub(monkeypatch, S, scen)
    got = S.one((scen, r))["f"]
    for k, v in expect(scen, r).items():
        assert got[k] == pytest.approx(v, rel=1e-10, abs=0), (scen, k)


@pytest.mark.parametrize("scen", ["mem", "int", "null", "weak"])
def test_e_efr_q_qfr_equal_independent_formula_for_each_scenario(monkeypatch, scen):
    holds(SH.S(), monkeypatch, scen)


def test_kinds_per_scenario_weak_has_no_amp():
    S = SH.S()
    assert S.KINDS == SH.KINDS and S.SCENS == ("mem", "int", "null", "weak")


def test_control_of_strength_measures_and_scenarios_differ():
    e = {s: expect(s, 3) for s in ("mem", "int", "null")}
    assert len({round(e[s]["e.AM.new"], 12) for s in e}) == 3
    a = e["mem"]
    assert len({round(a[k], 12) for k in ("e.AM.new", "efr.AM.new", "q.AM.new", "qfr.AM.new")}) == 4
    assert a["e.AM.new"] != a["e.AM.old"] and a["e.AM.new"] != a["e.AMT.new"]


def test_one_uses_only_valid_seed_and_same_z_for_all_scenarios(monkeypatch):
    from models_v2.s18 import iv_syn
    S = SH.S()
    stub(monkeypatch, S, "int")
    seen, orig = [], iv_syn.noise

    def spy(rng, n, kind="cal"):
        bg = rng.bit_generator
        seen.append([int(v) for v in (getattr(bg, "seed_seq", None) or bg._seed_seq).entropy])
        return orig(rng, n, kind)
    monkeypatch.setattr(iv_syn, "noise", spy)
    o = S.one(("int", 5))
    assert seen == [[20261114, 270, 2, 5]] and (o["scen"], o["r"], o["bad"]) == ("int", 5, [])
    from models_v2.s18 import al_world
    y_mem, y_int = al_world.y_of("mem", "valid", 2), al_world.y_of("int", "valid", 2)
    assert np.allclose(y_mem / np.exp(al_world.lnF_star("mem")), y_int / np.exp(al_world.lnF_star("int")), rtol=1e-12)


@pytest.mark.parametrize("scen", ["mem", "int", "null", "weak"])
def test_one_calls_walk2_once_per_kind_and_nothing_else(monkeypatch, scen):
    """AL-M14: единственный путь прохода — `al_rule.walk2`, по разу на ряд; `fit_month` и `month2` мимо него не вызываются."""
    from models_v2.s18 import al_rule, r_walk
    S, calls = SH.S(), []
    stub(monkeypatch, S, scen, calls)
    for mod, name in ((r_walk, "fit_month"), (al_rule, "month2")):
        monkeypatch.setattr(mod, name, lambda *a, **k: (_ for _ in ()).throw(AssertionError("мимо walk2")))
    S.one((scen, 0))
    assert calls == list(SH.KINDS[scen])


MUT = [
    ("AL-M17 против Y", [("RL.ell((fs if vs_star else y)[m]", "RL.ell(y[m]", 1)], "mem"),
    ("AL-M17 против F* другого сценария", [("np.exp(AW.lnF_star(scen)) if fs is None", 'np.exp(AW.lnF_star("mem")) if fs is None', 1)], "int"),
    ("AL-M17 против F* «mem» у null", [("np.exp(AW.lnF_star(scen)) if fs is None", 'np.exp(AW.lnF_star("mem")) if fs is None', 1)], "null"),
    ("AL-M17 на F_fr вместо F", [('("e", "F", True)', '("e", "F_fr", True)', 1)], "mem"),
    ("без маски активных", [('m = df["active"].to_numpy(bool)', "m = np.ones(len(df), bool)", 1)], "mem"),
    ("AL-M5 проверочный набор → настроечный", [('AW.y_of(scen, "valid", r)', 'AW.y_of(scen, "tune", r)', 1)], "mem"),
]


@pytest.mark.parametrize("name,edits,scen", MUT, ids=[m[0] for m in MUT])
def test_mutation_of_measure_or_seed_is_caught(monkeypatch, tmp_path, name, edits, scen):
    with H.mutant("syn", edits, tmp_path) as S:
        with pytest.raises(AssertionError):
            holds(S, monkeypatch, scen)


def walk_count_ok(S, monkeypatch, scen="mem") -> bool:
    """Критерий AL-M14: `one` вызвал `al_rule.walk2` ровно по разу на ряд сценария и дошёл до результата."""
    calls = []
    stub(monkeypatch, S, scen, calls)
    try:
        S.one((scen, 0))
    except Exception:
        return False
    return calls == list(SH.KINDS[scen])


@pytest.mark.parametrize("name,new", [
    ("walk2 дважды на ряд", 'return {"old": AR.walk2(AW.ctx(kind, y))["old"], "new": AR.walk2(AW.ctx(kind, y))["new"]}'),
    ("проход мимо walk2 (таблицы собраны без него)", "return {'old': AR.RW.fit_month, 'new': AR.RW.fit_month}"),
    ("walk2 не вызван, таблицы из кэша", "return _CACHE[kind]")])
def test_mutation_m14_pass_not_via_walk2_is_caught(monkeypatch, tmp_path, name, new):
    assert walk_count_ok(SH.S(), monkeypatch), "честный код: счётчик должен давать «да» (контроль силы)"
    with H.mutant("syn", [("return AR.walk2(AW.ctx(kind, y))", new, 1)], tmp_path) as S:
        assert not walk_count_ok(S, monkeypatch), "мутант «%s» не пойман" % name


def test_metrics_known_answer_direct():
    """`metrics` на константах: F = F*·e^{0,1}: e = e^{−0,1} + 0,1 − 1; F_fr = F·e^{0,3}; q — против Y."""
    S = SH.S()
    n = N
    fs, y = np.full(n, 2.0), np.full(n, 3.7)
    ln = np.log(fs * np.exp(0.1))
    df = pd.DataFrame(dict(active=np.ones(n, bool), F=np.exp(ln), F_fr=np.exp(ln + 0.3)))
    got = S.metrics("mem", y, {"old": df, "new": df}, fs)
    assert got["e.new"] == pytest.approx(np.exp(-0.1) + 0.1 - 1, abs=1e-12)
    assert got["efr.new"] == pytest.approx(np.exp(-0.4) + 0.4 - 1, abs=1e-12)
    F = fs * np.exp(0.1)
    assert got["q.new"] == pytest.approx(3.7 / F[0] + np.log(F[0]) - np.log(3.7) - 1, abs=1e-12)
    assert abs(got["q.new"] - got["e.new"]) > 0.05 and got["e.old"] == got["e.new"]
