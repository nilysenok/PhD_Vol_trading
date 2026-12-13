"""AC-OR-T, тестировщик: предпроверка О.2 (разд. 5.6) и правило замены (разд. 5.3; S_AC_SPEC_ADD разд. 1, Ж-272 п. 1) на заданных g_full,r.
`orchestrate(runner)` получает искусственный `runner` — результаты только {name, g, converged}: любое чтение других полей (ḡ_A, θ_A, share, результаты обучения) даёт KeyError.
Мутанты: T95 = 1,645 / 2,131, ddof = 0, годность по ḡ_A (качество процедуры), замена по k из конца лестницы."""
import inspect

import numpy as np
import pytest

import s18_ac_or_helpers as H


@pytest.fixture(autouse=True)
def _guard():
    yield
    H.restore()


def O():
    return H.real()[0]


def std_g(mean, sd, n=16):
    """16 значений со средним ровно mean и выборочным (ddof = 1) стандартным отклонением sd."""
    z = np.arange(n, dtype=float)
    z = (z - z.mean()) / z.std(ddof=1)
    return mean + sd * z


GOOD, NEG = std_g(1.0, 0.1), std_g(-1.0, 0.1)
EDGE = 1.753 / 4.0          # mean/sd на границе: lo = mean − 1,753·sd/4 = 0


def res(name, g, conv=True):
    return dict(name=name, g=np.asarray(g, float), converged=conv)


def make_runner(good: set, calls: list, conv_false=(), extra=None):
    def runner(tasks):
        calls.append([t[0] for t in tasks])
        out = {}
        for t in tasks:
            o = res(t[0], GOOD if t[0] in good else NEG, t[0] not in conv_false)
            out[t[0]] = dict(o, **(extra or {}))
        return out
    return runner


def run(good, conv_false=(), extra=None):
    calls = []
    return O().orchestrate(make_runner(set(good), calls, conv_false, extra)), calls


def test_precheck_known_answers():
    p = O().precheck(std_g(1.0, 0.1))
    assert p["mean"] == pytest.approx(1.0) and p["sd"] == pytest.approx(0.1) and p["lo"] == pytest.approx(1 - 1.753 * 0.1 / 4) and p["ok"]
    assert not O().precheck(NEG)["ok"] and not O().precheck(np.zeros(16))["ok"]
    assert not O().precheck(std_g(0.1, 1.0))["ok"] and O().precheck(std_g(0.1, 1.0))["mean"] > 0      # ḡ > 0, но нижняя граница ≤ 0: не годен
    assert O().precheck(np.full(16, 0.5))["ok"]                                                         # sd = 0: lo = mean


def test_precheck_boundary_catches_t_and_ddof_mutants(monkeypatch):
    above, below = std_g(EDGE * 0.1 * 1.001, 0.1), std_g(EDGE * 0.1 * 0.999, 0.1)
    assert O().precheck(above)["ok"] and not O().precheck(below)["ok"]
    monkeypatch.setattr(O(), "T95", 1.645)
    assert O().precheck(below)["ok"]                    # мутант: t мал — граница «0,999» проходит, известный ответ «не годен» нарушен
    monkeypatch.setattr(O(), "T95", 2.131)
    assert not O().precheck(above)["ok"]                # мутант: t велик — «1,001» не проходит, известный ответ «годен» нарушен
    # ddof = 0 занижает sd в √(15/16): «0,999» стало бы годным
    s0 = float(np.std(below, ddof=0))
    assert float(np.mean(below)) - 1.753 * s0 / 4 > 0 >= O().precheck(below)["lo"]


def test_defs_known_tuples():
    o = O()
    assert o.defs("mem") == ("mem", (0.9, 0.9, 0.0, 0.0, 0.0, 0.0), "cal")
    assert o.defs("int") == ("int", (0.5, 0.5, 0.0, 0.0, 1.0, 1.0), "cal")
    assert o.defs("rob") == ("rob", (0.5, 0.5, 0.0, 0.0, 1.0, 1.0), "stress")
    assert o.defs("mem", 0.25) == ("mem_k0.25", (0.9, 0.9, 0.0, 0.0, 0.25, 0.25), "cal")
    assert o.defs("int", 1.5) == ("int_k1.5", (0.5, 0.5, 0.0, 0.0, 1.5, 1.5), "cal")
    assert o.defs("rob", 2) == ("rob_k2", (0.5, 0.5, 0.0, 0.0, 2.0, 2.0), "stress")


def test_all_good_no_replacement():
    R, calls = run({"mem", "int", "rob"})
    assert R["verdict"] == "годен" and R["fin"] == dict(mem="mem", int="int", rob="rob") and R["ks"] == dict(mem=None, int=None, rob=None)
    assert calls == [["mem", "int", "rob"]] and R["att"] == dict(mem=["mem"], int=["int"], rob=["rob"])


def test_replacement_takes_smallest_k_and_stops():
    R, calls = run({"int", "rob", "mem_k0.25", "mem_k0.5", "mem_k0.75"})
    assert R["fin"]["mem"] == "mem_k0.25" and R["ks"]["mem"] == 0.25 and R["att"]["mem"] == ["mem", "mem_k0.25"]
    assert ["mem_k0.5"] not in calls and ["mem_k0.75"] not in calls
    R, _ = run({"int", "rob", "mem_k0.5", "mem_k0.75"})
    assert R["fin"]["mem"] == "mem_k0.5" and R["att"]["mem"] == ["mem", "mem_k0.25", "mem_k0.5"] and R["verdict"] == "годен"


def test_int_replacement_drags_rob_with_same_k():
    R, calls = run({"mem", "int_k2", "rob"})                      # rob базовый «годен», но берётся rob_k2 — вслед за S-int′
    assert R["fin"] == dict(mem="mem", int="int_k2", rob="rob_k2") and R["ks"]["rob"] == 2 and R["att"]["int"] == ["int", "int_k1.5", "int_k2"]
    assert calls[-1] == ["rob_k2"] and R["att"]["rob"] == ["rob", "rob_k2"]
    assert R["res"]["rob_k2"]["g"].mean() < 0 and R["verdict"] == "годен"       # качество rob в решение не входит


def test_nothing_good_is_dec0p_and_rob_does_not_decide():
    assert run({"int", "rob"})[0]["verdict"] == "AC-DEC-0п" and "mem" not in run({"int", "rob"})[0]["fin"]
    R, _ = run({"mem"})
    assert R["verdict"] == "AC-DEC-0п" and "int" not in R["fin"] and "rob" not in R["fin"]
    R, _ = run({"mem", "int"})                                    # rob плох: годен, S-rob′ — диагностика
    assert R["verdict"] == "годен" and R["fin"]["rob"] == "rob"


def test_not_converged_triggers_replacement_even_with_good_g():
    R, calls = run({"mem", "int", "rob", "mem_k0.25"}, conv_false={"mem"})
    assert R["fin"]["mem"] == "mem_k0.25" and R["att"]["mem"] == ["mem", "mem_k0.25"]
    R, _ = run({"mem", "int", "rob"}, conv_false={"int", "int_k1.5", "int_k2"})
    assert R["verdict"] == "AC-DEC-0п"                            # «оракул не сошёлся» при ḡ > 0 — тоже провал


def decisions(extra):
    R, calls = run({"mem_k0.75", "int_k1.5", "rob"}, extra=extra)
    return R["fin"], R["ks"], R["verdict"], calls


def test_replacement_uses_only_oracle_fields_not_procedure_quality():
    """Подмена результатов обучения (ḡ_A, θ_A, share, любые поля) не меняет решение; чтение их — KeyError (runner их не отдаёт)."""
    base = decisions(None)
    for extra in (dict(ea_A=np.full(16, -9.0), share=7.0, walk2=np.nan), dict(ea_A=np.full(16, 9.0), share=-3.0, theta_A=np.zeros(6))):
        assert decisions(extra) == base
    assert base[2] == "годен" and base[0]["mem"] == "mem_k0.75"


def test_mutation_decision_by_procedure_quality_is_caught(monkeypatch):
    base = decisions(dict(ea_A=np.full(16, 1.0)))
    o = O()
    monkeypatch.setattr(o, "good", lambda r: bool(r["converged"] and o.precheck(r["g"])["ok"] and float(np.mean(r["ea_A"])) > 0))
    assert decisions(dict(ea_A=np.full(16, 1.0))) == base
    assert decisions(dict(ea_A=np.full(16, -1.0))) != base      # мутант: решение зависит от качества — тест независимости на нём падает


def test_mutation_replacement_from_end_of_ladder_is_caught(monkeypatch):
    o = O()
    monkeypatch.setattr(o, "LADDER", {"mem": (0.75, 0.5, 0.25), "int": (2.0, 1.5)})
    assert run({"int", "rob", "mem_k0.25", "mem_k0.75"})[0]["fin"]["mem"] != "mem_k0.25"


def test_decision_functions_do_not_mention_training_weak_or_valid():
    o = O()
    src = "\n".join(inspect.getsource(f) for f in (o.orchestrate, o.good, o.precheck, o.defs))
    for w in ("walk2", "month2", "fit_r", "walk_variant", "fit_month", "choose", "weak", "valid", "ea_A", "share", "z_of"):
        assert w not in src, w


def test_training_functions_never_called_by_decision(monkeypatch):
    """Все функции обучения подменены на падающие: правило замены на заданных g проходит."""
    import importlib
    called = []

    def boom(*a, **k):
        called.append(1)
        raise AssertionError("обучение вызвано")
    for mod, names in (("al_rule", ("walk2", "month2")), ("r_walk", ("walk_variant", "fit_month", "choose")), ("r_loss", ("fit_r",)), ("cm_model", ("fit",)),
                       ("cm_walk", ("walk_variant", "fit_month"))):
        m = importlib.import_module("models_v2.s18." + mod)
        for n in names:
            monkeypatch.setattr(m, n, boom, raising=False)
    assert run({"mem_k0.5", "int", "rob"})[0]["verdict"] == "годен" and not called
