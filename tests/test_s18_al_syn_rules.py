"""AL-SYN-T, тестировщик: правила допуска (а), (а′), (в) и admitted на ПОСТРОЕННЫХ числах (S_AL_SPEC разд. 5.4, 5.6; GATES_AL Y.G2). `al_syn.derive(F, R)` и `al_syn.verdict` против независимого эталона `parts_ref`.
Построение (`make_F`): доли share_e,new на S-mem и S-int, разность Δe_new(AL − ALP) и ΔQ на S-null заданы наперёд (среднее и с. о. по повторам — ряд с известными моментами), старая процедура, F_fr и Q — заведомо другие числа,
поэтому подмена процедуры, меры или уровня меняет ответ (контроль силы, № 184). Нижняя граница — среднее − t_{0,95; R−1}·sd/√R (ddof = 1), не среднее и не 1,645; верхняя Δe — верхняя граница, не среднее;
пороги строгие/нестрогие ровно как в 5.6 (≥ 0,10; < 0; ≥ −0,15). Мутанты (копии модуля в tmp, `H.mutant`): среднее вместо нижней границы; z = 1,645 вместо t; hi по среднему; старая процедура; (в) без одного из двух условий;
порог 0,15 / −0,3; знак ΔQ; admitted через «или». Реальная RV не читается, ничего не пишется."""
import math

import numpy as np
import pytest

import test_s18_al_h as H
import test_s18_al_syn_h as SH


@pytest.fixture(scope="module", autouse=True)
def _env():
    yield
    SH.reset()


def derived(S, F, R):
    d = SH.table(S.derive(F, R))
    return {k: d[v] for k, v in SH.KEYS.items()}


def same(got: dict, want: dict) -> None:
    for k in want:
        if k.endswith("_ok") or k == "adm":
            assert bool(got[k]) == bool(want[k]), (k, got[k], want[k])
        else:
            assert got[k] == pytest.approx(want[k], rel=1e-9, abs=1e-12), (k, got[k], want[k])


OK = dict(sh_mem=0.30, sd_mem=0.2, sh_int=0.25, sd_int=0.2, dap=-0.3, sd_dap=0.2, dq_al=0.0, dq_alp=0.0)
CASES = {
    "всё проходит": dict(OK),
    "среднее велико, разброс велик: нижняя граница ниже порога (а)": dict(OK, sh_mem=0.30, sd_mem=0.7),
    "то же для (а′)": dict(OK, sh_int=0.30, sd_int=0.7),
    "t, а не 1,645: нижняя граница 0,0947 при R = 16 (а)": dict(OK, sh_mem=0.27, sd_mem=0.4),
    "t, а не 1,645 для (а′)": dict(OK, sh_int=0.27, sd_int=0.4),
    "Δe(AL − ALP): среднее < 0, верхняя граница ≥ 0": dict(OK, dap=-0.05, sd_dap=0.5),
    "Δe(AL − ALP) > 0 (ALP лучше)": dict(OK, dap=0.1),
    "(в): ALT лучше AL на 0,2 %": dict(OK, dq_al=-0.2),
    "(в): ALT лучше ALP на 0,2 %": dict(OK, dq_alp=-0.2),
    "(в): ΔQ −0,14 % — допускается": dict(OK, dq_al=-0.14, dq_alp=-0.14),
    "(в): ΔQ +0,5 % — допускается (знак)": dict(OK, dq_al=0.5, dq_alp=0.5),
    "новая доля мала, старая велика: решает новая": dict(OK, sh_mem=0.05, sd_mem=0.01),
}


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("R", [16, 32, 64])
def test_derive_equals_independent_reference(name, R):
    F = SH.make_F(R, **CASES[name])
    same(derived(SH.S(), F, R), SH.parts_ref(F, R))


def test_known_answers_of_cases_not_only_equal_to_reference():
    """Известный ответ задан построением, а не эталоном: контроль, что эталон и код не врут одинаково (№ 172)."""
    want = {"всё проходит": (True, True, True), "среднее велико, разброс велик: нижняя граница ниже порога (а)": (False, True, True), "то же для (а′)": (True, False, True),
            "t, а не 1,645: нижняя граница 0,0947 при R = 16 (а)": (False, True, True), "t, а не 1,645 для (а′)": (True, False, True),
            "Δe(AL − ALP): среднее < 0, верхняя граница ≥ 0": (False, True, True), "Δe(AL − ALP) > 0 (ALP лучше)": (False, True, True),
            "(в): ALT лучше AL на 0,2 %": (True, True, False), "(в): ALT лучше ALP на 0,2 %": (True, True, False),
            "(в): ΔQ −0,14 % — допускается": (True, True, True), "(в): ΔQ +0,5 % — допускается (знак)": (True, True, True),
            "новая доля мала, старая велика: решает новая": (False, True, True)}
    S = SH.S()
    for name, (a, a1, c) in want.items():
        g = derived(S, SH.make_F(16, **CASES[name]), 16)
        assert (bool(g["a_ok"]), bool(g["a1_ok"]), bool(g["c_ok"]), bool(g["adm"])) == (a, a1, c, a and a1 and c), name
    g = derived(S, SH.make_F(16, **CASES["всё проходит"]), 16)
    assert g["a_lo"] == pytest.approx(0.30 - SH.t90(16) * 0.2 / 4, rel=1e-9)
    assert SH.t90(16) == pytest.approx(1.753, abs=5e-4)
    assert g["c_al"] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("R", [16, 32, 64, 96])
@pytest.mark.parametrize("eps", [1e-4, -1e-4])
def test_lower_bound_boundary_exactly_at_threshold_for_each_R(R, eps):
    """Нижняя граница ровно 0,10 ± 1e-4: среднее = 0,10 + t_{0,95; R−1}·sd/√R + eps."""
    sd = 0.3
    m = 0.10 + SH.t90(R) * sd / math.sqrt(R) + eps
    g = derived(SH.S(), SH.make_F(R, **dict(OK, sh_mem=m, sd_mem=sd, sh_int=m, sd_int=sd)), R)
    assert bool(g["a_ok"]) == (eps > 0) and bool(g["a1_ok"]) == (eps > 0)


def test_t_depends_on_R_not_a_constant_1753():
    """R = 96: t = 1,661, а не 1,753: на границе R = 96 ответ различается (контроль силы)."""
    sd, R = 0.3, 96
    m = 0.10 + 0.5 * (1.753 + SH.t90(R)) * sd / math.sqrt(R)
    assert SH.t90(R) < 1.70
    g = derived(SH.S(), SH.make_F(R, **dict(OK, sh_mem=m, sd_mem=sd)), R)
    assert bool(g["a_ok"]) is True


def test_admitted_is_conjunction_truth_table():
    S = SH.S()
    bad = {"a": dict(sh_mem=0.0), "a1": dict(sh_int=0.0), "c": dict(dq_al=-1.0)}
    for mask in range(8):
        kw = dict(OK)
        for i, k in enumerate(("a", "a1", "c")):
            if mask >> i & 1:
                kw.update(bad[k])
        g = derived(S, SH.make_F(16, **kw), 16)
        flags = (not mask & 1, not mask >> 1 & 1, not mask >> 2 & 1)
        assert (bool(g["a_ok"]), bool(g["a1_ok"]), bool(g["c_ok"])) == flags, mask
        assert bool(g["adm"]) == all(flags), mask


def test_weak_scenario_and_old_procedure_do_not_change_admitted():
    S = SH.S()
    F = SH.make_F(16, **OK)
    for r in range(16):
        for k in list(F[("weak", r)]):
            if k.startswith(("e.", "efr.", "q.", "qfr.")):
                F[("weak", r)][k] *= 7.0
        for k in list(F[("mem", r)]):
            if k.endswith(".old"):
                F[("mem", r)][k] += 0.5
    assert derived(S, F, 16)["adm"] is True or derived(S, F, 16)["adm"] == 1.0
    same(derived(S, F, 16), SH.parts_ref(F, 16))


@pytest.mark.parametrize("a_lo,a_hi,ap_lo,vm,vp,want", [
    (0.10, -1e-9, 0.10, -0.15, -0.15, True), (0.0999, -1e-9, 0.10, 0.0, 0.0, False), (0.2, 0.0, 0.2, 0.0, 0.0, False), (0.2, -1e-9, 0.0999, 0.0, 0.0, False),
    (0.2, -1e-9, 0.2, -0.1501, 0.0, False), (0.2, -1e-9, 0.2, 0.0, -0.1501, False), (0.2, 1e-9, 0.2, 0.0, 0.0, False)])
def test_verdict_thresholds_and_strictness(a_lo, a_hi, ap_lo, vm, vp, want):
    assert SH.S().verdict(a_lo, a_hi, ap_lo, vm, vp)["admitted"] is want


def test_thresholds_are_declared_constants():
    S = SH.S()
    assert (S.SHARE_MIN, S.NULL_MIN) == (0.10, -0.15)
    assert S.SEED == (20261114, 270, 2) and S.KEY == "S.AL.SYN"


def test_diagnostics_g_to_z_present_and_equal_to_independent_numbers():
    S, R = SH.S(), 16
    F = SH.make_F(R, **OK)
    d = SH.table(S.derive(F, R))
    x = np.array([(F[("weak", r)]["e.AMT.new"] - F[("weak", r)]["e.AM.new"]) / SH.GS["weak"] for r in range(R)])
    assert d["Y.weak.new.share_e.mean"] == pytest.approx(x.mean(), rel=1e-12)
    assert d["Y.weak.new.share_e.sd"] == pytest.approx(x.std(ddof=1), rel=1e-12)
    assert d["Y.weak.new.share_e.hw"] == pytest.approx(SH.t90(R) * x.std(ddof=1) / math.sqrt(R), rel=1e-12)
    xo = np.array([(F[("mem", r)]["e.AMT.old"] - F[("mem", r)]["e.AM.old"]) / SH.GS["mem"] for r in range(R)])
    assert d["Y.mem.old.share_e.mean"] == pytest.approx(xo.mean(), rel=1e-12)                                    # (д) старая процедура
    xn = np.array([(F[("mem", r)]["e.AMT.new"] - F[("mem", r)]["e.AM.new"]) / SH.GS["mem"] for r in range(R)])
    assert d["Y.mem.new_minus_old.share_e.mean"] == pytest.approx(xn.mean() - xo.mean(), rel=1e-9)
    cost = np.mean([F[("null", r)]["e.AM.new"] - F[("null", r)]["e.AM.old"] for r in range(R)])
    assert d["Y.null.cost_e_new_minus_old.AM"] == pytest.approx(cost, rel=1e-12)                               # (е)
    assert d["Y.null.cost_pct_Qor.AM"] == pytest.approx(100 * cost / 0.23263315913819718, rel=1e-12)
    assert d["Y.mem.new.share_efr.mean"] != d["Y.mem.new.share_e.mean"]                                          # (з) F_fr отдельно от F
    assert [k for k, _, st in S.derive(F, R) if st == "допуск"], "строки со статусом «допуск» отсутствуют"


VERDICT = [(0.10, -1e-9, 0.10, -0.15, -0.15, True), (0.0999, -1e-9, 0.10, 0.0, 0.0, False), (0.2, 0.0, 0.2, 0.0, 0.0, False), (0.2, -1e-9, 0.0999, 0.0, 0.0, False),
           (0.2, -1e-9, 0.2, -0.1501, 0.0, False), (0.2, -1e-9, 0.2, 0.0, -0.1501, False), (0.2, 1e-9, 0.2, 0.0, 0.0, False), (0.0, -1.0, 0.2, 0.0, 0.0, False), (0.2, -1.0, 0.2, -1.0, 0.0, False)]


def verdict_ok(S) -> bool:
    return all(S.verdict(*a)["admitted"] is want for *a, want in VERDICT)


def derive_ok(S, F, R) -> bool:
    try:
        same(derived(S, F, R), SH.parts_ref(F, R))
        return True
    except AssertionError:
        return False


def R_edge(R, eps, **kw):
    sd, m = 0.3, 0.10 + SH.t90(R) * 0.3 / math.sqrt(R) + eps
    return SH.make_F(R, **dict(OK, sh_mem=m, sd_mem=sd, sh_int=m, sd_int=sd, **kw))


MUT_DERIVE = [   # (имя, правки (старое, новое, число вхождений), набор F, R)
    ("AL-M-а z = 1,645 вместо t", [("return float(stats.t.ppf(0.95, R - 1))", "return 1.645", 1)], CASES["t, а не 1,645: нижняя граница 0,0947 при R = 16 (а)"], 16),
    ("t от R = 16 при любом R", [("hw = tq(len(x)) *", "hw = tq(16) *", 1)], None, 96),
    ("ddof = 0", [("float(x.std(ddof=1))", "float(x.std(ddof=0))", 1)], CASES["t, а не 1,645: нижняя граница 0,0947 при R = 16 (а)"], 16),
    ("(а): среднее вместо нижней границы", [('d["Y.mem.new.share_e.lo"]', 'd["Y.mem.new.share_e.mean"]', 1)], CASES["среднее велико, разброс велик: нижняя граница ниже порога (а)"], 16),
    ("(а′): среднее вместо нижней границы", [('d["Y.int.new.share_e.lo"]', 'd["Y.int.new.share_e.mean"]', 1)], CASES["то же для (а′)"], 16),
    ("(а): hi по среднему", [('d["Y.mem.new.d_AM_AMP_e.hi"]', 'd["Y.mem.new.d_AM_AMP_e.mean"]', 1)], CASES["Δe(AL − ALP): среднее < 0, верхняя граница ≥ 0"], 16),
    ("(а): старая процедура вместо новой", [('d["Y.mem.new.share_e.lo"]', 'd["Y.mem.old.share_e.lo"]', 1)], CASES["новая доля мала, старая велика: решает новая"], 16),
    ("(а′): F_fr вместо F", [('d["Y.int.new.share_e.lo"]', 'd["Y.int.new.share_efr.lo"]', 1)], dict(OK, sh_int=0.0), 16),
    ("(в): знак ΔQ(AL − ALT)", [('= 100 * (q("AM") - q("AMT"))', '= 100 * (q("AMT") - q("AM"))', 1)], CASES["(в): ALT лучше AL на 0,2 %"], 16),
    ("(в): знак ΔQ(ALP − ALT)", [('100 * (q("AMP") - q("AMT"))', '100 * (q("AMT") - q("AMP"))', 1)], CASES["(в): ALT лучше ALP на 0,2 %"], 16),
    ("(в): Q старой процедуры", [('f("null", r, "q.%s.new" % k)', 'f("null", r, "q.%s.old" % k)', 1)], CASES["(в): ALT лучше AL на 0,2 %"], 16),
]
MUT_VERDICT = [
    ("(а) без условия hi", [("a_lo >= share_min and a_hi < 0", "a_lo >= share_min", 1)]),
    ("(а) hi нестрого", [("a_hi < 0", "a_hi <= 0", 1)]),
    ("(а) порог строго >", [("a_lo >= share_min", "a_lo > share_min", 1)]),
    ("(а′) порог строго >", [("ap_lo >= share_min", "ap_lo > share_min", 1)]),
    ("(в) без условия ALT", [("v_amt >= null_min and", "True and", 1)]),
    ("(в) без условия ALP", [("v_amp >= null_min", "True", 1)]),
    ("порог 0,15", [("SHARE_MIN, NULL_MIN, QOR = 0.10, -0.15,", "SHARE_MIN, NULL_MIN, QOR = 0.15, -0.15,", 1)]),
    ("порог (в) −0,3", [("SHARE_MIN, NULL_MIN, QOR = 0.10, -0.15,", "SHARE_MIN, NULL_MIN, QOR = 0.10, -0.3,", 1)]),
    ("admitted через «или»", [("bool(a and ap and v)", "bool(a or ap or v)", 1)]),
]


def test_honest_code_passes_every_mutant_scenario():
    """Контроль силы (№ 184): на честном коде все наборы F, на которых ловятся мутанты, проходят."""
    S = SH.S()
    assert verdict_ok(S)
    for name, _, kw, R in MUT_DERIVE:
        F = R_edge(96, 1e-4) if kw is None else SH.make_F(R, **kw)
        assert derive_ok(S, F, R), name


@pytest.mark.parametrize("name,edits,kw,R", MUT_DERIVE, ids=[m[0] for m in MUT_DERIVE])
def test_mutation_of_derive_is_caught(tmp_path, name, edits, kw, R):
    F = R_edge(96, 1e-4) if kw is None else SH.make_F(R, **kw)
    with H.mutant("syn", edits, tmp_path) as S:
        assert not derive_ok(S, F, R), "мутант «%s» не пойман" % name


@pytest.mark.parametrize("name,edits", MUT_VERDICT, ids=[m[0] for m in MUT_VERDICT])
def test_mutation_of_verdict_is_caught(tmp_path, name, edits):
    with H.mutant("syn", edits, tmp_path) as S:
        assert not verdict_ok(S), "мутант «%s» не пойман" % name
