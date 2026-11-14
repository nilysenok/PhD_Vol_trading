"""AC-SYN-T, тестировщик: допуск `ac_syn` / `ac_syn_der.derive` (S_AC_SPEC разд. 5.8; GATES_AC Y.G2). Известные ответы — на построенных повторах (numpy/scipy, не код автора).
admitted = (а) ∧ (а′) ∧ (в) только из строк уровня Б: (а) lo90 share_new(AM,AMT; S-mem′, Б) ≥ 0,10 ∧ hi90 Δe_new(AM − AMP) < 0; (а′) lo90 share_new(S-int′, Б) ≥ 0,10;
(в) 100·(mean Q(AM) − mean Q(AMT))/mean Q(AMT) ≥ −0,15 и то же для AMP на S-null′. Контроль силы (№ 184): каждая часть проваливается отдельно, знак и база (в) различимы.
Подмена всех чисел уровня А, S-weak′ и S-rob′ не меняет admitted (AC-M4, AC-M26); статусы «диагностика (Ж-272)» у S-weak′; знаменатель ḡ из `S.AC.OR`, не по повтору (AC-M24).
Реальные данные не читаются, проверочный набор не вызывается, ничего не пишется (класс № 145)."""
import numpy as np
import pytest
from scipy import stats

import s18_ac_syn_helpers as H

R = 16
TQ = float(stats.t.ppf(0.95, R - 1))
G = H.SYN_GD


@pytest.fixture(scope="module", autouse=True)
def _env():
    yield
    H.restore()


def share_fn(m_mem=0.5, m_int=0.5, sd=0.2):
    u = H.unit(R, 1)
    ud = H.unit(R, 2)

    def sh(scen, lv, p, r):
        if scen == "mem" or scen == "int":
            m = m_mem if scen == "mem" else m_int
            return m + sd * u[r] if (lv == "B" and p == "new") else 0.9 + 0.3 * ud[r]        # уровень А и старая — другие числа: подмена мер меняет ответ
        return 3.0 + ud[r]
    return sh


def run(F=None, **kw):
    F = F if F is not None else H.make_syn_F(share_fn(**{k: kw.pop(k) for k in ("m_mem", "m_int", "sd") if k in kw}), R, **kw)
    return H.table(H.derive_fn()(F, R, G)), F


def adm(t):
    return tuple(t[k] for k in ("Y.pass_a", "Y.pass_a1", "Y.pass_v", "Y.admitted"))


def test_honest_pass_and_numbers_known_answers():
    t, _ = run()
    assert adm(t) == (1.0, 1.0, 1.0, 1.0)
    lo = 0.5 - TQ * 0.2 / np.sqrt(R)
    assert t["Y.mem.B.new.share_e.mean"] == pytest.approx(0.5) and t["Y.mem.B.new.share_e.sd"] == pytest.approx(0.2)
    assert t["Y.mem.B.new.share_e.lo"] == pytest.approx(lo, rel=1e-9) and t["Y.int.B.new.share_e.lo"] == pytest.approx(lo, rel=1e-9)
    assert t["Y.mem.B.new.d_AM_AMP_e.mean"] == pytest.approx(-0.001) and t["Y.mem.B.new.d_AM_AMP_e.hi"] < 0
    assert t["Y.null.B.dq_new_AM_AMT_pct"] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("kw,want", [(dict(m_mem=0.15), (0, 1, 1, 0)), (dict(m_int=0.15), (1, 0, 1, 0)), (dict(damp=-0.001), (0, 1, 1, 0)), (dict(damp=0.0), (0, 1, 1, 0)),
                                     (dict(v_am=-0.2), (1, 1, 0, 0)), (dict(v_amp=-0.2), (1, 1, 0, 0)), (dict(v_am=-0.1, v_amp=-0.1), (1, 1, 1, 1)), (dict(v_am=0.5, v_amp=0.5), (1, 1, 1, 1))])
def test_each_part_fails_alone_and_admitted_is_their_conjunction(kw, want):
    t, _ = run(**kw)
    assert adm(t) == tuple(map(float, want))


def test_part_a_threshold_is_lower_bound_ge_010_exact_boundary():
    lo_of = lambda m: m - TQ * 0.2 / np.sqrt(R)
    m_edge = 0.10 + TQ * 0.2 / np.sqrt(R)                  # lo ровно 0,10 (с запасом на плавающую точку)
    for m, want in ((m_edge + 1e-6, 1.0), (m_edge - 1e-6, 0.0)):
        t, _ = run(m_mem=m)
        assert abs(lo_of(m) - 0.10) < 1e-5 and t["Y.pass_a"] == want


def test_null_cost_sign_base_and_AM_vs_AMP_are_distinguishable():
    t, _ = run(v_am=-0.3, v_amp=0.2)
    assert t["Y.null.B.dq_new_AM_AMT_pct"] == pytest.approx(-0.3, abs=1e-9) and t["Y.null.B.dq_new_AMP_AMT_pct"] == pytest.approx(0.2, abs=1e-9)
    assert (t["Y.pass_v"], t["Y.admitted"]) == (0.0, 0.0)
    t, _ = run(v_am=-0.149, v_amp=-0.151)
    assert t["Y.pass_v"] == 0.0
    t, _ = run(v_am=-0.151, v_amp=-0.149)
    assert t["Y.pass_v"] == 0.0
    t, _ = run(v_am=-0.149, v_amp=-0.149)
    assert t["Y.pass_v"] == 1.0
    t, _ = run(v_am=-1.0, v_amp=-1.0, qamt=1.0)
    assert t["Y.pass_v"] == 0.0


def test_swapping_level_A_numbers_with_garbage_does_not_change_admitted_or_B_rows():
    t0, F = run(m_mem=0.15)                                # допуск не пройден на Б
    G2 = {k: dict(v) for k, v in F.items()}
    for (s, r), f in G2.items():
        for k in list(f):
            if k.split(".")[1:2] == ["A"] or ".A." in k:
                f[k] = f[k] * 50.0 + 7.0 if k.startswith(("e.", "efr.", "q.", "qfr.")) else f[k]
    for (s, r), f in G2.items():                           # уровень А «идеален»: share = 5
        if s in ("mem", "int"):
            f["e.A.AMT.new"] = f["e.A.AM.new"] + 5.0 * G["mem", "A"]
    t1 = H.table(H.derive_fn()(G2, R, G))
    assert adm(t1) == adm(t0) == (0.0, 1.0, 1.0, 0.0)
    assert all(t1[k] == t0[k] for k in t0 if ".B." in k or k.startswith("Y.pass") or k == "Y.admitted")
    assert t1["Y.mem.A.new.share_e.lo"] != t0["Y.mem.A.new.share_e.lo"]


@pytest.mark.parametrize("scen", ["weak", "rob"])
def test_garbage_in_weak_or_rob_does_not_change_admitted_AC_M26(scen):
    t0, F = run()
    G2 = {k: dict(v) for k, v in F.items()}
    for (s, r), f in G2.items():
        if s == scen:
            for k in f:
                if k.startswith(("e.", "efr.", "q.", "qfr.")):
                    f[k] = f[k] * (-3.0 if "AMT" in k else 40.0)
    t1 = H.table(H.derive_fn()(G2, R, G))
    assert adm(t1) == adm(t0) == (1.0, 1.0, 1.0, 1.0)
    changed = [k for k in t0 if t1[k] != t0[k]]
    assert changed and all(k.startswith("Y.%s." % scen) or k.startswith("Y.rob.B.new.crit") for k in changed)


def test_statuses_admission_rows_weak_marked_and_nothing_else_admission():
    _, F = run()
    rows = H.derive_fn()(F, R, G)
    st = {k: s for k, _, s in rows}
    adm_rows = {k for k, s in st.items() if s == "допуск"}
    assert {"Y.pass_a", "Y.pass_a1", "Y.pass_v", "Y.admitted", "Y.mem.B.new.share_e.lo", "Y.int.B.new.share_e.lo", "Y.mem.B.new.d_AM_AMP_e.hi", "Y.null.B.dq_new_AM_AMT_pct", "Y.null.B.dq_new_AMP_AMT_pct"} <= adm_rows
    assert all(".weak." not in k and not k.startswith(("Y.weak.", "Y.rob.")) and ".A." not in k for k in adm_rows)
    weak = [k for k in st if k.startswith("Y.weak.")]
    assert weak and all(st[k] == "диагностика (Ж-272)" for k in weak)
    assert all(st[k] == "диагностика" for k in st if k.startswith("Y.rob.") or k.startswith("Y.mem.A."))
    assert len({k for k, _, _ in rows}) == len(rows)


def test_denominator_is_gd_from_OR_by_scenario_and_level_not_per_repeat():
    t, F = run()
    G2 = dict(G)
    G2[("mem", "B")] *= 2.0
    t2 = H.table(H.derive_fn()(F, R, G2))
    assert t2["Y.mem.B.new.share_e.mean"] == pytest.approx(t["Y.mem.B.new.share_e.mean"] / 2) and t2["Y.int.B.new.share_e.mean"] == t["Y.int.B.new.share_e.mean"]
    G3 = dict(G)
    G3[("mem", "A")] *= 4.0
    t3 = H.table(H.derive_fn()(F, R, G3))
    assert t3["Y.mem.B.new.share_e.mean"] == t["Y.mem.B.new.share_e.mean"] and t3["Y.mem.A.new.share_e.mean"] == pytest.approx(t["Y.mem.A.new.share_e.mean"] / 4)


def test_2x2_effects_known_answers_both_levels():
    t, F = run()
    for lv in "AB":
        em = lambda k, p: np.array([F[("mem", r)]["e.%s.%s.%s" % (lv, k, p)] for r in range(R)])
        assert t["Y.mem.%s.d_AM_new_minus_old_e.mean" % lv] == pytest.approx((em("AM", "new") - em("AM", "old")).mean())
        assert t["Y.mem.%s.new.a_clock_e.mean" % lv] == pytest.approx((em("AMT", "new") - em("AM", "new")).mean())
        assert t["Y.mem.%s.interaction_e.mean" % lv] == pytest.approx(((em("AMT", "new") - em("AM", "new")) - (em("AMT", "old") - em("AM", "old"))).mean())
    assert t["Y.mem.B.old.share_pos_frac"] == 1.0 and "Y.mem.B.old.share_q50" in t and t["Y.rob.B.new.crit_a1_lo_ge_share_min"] in (0.0, 1.0)
