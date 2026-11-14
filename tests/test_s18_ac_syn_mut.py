"""AC-SYN-T, тестировщик: мутанты допуска (AC-M4 «А вместо Б», AC-M24 знаменатель, AC-M26 S-weak′ в admitted, обязательные части (а), (а′), (в)) — копии `ac_syn_der.py` с точечной правкой (в tmp, не в sys.modules).
`violations(derive)` — набор независимых свойств допуска на построенных повторах; честный код — 0 нарушений, каждый мутант — хотя бы одно (контроль силы, № 184). Знаки и базы (в) различаются на границе −0,15 %.
Боевые файлы не читаются и не пишутся; проверочный набор не вызывается."""
import numpy as np
import pytest

import s18_ac_syn_helpers as H
import test_s18_ac_syn_rules as TR

D_SHARE = 'AS.verdict(d["Y.mem.B.new.share_e.lo"], d["Y.mem.B.new.d_AM_AMP_e.hi"], d["Y.int.B.new.share_e.lo"], v_amt, v_amp)'
MUT = {
    "A_instead_of_B_mem": [(D_SHARE, D_SHARE.replace("Y.mem.B.new.share_e.lo", "Y.mem.A.new.share_e.lo"), 1)],
    "A_instead_of_B_int": [(D_SHARE, D_SHARE.replace("Y.int.B.new.share_e.lo", "Y.int.A.new.share_e.lo"), 1)],
    "weak_in_admitted": [(D_SHARE, D_SHARE.replace("Y.int.B.new.share_e.lo", "Y.weak.B.new.share_e.lo"), 1)],
    "rob_in_admitted": [(D_SHARE, D_SHARE.replace("Y.int.B.new.share_e.lo", "Y.rob.B.new.share_e.lo"), 1)],
    "weak_status_not_marked": [('st0 = WEAK if s == "weak" else DIAG', "st0 = DIAG", 2)],
    "weak_status_admission": [('st0 = WEAK if s == "weak" else DIAG', 'st0 = ADM if s == "weak" else DIAG', 2)],
    "amp_condition_dropped": [('d["Y.mem.B.new.d_AM_AMP_e.hi"]', "-1.0", 1)],
    "amp_uses_lo": [('d["Y.mem.B.new.d_AM_AMP_e.hi"]', 'd["Y.mem.B.new.d_AM_AMP_e.lo"]', 1)],
    "null_sign_flip": [('v_amt, v_amp = 100 * (q("AM") - q("AMT")) / q("AMT"), 100 * (q("AMP") - q("AMT")) / q("AMT")', 'v_amt, v_amp = 100 * (q("AMT") - q("AM")) / q("AMT"), 100 * (q("AMT") - q("AMP")) / q("AMT")', 1)],
    "null_base_AM": [('v_amt, v_amp = 100 * (q("AM") - q("AMT")) / q("AMT"), 100 * (q("AMP") - q("AMT")) / q("AMT")', 'v_amt, v_amp = 100 * (q("AM") - q("AMT")) / q("AM"), 100 * (q("AMP") - q("AMT")) / q("AMP")', 1)],
    "null_amt_only": [('v_amt, v_amp = 100 * (q("AM") - q("AMT")) / q("AMT"), 100 * (q("AMP") - q("AMT")) / q("AMT")', 'v_amt, v_amp = 100 * (q("AM") - q("AMT")) / q("AMT"), 100 * (q("AM") - q("AMT")) / q("AMT")', 1)],
    "denom_full_for_A": [("/ gd[(s, lv)] for r in range(R)]", '/ gd[(s, "B")] for r in range(R)]', 1)],
    "denom_one": [("/ gd[(s, lv)] for r in range(R)]", "/ 1.0 for r in range(R)]", 1)],
    "q_on_old_proc": [('"q.B.%s.new" % k', '"q.B.%s.old" % k', 1)],
    "rob_crit_threshold": [("d[\"Y.rob.B.new.share_e.lo\"] >= SHARE_MIN", 'd["Y.rob.B.new.share_e.lo"] >= 0.0', 1)],
}


@pytest.fixture(scope="module", autouse=True)
def _env():
    yield
    H.restore()


def derived(fn, F):
    return H.table(fn(F, TR.R, H.SYN_GD))


def violations(fn) -> list:
    bad = []
    sc = lambda **kw: H.make_syn_F(TR.share_fn(**{k: kw.pop(k) for k in ("m_mem", "m_int") if k in kw}), TR.R, **kw)
    cases = [("honest", sc(), (1, 1, 1, 1)), ("a_fail", sc(m_mem=0.15), (0, 1, 1, 0)), ("a1_fail", sc(m_int=0.15), (1, 0, 1, 0)), ("amp_fail", sc(damp=-0.001), (0, 1, 1, 0)),
             ("v_am_fail", sc(v_am=-0.2), (1, 1, 0, 0)), ("v_amp_fail", sc(v_amp=-0.2), (1, 1, 0, 0)), ("v_pass_pos", sc(v_am=0.4, v_amp=0.4), (1, 1, 1, 1)),
             ("v_edge_pass", sc(v_am=-0.1499, v_amp=-0.1499), (1, 1, 1, 1)), ("v_edge_fail", sc(v_am=-0.1501, v_amp=-0.1499), (1, 1, 0, 0)), ("v_edge_fail2", sc(v_am=-0.1499, v_amp=-0.1501), (1, 1, 0, 0))]
    for name, F, want in cases:
        t = derived(fn, F)
        if tuple(t[k] for k in ("Y.pass_a", "Y.pass_a1", "Y.pass_v", "Y.admitted")) != tuple(map(float, want)):
            bad.append("%s: части допуска" % name)
    F = sc(m_mem=0.15, m_int=0.15)                                       # уровень Б не проходит; А, weak, rob «идеальны»
    for (s, r), f in F.items():
        if s in ("weak", "rob"):
            for k in f:
                if k.startswith("e.") and "AMT" in k:
                    f[k] += 1.0
    if derived(fn, F)["Y.admitted"] != 0.0:
        bad.append("admitted читает A / weak / rob")
    rows = fn(sc(), TR.R, H.SYN_GD)
    st = {k: s for k, _, s in rows}
    if any(s != "диагностика (Ж-272)" for k, s in st.items() if k.startswith("Y.weak.")) or any(s == "допуск" for k, s in st.items() if k.startswith(("Y.weak.", "Y.rob.")) or ".A." in k):
        bad.append("статусы weak / rob / A")
    G2 = dict(H.SYN_GD)
    G2[("mem", "A")] *= 4.0
    t1, t2 = derived(fn, sc()), H.table(fn(sc(), TR.R, G2))
    if t2["Y.mem.A.new.share_e.mean"] != pytest.approx(t1["Y.mem.A.new.share_e.mean"] / 4) or t2["Y.mem.B.new.share_e.mean"] != t1["Y.mem.B.new.share_e.mean"]:
        bad.append("знаменатель ḡ по сценарию и уровню")
    t3 = derived(fn, sc(v_am=-0.3, v_amp=0.2))
    if not (abs(t3["Y.null.B.dq_new_AM_AMT_pct"] + 0.3) < 1e-9 and abs(t3["Y.null.B.dq_new_AMP_AMT_pct"] - 0.2) < 1e-9):
        bad.append("(в): формула и база")
    Fr = sc()
    for r in range(TR.R):
        Fr[("rob", r)]["e.B.AMT.new"] = Fr[("rob", r)]["e.B.AM.new"] + 0.05 * H.SYN_GD[("rob", "B")]          # share rob = 0,05 < 0,10
    if derived(fn, Fr)["Y.rob.B.new.crit_a1_lo_ge_share_min"] != 0.0:
        bad.append("(е) rob: порог 0,10")
    Fq = sc(v_am=-0.3, v_amp=0.2)
    for r in range(TR.R):
        for k, v in (("AM", 7.0), ("AMT", 5.0), ("AMP", 9.0)):
            Fq[("null", r)]["q.B.%s.old" % k] = v + r                    # у старой процедуры другое отношение Q; (в) считается по новой
    if derived(fn, Fq)["Y.null.B.dq_new_AM_AMT_pct"] != pytest.approx(-0.3, abs=1e-9):
        bad.append("(в) по новой процедуре")
    t4 = derived(fn, sc(damp=0.001, damp_sd=0.003))                       # Δe(AM − AMP): среднее < 0, верхняя граница > 0 — часть (а) не пройдена
    if t4["Y.pass_a"] != 0.0 or not (t4["Y.mem.B.new.d_AM_AMP_e.mean"] < 0 < t4["Y.mem.B.new.d_AM_AMP_e.hi"]):
        bad.append("(а): условие на верхнюю границу 90 % Δe(AM − AMP)")
    return bad


def test_honest_derive_has_no_violations():
    assert violations(H.derive_fn()) == []


@pytest.mark.parametrize("name", list(MUT))
def test_mutant_is_caught(name, tmp_path):
    H.syn()
    m = H.mutant("ac_syn_der", MUT[name], tmp_path)
    try:
        bad = violations(m.derive)
    except (KeyError, ZeroDivisionError) as e:                           # мутант упал на данных — тоже «пойман», но фиксируем причину
        bad = ["исключение %r" % e]
    assert bad, "мутант %s не пойман ни одним свойством допуска (№ 184)" % name
    assert np.isfinite(len(bad))
