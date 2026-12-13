"""S-B10-EVAL-1 (Ж-260, E1.G2), тестировщик: `b10_eval_chk.problems` и таблицы `b10_eval_*` на синтетическом мире (2198 дат D_M, B = 200); боевой путь `b10_eval.compute`; пишется только tmp.
Мутации разд. 10.5: обрезка дат в основном Δ; QLIKE окна как среднее годовых (№ 160); база процентов H-B10a не S-RCK; H-B10a против W5-G; H-B10b против W5-G; Холм N = числу строк (№ 103);
знак Δ / «лучше–хуже» (№ 125); подменённое число; «эквивалентно» при p ≥ 0,05; «подтверждено» при p Холма ≥ 0,05 (№ 158); B10-DEC п. 1 без подтверждения или без набора Б; A-B10 п. 5 при Q(S-B10) ≥ Q(S-B10S).
Мутант — настоящая функция, подменённая через monkeypatch, либо порча таблицы; настоящий проверяющий обязан вернуть непустой список. Ключ и `--check` — в test_s18_b10_eval_key.py."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import test_s18_b10_eval_fx as FX
from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import b10_eval_chk as K
from models_v2.s18 import b10_eval_cfg as C
from models_v2.s18 import b10_eval_gd as GD
from models_v2.s18 import b10_eval_tab as T

B, BP, BC, BS, BF, RK, W = FX.B, FX.BP, FX.BC, FX.BS, FX.BF, FX.RK, FX.W
NOREP = Path("/nonexistent_b10_rep")                                  # без S_B10_COMP.csv: COMP = None
Y = FX.calendar().year.to_numpy()
OTHERS = {BP: 0.1, BC: 0.1, BS: 0.1, BF: 0.1, "S-RCD": 0.1, RK: 0.1}
STRONG = {**OTHERS, B: 0.5}                                           # S-B10 сильно лучше всех: B10-DEC = 1
SETB = {**OTHERS, B: np.where(Y == 2018, 0.1, 0.5), RK: np.where(Y == 2018, 0.5, 0.1)}   # в 2018 хуже S-RCK > 1 %: набор Б не проходит, набор А — проходит
WEAK = {BP: 0.0, RK: 0.0, BC: 0.2, BS: 0.2, BF: 0.2, W: -0.2, "X1": -0.2, B: 0.01}      # лучше обеих баз, но p Холма N не пройден
C_BETTER = {**OTHERS, B: 0.3, BC: 0.4}                                # A-B10 = 2
S_BETTER = {**OTHERS, B: 0.3, BS: 0.4}                                # A-B10 = 3
REV = {B: 0.2, RK: 0.3, BP: 0.3}                                      # лучше W5-G, но хуже S-RCK и S-B10P
XOR = {**OTHERS, B: 0.3, BP: 0.5}                                     # лучше S-RCK, хуже S-B10P
CONC = {B: np.where(Y == 2022, 0.9, -0.0015)}                         # весь выигрыш в 2022


def build(gain, noise=0.03):
    with pytest.MonkeyPatch.context() as mp:
        FX.patch_boot(mp)
        inp = FX.inputs(gain, noise=noise)
        FX.patch_eval(mp, inp)
        t = FX.synth_t(inp)
    S.idx_for.cache_clear()
    return inp, t


@pytest.fixture(scope="module")
def strong():
    return build(STRONG)


@pytest.fixture(scope="module")
def setb():
    return build(SETB)


@pytest.fixture(scope="module")
def weak():
    return build(WEAK, noise=0.1)


@pytest.fixture(scope="module")
def cbet():
    return build(C_BETTER)


@pytest.fixture(scope="module")
def sbet():
    return build(S_BETTER)


@pytest.fixture(scope="module")
def rev():
    return build(REV)


@pytest.fixture(scope="module")
def xor():
    return build(XOR)


@pytest.fixture(scope="module")
def conc():
    return build(CONC, noise=0.001)


@pytest.fixture
def boot(monkeypatch):
    """малый бутстрап и синтетические sha; сохранённые ряды прежних этапов в tmp не читаются"""
    FX.patch_boot(monkeypatch)
    monkeypatch.setattr(K, "p_saved", lambda t, rep: [])
    yield monkeypatch
    monkeypatch.undo()
    S.idx_for.cache_clear()


def patched(mp, inp):
    FX.patch_eval(mp, inp)
    return inp


def all_p(t, inp, rep=NOREP):
    return K.p_const() + K.p_dm(inp) + K.p_qlike(t, inp) + K.p_stats(t, inp) + K.p_dec(t, inp, rep) + K.p_slices(t, inp)


def dec(t):
    return t["dec"].set_index("id")


def mut_t(mp, inp, comp=None, patches=None):
    """настоящий `compute` под подменённой функцией: patches = {(модуль, имя): значение}"""
    patched(mp, inp)
    for (mod, name), v in (patches or {}).items():
        mp.setattr(mod, name, v)
    t = FX.synth_t(inp, comp)
    mp.undo()
    FX.patch_boot(mp)
    mp.setattr(K, "p_saved", lambda t_, rep: [])
    patched(mp, inp)
    return t


def write_comp(rep: Path, text: str) -> Path:
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "S_B10_COMP.csv").write_text("# x\nkind,item,text\nverdict,COMP,\"%s\"\n" % text, encoding="utf-8")
    return rep


def test_good_worlds_have_no_problems_and_decisions_are_derived(boot, strong, setb, weak, cbet, sbet, rev, xor):
    for inp, t in (strong, setb, weak, cbet, sbet, rev, xor):
        patched(boot, inp)
        assert all_p(t, inp) == []
        assert t["identity"] <= 1e-12 and (inp["N"], inp["N_wide"], C.M_FAMILY) == (863, 3431, 10) and len(t["stats"][t["stats"]["kind"] == "main"]) == 10
    assert str(dec(strong[1]).loc["B10-DEC", "value"]) == "1" and bool(dec(strong[1]).loc["подтверждение H-B10a", "passed"]) and bool(dec(strong[1]).loc["У к S-RCK", "passed"])
    assert str(dec(setb[1]).loc["B10-DEC", "value"]) == "2" and not bool(dec(setb[1]).loc["У к S-RCK", "passed"]) and bool(dec(setb[1]).loc["У к W5-G", "passed"])
    d = dec(weak[1])
    assert str(d.loc["B10-DEC", "value"]) == "2" and bool(d.loc["H-B10", "passed"]) and not bool(d.loc["подтверждение H-B10a", "passed"])
    assert str(dec(cbet[1]).loc["A-B10", "value"]) == "2" and str(dec(sbet[1]).loc["A-B10", "value"]) == "3" and str(dec(strong[1]).loc["A-B10", "value"]) == "4-5"
    assert str(dec(rev[1]).loc["B10-DEC", "value"]) == "5" and str(dec(rev[1]).loc["A-B10", "value"]) == "1" and str(dec(xor[1]).loc["B10-DEC", "value"]) == "4"
    assert list(strong[1]["dec"]["id"][:4]) == ["H-B10a", "H-B10b", "H-B10", "H-B10R"]


def test_mut_trimmed_dates_in_main_delta_caught(boot, strong):
    inp, t = strong
    real_t, real_s, k = T.table, T.stats, 44

    def trimmed_table(rv, tp, F, ls):
        return real_t(rv[k:], tp[k:], {n: v[k:] for n, v in F.items()}, {n: v[k:] for n, v in ls.items()})

    def trimmed_stats(rv, tp, ls, spa, N, N_wide, act):
        return real_s(rv[k:], tp[k:], {n: v[k:] for n, v in ls.items()}, spa, N, N_wide, act[k:])
    t2 = mut_t(boot, inp, patches={(T, "table"): trimmed_table, (T, "stats"): trimmed_stats})
    assert (t2["table"]["n"] == C.N_D - k).all()
    bad = K.p_qlike(t2, inp)
    assert any("n ≠ 2198" in b for b in bad) and any("обрезка" in b for b in K.p_stats(t2, inp))
    t3 = FX.copy_t(t)
    t3["table"]["first_tplus"] = "2018-03-01"
    assert any("границы дат" in b for b in K.p_qlike(t3, inp))
    assert (t["table"]["n"] == C.N_D).all() and (t["stats"].loc[t["stats"]["kind"] == "main", "n"] == C.N_D).all()


def test_mut_qlike_mean_of_annual_means_caught_n160(boot, strong):
    inp, t = strong
    real = T.table

    def annual(rv, tp, F, ls):
        tb = real(rv, tp, F, ls)
        y = pd.DatetimeIndex(tp).year.to_numpy()
        tb["qlike"] = [float(np.mean([ls[s][y == g].mean() for g in np.unique(y)])) for s in tb["series"]]
        return tb
    t2 = mut_t(boot, inp, patches={(T, "table"): annual})
    assert any("QLIKE" in b for b in K.p_qlike(t2, inp))
    ls = T.losses(inp["rv"], inp["F"])
    assert abs(t["table"].set_index("series").loc[B, "qlike"] - float(ls[B].mean())) < 1e-12            # настоящая таблица: среднее дневных потерь


def test_mut_hb10a_base_not_rck_and_vs_w5g_caught(boot, rev, strong):
    inp, t = rev                                              # S-B10 лучше W5-G, но хуже S-RCK: честный ответ H-B10a — «нет»
    q = t["table"].set_index("series")["qlike"]
    assert q[B] < q[W] and q[B] > q[RK] and not bool(dec(t).loc["H-B10a", "passed"])
    t2 = mut_t(boot, inp, patches={(GD, "RK"): W})                  # настоящий dec_rows с базой W5-G вместо S-RCK
    assert bool(dec(t2).loc["H-B10a", "passed"])
    assert any("H-B10a" in b for b in K.p_dec(t2, inp, NOREP))
    s, ts = strong                                            # только база процентов: проходит по S-RCK, значение — в % QLIKE W5-G
    t3 = FX.copy_t(ts)
    qs = t3["table"].set_index("series")["qlike"]
    t3["dec"].loc[t3["dec"]["id"] == "H-B10a", "value"] = 100.0 * (qs[B] - qs[W]) / qs[W]
    assert any("Δ не в % QLIKE S-RCK" in b for b in K.p_dec(t3, s, NOREP))
    t4 = FX.copy_t(ts)
    t4["table"]["d_S-RCK_pct"] = t4["table"]["d_W5-G_pct"]
    assert any("S-RCK" in b for b in K.p_qlike(t4, s))
    st = FX.copy_t(ts)
    m = st["stats"]
    m.loc[(m["kind"] == "main") & (m["hypothesis"] == "S-B10|S-RCK"), "delta_pct"] = m.loc[(m["hypothesis"] == "S-B10|W5-G") & (m["kind"] == "main"), "delta_pct"].iloc[0]
    assert any("знак или база" in b for b in K.p_stats(st, s))


def test_mut_hb10b_vs_w5g_instead_of_b10p_caught(boot, rev):
    inp, t = rev
    t2 = mut_t(boot, inp, patches={(GD, "BP"): W})
    assert bool(dec(t2).loc["H-B10b", "passed"]) and not bool(dec(t).loc["H-B10b", "passed"])
    bad = K.p_dec(t2, inp, NOREP)
    assert any("H-B10b" in b for b in bad)


def test_mut_holm_n_equals_row_count_caught_n103(boot, strong):
    inp, t = strong
    m = t["stats"]["kind"] == "main"
    p = t["stats"].loc[m, "p_dm"].to_numpy()
    t2 = FX.copy_t(t)
    t2["stats"].loc[m, "p_holm_N"] = S.holm_n(p, len(p))
    assert any("p_holm_N" in b for b in K.p_stats(t2, inp))
    t3 = FX.copy_t(t)
    t3["stats"]["n_holm"] = 10
    assert any("N Холма" in b for b in K.p_stats(t3, inp))
    t4 = FX.copy_t(t)
    t4["stats"].loc[m, "p_holm_Nwide"] = S.holm_n(p, 863)
    assert any("p_holm_Nwide" in b for b in K.p_stats(t4, inp))
    t5 = FX.copy_t(t)
    dd = t5["stats"]["kind"] == "decomp"
    t5["stats"].loc[dd, "p_holm_N"] = S.holm_n(t5["stats"].loc[dd, "p_dm"].to_numpy(), 4)
    assert any("Холм разложения" in b for b in K.p_stats(t5, inp))
    inp2 = dict(inp, N=10, N_wide=10)                          # настоящий compute получил N = числу строк
    t6 = mut_t(boot, inp2)
    assert any("N Холма" in b for b in K.p_stats(t6, inp2)) and any("N ≠ ключу" in b for b in K.p_dm(inp2))
    assert (inp["N"], inp["N_wide"]) == (863, 3431) and (t["stats"]["n_holm"] == 863).all() and len(p) == 10


def test_mut_sign_and_better_worse_words_caught_n125(boot, strong):
    inp, t = strong
    t2 = FX.copy_t(t)
    t2["stats"]["delta_pct"] = -t2["stats"]["delta_pct"]
    assert any("знак или база" in b for b in K.p_stats(t2, inp))
    real = T.verdict
    t3 = mut_t(boot, inp, patches={(T, "verdict"): lambda d, ph, ps, b: real(-d, ph, ps, b)})               # знак Δ в формулировке перевёрнут
    assert any("№ 125" in b or "подтверждено" in b for b in K.p_stats(t3, inp))
    t4 = FX.copy_t(t)
    mm = t4["stats"]["kind"] == "main"
    t4["stats"].loc[mm, "delta_pct"] = 0.1
    t4["stats"].loc[mm, "verdict"] = "лучше S-RCK; подтверждено (p Холма N < 0,05 и p SPA < 0,05)"
    assert any("№ 125" in b for b in K.p_stats(t4, inp))
    t5 = FX.copy_t(t)
    mm = t5["stats"]["kind"] == "main"
    t5["stats"].loc[mm, "delta_pct"] = 0.1
    t5["stats"].loc[mm, "verdict"] = "численно лучше S-RCK; не подтверждено (p Холма N ≥ 0,05 или p SPA ≥ 0,05)"
    assert any("Δ ≥ 0 названо «лучше»" in b for b in K.p_stats(t5, inp))
    t6 = mut_t(boot, inp, patches={(T, "verdict"): lambda d, ph, ps, b: "численно не лучше %s; не подтверждено" % b if d < 0 else "лучше %s; подтверждено" % b})    # «лучше» ↔ «хуже»
    assert K.p_stats(t6, inp)


def test_verdict_known_answers_minus_is_better():
    v = T.verdict
    assert v(-0.5, 0.01, 0.01, "B").startswith("лучше B; подтверждено")
    assert v(-0.5, 0.01, 0.2, "B") == "численно лучше B; не подтверждено (p Холма N ≥ 0,05 или p SPA ≥ 0,05)"
    assert v(-0.5, 0.2, 0.01, "B").startswith("численно лучше")
    assert v(0.5, 0.001, 0.001, "B") == "численно не лучше B; не подтверждено"
    assert v(-0.5, 0.05, 0.01, "B").startswith("численно") and v(0.0, 0.001, 0.001, "B").startswith("численно не лучше")


def test_mut_substituted_number_caught(boot, strong):
    inp, t = strong
    for col, f in (("qlike", lambda v: v * 1.0001), ("d_S-RCK_pct", lambda v: v + 1e-6), ("d_S-RCD_pct", lambda v: v + 1e-6)):
        t2 = FX.copy_t(t)
        i = t2["table"].index[t2["table"]["series"] == B][0]
        t2["table"].loc[i, col] = f(t2["table"].loc[i, col])
        assert K.p_qlike(t2, inp), col
    t3 = FX.copy_t(t)
    j = t3["stats"].index[(t3["stats"]["hypothesis"] == "S-B10|K2") & (t3["stats"]["kind"] == "main")][0]
    t3["stats"].loc[j, "lo90"] += 1e-6
    assert any("интервал" in b for b in K.p_stats(t3, inp))
    t4 = FX.copy_t(t)
    t4["stats"].loc[j, "delta_pct"] += 1e-6
    assert any("знак или база" in b for b in K.p_stats(t4, inp))
    t5 = FX.copy_t(t)
    t5["dec"].loc[t5["dec"]["id"] == "H-B10R", "value"] += 1e-6
    assert any("H-B10R" in b for b in K.p_dec(t5, inp, NOREP))


def test_mut_equivalent_word_and_confirmed_at_p_ge_005_caught_n158(boot, weak):
    inp, t = weak
    assert not t["stats"]["verdict"].str.contains("эквивал").any() and not t["dec"].astype(str).apply(lambda c: c.str.contains("эквивал")).any().any()
    m = t["stats"][t["stats"]["kind"] == "main"]
    assert (m["p_holm_N"] >= 0.05).any() and (m["delta_pct"] < 0).any()
    t2 = mut_t(boot, inp, patches={(T, "verdict"): lambda d, ph, ps, b: "эквивалентно %s" % b if ph >= 0.05 else "лучше %s; подтверждено" % b})   # «эквивалентно» при p ≥ 0,05
    assert any("эквивалент" in b for b in K.p_stats(t2, inp))
    t3 = mut_t(boot, inp, patches={(T, "verdict"): lambda d, ph, ps, b: "лучше %s; подтверждено (p Холма N < 0,05 и p SPA < 0,05)" % b if d < 0 else "численно не лучше %s; не подтверждено" % b})   # p Холма не смотрится
    assert any("№ 158" in b for b in K.p_stats(t3, inp))
    t4 = mut_t(boot, inp, patches={(T, "verdict"): lambda d, ph, ps, b: "лучше %s; подтверждено (p Холма N < 0,05 и p SPA < 0,05)" % b if d < 0 and ph < 0.05 else "численно лучше %s; не подтверждено" % b if d < 0 else "численно не лучше %s; не подтверждено" % b})   # SPA не смотрится
    assert any("№ 158" in b for b in K.p_stats(t4, inp)) or all(r["p_spa_c"] < 0.05 for _, r in t4["stats"][t4["stats"]["kind"] == "main"].iterrows() if r["p_holm_N"] < 0.05)
    t5 = FX.copy_t(t)
    k = t5["stats"]["kind"] == "main"
    t5["stats"].loc[k, "p_holm_N"] = 0.2
    t5["stats"].loc[k, "verdict"] = "лучше X; подтверждено (p Холма N < 0,05 и p SPA < 0,05)"
    assert K.p_stats(t5, inp)


def test_mut_b10dec_1_without_confirmation_or_without_set_b_caught(boot, strong, weak, setb):
    real = GD.decide

    def no_conf(dec_, g, text_a, comp):
        p = dec_.set_index("id")["passed"].map(bool)
        if p["H-B10a"] and p["H-B10b"] and p["У к W5-G"] and p["У к S-RCK"]:
            return "1", "S-B10 превзошёл S-RCK"
        return real(dec_, g, text_a, comp)

    def no_set_b(dec_, g, text_a, comp):
        p = dec_.set_index("id")["passed"].map(bool)
        if p["H-B10a"] and p["H-B10b"] and p["У к W5-G"] and p["подтверждение H-B10a"]:
            return "1", "S-B10 превзошёл S-RCK"
        return real(dec_, g, text_a, comp)
    inp, tw = weak
    assert str(dec(tw).loc["B10-DEC", "value"]) == "2"
    t2 = mut_t(boot, inp, patches={(GD, "decide"): no_conf})
    assert str(dec(t2).loc["B10-DEC", "value"]) == "1"
    assert any("«превзошёл» без подтверждения, без набора А или Б" in b for b in K.p_dec(t2, inp, NOREP)) and any("B10-DEC" in b for b in K.p_dec(t2, inp, NOREP))
    inp, tb = setb
    assert str(dec(tb).loc["B10-DEC", "value"]) == "2"
    t3 = mut_t(boot, inp, patches={(GD, "decide"): no_set_b})
    assert str(dec(t3).loc["B10-DEC", "value"]) == "1"
    assert any("«превзошёл» без подтверждения, без набора А или Б" in b for b in K.p_dec(t3, inp, NOREP))
    inp, ts = strong                                          # порча таблицы: код 1 при ложных строках
    for k_, v in (("подтверждение H-B10a", False), ("У к S-RCK", False), ("У к W5-G", False)):
        t4 = FX.copy_t(ts)
        t4["dec"].loc[t4["dec"]["id"] == k_, "passed"] = v
        assert any(k_.split()[-1] in b or "превзошёл" in b for b in K.p_dec(t4, inp, NOREP)), k_
    t5 = FX.copy_t(tw)
    t5["dec"].loc[t5["dec"]["id"] == "B10-DEC", "value"] = "1"
    assert any("B10-DEC" in b for b in K.p_dec(t5, weak[0], NOREP))


def test_decide_known_answers_each_component_is_needed():
    base = {"H-B10a": True, "H-B10b": True, "У к W5-G": True, "У к S-RCK": True, "подтверждение H-B10a": True, "подтверждение H-B10R": True, "H-B10R": True}

    def mk(**o):
        p = dict(base, **o)
        d = pd.DataFrame([dict(id=k, passed=v, value=0.0) for k, v in p.items()])
        g = pd.DataFrame(dict(set=["к W5-G"], id=["У1-S"], passed=[True], series=[B], value=[0.0]))
        return GD.decide(d, g, "A", None)[0]
    assert mk() == "1"
    for k in ("У к S-RCK", "подтверждение H-B10a"):
        assert mk(**{k: False}) == "2"                         # без любого из условий «превзошёл» невозможен
    assert mk(**{"У к W5-G": False}) == "3" and mk(**{"H-B10a": False}) == "4" and mk(**{"H-B10b": False}) == "4"
    assert mk(**{"H-B10a": False, "H-B10b": False}) == "5"


def test_a_b10_known_answers_order_and_item5_needs_b10s():
    q = {B: 1.0, RK: 1.2, BP: 1.2, BC: 1.1, BS: 1.1}
    assert GD.a_b10(q, None)[0] == "4-5" and GD.a_b10(q, GD.COMP_OK)[0] == "5"
    assert GD.a_b10(q, "π и C компенсируют друг друга")[0] == "4" and "компенсируют" in GD.a_b10(q, "π и C компенсируют друг друга")[1]
    assert GD.a_b10(dict(q, **{BC: 0.9}), GD.COMP_OK)[0] == "2"
    assert GD.a_b10(dict(q, **{BS: 0.9}), GD.COMP_OK)[0] == "3"                           # Q(S-B10) ≥ Q(S-B10S): пункт 5 невозможен
    assert GD.a_b10(dict(q, **{BS: 1.0}), GD.COMP_OK)[0] == "3"                           # равенство — не «лучше»
    assert GD.a_b10(dict(q, **{RK: 0.9}), GD.COMP_OK)[0] == "1" and GD.a_b10(dict(q, **{BP: 1.0}), GD.COMP_OK)[0] == "1"


def test_mut_a_b10_item5_when_q_b10_ge_q_b10s_caught(boot, sbet, tmp_path):
    inp, t = sbet                                              # Q(S-B10) > Q(S-B10S), S-B10 лучше обеих баз и S-B10C
    rep = write_comp(tmp_path / "rep", GD.COMP_OK)
    real = GD.a_b10

    def skips_b10s(q, comp):
        if q[B] < q[RK] and q[B] < q[BP] and q[B] < q[BC]:
            return ("5", "да, численно") if comp == GD.COMP_OK else real(q, comp)
        return real(q, comp)
    t_ok = mut_t(boot, inp, GD.COMP_OK)
    assert str(dec(t_ok).loc["A-B10", "value"]) == "3" and all_p(t_ok, inp, rep) == []
    t2 = mut_t(boot, inp, GD.COMP_OK, patches={(GD, "a_b10"): skips_b10s})
    assert str(dec(t2).loc["A-B10", "value"]) == "5"
    assert any("A-B10 5 ≠ независимому 3" in b for b in K.p_dec(t2, inp, rep))
    inp2, _ = build(C_BETTER)                                  # S-B10C лучше S-B10: честный пункт 2; мутант без проверки S-B10C
    patched(boot, inp2)
    t3 = mut_t(boot, inp2, GD.COMP_OK)
    assert str(dec(t3).loc["A-B10", "value"]) == "2" and not any("A-B10" in b for b in K.p_dec(t3, inp2, rep))
    t4 = mut_t(boot, inp2, GD.COMP_OK, patches={(GD, "a_b10"): lambda q, c: real(dict(q, **{BC: 9.0}), c)})
    assert str(dec(t4).loc["A-B10", "value"]) in "345" and any("A-B10" in b for b in K.p_dec(t4, inp2, rep))


def test_a_b10_uses_comp_from_file_items_4_and_5(boot, strong, tmp_path):
    inp, _ = strong
    for comp, code in (("π и C компенсируют друг друга", "4"), (GD.COMP_OK, "5")):
        rep = write_comp(tmp_path / code, comp)
        t = mut_t(boot, inp, GD.read_comp(rep))
        assert str(dec(t).loc["A-B10", "value"]) == code and all_p(t, inp, rep) == [], comp
        t2 = FX.copy_t(t)
        t2["dec"].loc[t2["dec"]["id"] == "A-B10", "value"] = "5" if code == "4" else "4"
        assert any("A-B10" in b for b in K.p_dec(t2, inp, rep))
    t3 = mut_t(boot, inp, None)                                # COMP в файле нет, а в таблице A-B10 = 5
    t3["dec"].loc[t3["dec"]["id"] == "A-B10", "value"] = "5"
    assert any("A-B10" in b for b in K.p_dec(t3, inp, NOREP))
    assert GD.read_comp(NOREP) is None


def test_mut_contributions_do_not_sum_to_delta_caught(boot, strong):
    inp, t = strong
    t2 = FX.copy_t(t)
    y = t2["years"]
    i = y.index[(y["series"] == B) & (y["base"] == RK) & (y["period"] == "2020")][0]
    y.loc[i, "contrib_pct"] += 1e-9
    assert any("Σ вкладов" in b for b in K.p_dec(t2, inp, NOREP))
    assert t["identity"] <= 1e-12


def test_mut_u5s_without_exclusion_of_best_period_caught(boot, conc):
    inp, t = conc
    patched(boot, inp)
    w = t["guard"]
    u5 = w[(w["id"] == "У5-S") & (w["set"] == "к W5-G")].iloc[0]
    assert not bool(u5["passed"])                              # без лучшего периода (2022) Δ > 0
    others = w[(w["set"] == "к W5-G") & (w["id"].isin(["У1-S", "У2-S", "У3-S", "У6-R"]))]
    assert others["passed"].map(bool).all(), others[["id", "value", "passed"]]
    assert all_p(t, inp) == []
    tot = float(t["years"][(t["years"]["series"] == B) & (t["years"]["base"] == W)]["delta_total_pct"].iloc[0])
    assert tot < 0
    real = GD._cv
    t2 = mut_t(boot, inp, patches={(GD, "_cv"): lambda cnc, h, b, item, key=None: tot if item == "loyo" else real(cnc, h, b, item, key)})   # период не исключён
    g2 = t2["guard"]
    assert bool(g2[(g2["id"] == "У5-S") & (g2["set"] == "к W5-G")].iloc[0]["passed"])
    assert any("набор к W5-G" in b for b in K.p_dec(t2, inp, NOREP))


def test_mut_ktrim_and_constants_changed_caught(boot, strong):
    inp, t = strong
    for name, val in (("KTRIM", 21), ("N_HOLM", 858), ("N_WIDE", 3421), ("M_FAMILY", 6)):
        boot.setattr(C, name, val)
        assert K.p_const(), name
        boot.undo()
        FX.patch_boot(boot)
    boot.setitem(C.THR, "У2-S", 0.6)
    assert K.p_const()
    boot.undo()
    boot.setattr(S, "SEED", 1)
    assert K.p_const()
    boot.undo()
    FX.patch_boot(boot)
    assert K.p_const() == [] and (C.KTRIM, C.N_HOLM, C.N_WIDE, C.M_FAMILY, tuple(C.THR.values())) == (22, 863, 3431, 10, (0.415, 0.50, 1.00))


def test_mut_slice_without_day_and_dm_sha_changed_caught(boot, strong):
    inp, t = strong
    t2 = FX.copy_t(t)
    c = t2["conc"]
    i = c.index[(c["series"] == B) & (c["base"] == RK) & (c["item"] == "no_day")][0]
    c.loc[i, "value"] += 1e-6
    assert any("2022-02-24" in b for b in K.p_slices(t2, inp))
    patched(boot, inp)
    frames = dict(inp["frames"])
    frames[BC] = frames[BC].assign(rv=frames[BC]["rv"] * 1.0000001)          # RV одного ряда Б10 изменён — неизменность D_M (разд. 9)
    assert any("S-B10C" in b for b in K.p_dm(dict(inp, frames=frames)))
    frames2 = dict(inp["frames"])
    frames2["S-RCD"] = frames2["S-RCD"].assign(d=frames2["S-RCD"]["d"] + pd.Timedelta(days=1))
    assert any("S-RCD" in b for b in K.p_dm(dict(inp, frames=frames2)))
    assert K.p_dm(inp) == []


def test_registered_n_own_key_not_later_n178(boot, strong, tmp_path):
    import json
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"S.B10.registered": dict(n=863, n_wide=3431), "S.B10X.registered": dict(n=900, n_wide=3500), "S.RCD.registered": dict(n=858, n_wide=3421)}), encoding="utf-8")
    assert C.registered_n(p) == (863, 3431)                     # свой ключ, не максимум по более поздним
    p.write_text(json.dumps({"S.RCD.registered": dict(n=858, n_wide=3421)}), encoding="utf-8")
    with pytest.raises(SystemExit):
        C.registered_n(p)
    p.write_text(json.dumps({"S.B10.registered": dict(n=863)}), encoding="utf-8")
    with pytest.raises(SystemExit):
        C.registered_n(p)

    def mutant(ckpt):                                          # максимум по всем `S.*.registered`
        cp = json.loads(Path(ckpt).read_text(encoding="utf-8"))
        v = [x for k, x in cp.items() if k.startswith("S.") and k.endswith(".registered")]
        return max(x["n"] for x in v if "n" in x), max(x["n_wide"] for x in v if "n_wide" in x)
    p.write_text(json.dumps({"S.B10.registered": dict(n=863, n_wide=3431), "S.B10X.registered": dict(n=900, n_wide=3500)}), encoding="utf-8")
    assert mutant(p) == (900, 3500)
    inp, _ = strong
    n, nw = mutant(p)
    inp2 = dict(inp, N=n, N_wide=nw)
    t2 = mut_t(boot, inp2)
    bad = K.p_dm(inp2) + K.p_stats(t2, inp2)
    assert any("N ≠ ключу" in b or "N Холма" in b for b in bad)
