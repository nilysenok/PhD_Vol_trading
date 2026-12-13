"""S-T-EVAL (Ж-262; `S_T_SPEC.md` разд. 9.2, 9.5), тестировщик: `t_eval_gd` — защита А / Б (пороги 0,415 / 0,50 / 1,00 / 0, K = 22), H-T1, H-T2 и T-DEC-1…4 из таблиц, Σ вкладов лет = Δ, множество дат.
Известные ответы: ряд T = база·(1 + a) на группе дат ⇒ Δ группы = 100·a точно. Синтетика; боевые выходы не пишутся."""
import numpy as np
import pandas as pd
import pytest

import test_s18_t_eval_fx as FX
from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import t_eval_cfg as C
from models_v2.s18 import t_eval_gd as GD
from models_v2.s18 import t_eval_tab as T

KEYS = ["S-RCKT", "X1_T(S-RCKT)", "S-RCK", "S-RCKTp", "W5-G", "X1", "S-RCD", "K2", "K3", "X1_R(S-RCK)", "S-RCKTs", "S-RCKT0", "S-RCDT"]


def scaled(a_of_t, seed=0):
    """Все базы = B; T и слой T = B·(1 + a(t)); остальные ряды = B."""
    rng = np.random.default_rng(seed)
    tp, _ = FX.calendar()
    b = rng.uniform(0.5, 1.5, len(tp))
    ls = {k: b.copy() for k in KEYS}
    a = np.array([a_of_t(t) for t in tp])
    ls["S-RCKT"] = b * (1 + a)
    ls["X1_T(S-RCKT)"] = b * (1 + a)
    return tp, ls


def guard_of(a_of_t):
    tp, ls = scaled(a_of_t)
    return GD.guard(GD.years(tp, ls), GD.conc(tp, ls))


def passed(g, name, i):
    return bool(g[(g["set"] == name) & (g["id"] == i)]["passed"].iloc[0])


def case(a18, a_h1rest, a_h2, extra=None):
    return lambda t: (extra(t) if extra and extra(t) is not None else a18 if t.year == 2018 else a_h1rest if t.year <= 2021 else a_h2)


@pytest.mark.parametrize("name", ["к W5-G", "к S-RCK"])
def test_thresholds_u1_u2_u3_boundaries_known_answers(name):
    ok = guard_of(case(0.0041, 0.0041, 0.0049))
    assert [passed(ok, name, i) for i in ("У1-S", "У2-S", "У3-S")] == [True, True, True]
    assert not passed(guard_of(case(0.0042, 0.0042, 0.0049)), name, "У1-S")          # Δ h1 = 0,42 > 0,415
    assert not passed(guard_of(case(0.0041, 0.0041, 0.0051)), name, "У2-S")          # Δ h2 = 0,51 > 0,50
    assert passed(guard_of(case(0.0099, 0.0, 0.0)), name, "У3-S") and not passed(guard_of(case(0.0101, 0.0, 0.0)), name, "У3-S")      # 2018: 0,99 / 1,01 против 1,00
    assert passed(guard_of(case(0.0099, 0.0, 0.0)), name, "У1-S")                    # 0,25 % в h1 при 2018 = 0,99 %


def test_u1_value_is_delta_in_percent_of_h1():
    g = guard_of(case(0.0041, 0.0041, 0.0049))
    r = g[(g["set"] == "к S-RCK") & (g["id"] == "У1-S")].iloc[0]
    assert abs(float(r["value"]) - 0.41) < 1e-9 and r["threshold"] == 0.415


def test_u5_without_best_period_and_u6_trim_known_answers():
    uniform = guard_of(lambda t: -0.01)
    for name in ("к W5-G", "к S-RCK"):
        assert passed(uniform, name, "У5-S") and passed(uniform, name, "У6-R") and passed(uniform, name, "набор")
    only25 = guard_of(lambda t: -0.3 if t.year == 2025 else 0.001)      # выигрыш — в одном периоде; без него Δ > 0
    assert not passed(only25, "к S-RCK", "У5-S") and not passed(only25, "к S-RCK", "набор")
    zero = guard_of(lambda t: 0.0)
    assert not passed(zero, "к S-RCK", "У6-R") and not passed(zero, "к W5-G", "У6-R")      # Δ_trim < 0 строго
    pos = guard_of(lambda t: 0.01)
    assert not passed(pos, "к S-RCK", "У6-R") and not passed(pos, "к S-RCK", "набор")


def test_u6_requires_layer_x1_t_too():
    tp, ls = scaled(lambda t: -0.01)
    ls["X1_T(S-RCKT)"] = ls["X1"] * 1.01                                            # слой хуже X1 при F лучше
    g = GD.guard(GD.years(tp, ls), GD.conc(tp, ls))
    assert not passed(g, "к W5-G", "У6-R") and not passed(g, "к S-RCK", "У6-R")


def test_mut_thresholds_changed_are_caught(monkeypatch):
    base = guard_of(case(0.0042, 0.0042, 0.0049))
    assert not passed(base, "к S-RCK", "У1-S")
    monkeypatch.setitem(C.THR, "У1-S", 0.5)                                         # мутант: порог 0,5 вместо 0,415 — известный ответ «не прошла» перестаёт выполняться
    assert passed(guard_of(case(0.0042, 0.0042, 0.0049)), "к S-RCK", "У1-S")
    monkeypatch.undo()
    assert C.THR["У1-S"] == 0.415 and C.KTRIM == 22


def test_years_contributions_sum_to_delta_and_mutation():
    tp, ls = scaled(lambda t: 0.003 * (t.year - 2017) - 0.01)
    y = GD.years(tp, ls)
    assert GD.identity_gap(y) <= 1e-12
    y2 = y.copy()
    i = y2.index[(y2["series"] == "S-RCKT") & (y2["base"] == "S-RCK") & (y2["period"] == "2020")][0]
    y2.loc[i, "contrib_pct"] += 1e-9                                                # вклад подменён — тождество Σ = Δ нарушено
    assert GD.identity_gap(y2) > 1e-12
    ls2 = {k: v[1:] for k, v in ls.items()}
    assert len(tp[1:]) == C.N_D - 1 and not (len(ls2["S-RCKT"]) == C.N_D)           # выброшенная дата — число дат ≠ 2198


def dec_frame(**over):
    v = {"H-T1": True, "H-T2": True, "T против А1b": True, "T против А2": True, "У к W5-G": True, "У к S-RCK": True, "подтверждение H-T1": False, "подтверждение H-T2": False}
    v |= over
    return pd.DataFrame([dict(id=k, passed=p, value=-0.5) for k, p in v.items()])


def test_decide_known_answers_codes_1_to_4_and_texts():
    c1, t1 = GD.decide(dec_frame())
    assert c1 == "1" and "связан с порядком баров" in t1 and "не подтверждено" in t1.lower() and "S-RCK остаётся кандидатом" in t1
    c1c, t1c = GD.decide(dec_frame(**{"подтверждение H-T1": True, "подтверждение H-T2": True}))
    assert c1c == "1" and "предложение владельцу (класс A)" in t1c
    for k in ("T против А1b", "T против А2", "У к W5-G", "У к S-RCK"):
        c, t = GD.decide(dec_frame(**{k: False}))
        assert c == "2" and "не выполнено" in t and "сравнительная версия" in t, k
    c3, t3 = GD.decide(dec_frame(**{"H-T2": False}))
    assert c3 == "3" and "не связан с порядком баров" in t3 and "повтор C" in t3
    c4, t4 = GD.decide(dec_frame(**{"H-T1": False, "H-T2": False}))
    assert c4 == "4" and "не улучшил S-RCK" in t4 and "направление не закрыто" in t4
    assert GD.decide(dec_frame(**{"H-T1": False}))[0] == "4"          # H-T2 без H-T1 — не код 3 и не 2


def test_mut_decide_ignores_one_condition_or_set_is_caught():
    def oracle(fn):
        for k in ("T против А1b", "T против А2", "У к W5-G", "У к S-RCK"):
            assert fn(dec_frame(**{k: False}))[0] == "2", k
        assert fn(dec_frame(**{"H-T2": False}))[0] == "3" and fn(dec_frame(**{"H-T1": False}))[0] == "4"
    oracle(GD.decide)
    def mut(dec):      # набор А не учитывается
        p = dec.set_index("id")["passed"].map(bool)
        return ("1" if p["H-T1"] and p["H-T2"] and p["T против А1b"] and p["T против А2"] and p["У к S-RCK"] else "2" if p["H-T1"] and p["H-T2"] else "3" if p["H-T1"] else "4", "")
    with pytest.raises(AssertionError):
        oracle(mut)


@pytest.fixture
def boot(monkeypatch):
    FX.patch_boot(monkeypatch)
    yield
    monkeypatch.undo()
    S.idx_for.cache_clear()


def pipeline(gain):
    rv, tp, d, F = FX.world(gain=gain)
    ls = T.losses(rv, F)
    tb, st = T.table(rv, tp, F, ls), T.stats(tp, ls, T.spa_blocks(ls), 868, 3441, np.asarray(d >= pd.Timestamp(C.ACTIVE_FROM)))
    yrs, cnc = GD.years(tp, ls), GD.conc(tp, ls)
    g = GD.guard(yrs, cnc)
    par = pd.DataFrame([dict(variant="S-RCKT", kind="months", item="share_theta_nonzero", key="", value=0.4)] + [dict(variant="S-RCKT", kind="lnratio", item="q", key=k, value=v) for k, v in (("q01", -0.1), ("q50", 0.0), ("q99", 0.1))])
    return GD.dec_rows(tb, g, st, par).set_index("id")


@pytest.mark.parametrize("gain,code", [({"S-RCKT": -0.05}, "4"), ({"S-RCKT": 0.02, "S-RCKTp": 0.06}, "3"), ({"S-RCKT": 0.06, "S-RCKTp": 0.01, "S-RCKTs": 0.12}, "2")])
def test_dec_rows_from_tables_codes_2_3_4(boot, gain, code):
    d = pipeline(gain)
    assert str(d.loc["T-DEC", "value"]) == code and d.loc["T-DEC", "text"].strip() != ""
    assert bool(d.loc["H-T1", "passed"]) == (code != "4") and bool(d.loc["H-T2", "passed"]) == (code == "2")


def test_dec_rows_h_t1_h_t2_bases_and_delta_percent(boot):
    rv, tp, d, F = FX.world(gain={"S-RCKT": 0.05})
    q = lambda k: FX.ql(rv, F[k]).mean()
    dd = pipeline({"S-RCKT": 0.05})
    assert abs(dd.loc["H-T1", "value"] - 100 * (q("S-RCKT") - q("S-RCK")) / q("S-RCK")) < 1e-9 and abs(dd.loc["H-T2", "value"] - 100 * (q("S-RCKT") - q("S-RCKTp")) / q("S-RCKTp")) < 1e-9
    assert abs(dd.loc["Δ(А3 к S-RCKT)", "value"] - 100 * (q("S-RCDT") - q("S-RCKT")) / q("S-RCKT")) < 1e-9 and abs(dd.loc["Δ(А2 к S-RCK)", "value"] - 100 * (q("S-RCKT0") - q("S-RCK")) / q("S-RCK")) < 1e-9
    assert dd.loc["подтверждение H-T2", "passed"] in (True, False) and GD.NOTE_G6 in dd.loc["T-DEC", "text"]
