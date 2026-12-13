"""S-AC-EVAL (S_AC_SPEC разд. 8.2–8.3; ADD разд. 4; гейты E.G1, E.G2, A.G4, A.G6), тестировщик: известные ответы таблиц (i)–(iii-н) и I на синтетических рядах потерь с точными множителями (Δ известны),
семейство Холма m = 13 с N своей регистрации (881, не 13 и не максимум по ключам; № 178, № 103), формулировки 8.3, коды AC-DEC по порядку 8.4, правило фразы ⇔ `phrase_ref`. Мутанты — копии `ac_eval_tab.py` / `ac_eval_gd.py` (AC-M31, AC-M28)."""
import itertools

import numpy as np
import pandas as pd
import pytest

import s18_ac_eval_helpers as H
from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import ac_eval_cfg as C
from models_v2.s18 import ac_eval_gd as GD
from models_v2.s18 import ac_eval_tab as T
from models_v2.s18 import ac_spec_chk as SPEC

AC = T.AC


@pytest.fixture(scope="module")
def world():
    tp, ls = H.dates(), H.synth_losses()
    act = np.asarray(tp >= pd.Timestamp(C.ACTIVE_FROM))
    spa = T.spa_blocks(ls)
    return dict(tp=tp, ls=ls, act=act, spa=spa, st=T.stats(None, tp, ls, spa, 881, 3467, act))


def main(st, h, b):
    return st[(st["kind"] == "main") & (st["hypothesis"] == "%s|%s" % (h, b))].iloc[0]


def q(ls, k):
    return float(ls[k].mean())


def test_family_is_13_rows_with_i_and_iii_o_and_constants():
    assert C.M_FAMILY == 13 == len(T.ROWS) and ("S-ACT", "S-RCK") in T.ROWS and ("S-ACO", "S-RCK") in T.ROWS and (AC, "S-ACO") in T.ROWS and (AC, T.I) in T.ROWS
    assert len([r for r in T.ROWS if r[0] == AC]) == 11 and C.THR == {"У1-S": 0.415, "У2-S": 0.50, "У3-S": 1.00} and C.KTRIM == 22
    assert (S.B, S.MEAN_BLOCK, S.SEED) == (10000, 20, 0)


@pytest.mark.parametrize("h,b,mult", [("S-ACT", "S-RCK", 0.98 / 1.00), (AC, "S-ACO", 0.95 / 1.01), ("S-ACO", "S-RCK", 1.01 / 1.00), (AC, "S-ACT", 0.95 / 0.98), (AC, "S-RCK", 0.95), (AC, "S-ACP", 0.95)])
def test_table_two_by_two_signs_and_bases_known_answer(world, h, b, mult):                  # (i), (ii), (iii-о), (iii-н), H-AC4, H-AC2: Δ в % базы, минус — лучше
    r = main(world["st"], h, b)
    assert r["delta_pct"] == pytest.approx(100.0 * (mult - 1.0), abs=1e-9) and r["base"] == b and r["series"] == h
    assert r["qlike_b"] == pytest.approx(q(world["ls"], b)) and r["lo90"] <= r["delta_pct"] <= r["hi90"]


def test_interaction_I_known_answer_percent_of_q_act(world):
    r = main(world["st"], AC, T.I)
    assert r["delta_pct"] == pytest.approx(100.0 * (0.95 - 0.98 - (1.01 - 1.00)) / 0.98, abs=1e-9)         # I = [Q(AC) − Q(ACT)] − [Q(ACO) − Q(RCK)], база Q(ACT)
    assert r["base"] == T.I and r["qlike_b"] == pytest.approx(q(world["ls"], "S-ACT")) and r["delta_pct"] < 0
    assert np.allclose(T.i_loss(world["ls"]), 0.98 / 1.0 * world["ls"]["S-RCK"] + 1.01 * world["ls"]["S-RCK"] - world["ls"]["S-RCK"])


def test_holm_family_13_rows_n_881_not_13_not_max(world):
    st = world["st"]
    m = st[st["kind"] == "main"]
    assert len(m) == 13 and set(m["m_family"]) == {13} and set(m["n_holm"]) == {881} and set(m["n_holm_wide"]) == {3467}
    assert np.allclose(m["p_holm_N"], S.holm_n(m["p_dm"].to_numpy(), 881), equal_nan=True) and np.allclose(m["p_holm_Nwide"], S.holm_n(m["p_dm"].to_numpy(), 3467), equal_nan=True)
    assert (m["p_holm_N"] >= m["p_holm_m"]).all() and (m["p_holm_N"] > m["p_holm_m"]).any()              # N = 881 строже, чем 13 строк
    big = T.stats(None, world["tp"], world["ls"], world["spa"], 900, 3500, world["act"])               # N — аргумент: максимум по ключам (900) дал бы другой p
    assert (big[big["kind"] == "main"]["p_holm_N"].to_numpy() != m["p_holm_N"].to_numpy()).any()


def test_verdict_formulations_known_answers():                                              # разд. 8.3
    v = T.verdict
    assert v(0.1, 0.001, 0.001, "S-ACT") == "численно не лучше S-ACT; не подтверждено" and v(0.0, 0.001, 0.001, "S-ACT").startswith("численно не лучше")
    assert v(-1.0, 0.01, 0.01, "S-ACT") == "лучше S-ACT; подтверждено (p Холма N < 0,05 и p SPA < 0,05)"
    assert v(-1.0, 0.06, 0.01, "S-ACT").startswith("численно лучше S-ACT; не подтверждено") and v(-1.0, 0.01, 0.06, "S-ACT").startswith("численно лучше S-ACT; не подтверждено")
    assert v(-1.0, 0.01, None, "S-RCK") == "лучше S-RCK; подтверждено (p Холма N < 0,05)" and v(-1.0, 0.06, None, "S-RCK").startswith("численно лучше") and "эквивалентно" not in v(-1.0, 0.5, 0.5, "S-RCK")


def test_verdict_column_in_stats_uses_holm_only_for_i_ii_iii_o_i_and_spa_for_rest(world):
    st = world["st"]
    for h, b in ((("S-ACT", "S-RCK")), (AC, "S-ACO"), ("S-ACO", "S-RCK"), (AC, T.I)):
        assert "SPA" not in main(st, h, b)["verdict"] and not T.need_spa(h, b)
    for b in ("S-ACT", "S-ACP", "S-RCK"):
        assert T.need_spa(AC, b)
    r = main(st, AC, "S-ACT")
    assert r["verdict"] == T.verdict(r["delta_pct"], r["p_holm_N"], r["p_spa_c"], "S-ACT")


# ---- мутанты AC-M31 ----
def _stats(m, w, **kw):
    return m.stats(None, w["tp"], w["ls"], w["spa"], 881, 3467, w["act"])


def test_mutation_holm_n_equals_row_count_is_caught(world, tmp_path):                       # N Холма = числу строк (№ 103)
    m = H.mutant(T, tmp_path, ("S.holm_n(p, N), S.holm_n", "S.holm_n(p, len(p)), S.holm_n"))
    got, want = _stats(m, world)["p_holm_N"].to_numpy(), world["st"]["p_holm_N"].to_numpy()
    assert not np.allclose(got, want, equal_nan=True)


def test_mutation_i_and_iii_o_out_of_family_is_caught(world, tmp_path):
    m = H.mutant(T, tmp_path, ('+ ((AC, I), ("S-ACT", "S-RCK"), ("S-ACO", "S-RCK"))', "+ ((AC, I),)"))
    assert len(m.ROWS) == 11 != len(T.ROWS)


def test_mutation_sign_swapped_is_caught(world, tmp_path):                                  # AC-M31: знак перепутан (h и b местами)
    m = H.mutant(T, tmp_path, ('return AT._row(kind, win, "%s|%s" % (h, b), h, b, ls, tp, m)', 'return AT._row(kind, win, "%s|%s" % (h, b), b, h, ls, tp, m)'))
    r = main(_stats(m, world), "S-ACT", "S-RCK")
    assert r["delta_pct"] > 0 and main(world["st"], "S-ACT", "S-RCK")["delta_pct"] < 0


def test_mutation_i_base_wrong_is_caught(world, tmp_path):                                  # база I — Q(S-RCK) вместо Q(S-ACT)
    m = H.mutant(T, tmp_path, ('/ ls["S-ACT"][m].mean()', '/ ls["S-RCK"][m].mean()'))
    assert main(_stats(m, world), AC, T.I)["delta_pct"] != pytest.approx(main(world["st"], AC, T.I)["delta_pct"], abs=1e-6)


# ---- правило фразы A.G4 ----
def _st(i, ii, iii):
    """Строки main для (i), (ii), (iii-н): (Δ, p Холма, [p SPA])."""
    rows = [dict(kind="main", hypothesis="S-ACT|S-RCK", delta_pct=i[0], p_holm_N=i[1], p_spa_c=np.nan), dict(kind="main", hypothesis="%s|S-ACO" % AC, delta_pct=ii[0], p_holm_N=ii[1], p_spa_c=np.nan),
            dict(kind="main", hypothesis="%s|S-ACT" % AC, delta_pct=iii[0], p_holm_N=iii[1], p_spa_c=iii[2])]
    return pd.DataFrame(rows)


CASES = list(itertools.product((-1, 1), (0.01, 0.2), (-1, 1), (0.01, 0.2), (-1, 1), ((0.01, 0.01), (0.01, 0.2), (0.2, 0.01), (0.2, 0.2))))


@pytest.mark.parametrize("si,pi,sii,pii,siii,piii", CASES)
def test_phrase_iff_phrase_ref_on_all_cases(si, pi, sii, pii, siii, piii):
    i, ii, iii = (si * 1e-3, pi), (sii * 1e-3, pii), (siii * 1e-3, *piii)
    want = SPEC.phrase_ref(i, ii, iii)
    assert GD.phrase(_st(i, ii, iii)) == want
    assert want == (si < 0 and pi < 0.05 and sii < 0 and pii < 0.05 and not (siii < 0 and piii[0] < 0.05 and piii[1] < 0.05))


@pytest.mark.parametrize("pair", [("    return better(st, \"S-ACT\", \"S-RCK\") and better(st, AC, \"S-ACO\") and not better(st, AC, \"S-ACT\")", "    return better(st, \"S-ACT\", \"S-RCK\") and better(st, AC, \"S-ACO\") and better(st, AC, \"S-ACT\")"),
                                  ("    return better(st, \"S-ACT\", \"S-RCK\") and better(st, AC, \"S-ACO\") and not better(st, AC, \"S-ACT\")", "    return better(st, \"S-ACT\", \"S-RCK\") and not better(st, AC, \"S-ACT\")"),
                                  ("    return better(st, \"S-ACT\", \"S-RCK\") and better(st, AC, \"S-ACO\") and not better(st, AC, \"S-ACT\")", "    return not better(st, AC, \"S-ACT\")")])
def test_mutation_phrase_rule_is_caught(tmp_path, pair):                                    # AC-M28: фраза не при исходе или при другом исходе
    m = H.mutant(GD, tmp_path, pair)
    diff = [c for c in CASES if m.phrase(_st((c[0] * 1e-3, c[1]), (c[2] * 1e-3, c[3]), (c[4] * 1e-3, *c[5]))) != SPEC.phrase_ref((c[0] * 1e-3, c[1]), (c[2] * 1e-3, c[3]), (c[4] * 1e-3, *c[5]))]
    assert diff


def test_phrase_text_constant_and_positive_case_known():
    assert GD.PHRASE == "улучшение обучения и польза часов — разные выводы"
    assert GD.phrase(_st((-1e-3, 0.01), (-1e-3, 0.01), (-1e-3, 0.2, 0.01))) is True
    assert GD.phrase(_st((-1e-3, 0.01), (-1e-3, 0.01), (-1e-3, 0.01, 0.01))) is False and GD.phrase(_st((1e-3, 0.01), (-1e-3, 0.01), (1e-3, 0.2, 0.2))) is False


# ---- коды AC-DEC (8.4): порядок, результат, следующий шаг ----
def _dec(h1=True, h2=True, lvl=True, conf=True, d1=-3.0, d2=-2.0, d3=-1.0):
    ids = {"H-AC1": h1, "H-AC2": h2, "LVL": lvl, "подтверждение H-AC1": conf}
    dec = pd.DataFrame([dict(id=k, passed=v) for k, v in ids.items()])
    qs = {AC: 100.0, "S-ACT": 100.0 / (1 + d1 / 100), "S-ACP": 100.0 / (1 + d2 / 100), C.LVL: 100.0 / (1 + d3 / 100)}
    tbl = pd.DataFrame(dict(series=list(qs), qlike=list(qs.values())))
    return dec, tbl, pd.DataFrame([dict(kind="main", hypothesis="%s|S-ACT" % AC, p_holm_N=0.123)])


@pytest.mark.parametrize("kw,code,ans,res", [(dict(h1=False, h2=False, lvl=False, conf=False), "5", "нет", "не лучше календарной"), (dict(h2=False, lvl=False, conf=False), "4", "нет", "не лучше сдвинутой активности"),
                                               (dict(lvl=False, conf=False), "3", "нет", "помесячным уровнем"), (dict(conf=False), "2", "численно да, не подтверждено", "численно лучше календарной памяти"), ({}, "1", "да", "лучше календарной при одинаковом обучении")])
def test_decide_order_result_next_step_and_answer(kw, code, ans, res):
    c, text, a = GD.decide(*_dec(**kw))
    assert (c, a) == (code, ans) and res in text and "Следующий шаг: " + GD.NEXT[code] in text and text.endswith(GD.OWN) and GD.NEXT[code] and "параметры восстановлены" not in text and "эквивалентно" not in text
    assert ("Δ" in text) and any(ch.isdigit() for ch in text)


def test_decide_answer_yes_only_at_code_1_and_first_failed_wins():
    for kw in itertools.product((True, False), repeat=4):
        h1, h2, lvl, conf = kw
        c, _, a = GD.decide(*_dec(h1, h2, lvl, conf))
        want = "5" if not h1 else "4" if not h2 else "3" if not lvl else "2" if not conf else "1"
        assert c == want and (a == "да") == (c == "1")


def test_decide_numbers_come_from_inputs_not_constants():
    t1 = GD.decide(*_dec(h1=False, d1=1.234))[1]
    t2 = GD.decide(*_dec(h1=False, d1=2.345))[1]
    assert t1 != t2 and "1,2" in t1 and "2,3" in t2


@pytest.mark.parametrize("pair,kw,code", [
    (('    elif not p["H-AC2"]:\n', '    elif False:\n'), dict(h2=False), "4"), (('    elif not p["LVL"]:\n', '    elif False:\n'), dict(lvl=False), "3"),
    (('    elif not p["подтверждение H-AC1"]:\n', '    elif False:\n'), dict(conf=False), "2"), (('{"1": "да", "2": "численно да, не подтверждено"}', '{"1": "да", "2": "да"}'), dict(conf=False), "2"),
    (('"1": "предложение владельцу (класс A); до решения S-RCK — основная база"', '"1": "-"'), {}, "1")])
def test_mutation_decide_is_caught(tmp_path, pair, kw, code):
    m = H.mutant(GD, tmp_path, pair)
    assert m.decide(*_dec(**kw)) != GD.decide(*_dec(**kw))
