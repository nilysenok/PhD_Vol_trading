"""W9-X, честный код: известные ответы (b̂ = W8-U1, вложения, mean_T A = 1, лемма, PIT, сдвиг, отказы) и реальный ряд W9-U1n (skipif — файла нет до регистрации).
Реальной RV не используется (мир — RV_syn над F_A). Seeds — в шапке `test_s18_wx_ver.py`. Чтение сохранённых параметров W8-U1 — без rv и без потерь (как `wx_chk --pre`, шаг src)."""
from __future__ import annotations

import ast
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

import test_s18_wx_pitver as P
import test_s18_wx_ver as V
from test_s18_wx_ver import SM, UW, XW

REAL = XW.OUT / "W9-U1n.parquet"
REAL_E = XW.OUT / "W9-U1ne.parquet"


def test_operator_is_ws_model_final_known_answer():
    """Оператор на малом примере: hT = (0, ln 2) → m = ln 1,5; hR = (−1; 0,5; 2) обрезаются в [0; ln 2]; mean_T e^{final(hT, hT)} = 1."""
    hT = np.array([0.0, np.log(2.0)])
    lnA, m, nc = SM.final(hT, np.array([-1.0, 0.5, 2.0]))
    assert abs(m - np.log(1.5)) < 1e-15 and nc == 2
    assert np.allclose(lnA, [0 - np.log(1.5), 0.5 - np.log(1.5), np.log(2.0) - np.log(1.5)], atol=1e-15)
    assert abs(np.mean(np.exp(SM.final(hT, hT)[0])) - 1.0) < 1e-15 and SM.prop(hT) == (SM.prop(hT)[0], 0)


def test_b_hat_equals_w8_u1_bitwise_synthetic():
    V.a_src_bitwise(XW)


def test_ln_a_equals_independent_formula_and_mean_t_a_is_one_on_every_month():
    nclip = V.a_expected(XW)
    assert nclip > 0, "ни одна строка R не обрезана ни в одном из миров — мутанты «границы не по T» неотличимы"


def test_u1n_equals_ws2n_path_over_fa_bitwise():
    V.a_ws2n(XW)


def test_empty_pool_gives_fa_bitwise():
    V.a_empty_pool(XW)


def test_constant_h_gives_fa_bitwise():
    V.a_const_h(XW)


def test_lemma_shift_of_target_moves_only_intercept():
    V.a_lemma()


def test_lemma_check_is_not_vacuous_penalised_intercept_breaks_it():
    lam = V.QM.lam_vec(V.QM.LAM_L, V.QM.LAM_Q, 7) + np.r_[0.25, np.zeros(6)]
    with pytest.raises(AssertionError):
        V.a_lemma(lam)


def test_level_property_summary_in_three_worlds():
    n = len(V.D0()["d"])
    for kind in ("null", "red", "bias"):
        Ds = V.world(kind)
        parts = XW.walk(Ds, "wx1n", src=V.src_of(kind, "wx1n"))
        assert XW.SW._prop_bad(Ds, parts) == [] and sum(r["active"] for _, _, r in parts) == 75
        lnA = XW._lnA(parts, n)
        assert np.isfinite(lnA).all() and not lnA[Ds["masks"]["main"]].any()


def test_u1n_differs_from_u1_by_month_constant_only():
    V.a_const_bad(XW)


def test_nonvacuous_u1n_differs_from_u1_and_fa_in_bias_world():
    Ds = V.world("bias")
    a = V.run_df(XW, Ds, "wx1n", src=V.src_of("bias", "wx1n"))["lnA"].to_numpy()
    u = UW.assemble(Ds, "wu1", UW.walk(Ds, "wu1"))["lnA"].to_numpy()
    assert np.abs(a - u).max() > 1e-8 and np.abs(a).max() > 1e-8


def test_pit_future_corruption_does_not_change_past():
    P.a_pit_future(XW)


def test_pit_pool_pair_depends_on_rv_and_fa_not_on_srck():
    P.a_pit_pair(XW)


def test_fixed_b_hat_level_does_not_depend_on_rv_fa_or_srck_of_pool():
    P.a_fixed_b(XW)


def test_closed_plus_one_refused_with_honest_b_hat():
    P.a_guard_w9(XW)


def test_closed_plus_one_refused_by_guard_when_source_sizes_agree():
    P.a_guard_isolated(XW)


def test_default_pool_is_closed_pairs_only():
    P.a_default_pool(XW)


def test_u1ne_shift_252_sessions_no_wraparound():
    V.a_shift(XW)


def test_no_run_without_registration(monkeypatch, tmp_path):
    P.a_register(XW, monkeypatch, tmp_path)


def test_repeat_write_refused(monkeypatch, tmp_path):
    P.a_repeat(XW, monkeypatch, tmp_path)


def test_unknown_variant_not_written(monkeypatch):
    P.a_run_unknown(XW, monkeypatch)


def test_source_sha_substitution_refused(monkeypatch, tmp_path):
    P.a_src_sha(XW, monkeypatch, tmp_path)


def test_src_bad_detects_substituted_parameters_with_consistent_sha(monkeypatch, tmp_path):
    P.a_src_bad(XW, monkeypatch, tmp_path)


def test_src_bad_clean_on_saved_w8_series():
    D = V.D0()
    for v in V.VARS:
        assert XW.src_bad(D, v, XW.params_saved(D, v)) == []


def test_params_saved_equal_columns_of_saved_series():
    """Независимое чтение W8-U1: p0…p6 каждого активного месяца = `params_saved` побитно (b̂ W9-U1n = W8-U1)."""
    D = V.D0()
    s = pd.read_parquet(UW.OUT / "W8-U1.parquet", columns=["refit", "active"] + XW.PC)
    for (a, _, r) in XW.params_saved(D, "wx1n"):
        if r["active"]:
            row = s.iloc[a][XW.PC].to_numpy(float)
            assert row.tobytes() == r["p"][:7].tobytes(), "месяц %d: p0…p6 ≠ сохранённому W8-U1" % a


def test_check_reads_only(monkeypatch, tmp_path):
    P.a_check_readonly(XW, monkeypatch, tmp_path)


def test_check_flags_level_violation(monkeypatch):
    P.a_check_flags(XW, monkeypatch, "lev")


def test_check_flags_gap_violation(monkeypatch):
    P.a_check_flags(XW, monkeypatch, "const")


@pytest.mark.skipif(not (REAL.exists() and REAL_E.exists()), reason="реальные ряды W9 не записаны")
@pytest.mark.parametrize("what", ["lev", "const"])
def test_check_with_saved_series_flags_concrete_reason(monkeypatch, what):
    """Реальные ряды на месте: ветка сверки с записанным рядом; причина — конкретная (lev: флаг свойства; const: ряд ≠ повторный walk)."""
    P.a_check_flags(XW, monkeypatch, what)


def test_no_forbidden_seed_in_walk_module_and_no_roll():
    t = ast.parse((V.ROOT / "models_v2/s18/wx_walk.py").read_text(encoding="utf-8"))
    bad = [n.value for n in ast.walk(t) if isinstance(n, ast.Constant) and isinstance(n.value, int) and 53000 <= n.value <= 57999]
    assert not bad, bad
    assert not [n for n in ast.walk(t) if isinstance(n, ast.Attribute) and n.attr in ("roll", "ffill", "bfill")], "перенос/подстановка в wx_walk"


def test_team_scan_clean():
    from models_v2.s18 import w1_guard as GU
    assert "W9" in GU.WAVE_TEAMS and GU.WAVE_TEAMS["W9"] == "X"
    assert GU.team_scan("X") == []


def test_files_unchanged_since_admit():
    """Допуск записан (ADMIT.json): sha файлов команды теперь = записанным — правки после допуска нет."""
    from models_v2.s18 import wx_chk as XC
    import test_s18_wx_regver as R
    if not XC.ADMIT.exists():
        pytest.skip("ADMIT.json ещё нет")
    rec = json.loads(XC.ADMIT.read_text(encoding="utf-8"))
    R.a_files_since_admit()       # допустимо расхождение только REG.json = замороженная версия + переразметка W9-U1ne
    R.a_reg_marking()
    assert rec["v"] == "wx-admit-1" and rec["read_only"] is True


@pytest.mark.skipif(not (REAL.exists() and REAL_E.exists()), reason="ряды W9-U1n / W9-U1ne ещё не записаны (до регистрации)")
def test_real_series_known_answers():
    D = V.D0()
    for var, f, saved in (("wx1n", REAL, "W8-U1.parquet"), ("wx1ne", REAL_E, "W8-U1e.parquet")):
        df, u = pd.read_parquet(f), pd.read_parquet(UW.OUT / saved)
        assert len(df) == 2198 and np.isfinite(df["F"]).all() and (df["F"] > 0).all()
        assert all(df[c].to_numpy().tobytes() == u[c].to_numpy().tobytes() for c in XW.PC), "%s: p0…p6 ≠ %s побитно" % (var, saved)
        again = XW.assemble(D, var, XW.walk(D, var, src=XW.params_saved(D, var)))
        assert all(df[c].to_numpy().tobytes() == again[c].to_numpy().tobytes() for c in again.columns if c != "rv"), "%s: ряд ≠ повторному walk" % var
        early, msk = df["d"].to_numpy("datetime64[ns]") < np.datetime64("2020-08-03"), df["masked"].to_numpy(bool)
        assert df["F"].to_numpy()[early | msk].tobytes() == D["F0"][early | msk].tobytes(), "до включения и в маске F ≠ F_A"
        gap = (df["lnA"] - u["lnA"]).to_numpy()
        for _, g in df.assign(gap=gap, act=df["active"] & ~df["masked"]).groupby("refit"):
            gg = g.loc[g["act"], "gap"].to_numpy()
            assert gg.size == 0 or np.ptp(gg) <= 1e-12, "ln A − ln A_U1 не постоянна в месяце"
