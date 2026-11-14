"""TA-SYN, тестировщик (Y.G1–Y.G4): честные проверки на коде автора — предикаты `test_s18_ta_syn_p`; повтор против независимой сборки; k и разрывы против эталона;
`--check*` только читают. Полный допуск R = 200 — под TA_SLOW=1. Тесты не пишут в data/, docs/, боевой CHECKPOINT (№ 145)."""
import importlib
import os

import numpy as np
import pytest

import test_s18_ta_core_h as CH
import test_s18_ta_syn_h as H
import test_s18_ta_syn_p as P
import test_s18_ta_syn_p2 as P2

S = H.mod()
RW = importlib.import_module("models_v2.s18.ta_syn_rows")
CHK = importlib.import_module("models_v2.s18.ta_syn_chk")
CHK2 = importlib.import_module("models_v2.s18.ta_syn_chk2")
SERIES = ("TA1", "TA", "TAC", "TAX", "TAP")


def test_truth_gaps_and_e_measure_known_answers():
    assert P.bad_truth(S) == []


def test_z_is_iv_syn_noise_seed_sequence_one_call_per_rep():
    assert P.bad_z(S) == [] and np.array_equal(S.noise_of(5), H.noise(5)) and S.noise_of(0).shape == (2198,)


def test_rep_goes_through_ta_core_series_on_Y_of_truth():
    assert P.bad_boevoj(S) == []


def test_synthetic_does_not_read_real_rv():
    assert P.bad_iso(S) == [] and P.ast_bad(RW) == [] and P.ast_bad(CHK) == []


def test_rules_k_before_procedure_R_200_thresholds_admit_through_run():
    assert P.bad_rules(S, RW) == []


def test_rep_equals_independent_assembly_of_five_series():
    """`one` = независимая сборка: Y = F*·Z, ta_core.series на (Y, M̃, C̃), e и Q по формулам спецификации; выбор α и b."""
    X = H.inp()
    for scen, kd, k, r in (("speed", "TA", 4, 0), ("mean", "TAC", 1, 2), ("zero", "TA1", 4, 1)):
        M, C = H.tilde(X, k)
        Z = H.noise(r)
        Y, Fs = H.truth_own(Z, M, C, X, kd)
        o = S.one((scen, k, r))
        assert o["qor"] == pytest.approx(float(np.mean(Z - np.log(Z) - 1.0)), rel=1e-14)
        for kind in SERIES:
            s = CH.mod().series(kind, Y, M, C, X)
            assert o["e"][kind] == pytest.approx(H.e_of(s["F"], Fs), rel=1e-9, abs=1e-15)
            assert o["Q"][kind] == pytest.approx(float(np.mean(CH.ql(Y, s["F"]))), rel=1e-9)
        sa = CH.mod().series("TAX", Y, M, C, X)
        assert o["bnz"] == pytest.approx(float(np.mean(sa["b"][X["mstart"]] != 0)))
        assert o["e_star"] == 0.0
    o = S.one(("speed", 4, 0))
    assert o["e"]["TA1"] > o["e"]["TA"] and o["e"]["TAC"] > o["e"]["TA"]       # на «скорости» ряды неверного класса хуже: тест различим (№ 184)


def test_plan_g_and_q_or_equal_independent_formulas(monkeypatch):
    monkeypatch.setattr(S, "PROCS", 1)
    pl = S.plan(reps=2)
    for k in (1, 2, 3, 4):
        own = [H.gaps_own(k, r) for r in range(2)]
        assert pl["g_1"][k] == pytest.approx(np.mean([g[0] for g in own]), rel=1e-9)
        assert pl["g_C"][k] == pytest.approx(np.mean([g[1] for g in own]), rel=1e-9)
    Zs = [H.noise(r) for r in range(2)]
    assert pl["Q_or"] == pytest.approx(float(np.mean([np.mean(z - np.log(z) - 1.0) for z in Zs])), rel=1e-12)
    assert all(g > 0 for g in pl["g_C"].values()) and pl["g_C"][4] > pl["g_C"][1]


def sub(tmp_path, name):
    d = tmp_path / name
    d.mkdir()
    return d


def test_check_syn_clean_on_consistent_files_and_flags_tampering(tmp_path):
    assert P2.bad_check_syn(CHK, S, RW, sub(tmp_path, "a")) == []
    assert P2.bad_check_syn(CHK, S, RW, sub(tmp_path, "b"), tamper="admitted")      # admitted в ключе не выведен из частей
    assert P2.bad_check_syn(CHK, S, RW, sub(tmp_path, "c"), tamper="csv")           # значение CSV ≠ пересчёту побитно (ключ согласован)


def test_run_notices_write_and_check_truth_is_read_only(tmp_path, monkeypatch):
    assert P2.bad_run_detects(CHK, sub(tmp_path, "r")) == []
    monkeypatch.setenv("TA_WATCH_EXTRA", str(sub(tmp_path, "extra")))
    assert P2.bad_readonly(CHK, CHK.check_truth, "check_truth") == []
    assert P2.bad_readonly(CHK, CHK2.check_iso, "check_iso") == []


@pytest.mark.skipif(not S.CSV.exists(), reason="S_TA_SYN.csv ещё не записан (--write автора)")
def test_check_rules_read_only(tmp_path, monkeypatch):
    monkeypatch.setenv("TA_WATCH_EXTRA", str(sub(tmp_path, "extra")))
    assert P2.bad_readonly(CHK, CHK2.check_rules, "check_rules") == []


@pytest.mark.skipif(not os.environ.get("TA_SLOW"), reason="полный R = 200 (≈ 3 мин, 2 процесса): TA_SLOW=1")
def test_full_admission_r200_read_only_and_consistent():
    before = H.snapshot()
    a = S.admit()
    v = {k: x for k, x, _ in a["rows"]}
    assert v["A.R"] == 200 and a["plan"]["k"] in (1, 2, 3, 4) and v["A.k"] == a["plan"]["k"]
    adm = RW.admission(v)
    assert adm["admitted"] == a["adm"]["admitted"] == (adm["a"] and adm["b"] and adm["c"])
    assert v["S.zero.e_pct.TA1.mean"] >= 0 and all(np.isfinite(x) for k, x, s in a["rows"] if s == "допуск")
    assert H.snapshot() == before
