"""TA-SYN, тестировщик: мутации TA-M8, M10, M14, M17, M18 (S_TA_SPEC разд. 10) — копии модулей автора в памяти с точечной заменой (`test_s18_ta_syn_p.mutant`);
каждая ловится своим предикатом, и сообщение называет причину (не «что-нибудь упало»). Честные предикаты на коде автора пусты — `test_s18_ta_syn_chk.py`. Диск не пишется (№ 145)."""
import importlib

import pytest

import test_s18_ta_syn_h as H
import test_s18_ta_syn_p as P
import test_s18_ta_syn_p2 as P2

RW = importlib.import_module("models_v2.s18.ta_syn_rows")
CHK = importlib.import_module("models_v2.s18.ta_syn_chk")
INP = '_w["x"] = T.inputs()'


def syn(*repl):
    return P.mutant(P.SYN, list(repl), "ta_syn_mut")


def has(msgs, part):
    assert any(part in m for m in msgs), (part, msgs)


# ---- TA-M8: синтетика над реальной RV ----

def test_m8_inputs_with_real_rv_is_caught():
    m = syn((INP, '_w["x"] = T.inputs(True)', 1))
    msgs = P.bad_iso(m)
    has(msgs, "inputs() с аргументом")
    has(msgs, "read_parquet читает rv")


def test_m8_Y_replaced_by_real_rv_before_recursion_is_caught_dynamically():
    m = syn(("    Y, Fs = truth(Z, M, C, X, TRUTH[scen])\n", '    Y, Fs = truth(Z, M, C, X, TRUTH[scen])\n    Y = X.get("rv", Y)\n', 1))
    has(P.bad_iso(m), "X['rv']")


# ---- TA-M10: --check пишет файл ----

def test_m10_check_truth_writing_a_file_is_caught(tmp_path, monkeypatch):
    d = tmp_path / "extra"
    d.mkdir()
    monkeypatch.setenv("TA_WATCH_EXTRA", str(d))
    old = "    bad = truth_bad()\n"
    m = P.mutant(P.CHK, [(old, old + '    import os, pathlib\n    pathlib.Path(os.environ["TA_WATCH_EXTRA"], "w.txt").write_text("x")\n', 1)], "chk_mut")
    has(P2.bad_readonly(m, m.check_truth, "check_truth"), "изменила файлы")
    assert (d / "w.txt").exists()          # мутант действительно писал: снимок различал не пустоту


def test_m10_run_without_before_after_comparison_is_caught(tmp_path):
    m = P.mutant(P.CHK, [("    if after != before:\n", "    if False:\n", 1)], "chk_mut")
    has(P2.bad_run_detects(m, tmp_path), "не заметил запись")


# ---- TA-M14: проверка минует ta_core.series / ta_syn.run / ta_syn.admit ----

def test_m14_rep_without_ta_core_series_is_caught():
    m = syn(("s = T.series(kind, Y, M, C, X)", 's = dict(F=Fs, alpha=np.zeros((N, 2)), alpha_eff=np.ones(N), b=np.zeros(N))', 1))
    has(P.bad_boevoj(m), "не вызывает ta_core.series")


def test_m14_admit_without_ta_syn_run_is_caught():
    old = 'runs = {"speed": run("speed", k, reps), "zero": run("zero", k, reps), "mean": run("mean", k, reps)}'
    m = syn((old, 'runs = {n: [one((n, k, r)) for r in range(reps)] for n in ("speed", "zero", "mean")}', 1))
    has(P.bad_rules(m, RW), "admit не вызывает ta_syn.run")


def test_m14_check_syn_without_admit_is_caught(tmp_path):
    (tmp_path / "x").mkdir()
    m = P.mutant(P.CHK, [("        a = S.admit()", "        a = dict(plan=dict(k=4, k_bound=True, g_1={}, g_C={}, Q_or=1.0), rows=[], adm={}, sec=0.0)", 1)], "chk_mut")
    has(P2.bad_check_syn(m, H.mod(), RW, tmp_path / "x"), "не вызывает ta_syn.admit")


# ---- TA-M17: разрыв g при α*, знак e, e(F*) = 0 ----

def test_m17_gap_with_selected_alpha_instead_of_alpha_star_is_caught():
    old = 'pis, _ = T.recurse(T.qlike(Y, C), T.qlike(Y, M), X["s"], X["ncl"], lambda i: (astar, astar), mult_of(kind, X))\n    return T.final(M, C, pis[np.arange(X["n"]), X["s"]], X)'
    m = syn((old, 'return T.series(kind, Y, M, C, X)["F"]', 1))
    msgs = P.bad_truth(m)
    has(msgs, "F с α* на Y ≠ F* побитно")
    has(msgs, "разрыв g ≠ эталону")


def test_m17_e_with_minus_sign_is_caught():
    m = syn(("    return float(np.mean(r - np.log(r) - 1.0))", "    return -float(np.mean(r - np.log(r) - 1.0))", 1))
    has(P.bad_truth(m), "e(F*) ≠ 0 или e ≠ r − ln r − 1")
    has(P.bad_truth(m), "e(F) < 0")


def test_m17_e_of_truth_not_zero_is_caught():
    m = syn(("    return float(np.mean(r - np.log(r) - 1.0))", "    return float(np.mean(r - np.log(r) - 1.0)) + 1e-3", 1))
    has(P.bad_truth(m), "e(F*) ≠ 0")


def test_m17_wrong_alpha_star_is_caught():
    m = syn(("0.15, -0.15, 0.005, 0.05,", "0.15, -0.15, 0.005, 0.03,", 1))
    msgs = P.bad_truth(m)
    assert msgs and any("истина ≠ эталону" in s or "константы" in s or "разрыв" in s for s in msgs)


# ---- TA-M18: k по выходу процедуры, R ≠ 200, пороги ----

def test_m18_k_by_procedure_output_is_caught():
    m = syn(("res = _map(gaps, [(k, r) for k in KGRID for r in range(reps)])", 'res = _map(one, [("speed", k, r) for k in KGRID for r in range(reps)])', 1))
    has(P.bad_rules(m, RW), "k выбран по выходу процедуры")


def test_m18_R_100_is_caught():
    m = syn(('"S.TA.SYN", 200,', '"S.TA.SYN", 100,', 1))
    msgs = P.bad_rules(m, RW)
    has(msgs, "константы")
    has(msgs, "R по умолчанию")


def test_m18_k_threshold_and_bound_rule_are_caught():
    has(P.bad_rules(syn(("0.15, -0.15, 0.005, 0.05", "0.15, -0.15, 0.007, 0.05", 1)), RW), "choose")
    has(P.bad_rules(syn(("return KGRID[-1], True", "return KGRID[0], True", 1)), RW), "choose")


@pytest.mark.parametrize("old,new,cnt,part", [("S.SHARE_MIN", "0.13", 3, "порог доли 0,15"), ("S.NULL_MIN", "-0.13", 4, "порог −0,15"),
                                              ("d_tap < 0", "d_tap <= 0", 1, "строго")])
def test_m18_admission_thresholds_are_caught(old, new, cnt, part):
    m = P.mutant(P.ROWS, [(old, new, cnt)], "rows_mut")
    has(P.bad_rules(H.mod(), m), part)
