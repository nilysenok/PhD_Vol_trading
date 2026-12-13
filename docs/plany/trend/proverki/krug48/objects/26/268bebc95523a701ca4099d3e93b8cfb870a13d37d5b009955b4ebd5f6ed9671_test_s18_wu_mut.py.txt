"""W8-U, мутанты `wu_walk` (копии исходника в tmp_path; ловятся только AssertionError / SystemExit — ошибка якоря или случайное падение мутанта не засчитывается).
Идентификаторы TU-w*; реестр — в конце файла. Каждый мутант проходит проверку `a_*` из `test_s18_wu_ver.py`, на которой честный код зелёный (`test_s18_wu_known.py`)."""
from __future__ import annotations

import numpy as np
import pytest

import test_s18_wu_pit as P
import test_s18_wu_ver as V

CAUGHT = V.CAUGHT
WU1 = '"wu1": dict(id="W8-U1", z="main", fit="ln", quad="scale", lam=LAM),'
TGT = 'x, U = D["x"], D["rv"] / D["F0"]'
POOL = 'pool = pool or (lambda a: RL.pool_of("CK", None, x, a))'
GUARD = 'if len(P) and D["tp"][P].max() > D["d"][a]:'
TRANS = 'lnA[okR], th, k, nclip = D["lnT"][R[okR]], np.zeros(0), np.nan, 0'
CONST = "M.calibrate(np.zeros(len(T)), U[T], np.zeros(int(okR.sum())))"
SHIFT_SPEC = '"wu1e": dict(id="W8-U1e", z="shift", fit="ln", quad="scale", lam=LAM),'
FA_LINE = 'df["F_A"] = D["F0"][: len(df)]'
LOAD_FA = 'FA = a["F"].to_numpy(float)'


def caught(fn, *a):
    with pytest.raises(CAUGHT) as ei:
        fn(*a)
    print("ПОЙМАН %s: %s" % (type(ei.value).__name__, str(ei.value)[:90]))


def test_control_copy_is_clean(tmp_path):
    uw = V.mutant(tmp_path, "wu_walk", [], "ctl")           # контроль стенда: неизмененная копия проходит
    V.a_nest_wq(uw)
    V.a_ridge(uw)
    V.a_u1t(uw)


# (id, замены, проверки) — W: опора и цель
BASE = {
    "TU-w01_cel_po_SRCK_vmesto_FA": ([(TGT, 'x, U = D["x"], D["rv"] / D["FR"]')], (V.a_nest_wq, V.a_ridge, V.a_u1c, P.a_pit_pair)),
    "TU-w02_FA_dnya_d_plus_1_v_celi": ([(TGT, 'x, U = D["x"], D["rv"] / np.append(D["F0"][1:], D["F0"][-1])')], (V.a_nest_wq, V.a_ridge)),
    "TU-w03_F_na_SRCK_vmesto_FA": ([(FA_LINE, 'df["F"] = D["FR"][: len(df)] * np.exp(df["lnA"].to_numpy())\n    ' + FA_LINE)], (V.a_assemble, V.a_empty_pool)),
    "TU-w04_FA_sdvinuta_na_plus_odin_v_load_base": ([(LOAD_FA, 'FA = np.append(a["F"].to_numpy(float)[1:], a["F"].to_numpy(float)[-1])')], (V.a_load_base,)),
    "TU-w05_U1_perenos_bez_pereobucheniya": ([(WU1, '"wu1": dict(id="W8-U1", z="main", fit="trans", quad=None, lam=None),')], (V.a_nest_wq, V.a_ridge)),
    "TU-w06_perenos_s_kalibrovkoj_u_U1t": ([(TRANS, 'lnA[okR], th, k, nclip = D["lnT"][R[okR]] + np.log(np.mean(U[T] * np.exp(-D["lnT"][T]))), np.zeros(0), np.nan, 0')], (V.a_u1t,)),
    "TU-w07_U1c_srednee_log_vmesto_log_srednego": ([(CONST, "np.full(int(okR.sum()), np.mean(np.log(U[T]))), 0.0, 0")], (V.a_u1c,)),
}
PIT = {
    "TU-w08_zakryto_plus_1_bez_storozha": ([(GUARD, "if False:"), (POOL, 'pool = pool or (lambda a: np.append(RL.pool_of("CK", None, x, a), a))')], (P.a_pit_future,)),
    "TU-w09_zakryto_plus_1_v_pule_po_umolchaniyu": ([(POOL, 'pool = pool or (lambda a: np.append(RL.pool_of("CK", None, x, a), a))')], (P.a_guard, P.a_pit_future)),
    "TU-w10_storozh_snyat": ([(GUARD, "if False:")], (P.a_guard,)),
}
LAMS = {
    "TU-w11_lambda_L_0_5": ([("LAM = (QM.LAM_L, QM.LAM_Q)", "LAM = (0.5, QM.LAM_Q)")], (V.a_ridge, V.a_nest_wq)),
    "TU-w12_lambda_Q_1_0": ([("LAM = (QM.LAM_L, QM.LAM_Q)", "LAM = (QM.LAM_L, 1.0)")], (V.a_ridge, V.a_nest_wq)),
    "TU-w13_lambda_L_0_1": ([("LAM = (QM.LAM_L, QM.LAM_Q)", "LAM = (0.1, QM.LAM_Q)")], (V.a_ridge,)),
    "TU-w14_lambdy_pereputany": ([("LAM = (QM.LAM_L, QM.LAM_Q)", "LAM = (QM.LAM_Q, QM.LAM_L)")], (V.a_ridge, V.a_nest_wq)),
}
ALL = {**BASE, **PIT, **LAMS}


@pytest.mark.parametrize("k", list(ALL), ids=list(ALL))
def test_walk_mutant_caught(tmp_path, k):
    pairs, checks = ALL[k]
    uw = V.mutant(tmp_path, "wu_walk", pairs, "m")
    hit = []
    for c in checks:
        try:
            c(uw)
        except CAUGHT as e:
            hit.append("%s: %s" % (c.__name__, str(e)[:70]))
    print("ПОЙМАН %d из %d проверок: %s" % (len(hit), len(checks), hit))
    assert hit, "мутант %s не пойман ни одной проверкой" % k


def test_w15_u1e_without_shift_in_spec(tmp_path):
    uw = V.mutant(tmp_path, "wu_walk", [(SHIFT_SPEC, SHIFT_SPEC.replace('z="shift"', 'z="main"'))], "m")
    caught(V.a_shift, uw)


@pytest.mark.parametrize("name,f", [("w16_np_roll_vmesto_sdviga", lambda s, p, n: np.roll(s, 252)), ("w17_sdvig_251", lambda s, p, n: p - 251),
                                    ("w18_sdvig_po_strokam_D_M", lambda s, p, n: np.maximum(np.arange(len(s)) - 252, 0))])
def test_u1e_source_mutants_caught(name, f):
    """Подмена `src` кадра (источник сдвига) — в `wk_*` код не правится; проверка `a_shift` обязана видеть неверный источник."""
    D = V.D()
    Dm = dict(D, src=f(D["src"], np.asarray(D["pos"]), len(D["sdates"])))
    caught(V.a_shift, V.UW, Dm)


def test_w19_run_without_registry_check(tmp_path, monkeypatch):
    uw =V.mutant(tmp_path, "wu_walk", [('REG.require("U", VARS[var]["id"])', "pass")], "m")
    caught(V.a_register, uw, monkeypatch, tmp_path)


def test_w20_run_overwrites_existing_file(tmp_path, monkeypatch):
    uw = V.mutant(tmp_path, "wu_walk", [("if f.exists():", "if False:")], "m")
    caught(V.a_repeat, uw, monkeypatch, tmp_path)


def test_w21_run_writes_check_variants(tmp_path, monkeypatch):
    uw = V.mutant(tmp_path, "wu_walk", [("if var not in VARS:", "if False:")], "m")
    caught(V.a_run_chk, uw, monkeypatch)
