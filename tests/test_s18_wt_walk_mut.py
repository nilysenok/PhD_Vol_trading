"""W8-T, мутанты тестировщика прохода `wt_walk`: копия `models_v2/s18/wt_walk.py` с точечной заменой в tmp_path; проверки `a_*` из `test_s18_wt_walk.py` обязаны падать (AssertionError / SystemExit).
Seeds 67201, 67301, 67302 (см. `tests/wt_tlib.py`). Дерево, ADMIT.*, склад и реальные ряды не правятся; `run` — только с подменой `REG.require` и `WK.load`."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import test_s18_wt_run as R
import test_s18_wt_walk as V
from models_v2.s18 import wk_data as WKD
from wt_tlib import load_mutant, mp

pytestmark = pytest.mark.skipif(not WKD.OUT.exists(), reason="нет склада W3-K")
LAM1E = '"wt1e": dict(id="W8-T1e", z="shift", form="r1", lam=(TM.LAM_L, TM.LAM_Q)'
POOL = 'pool = pool or (lambda a: RL.pool_of("CK", None, x, a))'
GUARD = 'if len(P) and D["tp"][P].max() > D["d"][a]:'
STD = "XT, XR = M.std(Z[T], Z[R[okR]])"
CAL = "M.calibrate(h(XT, WT, th, vv), U, h(XR, WR, th, vv))"
H = '    h = HF[v["form"]]\n'

# (id, замены, проверка(модуль, tmp_path, monkeypatch))
MUT = {
    "W01_T1d_pereobuchen": ([(H, H + '    if v["form"] == "offdiag0":\n        th = TM.inner(XT, (WT * WT) @ (vv * vv), e, lam)[0]\n')], lambda T, tp, mpa: V.a_t1d_params(T)),
    "W02_kT_u_T1d_ot_T1": ([(CAL, 'M.calibrate(HF["r1"](XT, WT, th, vv), U, h(XR, WR, th, vv))')], lambda T, tp, mpa: V.a_recon(T, "wt1d")),
    "W03_storozh_zakryto_plus_odin_snyat": ([(GUARD, "if False:")], lambda T, tp, mpa: V.a_closed_plus_one(T)),
    "W04_pul_zakryto_plus_odin_storozh_na_meste": ([(POOL, 'pool = pool or (lambda a: np.append(RL.pool_of("CK", None, x, a), a))')], lambda T, tp, mpa: V.a_t1d_params(T)),
    "W05_pul_zakryto_plus_odin_bez_storozha": ([(POOL, 'pool = pool or (lambda a: np.append(RL.pool_of("CK", None, x, a), a))'), (GUARD, "if False:")], lambda T, tp, mpa: V.a_pit(T, ("wt1",), (10, 40, 70))),
    "W06_T1e_sostoyanie_main": ([('id="W8-T1e", z="shift"', 'id="W8-T1e", z="main"')], lambda T, tp, mpa: V.a_shift(T)),
    "W07_T1e_drugaya_lambda": ([(LAM1E, LAM1E.replace("TM.LAM_L, TM.LAM_Q)", "1e-3, TM.LAM_Q)"))], lambda T, tp, mpa: V.a_shift(T)),
    "W08_standartizatsiya_po_vsej_vyborke": ([(STD, "XA, XR = M.std(Z[~mask], Z[R[okR]])\n            XT = XA[np.isin(np.flatnonzero(~mask), T)]")], lambda T, tp, mpa: V.a_pit(T, ("wt1",), (10, 40, 70))),
    "W09_vklyuchenie_100_vmesto_630": ([("len(P) >= RW.MIN_POOL", "len(P) >= 100")], lambda T, tp, mpa: V.a_inclusion(T)),
    "W10_maska_ne_F0": ([("lnA = np.zeros(len(R))", "lnA = np.full(len(R), 0.01)")], lambda T, tp, mpa: V.a_inclusion(T)),
    "W11_run_bez_registratsii": ([('    REG.require("T", VARS[var]["id"])\n', "")], lambda T, tp, mpa: R.a_run_guards(T, tp, mpa)),
    "W12_run_ne_otkazyvaet_povtor": ([("if f.exists():", "if False:")], lambda T, tp, mpa: R.a_run_guards(T, tp, mpa)),
    "W13_run_registratsiya_chuzhoj_komandy": ([('REG.require("T",', 'REG.require("S",')], lambda T, tp, mpa: R.a_run_guards(T, tp, mpa)),
    "W14_run_zapisyvaet_varianty_proverok": ([("if var not in VARS:", "if var not in VARS and var not in CHK:")], lambda T, tp, mpa: R.a_run_guards(T, tp, mpa)),
}


@pytest.mark.parametrize("k", list(MUT), ids=list(MUT))
def test_walk_mutants(k, tmp_path, monkeypatch):
    repl, chk = MUT[k]
    T = load_mutant("wt_walk", repl, tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    mp(chk, T, out, monkeypatch)


def shifted(kind):
    d = V.D()
    st = WKD.load(WKD.OUT)
    zs = np.column_stack([st[c] for c in WKD.ZCOLS])
    pos = st["dates"].get_indexer(pd.DatetimeIndex(d["d"]))
    if kind == "roll":
        sh = np.roll(zs[pos], 252, axis=0)                       # перенос через границу
    elif kind == "nol":
        sh = zs[pos].copy()
    else:
        lag = 252 if kind == "ffill" else int(kind)
        sh = np.full((len(pos), 3), np.nan)
        sh[pos - lag >= 0] = zs[pos[pos - lag >= 0] - lag]
        if kind == "ffill":
            sh = pd.DataFrame(sh).ffill().bfill().to_numpy()    # заполнение дыр состояния (21 строка 2023-04, 29.04.2022) вместо NaN (Д4)
    return dict(d, Z=dict(d["Z"], shift=sh))


@pytest.mark.parametrize("kind", ["251", "253", "nol", "roll", "ffill"], ids=["S01_sdvig_251", "S02_sdvig_253", "S03_sdvig_0", "S04_perenos_np_roll", "S05_zapolnenie_nachala"])
def test_shift_mutants(kind):
    mp(V.a_shift, V.T0, shifted(kind))
