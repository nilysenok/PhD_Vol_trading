"""W15-HW, синтетика `whw_syn`: матрица Хаара ортонормирована, Y_L + Y_S = Y, перестановка контроля сохраняет сумму и действует, оракул EFF — нормирован по уровню и имеет
наклон 0 в нуле (форма выпукла), знаки групп; NULL — E[Y | x] = W9, доля ~ Beta(4; 12); детерминизм по seed; отказ на неизвестный мир. Мутанты HW-S* — копии в tmp.
Реальные цели не читаются: реальны только календарь, W9, маска и φ_d (кадр `targets=False`); seeds тестов 85400…85499."""
from __future__ import annotations

import numpy as np
import pytest
import s18_whw_helpers as H


def a_mat(S):
    assert np.allclose(S.MAT.T @ S.MAT, np.eye(64), atol=1e-13) and np.allclose(S.MAT @ S.MAT.T, np.eye(64), atol=1e-13)
    x = np.random.default_rng(85420).normal(size=(5, 64))
    ds, a = H.WD.haar(x)
    assert np.allclose(np.hstack(ds + [a[:, None]]), x @ S.MAT, atol=1e-13)            # c(x) = x·M — ровно разложение `whw_data.haar`
    assert S.NS == 48


def a_split_sum(S):
    for w, sd in (("null", 85421), ("eff", 85422), ("prop", 85423)):
        Y = S.WORLDS[w](H.D(), sd)
        assert np.allclose(Y["yl"] + Y["ys"], Y["y"], rtol=1e-13, atol=0), w
        assert np.allclose(Y["ylp"] + Y["ysp"], Y["y"], rtol=1e-10, atol=0), w             # перестановка баров сохраняет RV
        assert not np.allclose(Y["ylp"], Y["yl"], rtol=1e-3), w                           # и действует (контроль не равен основному ряду)
        assert all(np.isfinite(v).all() and (v > 0).all() for v in Y.values()), w
        assert np.array_equal(Y["y"], S.WORLDS[w](H.D(), sd)["y"]) and not np.array_equal(Y["y"], S.WORLDS[w](H.D(), sd + 1)["y"])


def a_eff_oracle(S):
    D = H.D()
    gl, gs, K = S._g_eff(D)
    z, ok = S.zgen(D), ~D["mask"]
    assert np.allclose(gl, 0.75 * z) and np.allclose(gs, -0.25 * z) and abs(S.WL * S.BL - S.WS * S.BS) <= 1e-15      # g_L = +0,75 z, g_S = −0,25 z; наклон ln A* в нуле равен 0
    A = S.oracle(D, "eff") / D["F0"]
    assert abs(float(np.mean(A[ok])) - 1.0) <= 1e-12                                    # уровень закреплён: mean A* = 1 вне маски
    assert abs(float(np.mean((S.WL * np.exp(gl) + S.WS * np.exp(gs))[ok])) - K) <= 1e-15
    assert np.all(S.oracle(D, "null") == D["F0"]) and abs(float(np.mean(S.oracle(D, "prop")[ok] / D["F0"][ok])) - 1.0) <= 1e-12
    share = S.WL * np.exp(gl) / (S.WL * np.exp(gl) + S.WS * np.exp(gs))
    assert np.corrcoef(share[ok], z[ok])[0, 1] > 0.9                                    # доля медленной группы растёт с φ
    assert H.caught(S.oracle, D, "xxx")


def a_null(S):
    Y = S.WORLDS["null"](H.D(), 85424)
    assert abs(float(np.mean(Y["yl"] / Y["y"])) - 0.25) <= 0.02                         # Beta(4; 12): среднее 0,25
    assert abs(float(np.mean(Y["y"] / H.D()["F0"])) - 1.0) <= 0.05                       # E[Y | x] = W9


CHECKS = (a_mat, a_split_sum, a_eff_oracle, a_null)
MUTS = {
    "HW-S1_uroven_oracula_ne_zakreplyon": ([("    K = float(np.mean((WL * np.exp(gl) + WS * np.exp(gs))[ok]))", "    K = 1.0")], (a_eff_oracle,)),
    "HW-S2_znak_korotkoj_gruppy": ([("gl, gs = BL * z, -BS * z", "gl, gs = BL * z, BS * z")], (a_eff_oracle,)),
    "HW-S3_perm_tozhdestvennaya": ([("    xp = np.take_along_axis(x, np.argsort(rng.random((n, WD.N)), axis=1), axis=1)", "    xp = x")], (a_split_sum,)),
    "HW-S4_perm_menyaet_summu": ([("    cp = xp @ MAT", "    cp = (xp @ MAT) * 1.01")], (a_split_sum,)),
    "HW-S5_dolya_beta_obratnaya": ([("S0, SP, BETA, AB = 0.5, 0.5, 0.5, (4.0, 12.0)", "S0, SP, BETA, AB = 0.5, 0.5, 0.5, (12.0, 4.0)")], (a_null,)),
    "HW-S6_ys_ne_dopolnyaet": ([("    return _pack(rng, yl, y - yl, y)\n\n\ndef _g_eff", "    return _pack(rng, yl, 0.9 * (y - yl), y)\n\n\ndef _g_eff")], (a_split_sum,)),
    "HW-S7_matritsa_ne_ortonormirovana": ([("    return np.hstack(ds + [a[:, None]])", "    return np.hstack(ds + [1.1 * a[:, None]])")], (a_mat,)),
}


def _syn(tmp, pairs, tag):
    return H.load_copy(tmp, "whw_syn", pairs, tag)


def test_control_copy_is_clean(tmp_path):
    S = _syn(tmp_path, [("NS = sum", "NS = sum")], "ctl")
    for c in CHECKS:
        c(S)


def test_real_module_passes():
    for c in CHECKS:
        c(H.SY)


@pytest.mark.parametrize("mid", sorted(MUTS))
def test_mutant_is_caught(mid, tmp_path):
    pairs, checks = MUTS[mid]
    S = _syn(tmp_path, pairs, "m")
    assert any(H.caught(c, S) for c in checks), mid
