"""W15-LB, тестировщик: проход `wlb_walk` — независимое решение месяца (`s18_wlb_helpers.oracle_F`), PIT, вложение в W9, остатки вне выборки, тождества, и мутанты (копии в tmp_path).
Миры: нуль 85600, эффект 85602 (синтетика над W9; реальная RV заменена NaN сразу), порча будущего 85601.
Мутант, ломающий проход исключением, считается пойманным: честный код проходит без исключений."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import s18_wlb_helpers as H
from models_v2.s16 import x1_ya_walk as YA
from models_v2.s18 import r_loss as RL
from models_v2.s18 import wk_syn as KS
from models_v2.s18 import wlb_walk as WW0

guard = H.guard
CAUGHT = H.CAUGHT + (ValueError, np.linalg.LinAlgError, FloatingPointError, IndexError, KeyError)
VARS = ("lb1", "lb0", "lbc", "lbn", "lbd")


def Fv(W, D, var, pool=None):
    return W.assemble(D, var, W.walk(D, var, pool))["F"].to_numpy()


def act_months(D):
    return [a for a in YA.month_starts(D["x"]["d"]) if len(RL.pool_of("CK", None, D["x"], a)) >= 630]


def a_oracle(W, tmp):
    D = H.world("eff", H.SEED_EFF)
    for v in VARS:
        F, G = Fv(W, D, v), H.oracle_F(D, v)
        err = float(np.max(np.abs(np.log(F / G))))
        assert err < 1e-8, "%s: F ≠ независимому решению месяца (max |Δ ln F| = %.2e)" % (v, err)
        assert not np.array_equal(F, D["F0"]), "%s: F совпал с W9 везде (тест слеп)" % v


def _corrupt(Ds, i, rng):
    ds = Ds["d"][i]
    C = H.copy_world(Ds)
    ft, fd = Ds["tp"] > ds, Ds["d"] > ds
    C["rv"][ft] *= np.exp(rng.normal(0, 1.5, ft.sum()))
    C["F0"][fd] *= np.exp(rng.normal(0, 1.0, fd.sum()))
    for z in C["Z"].values():
        z[fd] += rng.normal(0, 2.0, z[fd].shape)
    return C


def a_pit(W, tmp):
    D = H.world("eff", H.SEED_EFF)
    act = act_months(D)
    rng = np.random.default_rng(H.SEED_PIT)
    base = {v: Fv(W, D, v) for v in VARS}
    for i in (act[12] + 5, act[50] + 3):
        C = _corrupt(D, i, rng)
        for v in VARS:
            assert Fv(W, C, v)[: i + 1].tobytes() == base[v][: i + 1].tobytes(), "%s: порча будущего после %s меняет F ≤ d*" % (v, pd.Timestamp(D["d"][i]).date())


def a_pool_guard(W, tmp):
    D = H.world("eff", H.SEED_EFF)
    leak = lambda m: np.append(RL.pool_of("CK", None, D["x"], m), m)  # noqa: E731
    H.expect_refuse(lambda: W.walk(D, "lb1", leak), "пул с парой t⁺ > D («закрыто + 1»)")


def a_oos(W, tmp):
    """Остаток пары блока V_k: сдвиг e пары меняет её остаток ровно на Δ и не меняет остальные (вне выборки, № 99)."""
    D = H.world("eff", H.SEED_EFF)
    a = act_months(D)[40]
    P = RL.pool_of("CK", None, D["x"], a)
    T = P[~D["mask_lb"][P]]
    Z = D["Z"]["main"][:, [1]]
    e = np.log(D["rv"] / D["F0"])
    r, Om, K = W.oos(e, Z, T)
    j = int(W.blocks(T)[-2][1][60])
    e2 = e.copy()
    e2[j] += 0.7
    r2, _, _ = W.oos(e2, Z, T)
    jj = int(np.flatnonzero(Om == j)[0])
    prior = np.flatnonzero(np.isin(Om, np.concatenate([v for _, v in W.blocks(T)[:-1]])))
    assert abs(float(r2[jj] - r[jj]) - 0.7) < 1e-12, "остаток пары блока не вне выборки (сдвиг e → Δ ≠ 0,7)"
    oth = prior[prior != jj]
    assert float(np.max(np.abs(r2[oth] - r[oth]))) == 0.0, "сдвиг e пары блока меняет остатки того же и более ранних блоков"
    assert K == (len(T) - 252) // 126 and len(Om) == 126 * K, "число блоков и размер Ω"


def a_blocks(W, tmp):
    T = np.arange(1000)
    bl = W.blocks(T)
    K = (1000 - 252) // 126
    assert len(bl) == K and all(len(v) == 126 for _, v in bl), "блоки: K = ⌊(|T| − 252)/126⌋, V_k по 126"
    assert all(Tk[-1] + 1 == Vk[0] for Tk, Vk in bl) and bl[-1][1][-1] == 999, "T_k — все пары раньше V_k; V_K — последние"
    assert len(W.blocks(np.arange(300))) == (300 - 252) // 126 == 0 and len(W.blocks(np.arange(378))) == 1, "малый T: K = 0 / 1"


def a_nest(W, tmp):
    D = H.world("eff", H.SEED_EFF)
    empty = lambda a: np.array([], int)  # noqa: E731
    for v in VARS:
        assert Fv(W, D, v, empty).tobytes() == D["F0"].tobytes(), "%s: пустой пул — F ≠ W9" % v
    D1 = KS.with_rv(D, D["F0"].copy())
    for v in ("lb1", "lb0", "lbc", "lbd"):
        assert Fv(W, D1, v).tobytes() == D["F0"].tobytes(), "%s: RV ≡ W9 — F ≠ W9 побитно" % v
    old = W.LAM
    W.LAM = np.r_[0.0, np.full(len(old) - 1, 1e300)]
    try:
        d = float(np.max(np.abs(np.log(Fv(W, D, "lb1") / Fv(W, D, "lb0")))))
    finally:
        W.LAM = old
    assert d <= 1e-12, "нулевые наклоны: LB1 ≠ LB0 (%.1e)" % d


def a_idents(W, tmp):
    D = H.world("eff", H.SEED_EFF)
    s = W.idents(D)
    assert s["d0c"] <= 1e-12 and s["d10"] <= 1e-12 and s["center_same"] == 0.0 and not s["bad"], "тождества нарушены: %s" % {k: s[k] for k in ("d0c", "d10", "center_same", "cal")}
    assert s["max_ratio"] > 1e-3, "ln(J/J₀) ≡ 0: тождество LB1 − LB0 слепо"


def a_rvnan(W, tmp):
    D = W.syn_frame()
    assert np.isnan(D["rv"]).all() and D["x"]["rv"].isna().all(), "rv кадра синтетики не NaN"


def a_nonorm(W, tmp):
    """Нормировки и обрезки ln A нет: ln A = центр + множитель; LB1 − LBc = ln J (не калибровано по T)."""
    D = H.world("eff", H.SEED_EFF)
    p = {v: W.assemble(D, v, W.walk(D, v)) for v in ("lb1", "lbc")}
    act = (p["lb1"]["active"] & ~p["lb1"]["masked"]).to_numpy()
    d = (p["lb1"]["lnA"] - p["lbc"]["lnA"] - p["lb1"]["lnJ"]).to_numpy()[act]
    assert float(np.max(np.abs(d))) <= 1e-12, "ln A_LB1 ≠ центр + ln J (нормировка или обрезка применена)"
    for v in ("lb1", "lbc"):
        assert float(np.max(np.abs((p[v]["lnA"] - p[v]["a"] - p[v]["lnJ"]).to_numpy()))) <= 1e-12, "%s: ln A ≠ a + ln J (нормировка k_T / обрезка на самом ряду)" % v
    assert float(np.max(np.abs(p["lbc"]["lnA"].to_numpy()[act]))) > 1.0e-3 and (p["lbc"]["lnJ"].to_numpy() == 0).all(), "LBc: множитель ≠ 0"


HONEST = [a_oracle, a_pit, a_pool_guard, a_oos, a_blocks, a_nest, a_idents, a_rvnan, a_nonorm]
_P = 'pool = pool or (lambda a: RL.pool_of("CK", None, x, a))'
_G = 'if len(P) and D["tp"][P].max() > D["d"][a]:'
_OOS = "        XT, XV = M.std(Z[Tk], Z[Vk])\n"
_SYN = 'return KS.with_rv(dict(D, x=D["x"].assign(rv=nan)), nan)'
MUT = {
    "TW-m01_zakryto_plus1_bez_storozha": ([(_P, 'pool = pool or (lambda a: np.append(RL.pool_of("CK", None, x, a), a))'), (_G, "if False:")], a_oracle),
    "TW-m02_zakryto_plus1_storozh_otkazyvaet": ([(_P, 'pool = pool or (lambda a: np.append(RL.pool_of("CK", None, x, a), a))')], a_oracle),
    "TW-m03_storozh_pula_snyat": ([(_G, "if False:")], a_pool_guard),
    "TW-m04_blok_V_v_obuchenii_centra_99": ([(_OOS, "        Tk = np.concatenate([Tk, Vk])\n" + _OOS)], a_oos),
    "TW-m05_blok_V_v_obuchenii_ne_sovpadaet_s_oracle": ([(_OOS, "        Tk = np.concatenate([Tk, Vk])\n" + _OOS)], a_oracle),
    "TW-m06_J_po_ostatkam_v_vyborke": ([("r, Om, K = oos(e, Z, T)", "Om, K = T, 1\n    r = e[T] - XT @ bh")], a_oracle),
    "TW-m07_standartizaciya_z_po_vsej_vyborke": ([("XT, XR = M.std(Z[T], Z[Rr])", "_A = Z[np.isfinite(Z[:, 0])]\n    XT, XR = M.std(_A, Z[T])[1], M.std(_A, Z[Rr])[1]")], a_pit),
    "TW-m08_standartizaciya_z_po_vsej_vyborke_oracle": ([("XT, XR = M.std(Z[T], Z[Rr])", "_A = Z[np.isfinite(Z[:, 0])]\n    XT, XR = M.std(_A, Z[T])[1], M.std(_A, Z[Rr])[1]")], a_oracle),
    "TW-m09_standartizaciya_Omega_po_T_i_R": ([("XO, XRJ = M.std(Z[Om], Z[Rr])", "_B = np.vstack([Z[Om], Z[Rr]])\n    XO, XRJ = M.std(_B, Z[Om])[1], M.std(_B, Z[Rr])[1]")], a_oracle),
    "TW-m10_shtraf_na_svobodnom_chlene": ([("LAM = np.r_[0.0, np.full(len(ZCOL), QM.LAM_L)]", "LAM = np.r_[QM.LAM_L, np.full(len(ZCOL), QM.LAM_L)]")], a_oracle),
    "TW-m11_shtraf_na_svobodnom_chlene_J": ([("g = QM.fit_point(XO, np.exp(r), LAM)", "g = QM.fit_point(XO, np.exp(r), np.r_[QM.LAM_L, LAM[1:]])")], a_oracle),
    "TW-m12_J0_po_T_vmesto_Omega": ([("lnJ0=SM.lme(r))", "lnJ0=SM.lme(e[T] - XT @ bh))")], a_oracle),
    "TW-m13_LB1_drugoj_centr": ([("bh = QM.fit_ln(XT, e[T], LAM)", 'bh = QM.fit_ln(XT, e[T], LAM * (2.0 if v["mult"] == "cond" else 1.0))')], a_idents),
    "TW-m14_LB1_drugoj_centr_oracle": ([("bh = QM.fit_ln(XT, e[T], LAM)", 'bh = QM.fit_ln(XT, e[T], LAM * (2.0 if v["mult"] == "cond" else 1.0))')], a_oracle),
    "TW-m15_LBn_sigma2_po_vsem": ([("s = QM.fit_point(XO, r * r, LAM)", "s = np.array([np.log(np.mean(r * r)), 0.0])")], a_oracle),
    "TW-m16_LBd_na_e_vmesto_U": ([("th = QM.fit_point(XT, U[T], LAM)", "th = QM.fit_ln(XT, e[T], LAM)")], a_oracle),
    "TW-m17_normirovka_kT": ([("lnA[okR] = ca[okR] + cj[okR]", "lnA[okR] = ca[okR] + cj[okR] - SM.lme(XT @ bh)")], a_nonorm),
    "TW-m18_obrezka_lnA": ([("lnA[okR] = ca[okR] + cj[okR]", "lnA[okR] = np.clip(ca[okR] + cj[okR], -0.05, 0.05)")], a_nonorm),
    "TW-m19_maska_ne_W9": ([('mask, Z = D["mask_lb"], D["Z"]["main"][:, ZCOL]', 'mask, Z = np.zeros_like(D["mask_lb"]), D["Z"]["main"][:, ZCOL]')], a_oracle),
    "TW-m20_J_ne_nulevoj_naklon_LB1_ne_LB0": ([("cj[okR] = XRJ @ g", "cj[okR] = XRJ @ g * 0.999")], a_nest),
    "TW-m21_rv_kadra_ne_NaN": ([(_SYN, "return KS.with_rv(D, nan)")], a_rvnan),
    "TW-m22_rv_polya_ne_NaN": ([(_SYN, 'return KS.with_rv(dict(D, x=D["x"].assign(rv=nan)), D["rv"])')], a_rvnan),
    "TW-m23_T_s_maskoj": ([("T = P[~mask[P]]", "T = P")], a_oracle),
    "TW-m24_aktivnost_s_pervogo_mesyaca": ([("active=len(P) >= RW.MIN_POOL", "active=len(P) >= 1")], a_oracle),
    "TW-m25_pustoj_pul_aktiven": ([("active=len(P) >= RW.MIN_POOL", "active=True")], a_nest),
    "TW-m26_blok_ne_126": ([("VAL, MIN_T = 126, 252", "VAL, MIN_T = 120, 252")], a_blocks),
    "TW-m27_LBc_mnozhitel_ne_nol": ([('elif v["mult"] == "common":', 'elif v["mult"] == "none":\n        cj[okR] = 1e-3\n    elif v["mult"] == "common":')], a_nonorm),
}


@pytest.mark.parametrize("c", HONEST, ids=lambda f: f.__name__)
def test_honest_walk(tmp_path, c):
    c(WW0, tmp_path)


def test_control_copy_clean(tmp_path):
    W = H.mutant(tmp_path, "wlb_walk", [], "ctl")
    for c in HONEST:
        c(W, tmp_path)


@pytest.mark.parametrize("k", list(MUT), ids=list(MUT))
def test_walk_mutant_caught(tmp_path, k):
    pairs, check = MUT[k]
    W = H.mutant(tmp_path, "wlb_walk", pairs)
    with pytest.raises(CAUGHT):
        check(W, tmp_path)


def test_pit_check_is_not_blind():
    """Порча пары пула (RV, W9) меняет LB1 месяца — тест PIT не слеп."""
    D = H.world("eff", H.SEED_EFF)
    i = act_months(D)[40] + 4
    a = max(p for p in YA.month_starts(D["x"]["d"]) if p <= i)
    P = RL.pool_of("CK", None, D["x"], a)
    j = int(P[np.argmax(D["tp"][P])])
    base = Fv(WW0, D, "lb1")
    for what, key in (("RV пары пула", "rv"), ("W9 пары пула", "F0")):
        C = H.copy_world(D)
        C[key][j] = C[key][j] * 50.0
        assert Fv(WW0, C, "lb1")[a:i + 1].tobytes() != base[a:i + 1].tobytes(), "порча «%s» не меняет LB1 (проверка PIT слепа)" % what


def test_null_world_cost_small_and_effect_world_gains():
    """Известный ответ: в нуле цена шума LB1 мала (≤ 0,5 %), в мире хвоста LB1 лучше W9, а LBc (нет множителя) эффекта не берёт."""
    Dn, De = H.world("null", H.SEED_NULL), H.world("eff", H.SEED_EFF)
    a = (np.arange(len(Dn["d"])) >= act_months(Dn)[0]) & ~Dn["mask_lb"]
    q = lambda D, F: KS.qlike(D["rv"][a], F[a])  # noqa: E731
    cost = 100 * (q(Dn, Fv(WW0, Dn, "lb1")) / q(Dn, Dn["F0"]) - 1)
    assert cost <= 0.7, "цена шума LB1 в нуле %.3f %% (ожидается порядка ≤ 0,5)" % cost
    g = {v: 100 * (q(De, Fv(WW0, De, v)) / q(De, De["F0"]) - 1) for v in VARS}
    assert g["lb1"] < g["lbc"] and g["lb1"] < -0.5, "LB1 не берёт эффект хвоста лучше LBc: %s" % g
