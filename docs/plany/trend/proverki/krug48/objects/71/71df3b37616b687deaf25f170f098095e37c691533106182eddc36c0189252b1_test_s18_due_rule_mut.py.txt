"""UE, Т-А: мутанты `due_rule` — CARD разд. 9 «вход», «оценка», «ряд». Копии модуля в scratchpad `ut_a/`; каждый мутант обязан уронить сценарий `chk_*` из `test_s18_due_rule.py`, честный модуль — пройти."""
from __future__ import annotations

import pytest
import s18_due_helpers as H
import test_s18_due_rule as T

DEN = "np.maximum(W9[kc], DRe[kc])"
ZT, ZR = "zT = np.minimum(xT, cap) / s", "zR=np.minimum(np.minimum(xR, cap) / s, zmax)"
FX = "Fx = np.where(upx, RG * np.exp(np.where(upx, h, 0.0)), RG)"
UPX, UPC = 'upx = act & fin & (f["s_T"] > 0) & (h > 0)', 'upc = act & fin & (f["c"] > 0)'
PL, GD = 'pool = pool or (lambda a: RL.pool_of("CK", None, xdf, a))', "if len(P) and tp[P].max() > d[a]:"
FB = "return max(0.0, float(QM.fit_point(np.asarray(zT"
FC = "return max(0.0, float(QM.fit_point(np.ones"
COLX = 'f["d"], f["t_plus"], f["rv"], f["k_d"], f["den"] = d, tp, rv, np.asarray'
MUT = {
    # вход
    ("den_prognoz_na_t_plus_stroki", "x"): [(DEN, "np.maximum(W9, DRe)")],
    ("den_min_vmesto_max", "x"): [(DEN, "np.minimum(W9[kc], DRe[kc])")],
    ("den_tolko_w9", "x"): [(DEN, "W9[kc]")],
    ("rv_d_svoej_pary_budushchee", "x"): [('k, rv_d = L["k"], L["rv_d"]', 'k, rv_d = L["k"], np.where(L["k"] >= 0, rv, np.nan)')],
    ("bez_max0", "x"): [("np.maximum(0.0, np.log(", "(0.0 + np.log(")],
    ("x_bez_pary_nol_vmesto_nan", "x"): [("np.where(ok, den, 1.0))), np.nan)", "np.where(ok, den, 1.0))), 0.0)")],
    ("lag2_para_d_minus_1", "x"): [("kc = np.where(k >= 0, k, 0)", "kc = np.where(k >= 1, k - 1, 0)")],
    # оценка
    ("centrirovanie_z", "z"): [(ZT, "zT = (np.minimum(xT, cap) - m) / s"), (ZR, "zR=np.minimum((np.minimum(xR, cap) - m) / s, zmax)")],
    ("cap_ne_primenen", "z"): [("cap = m + ZCLIP * s", "cap = np.inf")],
    ("cap_po_vsej_vyborke", "z"): [("m, s = float(xT.mean()), float(xT.std(ddof=1))", "m, s = float(np.concatenate([xT, xR]).mean()), float(np.concatenate([xT, xR]).std(ddof=1))")],
    ("ddof0", "z"): [("xT.std(ddof=1)", "xT.std(ddof=0)")],
    ("nizhnyaya_obrezka_podnimaet_nol", "z"): [(ZT, "zT = np.maximum(np.minimum(xT, cap), m - ZCLIP * s) / s"), (ZR, "zR=np.minimum(np.maximum(np.minimum(xR, cap), m - ZCLIP * s) / s, zmax)")],
    ("net_obrezki_po_diapazonu_pula", "z"): [(ZR, "zR=np.minimum(xR, cap) / s")],
    ("lam0", "fit"): [("LAM_L, ZCLIP, N_D = 0.25,", "LAM_L, ZCLIP, N_D = 0.0,")],
    ("lam05", "fit"): [("LAM_L, ZCLIP, N_D = 0.25,", "LAM_L, ZCLIP, N_D = 0.5,")],
    ("beta_bez_ogranicheniya", "fit"): [(FB, "return (float(QM.fit_point(np.asarray(zT")],
    ("c_otricatelnyj", "fit"): [(FC, "return (float(QM.fit_point(np.ones")],
    ("normirovka_mT_v_beta", "fit"): [("np.asarray(UT, np.float64), np.array([LAM_L]))[0]))", "np.asarray(UT, np.float64) / np.mean(UT), np.array([LAM_L]))[0]))")],
    ("pul_zakryto_plus_1_bez_storozha", "build"): [(PL, 'pool = pool or (lambda a: RL.pool_of("CK", None, xdf, min(a + 1, n - 1)))'), (GD, "if False:")],
    ("pul_zakryto_plus_1_so_storozhem", "build"): [(PL, 'pool = pool or (lambda a: RL.pool_of("CK", None, xdf, min(a + 1, n - 1)))')],
    ("storozh_pula_snyat", "pit"): [(GD, "if False:")],
    ("porog_pula_629", "boundary"): [("res = dict(active=len(P) >= RW.MIN_POOL", "res = dict(active=len(P) >= RW.MIN_POOL - 1")],
    ("porog_pula_631", "boundary"): [("res = dict(active=len(P) >= RW.MIN_POOL", "res = dict(active=len(P) > RW.MIN_POOL")],
    ("U_po_W9_vmesto_RG", "build"): [("U = rv / RG", "U = rv / W9")],
    # ряд
    ("kopiya_ne_pobitnaya", "build"): [(FX, "Fx = np.where(upx, RG * np.exp(np.where(upx, h, 0.0)), RG * (1 + 3e-16))")],
    ("beta0_umnozhenie_na_e0_vmesto_vetki", "nest"): [(UPX, 'upx = act & fin & (f["s_T"] > 0)')],
    ("c0_umnozhenie_na_e0_vmesto_vetki", "nest"): [(UPC, 'upc = act & fin & np.isfinite(f["c"])')],
    ("uec_na_strokah_bez_x", "invariants"): [(UPC, 'upc = act & (f["c"] > 0)')],
    ("uek_pereotsenka_beta", "invariants"): [("Fk = np.where(upx, np.minimum(Fx, cmax), RG)", "Fk = np.where(upx, np.minimum(RG * np.exp(np.where(upx, 0.9 * h, 0.0)), cmax), RG)")],
    ("uek_bez_potolka", "invariants"): [("Fk = np.where(upx, np.minimum(Fx, cmax), RG)", "Fk = Fx")],
    ("potolok_po_prognozam_na_d", "invariants"): [("    cmax = np.maximum(W9, DRe)\n    Fx = ", "    cmax = np.maximum(np.r_[W9[:1], W9[:-1]], np.r_[DRe[:1], DRe[:-1]])\n    Fx = ")],
    ("kolonka_rv_ne_rck", "build"): [(COLX, 'f["d"], f["t_plus"], f["rv"], f["k_d"], f["den"] = d, tp, rv * 1.0000001, np.asarray')],
    ("kolonki_d_tp_pereputany", "build"): [(COLX, 'f["d"], f["t_plus"], f["rv"], f["k_d"], f["den"] = tp, d, rv, np.asarray')],
}
SC = {"x": T.chk_x, "z": T.chk_z, "fit": T.chk_fit, "build": T.chk_build, "pit": T.chk_pit, "boundary": T.chk_boundary, "nest": T.chk_nest, "invariants": T.chk_invariants}


@pytest.fixture(scope="module", autouse=True)
def guard():
    before = H.guard_snapshot()
    yield
    assert H.guard_snapshot() == before


@pytest.mark.parametrize("sc", sorted(SC))
def test_honest_module_passes_scenario(sc):
    SC[sc](T.R)


@pytest.mark.parametrize("name,sc", sorted(MUT))
def test_rule_mutant_caught(name, sc):
    M = H.mutant("due_rule", MUT[(name, sc)], name)
    with pytest.raises(H.CAUGHT):
        SC[sc](M)


def test_mutants_cover_card_section9_groups():
    names = {n for n, _ in MUT}
    assert len(names) == len(MUT) >= 30
