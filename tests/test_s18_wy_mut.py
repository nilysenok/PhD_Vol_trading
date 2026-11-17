"""W10-Y, мутанты `wy_model` и `wy_walk` (копии исходников в tmp_path; ловятся только AssertionError / SystemExit — ошибка якоря (RuntimeError) или случайное падение не засчитывается).
Идентификаторы TY-m*; контроль стенда — неизменённая копия проходит те же проверки. Мутант модели подключается к копии прохода через `yw.YM`. Только синтетика над F_A, rv реальный не читается."""
from __future__ import annotations

import numpy as np
import pytest

import test_s18_wy_basis as B
import test_s18_wy_nest as N
import test_s18_wy_pit as P
import test_s18_wy_ver as V
from test_s18_wy_ver import CAUGHT, mutant, world

IND = "\n            "
FINAL = "lnA[okR], m, nclip = SM.final(hT, hR)"
POOL = 'pool = pool or (lambda a: RL.pool_of("CK", None, x, a))'
GUARD = 'if len(P) and D["tp"][P].max() > D["d"][a]:'
LAMN = 'ln, ey, eu, fl = YM.lam_n(QT, YM.design(XT, XR, "quad")[0])'
SPEC = '"wy1": dict(id="W10-Y1", z="main", form="ncs", lam_n="edf"),'
CLIP = "np.clip(hR, float(hT.min()), float(hT.max()))"
NCSRET = "return (p(a) - p(c)) / (c - a) - (p(b) - p(c)) / (c - b)"
LAMRET = "return QM.lam_vec(QM.LAM_L, float(lam_n), 7)"
SJ = "sj = float(rT.std(ddof=1)) if len(rT) > 1 else 0.0"
EDFRET = "return float(np.trace(np.linalg.solve(G + np.diag(2.0 * np.asarray(lv, float)), G)))"


def a_edf_bad(yw):
    """`edf_bad`: честные части — []; флаг 1 или |Δ edf| = 1e-6 на одном месяце — замечание; у линейного ряда без λ_N — [] (нет правила)."""
    Ds = world("null")
    parts = yw.walk(Ds, "wy1")
    assert yw.edf_bad(parts, "wy1") == [], "честные части флагуются"
    i = next(i for i, (_, _, r) in enumerate(parts) if r["active"])
    for key, val in (("flag", 1), ("edf", parts[i][2]["edf"] + 1e-6)):
        bad = [(a, b, dict(r, **{key: val}) if j == i else r) for j, (a, b, r) in enumerate(parts)]
        assert yw.edf_bad(bad, "wy1"), "edf_bad слепа к %s = %r" % (key, val)
    assert yw.edf_bad(parts, "wy1l") == []


def wp(*pairs):
    return list(pairs)


def lam_mut(old, new):
    return [(old, new)]


# id: (пары для wy_walk, пары для wy_model, проверки)
WALK = {
    "TY-m01_uzly_po_vsej_vyborke": (wp(("    KZ = None\n", "    KZ = M.std(Z[T], Z[np.where(~mask)[0]])[1][:, 1:]\n")), (), (P.a_pit_future, V.a_ref)),
    "TY-m02_uzly_po_R": (wp(("    KZ = None\n", "    KZ = M.std(Z[T], Z[R[okR]] if okR.any() else Z[T])[1][:, 1:]\n")), (), (P.a_pit_future, V.a_ref)),
    "TY-m03_zakryto_plus_1_po_umolchaniyu": (wp((POOL, 'pool = pool or (lambda a: np.append(RL.pool_of("CK", None, x, a), a))')), (), (P.a_default_pool, P.a_guard)),
    "TY-m04_zakryto_plus_1_i_storozh_snyat": (wp((GUARD, "if False:"), (POOL, 'pool = pool or (lambda a: np.append(RL.pool_of("CK", None, x, a), a))')), (), (P.a_pit_future, V.a_ref, P.a_default_pool)),
    "TY-m05_storozh_snyat": (wp((GUARD, "if False:")), (), (P.a_guard,)),
    "TY-m06_lambda_N_po_RV": (wp((LAMN, LAMN + "\n        ln = ln * float(np.exp(0.5 * np.mean(np.log(D['rv'][T] / D['F0'][T]))))")), (), (P.a_lamn_state_only, V.a_edf, V.a_ref)),
    "TY-m07_lambda_N_fiksirovana_05": (wp((SPEC, '"wy1": dict(id="W10-Y1", z="main", form="ncs", lam_n=0.5),')), (), (V.a_edf, V.a_ref)),
    "TY-m08_normirovka_clip_h_minus_mean": (wp((FINAL, "lnA[okR], m, nclip = np.clip(hR - float(hT.mean()), float(hT.min() - hT.mean()), float(hT.max() - hT.mean())), float(hT.mean()), 0")), (), (V.a_ref, V.a_level)),
    "TY-m09_k_T_primenyon": (wp((FINAL, "kT = float(np.log(np.mean(U[T] * np.exp(-hT))))" + IND + "lnA[okR], m, nclip = %s + kT, -kT, 0" % CLIP)), (), (V.a_ref, V.a_level, N.a_const_h)),
    "TY-m10_bez_obrezki_h": (wp((FINAL, "lnA[okR], m, nclip = hR - SM.lme(hT), SM.lme(hT), 0")), (), (V.a_ref, V.a_level)),
    "TY-m11_znak_m_pereputan": (wp((FINAL, "lnA[okR], m, nclip = %s + SM.lme(hT), -SM.lme(hT), 0" % CLIP)), (), (V.a_ref, V.a_level)),
    "TY-m12_granicy_po_shirokomu_diapazonu": (wp((FINAL, "lnA[okR], m, nclip = np.clip(hR, float(hT.min()) - 5.0, float(hT.max()) + 5.0) - SM.lme(hT), SM.lme(hT), 0")), (), (V.a_ref, V.a_level)),
    "TY-m13_U1e_bez_sdviga": (wp(('"wy1e": dict(id="W10-Y1e", z="shift"', '"wy1e": dict(id="W10-Y1e", z="main"')), (), (N.a_shift,)),
    "TY-m14_F_na_SRCK_vmesto_FA": (wp(('df["F_A"] = D["F0"][:n]', 'df["F"] = D["FR"][:n] * np.exp(df["lnA"].to_numpy())\n    df["F_A"] = D["F0"][:n]')), (), (N.a_assemble_base, N.a_empty_pool)),
    "TY-m15_tsel_po_FR_vmesto_FA": (wp(('x, U = D["x"], D["rv"] / D["F0"]', 'x, U = D["x"], D["rv"] / D["FR"]')), (), (V.a_ref, P.a_pit_pair)),
    "TY-m16_maska_ne_isklyuchena_iz_T": (wp(("T = P[~mask[P]]", "T = P")), (), (N.a_linear_equals_u1l, V.a_ref)),
    "TY-m17_kolonki_lamN_edf_pereputany": (wp(('r["lam_n"], r["edf"], r["edf_U"], r["flag"], r["ndeg"]', 'r["edf"], r["lam_n"], r["edf_U"], r["flag"], r["ndeg"]')), (), (V.a_columns,)),
    "TY-m18_edf_bad_dopusk_1e_3": (wp(('<= YM.TOL_EDF)]', "<= 1e-3)]")), (), (a_edf_bad,)),
    "TY-m19_edf_bad_bez_flaga": (wp(('r["flag"] == 0 and abs', "abs")), (), (a_edf_bad,)),
}
MODEL = {
    "TY-m20_svobodnyj_chlen_shtrafuetsya": (wp(), lam_mut(LAMRET, "return QM.lam_vec(QM.LAM_L, float(lam_n), 7) + np.r_[0.1, np.zeros(6)]"), (V.a_lemma, V.a_ref)),
    "TY-m21_lambda_L_05": (wp(), lam_mut(LAMRET, "return QM.lam_vec(0.5, float(lam_n), 7)"), (V.a_ref, V.a_edf)),
    "TY-m22_cel_edf_sdvinuta": (wp(), lam_mut('tgt = edf(QU, lam("quad"))', 'tgt = edf(QU, lam("quad")) + 0.05'), (V.a_edf, V.a_ref)),
    "TY-m23_edf_formula_drugaya": (wp(), lam_mut(EDFRET, EDFRET.replace("2.0 *", "1.0 *")), (V.a_ref, V.a_edf)),
    "TY-m24_sd_po_T_i_R": (wp(), lam_mut(SJ, "sj = float(np.r_[rT, nR - AR @ co].std(ddof=1)) if len(rT) > 1 else 0.0"), (P.a_pit_future, V.a_ref)),
    "TY-m25_uzly_5_95": (wp(), lam_mut("QK = (0.10, 0.50, 0.90)", "QK = (0.05, 0.50, 0.95)"), (V.a_ref,)),
    "TY-m26_uzly_po_R_v_modeli": (wp(), lam_mut("KZ = XT[:, 1:] if KZ is None else np.atleast_2d(KZ)", "KZ = (XR if len(XR) > 3 else XT)[:, 1:] if KZ is None else np.atleast_2d(KZ)"), (P.a_pit_future, V.a_ref)),
    "TY-m27_ncs_ne_naturalnyj": (wp(), lam_mut(NCSRET, "return np.maximum(x - b, 0.0) ** 3"), (V.a_ref,)),
}
BASIS = {
    "TY-m28_usechennyj_kub": lam_mut(NCSRET, "return np.maximum(x - b, 0.0) ** 3"),
    "TY-m29_bez_vychitaniya_vtorogo_chlena": lam_mut(NCSRET, "return (p(a) - p(c)) / (c - a)"),
    "TY-m30_uzly_5_95": lam_mut("QK = (0.10, 0.50, 0.90)", "QK = (0.05, 0.50, 0.95)"),
    "TY-m31_bez_ortogonalizacii": lam_mut("rT = nT - AT @ co", "rT = nT - nT.mean()"),
    "TY-m32_ddof_0": lam_mut(SJ, "sj = float(rT.std(ddof=0)) if len(rT) > 1 else 0.0"),
    "TY-m33_vyrozhdenie_ne_obrabatyvaetsya": lam_mut("if degenerate(kj):", "if False:"),
    "TY-m34_alpha_beta_po_R": lam_mut("co = np.linalg.lstsq(AT, nT, rcond=None)[0]", "co = np.linalg.lstsq(AR, nR, rcond=None)[0]"),
    "TY-m35_R_bez_masshtaba": lam_mut("(nR - AR @ co) / sj", "(nR - AR @ co)"),
    "TY-m36_granicy_porog_uzlov": lam_mut("EPS_KNOT, EPS_SD = 1e-6, 1e-8", "EPS_KNOT, EPS_SD = 1e-12, 1e-8"),
}
ALL = {**WALK, **MODEL}


def build(tmp_path, wpairs, mpairs):
    yw = mutant(tmp_path, "wy_walk", wpairs, "m")
    if mpairs:
        yw.YM = mutant(tmp_path, "wy_model", mpairs, "m")
    return yw


def test_control_copy_is_clean(tmp_path):
    yw = build(tmp_path, [], [("QK = (0.10, 0.50, 0.90)", "QK = (0.10, 0.50, 0.90)")])
    for c in (V.a_ref, V.a_edf, V.a_level, V.a_lemma, V.a_columns, N.a_empty_pool, N.a_const_h, N.a_assemble_base, N.a_shift, P.a_pit_future, P.a_pit_pair, P.a_lamn_state_only,
              P.a_guard, P.a_default_pool, a_edf_bad):
        c(yw)
    for c in B.CHECKS:
        c(yw.YM)


@pytest.mark.parametrize("k", list(ALL), ids=list(ALL))
def test_walk_model_mutant_caught(tmp_path, k):
    wpairs, mpairs, checks = ALL[k]
    yw = build(tmp_path, wpairs, mpairs)
    hit = []
    for c in checks:
        try:
            c(yw)
        except CAUGHT as e:
            hit.append("%s: %s" % (c.__name__, str(e)[:70]))
    print("ПОЙМАН %d из %d проверок: %s" % (len(hit), len(checks), hit))
    assert hit, "мутант %s не пойман ни одной проверкой" % k


@pytest.mark.parametrize("k", list(BASIS), ids=list(BASIS))
def test_basis_mutant_caught(tmp_path, k):
    ym = mutant(tmp_path, "wy_model", BASIS[k], "m")
    hit = []
    for c in B.CHECKS:
        try:
            c(ym)
        except CAUGHT as e:
            hit.append("%s: %s" % (c.__name__, str(e)[:60]))
    print("ПОЙМАН %d: %s" % (len(hit), hit))
    assert hit, "мутант %s не пойман ни одной проверкой базиса" % k


CHKW = "    bad = []\n    saved = {v: OUT"
EFFECT = [   # (id, пары, проверка, вид)
    ("TY-m37_run_bez_reestra", [('REG.require("Y", reg_spec(var)["id"])', "pass")], P.a_register, "tmp"),
    ("TY-m38_run_perezapisyvaet", [("if f.exists():", "if False:")], P.a_repeat, "tmp"),
    ("TY-m39_run_bez_sverki_rck", [("if len(df) != WFD.N_D or not all(", "if False and not all(")], P.a_run_ref_check, "tmp"),
    ("TY-m40_run_bez_proverki_konechnosti", [('if not (np.isfinite(df["F"]).all() and (df["F"] > 0).all()):', "if False:")], P.a_run_finite, "tmp"),
    ("TY-m41_check_pishet_fajl", [(CHKW, '    OUT.mkdir(parents=True, exist_ok=True)\n    (OUT / "x.txt").write_text("1")\n' + CHKW)], P.a_check_readonly, "tmp"),
    ("TY-m42_check_bez_svojstva_urovnya", [("b1, b2 = SW._prop_bad(Ds, parts), edf_bad(parts, v)", "b1, b2 = [], edf_bad(parts, v)")],
     lambda yw, mp, t: P.a_check_flags(yw, mp, t, "lev"), "tmp"),
    ("TY-m43_check_bez_ravenstva_edf", [("b1, b2 = SW._prop_bad(Ds, parts), edf_bad(parts, v)", "b1, b2 = SW._prop_bad(Ds, parts), []")],
     lambda yw, mp, t: P.a_check_flags(yw, mp, t, "edf"), "tmp"),
    ("TY-m44_run_pishet_ne_cherez_podkatalog_chast", [('(OUT / "_part").mkdir(parents=True, exist_ok=True)', "pass"), ('tmp = OUT / "_part" / (VARS[var]["id"] + ".tmp.parquet")', 'tmp = OUT / (VARS[var]["id"] + ".tmp.parquet")')],
     P.a_run_honest, "tmp"),
]


@pytest.mark.parametrize("k,pairs,check,kind", EFFECT, ids=[e[0] for e in EFFECT])
def test_effect_mutant_caught(tmp_path, monkeypatch, k, pairs, check, kind):
    (tmp_path / "w").mkdir()
    (tmp_path / "o").mkdir()
    yw = mutant(tmp_path / "w", "wy_walk", pairs, "m")
    with pytest.raises(CAUGHT) as ei:
        check(yw, monkeypatch, tmp_path / "o")
    print("ПОЙМАН %s: %s" % (type(ei.value).__name__, str(ei.value)[:100]))


@pytest.mark.parametrize("k,pairs,check,kind", EFFECT, ids=[e[0] for e in EFFECT])
def test_effect_control_copy_clean(tmp_path, monkeypatch, k, pairs, check, kind):
    """Контроль стенда: та же проверка на неизменённой копии зелёная."""
    (tmp_path / "w").mkdir()
    (tmp_path / "o").mkdir()
    check(mutant(tmp_path / "w", "wy_walk", [], "ctl"), monkeypatch, tmp_path / "o")
