"""W11-Z, мутанты `wz_walk` / `ws_walk` / `ws_model` (копии исходников в tmp_path; ловятся только AssertionError / SystemExit — ошибка якоря (RuntimeError) не засчитывается).
Идентификаторы TZ-m*; контроль стенда — неизменённая копия проходит те же проверки. Мутант `ws_walk` подключается как `zw.SW`, мутант `ws_model` — как `SW.SM`. Только синтетика над F_A."""
from __future__ import annotations

import pytest

import test_s18_wz_known as K
import test_s18_wz_pit as P
from test_s18_wz_ver import CAUGHT, build_zw, mutant

WALK = "    return SW.walk(frame_for(D, var), PROC, pool)"
FINAL = "    hc = np.clip(hR, float(hT.min()), float(hT.max()))"
FINAL_CALL = "            lnA[okR], m, nclip = SM.final(hT, hR)"
GUARD = 'if len(P) and D["tp"][P].max() > D["d"][a]:'
LAMV = "    lam = QM.lam_vec(QM.LAM_L, QM.LAM_Q, QT.shape[1])"
STARTS = "starts=(th[1:], np.zeros(QT.shape[1] - 1))"
BEST = "    best = 0\n    for i, s in enumerate(sols):"
PLUS1 = "    pool = pool or (lambda a: np.append(np.flatnonzero(D[\"tp\"] <= D[\"d\"][a]), a))\n"
SH = (K.a_nest, K.a_shift_frame, K.a_indep)
# id: (пары wz_walk, пары ws_walk, пары ws_model, проверки)
ALL = {
    "TZ-m01_ws1n_vmesto_ws1c": ([('PROC = "ws1c"', 'PROC = "ws1n"')], [], [], (K.a_nest, K.a_indep)),
    "TZ-m02_ws2n_vmesto_ws1c": ([('PROC = "ws1c"', 'PROC = "ws2n"')], [], [], (K.a_nest, K.a_indep)),
    "TZ-m03_opora_SRCK_vmesto_FA": ([(WALK, '    return SW.walk(dict(frame_for(D, var), F0=D["FR"]), PROC, pool)')], [], [], (K.a_nest, K.a_indep, K.a_starts)),
    "TZ-m04_kontrol_bez_sdviga": ([('    if spec(var)["z"] == "main":', "    if True:")], [], [], (K.a_nest, K.a_shift_frame, K.a_indep)),
    "TZ-m05_kontrol_np_roll": ([('main=D["Z"]["shift"]', 'main=__import__("numpy").roll(D["Z"]["main"], 252, axis=0)')], [], [], SH),
    "TZ-m06_kontrol_maska_ne_K1e": ([('masks=dict(D["masks"], main=D["masks"]["shift"])', 'masks=D["masks"]')], [], [], (K.a_shift_frame, K.a_mask_finite, K.a_indep)),
    "TZ-m07_zakryto_plus_1_po_umolchaniyu": ([(WALK, PLUS1 + WALK)], [], [], (P.a_default_pool, P.a_guard)),
    "TZ-m08_zakryto_plus_1_i_storozh_snyat": ([(WALK, PLUS1 + WALK)], [(GUARD, "if False:")], [], (P.a_default_pool, P.a_pit_future, K.a_indep)),
    "TZ-m09_storozh_snyat": ([], [(GUARD, "if False:")], [], (P.a_guard,)),
    "TZ-m10_k_T_primenyon": ([], [(FINAL_CALL, FINAL_CALL + "\n            kT = float(np.log(np.mean(U[T] * np.exp(-hT)))); lnA[okR] += kT; m -= kT")], [], (K.a_nest, K.a_indep, K.a_level)),
    "TZ-m11_obrezka_bez_granic": ([], [], [(FINAL, "    hc = hR")], (K.a_indep, K.a_level)),
    "TZ-m12_lambda_x2": ([], [(LAMV, LAMV + "\n    lam = 2.0 * lam")], [], (K.a_nest, K.a_indep, K.a_starts)),
    "TZ-m13_stary_bez_Q1": ([], [(STARTS, "starts=(np.zeros(QT.shape[1] - 1),)")], [], (K.a_nest, K.a_starts)),
    "TZ-m14_stary_nol_nol": ([], [(STARTS, "starts=(np.zeros(QT.shape[1] - 1), np.zeros(QT.shape[1] - 1))")], [], (K.a_starts,)),
    "TZ-m15_nichya_v_pol_zy_poslednego": ([], [], [(BEST, "    best = len(sols) - 1\n    for i, s in enumerate(sols):")], (K.a_starts, K.a_select)),
    "TZ-m16_vybor_maksimuma_celi": ([], [], [("if s[0] < sols[best][0] - TOL_TIE:", "if s[0] > sols[best][0] + TOL_TIE:")], (K.a_starts, K.a_select)),
    "TZ-m16b_vybor_posledn_start": ([], [], [("            best = i\n", "            best = i\n        best = len(sols) - 1\n")], (K.a_starts, K.a_select)),
    "TZ-m17_maska_ne_isklyuchena_iz_T": ([], [("T = P[~mask[P]]", "T = P")], [], (K.a_indep, K.a_nest, K.a_mask_finite)),
    "TZ-m18_kolonka_FA_iz_SRCK": ([('df["F_A"] = D["F0"][:n]', 'df["F_A"] = D["FR"][:n]')], [], [], (K.a_base, K.a_assemble_cols)),
    "TZ-m19_over_a_ne_proveryaetsya": ([("    _over_a(D)\n    return SW.walk", "    return SW.walk")], [], [], (K.a_base,)),
}
CHKW = "    bad = []\n    saved = {v: OUT"
EFFECT = [   # (id, пары wz_walk, проверка(zw, mp, d))
    ("TZ-m21_run_bez_reestra", [('REG.require("Z", reg_spec(var)["id"])', "pass")], P.a_register),
    ("TZ-m22_run_perezapisyvaet", [("if f.exists():", "if False:")], P.a_repeat),
    ("TZ-m23_run_bez_sverki_rck", [("if len(df) != WFD.N_D or not all(", "if False and not all(")], P.a_run_ref_check),
    ("TZ-m24_run_bez_konechnosti", [('if not (np.isfinite(df["F"]).all() and (df["F"] > 0).all()):', "if False:")], P.a_run_finite),
    ("TZ-m25_run_bez_svojstva_urovnya", [("    bad = SW._prop_bad(frame_for(D, var), parts)\n    if bad:", "    bad = []\n    if bad:")], P.a_run_prop),
    ("TZ-m26_check_pishet_fajl", [(CHKW, '    OUT.mkdir(parents=True, exist_ok=True)\n    (OUT / "x.txt").write_text("1")\n' + CHKW)], P.a_check_readonly),
    ("TZ-m27_check_bez_svojstva_urovnya", [("                b = SW._prop_bad(frame_for(Ds, v), parts)", "                b = []")], lambda z, m, d: P.a_check_flags(z, m, d, "lev")),
    ("TZ-m28_check_bez_sverki_obyortki", [('([] if same else ["[%s] %s: обёртка ≠ ws_walk.walk(ws1c) побитно" % (name, v)])', "[]")], lambda z, m, d: P.a_check_flags(z, m, d, "wrap")),
]


def test_control_copy_is_clean(tmp_path):
    zw = build_zw(tmp_path, [("PROC = \"ws1c\"", "PROC = \"ws1c\"")], [(GUARD, GUARD)], [(FINAL, FINAL)])
    for c in K.CHECKS + (P.a_pit_future, P.a_pit_pair, P.a_guard, P.a_default_pool):
        c(zw)


@pytest.mark.parametrize("k", list(ALL), ids=list(ALL))
def test_walk_mutant_caught(tmp_path, k):
    zp, sp, mp, checks = ALL[k]
    zw = build_zw(tmp_path, zp, sp, mp)
    hit = []
    for c in checks:
        try:
            c(zw)
        except CAUGHT as e:
            hit.append("%s: %s" % (c.__name__, str(e)[:70]))
    print("ПОЙМАН %d из %d проверок: %s" % (len(hit), len(checks), hit))
    assert hit, "мутант %s не пойман ни одной проверкой" % k


@pytest.mark.parametrize("k,pairs,check", EFFECT, ids=[e[0] for e in EFFECT])
def test_effect_mutant_caught(tmp_path, monkeypatch, k, pairs, check):
    (tmp_path / "w").mkdir()
    (tmp_path / "o").mkdir()
    zw = mutant(tmp_path / "w", "wz_walk", pairs, "m")
    with pytest.raises(CAUGHT) as ei:
        check(zw, monkeypatch, tmp_path / "o")
    print("ПОЙМАН %s: %s" % (type(ei.value).__name__, str(ei.value)[:100]))


@pytest.mark.parametrize("k,pairs,check", EFFECT, ids=[e[0] for e in EFFECT])
def test_effect_control_copy_clean(tmp_path, monkeypatch, k, pairs, check):
    (tmp_path / "w").mkdir()
    (tmp_path / "o").mkdir()
    check(mutant(tmp_path / "w", "wz_walk", [], "ctl"), monkeypatch, tmp_path / "o")
