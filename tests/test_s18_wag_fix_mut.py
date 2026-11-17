"""W12-AG `wag-pos-fix-1`, тестировщик: обязательные мутации (AUDIT_ADMIT разд. 7 п. 9; задание п. 4) модуля мира `wag_fix` — каждая ловится независимой проверкой `test_s18_wag_fix_chk*.chk_*`.
Мутант — копия `wag_fix.py` в tmp_path с точечной заменой (число вхождений проверяется), на нём проверка обязана упасть; на честном модуле та же проверка проходит (`test_s18_wag_fix_gen/eval`).
Классы: истина не неподвижная точка (архивная истина; обрыв Пикара); F_fr вместо выпуска со слоями; база F⁰ вместо F_e; оракул F⁰·e^{g*}; ḡ на уровне F_fr; знаменатель по повтору / проверочного набора; знак; порог; Y будущей пары в уровне мира.
Быстрые — здесь; генераторные медленные (Y будущей пары в состоянии, остановка по допуску) — `test_s18_wag_fix_mut_slow.py` под WAG_FIX_SLOW=1. Мутанты не пишут в боевые каталоги, seeds 98000/98001."""
import pytest

import test_s18_wag_fix_chk as C1
import test_s18_wag_fix_chk2 as C2
import test_s18_wag_fix_common as H

STEP = 'fn = L["F"].to_numpy(float)'
SER_AG = 'F_AG=df["F"].to_numpy(float)'
SER_E = "F_e=Fw[\"F0\"]"
SER_ST = 'F_star=rep["gen"]["F"]'
LVL = 'f0, p0 = L["F"].to_numpy(float), L["pi"].to_numpy(float)'
GONLY = '"F_star": SY.qlike(Y[a], gen["F"][a])}'
GREP = 'return qr["q"]["F_e"] - qr["q"]["F_star"]'
SHARE = "sh = share(qe, qa, g_bar)"
SHR_RET = "return (float(np.mean(q_e)) - float(np.mean(q_ag))) / float(g_bar)"
NZOK = 'out["nz_ok"] = bool(sh >= NZ_MIN and out["q_AG"] < out["q_e"])'
SDMIN = 'sd_ratio_min=float(min(q["sd_ratio"] for q in qs))'
LOW = "stats.t.ppf(0.95, len(x) - 1)"
SETS = '"valid": (98500, 98999)}'
ORACLE = "dh_star(SY.A_POS)"

# имя: (правки, проверка)
M = {
    "truth_old_archive_not_fixed_point": ([(STEP, "fn = SY.oracle(base(), SY.A_POS)", 1)], ("fixed", None)),
    "picard_cut_after_3_not_fixed_point": ([("if (fn == f).all():", "if k >= 3:", 1)], ("fixed", None)),
    "F_fr_instead_of_final_with_layers": ([(SER_AG, 'F_AG=df["F_fr"].to_numpy(float)', 1)], ("series", None)),
    "base_is_F0_archive_not_F_e": ([(SER_E, 'F_e=base()["F0"]', 1)], ("series", None)),
    "oracle_F0_exp_gstar_not_F_star": ([(SER_ST, 'F_star=Fw["F0"] * np.exp(Fw["pi0"] * dh_star(SY.A_POS))', 1)], ("series", None)),
    "level_is_archive_F0_pi0_not_layers_of_Y": ([(LVL, 'f0, p0 = Fr["F0"], Fr["pi0"]', 1)], ("level_eq", None)),
    "g_bar_on_F_fr_in_q": ([(GREP, 'return qr["q"]["F_e"] - qr["q"]["F_fr"]', 1)], ("q", None)),
    "g_only_oracle_on_F_fr_level": ([(GONLY, '"F_star": SY.qlike(Y[a], (base()["F0"] * np.exp(base()["pi0"] * dh_star(SY.A_POS)))[a])}', 1)], ("gonly", None)),
    "share_denominator_per_repeat": ([(SHARE, "sh = float(np.mean([(a - b) / (a - c) for a, b, c in zip(qe, qa, qst)]))", 1)], ("share", None)),
    "share_denominator_of_valid_set_not_tune_key": ([(SHARE, "sh = share(qe, qa, float(np.mean(qe) - np.mean(qst)))", 1)], ("share", None)),
    "share_sign_flipped": ([(SHR_RET, "return (float(np.mean(q_ag)) - float(np.mean(q_e))) / float(g_bar)", 1)], ("share", None)),
    "share_median_of_repeats_instead_of_mean": ([(SHR_RET, "return (float(np.median(q_e)) - float(np.median(q_ag))) / float(g_bar)", 1)], ("share", None)),
    "threshold_strict_greater": ([("sh >= NZ_MIN", "sh > NZ_MIN", 1)], ("share", None)),
    "nz_without_better_than_base_clause": ([(NZOK, 'out["nz_ok"] = bool(sh >= NZ_MIN)', 1)], ("share", None)),
    "sd_ratio_max_instead_of_min": ([(SDMIN, 'sd_ratio_min=float(max(q["sd_ratio"] for q in qs))', 1)], ("share", None)),
    "lower90_two_sided_95_instead_of_90": ([(LOW, "stats.t.ppf(0.975, len(x) - 1)", 1)], ("lower90", None)),
    "valid_set_starts_at_98400_gap_not_refused": ([(SETS, '"valid": (98400, 98999)}', 1)], ("seeds", None)),
    "level_of_world_sees_next_pair_Y": ([(LVL, 'f0, p0 = L["F"].to_numpy(float), L["pi"].to_numpy(float)\n    L = CL.layers(dict_x_lead(Fr), Fr["CR"], Fr["gap"])\n    f0, p0 = L["F"].to_numpy(float), L["pi"].to_numpy(float)', 1),
                                         ("def frame_w(Y) -> dict:", 'def dict_x_lead(Fr):\n    x = Fr["x"].copy()\n    x["rv"] = np.r_[x["rv"].to_numpy(float)[1:], x["rv"].to_numpy(float)[-1]]\n    return x\n\n\ndef frame_w(Y) -> dict:', 1)], ("level_pit", None)),
}


def run(kind, w):
    if kind == "fixed":
        return C1.chk_fixed(w)
    if kind == "series":
        return C1.chk_series(w, H.fake_rep())
    if kind == "level_eq":
        return C1.chk_level_eq(w)
    if kind == "level_pit":
        return C1.chk_level_pit(w)
    if kind == "q":
        return C1.chk_q(w, H.fake_rep())
    if kind == "gonly":
        return C1.chk_gonly(w)
    if kind == "share":
        return C2.chk_share(w)
    if kind == "lower90":
        return C2.chk_lower90(w)
    if kind == "seeds":
        return C2.chk_seed_sets(w)
    raise KeyError(kind)


def fails(kind, w) -> bool:
    try:
        run(kind, w)
    except BaseException as e:           # падение любого рода — мутант пойман (в т. ч. отказ SystemExit «Пикар не сошёлся»)
        if isinstance(e, KeyboardInterrupt):
            raise
        return True
    return False


@pytest.mark.parametrize("name", sorted(M))
def test_mutant_is_caught(tmp_path, name):
    edits, (kind, _) = M[name]
    H.honest_gen()
    with H.mutant_fix(edits, tmp_path) as w:
        assert fails(kind, w), name


def test_mutant_edits_hit_exactly_one_place_in_the_real_source():
    text = H.src("wag_fix.py")
    for name, (edits, _) in M.items():
        for old, _new, cnt in edits:
            assert text.count(old) == cnt, (name, old)


def test_honest_module_passes_every_cheap_check():
    w = H.real()
    for kind in ("series", "level_eq", "q", "share", "lower90", "seeds"):
        run(kind, w)


def test_archive_level_mutant_is_invisible_to_nest_on_real_rv_but_caught_by_level_eq(tmp_path):
    """Тождество обёртки на реальной RV (nest) не видит подмену уровня на архивный F⁰ — её ловит только сверка на синтетическом Y (`chk_level_eq`)."""
    edits, _ = M["level_is_archive_F0_pi0_not_layers_of_Y"]
    H.honest_gen()
    with H.mutant_fix(edits, tmp_path) as w:
        C1.chk_nest(w)
        assert fails("level_eq", w)


def test_mutant_machinery_restores_process_state(tmp_path):
    import sys
    before = H.real()
    with H.mutant_fix([("KMAX = 400", "KMAX = 3", 1)], tmp_path) as m:
        assert m is not before and sys.modules["models_v2.s18.wag_fix"] is m and m.KMAX == 3
    assert sys.modules["models_v2.s18.wag_fix"] is before and H.real() is before and before.KMAX == 400
