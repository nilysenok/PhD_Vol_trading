"""W10-Y, честный `wy_chk` и мутанты скрипта допуска (копии исходника в tmp_path; ловятся только AssertionError / SystemExit).
Идентификаторы TY-c*; контроль стенда — неизменённая копия проходит те же проверки. Боевые ADMIT.* не создаются: `admit(cfg, out, lock, pre)` — только на путях tmp_path.
Чувствительность собственных проверок `--pre` автора к ошибкам прохода — в конце файла (подмена `ch.YW` мутантной копией `wy_walk`)."""
from __future__ import annotations

import pytest

import test_s18_wy_chkver as C
import test_s18_wy_mut as M
import test_s18_wy_ver as V
from models_v2.s18 import wy_chk as CH
from test_s18_wy_ver import CAUGHT, ROOT, mutant

CHK_SRC = (ROOT / "models_v2/s18/wy_chk.py").read_text(encoding="utf-8")
THR = "B8_MAX, OR_MIN, SH_MIN, SD_MIN, P1_DELTA = 0.50, 0.40, 0.50, 0.25, 0.10"
BASE = 'y["share_oracle"] >= OR_MIN and y["q"] < m0 and y["r2_shape"] >= SH_MIN and y["sd_ratio_min"] >= SD_MIN'
LOCKW = 'lock.write_text(json.dumps({"v": "wy-lock-1"'
PRE = "    bad = (pre or _pre)()"
# id: (пары, проверка(ch, mp, d) | (ch, mp) | (ch,))
MUT = {
    "TY-c01_zamok_posle_rascheta": ([(LOCKW, "(lambda s, **k: None)(json.dumps({\"v\": \"wy-lock-1\""), (PRE, PRE + '\n    lock.write_text("x")')], C.a_admit_order, "d"),
    "TY-c02_otkaz_snyat": ([("if out.exists() or lock.exists():", "if False:")], C.a_admit_refuse, "d"),
    "TY-c03_otkaz_tolko_po_zamku": ([("if out.exists() or lock.exists():", "if lock.exists():")], C.a_admit_refuse, "d"),
    "TY-c04_bez_podklyucheniya_W10_dopusk_idyot": ([("if pre is None and not connected():", "if False:")], C.a_admit_unconnected, "d"),
    "TY-c05_zamok_snimaetsya_pri_isklyuchenii": ([(PRE, "    try:\n        bad = (pre or _pre)()\n    except Exception:\n        lock.unlink()\n        raise")], C.a_admit_exception, "d"),
    "TY-c06_porogi_B8_09": ([(THR, THR.replace("0.50, 0.40", "0.90, 0.40"))], C.a_thresholds, "x"),
    "TY-c07_porog_P1_delta_05": ([(THR, THR[:-4] + "0.50")], C.a_thresholds, "x"),
    "TY-c08_B8w_ne_uslovie": ([('bad += [] if r["mean_all"] <= B8_MAX else ["A-B8w %s: %.3f %% > %.2f %%" % (name, r["mean_all"], B8_MAX)]', "pass")], C.a_null_conditions, "mp"),
    "TY-c09_B8_tolko_dlya_Y1": ([('if v in MAIN_ROWS:\n            bad +=', 'if v == "wy1":\n            bad +=')], C.a_null_conditions, "mp"),
    "TY-c10_B8_po_vsem_10": ([("b8=float(c[:nb].mean())", "b8=float(c.mean())")], C.a_null_conditions, "mp"),
    "TY-c11_AF_ne_uslovie_v_nule": ([('bad += [] if fin else ["%s: F не конечен или ≤ 0 (нуль, seed %d)" % (v, sd)]', "pass")], C.a_null_conditions, "mp"),
    "TY-c12_AP2_nestrogoe": ([('share["wy1"] > share["y1q"]', 'share["wy1"] >= share["y1q"]')], C.a_p2_conditions, "mp"),
    "TY-c13_AP1_bez_delta": ([('ok = base_ok and share["wy1"] >= share["y1q"] - P1_DELTA', "ok = base_ok")], C.a_p1_conditions, "mp"),
    "TY-c14_sd_po_srednemu": ([('y["sd_ratio_min"] >= SD_MIN', 'y["sd_ratio_mean"] >= SD_MIN')], C.a_p1_conditions, "mp"),
    "TY-c15_bez_R2_shape": ([('y["r2_shape"] >= SH_MIN and ', "")], C.a_p1_conditions, "mp"),
    "TY-c16_bez_doli_oracula": ([('y["share_oracle"] >= OR_MIN and ', "")], C.a_p1_conditions, "mp"),
    "TY-c17_cena_k_SRCK": ([('KS.qlike(Ds["rv"][a], Ds["F0"][a])', 'KS.qlike(Ds["rv"][a], Ds["FR"][a])')], C.a_cost, "x"),
    "TY-c18_cena_bez_maski": ([('(df["active"] & ~df["masked"])', '(df["active"])')], C.a_cost, "x"),
    "TY-c19_REG_rol_ctrl_bez_vs": ([('"W10-Y1e": ("ctrl", "retrain", ["W10-Y1"])', '"W10-Y1e": ("ctrl", "retrain", None)')], C.a_reg, "x"),
    "TY-c20_main_bez_kontrolya_chteniya_pre": ([("ro = snapshot() == before", "ro = True")], C.a_readonly_main, "d"),
    "TY-c21_admit_bez_kontrolya_chteniya": ([("ro = snapshot(out.parent, (out.name, lock.name)) == before", "ro = True")], C.a_readonly_main, "d"),
}


def call(f, kind, ch, mp, d):
    return f(ch, mp, d) if kind == "d" else f(ch, mp) if kind == "mp" else f(ch)


def test_honest_chk(monkeypatch, tmp_path):
    C.a_seeds(CH)
    C.a_ast_seeds(CHK_SRC)
    C.a_thresholds(CH)
    C.a_reg(CH)
    C.a_cost(CH)
    for i, (f, kind) in enumerate(((C.a_admit_order, "d"), (C.a_admit_refuse, "d"), (C.a_admit_exception, "d"), (C.a_admit_unconnected, "d"), (C.a_admit_failure_is_recorded, "d"),
                                   (C.a_lock_content, "d"), (C.a_readonly_main, "d"))):
        monkeypatch.undo()
        (tmp_path / str(i)).mkdir()
        call(f, kind, CH, monkeypatch, tmp_path / str(i))
    for f in (C.a_null_conditions, C.a_p1_conditions, C.a_p2_conditions, C.a_lin_reference):
        monkeypatch.undo()
        f(CH, monkeypatch)


def test_ast_catches_seed_outside_cfg():
    with pytest.raises(AssertionError):
        C.a_ast_seeds(CHK_SRC + "\nX = 58123\n")


@pytest.mark.parametrize("k", list(MUT), ids=list(MUT))
def test_chk_mutant_caught(tmp_path, monkeypatch, k):
    pairs, f, kind = MUT[k]
    (tmp_path / "m").mkdir()
    (tmp_path / "d").mkdir()
    ch = mutant(tmp_path / "m", "wy_chk", pairs, "m")
    with pytest.raises(CAUGHT) as ei:
        call(f, kind, ch, monkeypatch, tmp_path / "d")
    print("ПОЙМАН %s: %s" % (type(ei.value).__name__, str(ei.value)[:100]))


@pytest.mark.parametrize("k", list(MUT), ids=list(MUT))
def test_chk_control_copy_clean(tmp_path, monkeypatch, k):
    """Контроль стенда: та же проверка на неизменённой копии зелёная."""
    _, f, kind = MUT[k]
    (tmp_path / "m").mkdir()
    (tmp_path / "d").mkdir()
    call(f, kind, mutant(tmp_path / "m", "wy_chk", [], "ctl"), monkeypatch, tmp_path / "d")


def _with_walk(tmp_path, monkeypatch, walk_pairs, model_pairs=()):
    (tmp_path / "w").mkdir()
    monkeypatch.setattr(CH, "YW", M.build(tmp_path / "w", walk_pairs, list(model_pairs)))


@pytest.mark.parametrize("k,chk", [("TY-m01_uzly_po_vsej_vyborke", "k_pit"), ("TY-m02_uzly_po_R", "k_pit"), ("TY-m03_zakryto_plus_1_po_umolchaniyu", "k_pit"),
                                   ("TY-m06_lambda_N_po_RV", "k_edf"), ("TY-m07_lambda_N_fiksirovana_05", "k_edf"), ("TY-m13_U1e_bez_sdviga", "k_shift"),
                                   ("TY-m20_svobodnyj_chlen_shtrafuetsya", "k_lemma")])
def test_own_pre_checks_see_walk_mutants(tmp_path, monkeypatch, k, chk):
    """Собственные проверки `--pre` автора (`wy_chk.k_*`) обязаны видеть ошибку прохода: непустой список замечаний (иначе `--admit` пропустит ошибку)."""
    wp, mp, _ = M.ALL[k]
    _with_walk(tmp_path, monkeypatch, wp, mp)
    monkeypatch.setitem(CH._C, "D", V.D0())
    try:
        bad = getattr(CH, chk)()
    except CAUGHT as e:                      # проверка отказала исключением — `--admit` тоже не пройдёт
        bad = [str(e)[:60]]
    assert bad, "%s не видит мутант %s" % (chk, k)


@pytest.mark.xfail(strict=True, reason="слепое место --pre автора: k_edf проверяет равенство edf той же функцией `wy_model.edf`, которой решает λ_N, — самосогласованная неверная формула edf (1,0·Λ вместо 2,0·Λ) проходит k_edf (ловится только независимой формулой a_edf тестировщика)")
def test_own_pre_edf_sees_wrong_edf_formula(tmp_path, monkeypatch):
    wp, mp, _ = M.ALL["TY-m23_edf_formula_drugaya"]
    _with_walk(tmp_path, monkeypatch, wp, mp)
    monkeypatch.setitem(CH._C, "D", V.D0())
    assert CH.k_edf(), "k_edf не видит неверной формулы edf"


@pytest.mark.xfail(strict=True, reason="слепое место --pre автора: k_level считает свойство по SM.final / SM.prop(hT) и не сверяет ln A прохода с независимой формулой — мутант «k_T применён» в wy_walk проходит k_level (ловится только a_ref / a_level тестировщика)")
def test_own_pre_level_sees_kT_applied_in_walk(tmp_path, monkeypatch):
    wp, mp, _ = M.ALL["TY-m09_k_T_primenyon"]
    _with_walk(tmp_path, monkeypatch, wp, mp)
    assert CH.k_level(), "k_level не видит «k_T применён» в проходе"
