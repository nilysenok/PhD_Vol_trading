"""W11-Z, честный `wz_chk` и мутанты скрипта допуска (копии исходника в tmp_path; ловятся только AssertionError / SystemExit).
Идентификаторы TZ-c*; контроль стенда — неизменённая копия проходит те же проверки. Боевые ADMIT.* не создаются: `admit(cfg, out, lock, pre)` — только на путях tmp_path.
Чувствительность собственных проверок `--pre` автора к ошибкам прохода — в конце файла (подмена `ch.ZW` мутантной копией `wz_walk`)."""
from __future__ import annotations

import pytest

import test_s18_wz_chkver as C
import test_s18_wz_mut as M
import test_s18_wz_ver as V
from models_v2.s18 import wz_chk as CH
from test_s18_wz_ver import CAUGHT, ROOT, mutant

CHK_SRC = (ROOT / "models_v2/s18/wz_chk.py").read_text(encoding="utf-8")
THR = "B8_MAX, NZ_MIN, SH_MIN, SD_MIN = 0.50, 0.40, 0.50, 0.25"
LOCKW = 'lock.write_text(json.dumps({"v": "wz-lock-1"'
PRE = "    bad = (pre or _pre)()"
B8W = 'bad += [] if r["mean_all"] <= B8_MAX else ["A-B8w %s: %.3f %% > %.2f %%" % (name, r["mean_all"], B8_MAX)]'
B8 = 'bad += [] if r["b8"] <= B8_MAX else ["A-B8 %s: %.3f %% > %.2f %%" % (name, r["b8"], B8_MAX)]'
SHC = 'r["r2_shape"] >= SH_MIN and r["sd_ratio_min"] >= SD_MIN'
# id: (пары, проверка(ch, mp, d) | (ch, mp) | (ch,))
MUT = {
    "TZ-c01_zamok_posle_rascheta": ([(LOCKW, "(lambda s, **k: None)(json.dumps({\"v\": \"wz-lock-1\""), (PRE, PRE + '\n    lock.write_text("x")')], C.a_admit_order, "d"),
    "TZ-c02_otkaz_snyat": ([("if out.exists() or lock.exists():", "if False:")], C.a_admit_refuse, "d"),
    "TZ-c03_otkaz_tolko_po_zamku": ([("if out.exists() or lock.exists():", "if lock.exists():")], C.a_admit_refuse, "d"),
    "TZ-c04_bez_podklyucheniya_W11_dopusk_idyot": ([("if pre is None and not connected():", "if False:")], C.a_admit_unconnected, "d"),
    "TZ-c05_zamok_snimaetsya_pri_isklyuchenii": ([(PRE, "    try:\n        bad = (pre or _pre)()\n    except Exception:\n        lock.unlink()\n        raise")], C.a_admit_exception, "d"),
    "TZ-c06_porog_B8_090": ([(THR, THR.replace("0.50, 0.40", "0.90, 0.40"))], C.a_thresholds, "x"),
    "TZ-c07_porog_NZ_030": ([(THR, THR.replace("0.40", "0.30"))], C.a_thresholds, "x"),
    "TZ-c08_B8w_ne_uslovie": ([(B8W, "pass")], C.a_null_conditions, "mp"),
    "TZ-c09_B8_tolko_dlya_S1cA": ([("        if v in ROWS:\n            bad +=", '        if v == "wz1":\n            bad +=')], C.a_null_conditions, "mp"),
    "TZ-c10_B8_po_vsem_10": ([("b8=float(c[:nb].mean())", "b8=float(c.mean())")], C.a_null_conditions, "mp"),
    "TZ-c11_AF_ne_uslovie_v_nule": ([('bad += [] if fin else ["%s: F не конечен или ≤ 0 (нуль, seed %d)" % (v, sd)]', "pass")], C.a_null_conditions, "mp"),
    "TZ-c12_B8_po_otdelnoj_realizacii": ([(B8, 'bad += [] if r["first5_over"] == 0 else ["A-B8 %s: реализация > порога" % name]')], C.a_null_conditions, "mp"),
    "TZ-c13_B8_snyato": ([(B8, "pass")], C.a_null_conditions, "mp"),
    "TZ-c14_B8_strogo_menshe": ([(B8, B8.replace("<= B8_MAX", "< B8_MAX"))], C.a_null_conditions, "mp"),
    "TZ-c15_NZ_nestrogoe_porog_net": ([('r["share_oracle"] >= NZ_MIN and mv < m0', 'r["share_oracle"] > 0.0 and mv < m0')], C.a_world, "mp"),
    "TZ-c16_sd_po_srednemu": ([(SHC, SHC.replace("sd_ratio_min", "sd_ratio_mean"))], C.a_world, "mp"),
    "TZ-c17_bez_R2_shape": ([(SHC, 'r["sd_ratio_min"] >= SD_MIN')], C.a_world, "mp"),
    "TZ-c18_bez_sd_doli": ([(SHC, 'r["r2_shape"] >= SH_MIN')], C.a_world, "mp"),
    "TZ-c19_usloviya_dlya_vseh_ryadov": ([('cond = wn == "red" and v == "wz1"', 'cond = wn == "red"')], C.a_world, "mp"),
    "TZ-c20_AF_ne_uslovie_v_mire": ([('bad += [] if fin else ["%s: F не конечен или ≤ 0 (%s, seed %d)" % (v, wn, sd)]', "pass")], C.a_world_finite, "mp"),
    "TZ-c21_cena_k_SRCK": ([('KS.qlike(Ds["rv"][a], Ds["F0"][a])', 'KS.qlike(Ds["rv"][a], Ds["FR"][a])')], C.a_cost, "x"),
    "TZ-c22_cena_bez_maski": ([('(df["active"] & ~df["masked"])', '(df["active"])')], C.a_cost, "x"),
    "TZ-c23_REG_rol_kontrolya_ctrl_vs": ([('"W11-S1cAe": ("abl", "retrain", None)', '"W11-S1cAe": ("ctrl", "retrain", ["W11-S1cA"])')], C.a_roles, "x"),
    "TZ-c24_REG_rol_bez_retrain": ([('"W11-S1cAe": ("abl", "retrain", None)', '"W11-S1cAe": ("abl", None, None)')], C.a_roles, "x"),
    "TZ-c25_main_bez_kontrolya_chteniya_pre": ([("ro = snapshot() == before", "ro = True")], C.a_readonly_main, "d"),
    "TZ-c26_admit_bez_kontrolya_chteniya": ([("ro = snapshot(out.parent, (out.name, lock.name)) == before", "ro = True")], C.a_readonly_main, "d"),
}


def call(f, kind, ch, mp, d):
    return f(ch, mp, d) if kind == "d" else f(ch, mp) if kind == "mp" else f(ch)


def test_honest_chk(monkeypatch, tmp_path):
    C.a_seeds(CH)
    C.a_ast_seeds(CHK_SRC)
    C.a_thresholds(CH)
    C.a_roles(CH)
    C.a_cost(CH)
    for i, (f, kind) in enumerate(((C.a_admit_order, "d"), (C.a_admit_refuse, "d"), (C.a_admit_exception, "d"), (C.a_admit_unconnected, "d"), (C.a_admit_failure_is_recorded, "d"),
                                   (C.a_lock_content, "d"), (C.a_readonly_main, "d"))):
        monkeypatch.undo()
        (tmp_path / str(i)).mkdir()
        call(f, kind, CH, monkeypatch, tmp_path / str(i))
    for f in (C.a_null_conditions, C.a_world, C.a_world_finite):
        monkeypatch.undo()
        f(CH, monkeypatch)


def test_ast_catches_seed_outside_cfg():
    with pytest.raises(AssertionError):
        C.a_ast_seeds(CHK_SRC + "\nX = 59123\n")


@pytest.mark.parametrize("k", list(MUT), ids=list(MUT))
def test_chk_mutant_caught(tmp_path, monkeypatch, k):
    pairs, f, kind = MUT[k]
    (tmp_path / "m").mkdir()
    (tmp_path / "d").mkdir()
    ch = mutant(tmp_path / "m", "wz_chk", pairs, "m")
    with pytest.raises(CAUGHT) as ei:
        call(f, kind, ch, monkeypatch, tmp_path / "d")
    print("ПОЙМАН %s: %s" % (type(ei.value).__name__, str(ei.value)[:100]))


@pytest.mark.parametrize("k", list(MUT), ids=list(MUT))
def test_chk_control_copy_clean(tmp_path, monkeypatch, k):
    """Контроль стенда: та же проверка на неизменённой копии зелёная."""
    _, f, kind = MUT[k]
    (tmp_path / "m").mkdir()
    (tmp_path / "d").mkdir()
    call(f, kind, mutant(tmp_path / "m", "wz_chk", [], "ctl"), monkeypatch, tmp_path / "d")


def _with_walk(tmp_path, monkeypatch, k):
    zp, sp, mp, _ = M.ALL[k]
    (tmp_path / "w").mkdir()
    monkeypatch.setattr(CH, "ZW", V.build_zw(tmp_path / "w", zp, sp, mp))
    monkeypatch.setitem(CH._C, "D", V.D0())


OWN = [("TZ-m01_ws1n_vmesto_ws1c", "k_nest"), ("TZ-m03_opora_SRCK_vmesto_FA", "k_nest"), ("TZ-m04_kontrol_bez_sdviga", "k_shift"), ("TZ-m05_kontrol_np_roll", "k_shift"),
       ("TZ-m07_zakryto_plus_1_po_umolchaniyu", "k_pit"), ("TZ-m10_k_T_primenyon", "k_level"), ("TZ-m11_obrezka_bez_granic", "k_level"), ("TZ-m12_lambda_x2", "k_indep")]


@pytest.mark.xfail(strict=True, reason="слепое место --pre автора (классы № 195 / 196): правило выбора старта (минимум цели) не проверяется ни одним шагом — k_opt сверяет цель выбранного с минимумом по стартам, "
                   "но оба старта сходятся в один минимум (ничья ≤ 1e-12, выбран старт Q1 в 75 / 75 месяцах), поэтому мутант «выбор максимума цели» (при ничьей — старт 0) неотличим от честного; "
                   "ловится только a_select тестировщика (подложенные цели стартов). Численно мутант эквивалентен на синтетике, различается лишь при разных локальных минимумах (на D_M)")
def test_own_pre_selection_rule_blind_spot(tmp_path, monkeypatch):
    _with_walk(tmp_path, monkeypatch, "TZ-m16_vybor_maksimuma_celi")
    bad = []
    for chk in ("k_nest", "k_opt", "k_indep", "k_level"):
        try:
            bad += getattr(CH, chk)()
        except (Exception, SystemExit) as e:     # noqa: BLE001
            bad.append(repr(e)[:60])
    assert bad, "собственные проверки --pre не видят мутант «выбор максимума цели»"


@pytest.mark.parametrize("k,chk", OWN, ids=["%s-%s" % x for x in OWN])
def test_own_pre_checks_see_walk_mutants(tmp_path, monkeypatch, k, chk):
    """Собственные проверки `--pre` автора (`wz_chk.k_*`) обязаны видеть ошибку прохода: непустой список замечаний (иначе `--admit` пропустит ошибку)."""
    _with_walk(tmp_path, monkeypatch, k)
    try:
        bad = getattr(CH, chk)()
    except (Exception, SystemExit) as e:     # noqa: BLE001  отказ исключением (в т. ч. TypeError на ряде без `fit`) — `--admit` не запишет ADMIT.json (замок остаётся)
        bad = [repr(e)[:60]]
    assert bad, "%s не видит мутант %s" % (chk, k)
