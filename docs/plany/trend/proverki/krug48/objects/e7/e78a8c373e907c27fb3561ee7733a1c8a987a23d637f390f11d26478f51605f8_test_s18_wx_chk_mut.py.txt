"""W9-X, мутанты `wx_chk` (копии в tmp_path; ловятся только AssertionError / SystemExit). Идентификаторы TX-c*. Боевые ADMIT.* не трогаются.
Мутант проходит ту же проверку `a_*` из `test_s18_wx_chkver.py`, что и честный код (`test_s18_wx_chk_known.py`)."""
from __future__ import annotations

import pytest

import test_s18_wx_chkver as C
import test_s18_wx_ver as V

CAUGHT = V.CAUGHT
REFUSE = "if out.exists() or lock.exists():"
PRE = "    bad = (pre or _pre)()"
LOCKW = '    lock.write_text(json.dumps({"v": "wx-lock-1"'
THR = "B8_MAX, NZ_MIN, SH_MIN, SD_MIN = 0.50, 0.40, 0.50, 0.25"
NZ = 'r["share_oracle"] >= NZ_MIN and mv < m0 else'
SH = 'r["r2_shape"] >= SH_MIN and r["sd_ratio_min"] >= SD_MIN else'
B8W = '            bad += [] if r["mean_all"] <= B8_MAX else ["A-B8w W9-U1n: %.3f %% > %.2f %%" % (r["mean_all"], B8_MAX)]'
FIN = 'bad += [] if fin else ["%s: F не конечен или ≤ 0 (нуль, seed %d)" % (v, sd)]'


def thr(a, b, c, d):
    return [(THR, "B8_MAX, NZ_MIN, SH_MIN, SD_MIN = %s, %s, %s, %s" % (a, b, c, d))]


# (id, замены, проверка, вид)
M = {
    "TX-c01_otkaz_tolko_pri_rezultate": ([(REFUSE, "if out.exists():")], C.a_admit_refuse, "tmp"),
    "TX-c02_otkaz_tolko_pri_zamke": ([(REFUSE, "if lock.exists():")], C.a_admit_refuse, "tmp"),
    "TX-c03_otkaza_net": ([(REFUSE, "if False:")], C.a_admit_refuse, "tmp"),
    "TX-c04_zamok_posle_rascheta": ([(LOCKW, '    _late = lambda: lock.write_text(json.dumps({"v": "wx-lock-1"'), (PRE, PRE + "\n    _late()")], C.a_admit_order, "tmp"),
    "TX-c05_zamok_snimaetsya_pri_isklyuchenii": ([(PRE, "    try:\n        bad = (pre or _pre)()\n    except BaseException:\n        lock.unlink()\n        raise")], C.a_admit_exception, "tmp"),
    "TX-c06_bez_podklyucheniya_W9_dopusk_idyot": ([("if pre is None and not connected():", "if False:")], C.a_admit_unconnected, "tmp"),
    "TX-c07_sha_GATES_ne_v_zamke": ([('"CARD.md", "DIFF.md", "REG.json", "GATES.md"', '"CARD.md", "DIFF.md", "REG.json"')], C.a_lock_content, "tmp"),
    "TX-c08_zamykanie_bez_modelej": ([("startswith(str(base))", 'startswith("/net/takogo")')], C.a_lock_content, "tmp"),
    "TX-c09_snapshot_posle_ne_sravnivaetsya": ([("ok = ro and not any(bad.values())", "ok = not any(bad.values())")], C.a_readonly_main, "tmp"),
    "TX-c10_snapshot_main_ne_sravnivaetsya": ([("ro = snapshot() == before", "ro = True")], C.a_readonly_main, "tmp"),
    "TX-c11_provalennye_proverki_ne_uchityvayutsya": ([("ok = ro and not any(bad.values())", "ok = ro")], C.a_admit_failure_is_recorded, "tmp"),
    "TX-c12_porog_B8_0_6": (thr("0.60", "0.40", "0.50", "0.25"), C.a_null_conditions, "mp"),
    "TX-c13_porog_NZ_0": (thr("0.50", "0.0", "0.50", "0.25"), C.a_thresholds, "none"),
    "TX-c14_porog_SH_0_05": (thr("0.50", "0.40", "0.05", "0.25"), C.a_thresholds, "none"),
    "TX-c15_porog_SD_0": (thr("0.50", "0.40", "0.50", "0.0"), C.a_world_conditions, "mp"),
    "TX-c16_uslovie_A_NZ_snyato": ([(NZ, "True else")], C.a_world_conditions, "mp"),
    "TX-c17_uslovie_A_SH_snyato": ([(SH, "True else")], C.a_world_conditions, "mp"),
    "TX-c18_uslovie_A_SH_bez_sd_doli": ([(" and r[\"sd_ratio_min\"] >= SD_MIN else", " else")], C.a_world_conditions, "mp"),
    "TX-c19_uslovie_A_B8_snyato": ([('r["b8"] <= B8_MAX else', "True else")], C.a_null_conditions, "mp"),
    "TX-c20_uslovie_A_B8w_snyato": ([('r["mean_all"] <= B8_MAX else', "True else")], C.a_null_conditions, "mp"),
    "TX-c21_B8_po_poslednim_5_seeds": ([("b8=float(c[:nb].mean())", "b8=float(c[-nb:].mean())")], C.a_null_conditions, "mp"),
    "TX-c22_gruppy_prevrasheny_v_uslovie": ([(B8W, B8W + '\n            bad += [] if r["groups_over"] == 0 else ["группа > 0,50"]')], C.a_null_conditions, "mp"),
    "TX-c23_A_F_snyato": ([(FIN, "bad += []")], C.a_null_conditions, "mp"),
    "TX-c24_cena_k_SRCK_vmesto_FA": ([('Ds["F0"][a]) - 1.0)', 'Ds["FR"][a]) - 1.0)')], C.a_cost, "none"),
    "TX-c25_maska_ne_uchtena_v_cene": ([('return (df["active"] & ~df["masked"]).to_numpy()', 'return df["active"].to_numpy()')], C.a_cost, "none"),
}


@pytest.mark.parametrize("k", list(M), ids=list(M))
def test_chk_mutant_caught(tmp_path, monkeypatch, k):
    pairs, check, kind = M[k]
    (tmp_path / "c").mkdir()
    ch = V.mutant(tmp_path / "c", "wx_chk", pairs, "m")
    (tmp_path / "w").mkdir()
    with pytest.raises(CAUGHT) as ei:
        if kind == "tmp":
            check(ch, monkeypatch, tmp_path / "w")
        elif kind == "mp":
            check(ch, monkeypatch)
        else:
            check(ch)
    print("ПОЙМАН %s: %s" % (type(ei.value).__name__, str(ei.value)[:100]))


@pytest.mark.parametrize("old,new", [("range(57000, 57050)", "range(55000, 55050)"), ("range(57100, 57120)", "range(56100, 56120)"), ("range(69460, 69465)", "range(57000, 57005)"),
                                     ("range(69310, 69360)", "range(54000, 54050)"), ("PRE_PIT, PRE_BIAS = XW.PRE_NULL, XW.PRE_RED, 69302, 69303", "PRE_PIT, PRE_BIAS = XW.PRE_NULL, XW.PRE_RED, 57001, 69303")],
                         ids=["TX-c26_admit_null_ne_57000", "TX-c27_admit_red_ne_57100", "TX-c28_lock_v_57000", "TX-c29_smoke_v_54000", "TX-c30_PRE_v_57001"])
def test_seed_range_mutants_caught(tmp_path, old, new):
    src = (V.ROOT / "models_v2/s18/wx_chk.py").read_text(encoding="utf-8")
    if old not in src:
        raise RuntimeError("якорь не найден: %r" % old)
    ch = V.mutant(tmp_path, "wx_chk", [(old, new)], "s")
    with pytest.raises(CAUGHT):
        C.a_seeds(ch)
        C.a_ast_seeds(src.replace(old, new))


def test_a_seeds_clean_on_honest_chk():
    from models_v2.s18 import wx_chk as XC
    C.a_seeds(XC)
    C.a_ast_seeds((V.ROOT / "models_v2/s18/wx_chk.py").read_text(encoding="utf-8"))
    C.a_thresholds(XC)
