"""W8-U, мутанты `wu_chk` (копии в tmp_path; ловятся только AssertionError / SystemExit). Идентификаторы TU-c*; реестр — в `docs/otchety/harj_struct/W8/U/` не пишется (итог в отчёте тестировщика).
Мутант проходит ту же проверку `a_*` из `test_s18_wu_chkver.py`, что и честный код (`test_s18_wu_chk_known.py`). Боевые ADMIT.* не трогаются."""
from __future__ import annotations

import pytest

import test_s18_wu_chkver as C
import test_s18_wu_ver as V

CAUGHT = V.CAUGHT
REFUSE = "if out.exists() or lock.exists():"
PRE = "    bad = (pre or _pre)()"
LOCKW = '    lock.write_text(json.dumps({"v": "wu-lock-1"'
LOCKEND = 'ensure_ascii=False, indent=1), encoding="utf-8")'
THR = "B8_MAX, NZ_MIN, OR_MIN, FORM_MIN, TOL_BIG, TAUT = 0.50, 0.40, 0.50, 0.70, 1e-8, 0.01"
COND = 'bad += [] if so >= OR_MIN else ["A-OR: доля оракула %.3f < %.2f" % (so, OR_MIN)]'


def run(ch, check, mp, tmp_path):
    check(ch, mp, tmp_path)


def thr(a, b, c, d):
    return [(THR, "B8_MAX, NZ_MIN, OR_MIN, FORM_MIN, TOL_BIG, TAUT = %s, %s, %s, %s, 1e-8, 0.01" % (a, b, c, d))]


# (id, замены, проверка)
M = {
    "TU-c01_otkaz_tolko_pri_rezultate": ([(REFUSE, "if out.exists():")], C.a_admit_refuse),
    "TU-c02_otkaz_tolko_pri_zamke": ([(REFUSE, "if lock.exists():")], C.a_admit_refuse),
    "TU-c03_otkaza_net": ([(REFUSE, "if False:")], C.a_admit_refuse),
    "TU-c04_zamok_posle_rascheta": ([(LOCKW, "    _late = lambda: lock.write_text(json.dumps({\"v\": \"wu-lock-1\""), (PRE, PRE + "\n    _late()")], C.a_admit_order),
    "TU-c05_zamok_snimaetsya_pri_isklyuchenii": ([(PRE, "    try:\n        bad = (pre or _pre)()\n    except BaseException:\n        lock.unlink()\n        raise")], C.a_admit_exception),
    "TU-c06_sha_GATES_ne_v_zamke": ([('"docs/otchety/harj_struct/W8/U/GATES.md", ', "")], C.a_lock_content),
    "TU-c07_zamykanie_bez_modelej": ([("startswith(str(base))", 'startswith("/net/takogo")')], C.a_lock_content),
    "TU-c08_snapshot_posle_ne_sravnivaetsya_v_main": ([("ro = snapshot() == before", "ro = True")], C.a_readonly_main),
    "TU-c09_snapshot_posle_ne_sravnivaetsya_v_admit": ([("ro = snapshot(out.parent, (out.name, lock.name)) == before", "ro = True")], C.a_readonly_main),
    "TU-c10_porog_B8_0_6": (thr("0.60", "0.40", "0.50", "0.70"), C.a_thresholds),
    "TU-c11_porog_OR_0_05": (thr("0.50", "0.40", "0.05", "0.70"), C.a_thresholds),
    "TU-c12_porog_NZ_0": (thr("0.50", "0.0", "0.50", "0.70"), C.a_thresholds),
    "TU-c13_porog_FORM_0": (thr("0.50", "0.40", "0.50", "0.0"), C.a_thresholds),
    "TU-c14_uslovie_A_OR_snyato": ([(COND, "bad += []")], C.a_syn_conditions),
    "TU-c15_uslovie_A_NZ_snyato": ([('r["share_beyond"] >= NZ_MIN and mu["wu1"] < m0 else', "True else")], C.a_syn_conditions),
    "TU-c16_uslovie_A_FORM_snyato": ([('r["corr_form"] >= FORM_MIN else', "True else")], C.a_syn_conditions),
    "TU-c17_uslovie_A_B8_snyato": ([('r["b8"] <= B8_MAX else', "True else")], C.a_syn_conditions),
    "TU-c18_uslovie_A_B8w_snyato": ([('r["mean_all"] <= B8_MAX else', "True else")], C.a_syn_conditions),
    "TU-c19_B8_po_poslednim_5_seeds": ([('b8=float(c[:nb].mean())', "b8=float(c[-nb:].mean())")], C.a_syn_conditions),
    "TU-c20_cena_k_SRCK_vmesto_FA": ([('Ds["F0"][a]) - 1.0)', 'Ds["FR"][a]) - 1.0)')], None),
    "TU-c21_maska_ne_uchtena_v_cene": ([('return (df["active"] & ~df["masked"]).to_numpy()', 'return df["active"].to_numpy()')], None),
}


def _check(k):
    return M[k][1] or C.a_cost


@pytest.mark.parametrize("k", list(M), ids=list(M))
def test_chk_mutant_caught(tmp_path, monkeypatch, k):
    pairs, check = M[k][0], _check(k)
    ch = V.mutant(tmp_path, "wu_chk", pairs, "m")
    with pytest.raises(CAUGHT) as ei:
        if check is C.a_seeds or check is C.a_thresholds or check is C.a_cost:
            check(ch)
        elif check is C.a_syn_conditions:
            check(ch, monkeypatch)
        else:
            (tmp_path / "w").mkdir()
            check(ch, monkeypatch, tmp_path / "w")
    print("ПОЙМАН %s: %s" % (type(ei.value).__name__, str(ei.value)[:100]))


@pytest.mark.parametrize("old,new", [("range(64400, 64450)", "range(55000, 55050)"), ("range(64520, 64522)", "range(55100, 55102)"), ("PRE_NULL, PRE_QUAD, PRE_PIT = 64400, 64500, 64501", "PRE_NULL, PRE_QUAD, PRE_PIT = 55001, 64500, 64501"),
                                     ("quad=tuple(range(55100, 55120))", "quad=tuple(range(56100, 56120))")], ids=["TU-c22_smoke_v_55000", "TU-c23_lock_v_55100", "TU-c24_PRE_v_55001", "TU-c25_admit_quad_ne_55100"])
def test_seed_range_mutants_caught(tmp_path, old, new):
    src = (V.ROOT / "models_v2/s18/wu_chk.py").read_text(encoding="utf-8")
    if old not in src:
        raise RuntimeError("якорь не найден: %r" % old)
    ch = V.mutant(tmp_path, "wu_chk", [(old, new)], "s")
    with pytest.raises(CAUGHT):
        C.a_seeds(ch)
        C.a_ast_seeds(src.replace(old, new))


def test_a_cost_control_clean(tmp_path):
    C.a_cost(V.mutant(tmp_path, "wu_chk", [], "ctl"))
