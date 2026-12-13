"""W9-X, мутанты `wx_walk` (копии исходника в tmp_path; ловятся только AssertionError / SystemExit — ошибка якоря или случайное падение мутанта не засчитывается).
Идентификаторы TX-w*; реестр — в конце файла. Каждый мутант проходит проверку `a_*` из `test_s18_wx_ver.py` / `test_s18_wx_pitver.py`, на которой честный код зелёный (`test_s18_wx_known.py`)."""
from __future__ import annotations

import numpy as np
import pytest

import test_s18_wx_pitver as P
import test_s18_wx_ver as V
from test_s18_wx_ver import CAUGHT, mutant

FINAL = "lnA[okR], m, nclip = SM.final(hT, hR)"
POOL = 'pool = pool or (lambda a: RL.pool_of("CK", None, D["x"], a))'
GUARD = 'if len(P) and D["tp"][P].max() > D["d"][a]:'
SRCL = 'src = UW.walk(D, v["src"], pool) if src is None else src'
CLIP = "np.clip(hR, float(hT.min()), float(hT.max()))"
IND = "\n            "


def wmean(key):
    return ('mm = float(np.log(np.sum(D["%s"][T] / D["%s"][T].sum() * np.exp(hT))))' % (key, key)) + IND + "lnA[okR], m, nclip = %s - mm, mm, 0" % CLIP


def a_assemble(xw):
    """Активные строки вне маски: F = F_A·exp(lnA) (не S-RCK); остальные — F_A копией; колонка F_A — опора."""
    Ds = V.world("red")
    df = V.run_df(xw, Ds, "wx1n", src=V.src_of("red", "wx1n"))
    act = (df["active"] & ~df["masked"]).to_numpy()
    F, F0 = df["F"].to_numpy(), Ds["F0"]
    assert act.sum() > 1000 and np.allclose(F[act], F0[act] * np.exp(df["lnA"].to_numpy()[act]), rtol=1e-12, atol=0), "F ≠ F_A·exp(lnA)"
    assert F[~act].tobytes() == F0[~act].tobytes() and df["F_A"].to_numpy().tobytes() == F0.tobytes(), "вне активных строк F ≠ F_A или колонка F_A ≠ опоре"


EXP, ASEM = (V.a_expected, V.a_ws2n)
# (id, замены, проверки) — оператор, уровень, граница, вес, источник
OPER = {
    "TX-w01_normirovka_a_clip_h_minus_mean": ([(FINAL, "hc0 = hT - float(hT.mean())" + IND + "lnA[okR], m, nclip = np.clip(hR - float(hT.mean()), float(hc0.min()), float(hc0.max())), float(hT.mean()), 0")], (EXP, ASEM)),
    "TX-w02_k_T_primenyon": ([(FINAL, "lnA[okR], m, nclip = %s + float(s[\"k\"]), -float(s[\"k\"]), 0" % CLIP)], (EXP, V.a_const_h, ASEM)),
    "TX-w03_granicy_obrezki_po_R": ([(FINAL, "lnA[okR], m, nclip = np.clip(hR, float(np.min(hR, initial=np.inf)), float(np.max(hR, initial=-np.inf))) - SM.lme(hT), SM.lme(hT), 0")], (EXP, ASEM)),
    "TX-w03b_granicy_obrezki_shire_na_0_1": ([(FINAL, "lnA[okR], m, nclip = np.clip(hR, float(hT.min()) - 0.1, float(hT.max()) + 0.1) - SM.lme(hT), SM.lme(hT), 0")], (EXP, ASEM)),
    "TX-w04_m_T_ves_RV": ([(FINAL, wmean("rv"))], (EXP, ASEM, P.a_fixed_b)),
    "TX-w05_m_T_ves_F_A": ([(FINAL, wmean("F0"))], (EXP, ASEM, P.a_fixed_b)),
    "TX-w06_m_T_ves_F0_SRCK": ([(FINAL, wmean("FR"))], (EXP, ASEM, P.a_fixed_b)),
    "TX-w07_m_T_po_T_i_R": ([(FINAL, "mm = SM.lme(np.r_[hT, hR])" + IND + "lnA[okR], m, nclip = %s - mm, mm, 0" % CLIP)], (EXP, ASEM)),
    "TX-w08_znak_m_pereputan": ([(FINAL, "lnA[okR], m, nclip = %s + SM.lme(hT), -SM.lme(hT), 0" % CLIP)], (EXP, ASEM)),
    "TX-w09_b_chuzhogo_mesyaca": ([(SRCL, SRCL + "\n    src = [(a, b, dict(s, p=src[min(i + 1, len(src) - 1)][2][\"p\"])) for i, (a, b, s) in enumerate(src)]")], (V.a_src_bitwise, EXP)),
    "TX-w10_maska_ne_isklyuchena_iz_T": ([("T = P[~mask[P]]", "T = P")], (V.a_src_bitwise, EXP)),
    "TX-w11_F_na_SRCK_vmesto_FA": ([('df["F_A"] = D["F0"][: len(df)]', 'df["F"] = D["FR"][: len(df)] * np.exp(df["lnA"].to_numpy())\n    df["F_A"] = D["F0"][: len(df)]')], (a_assemble, V.a_empty_pool)),
}
PIT = {
    "TX-w12_zakryto_plus_1_po_umolchaniyu": ([(POOL, 'pool = pool or (lambda a: np.append(RL.pool_of("CK", None, D["x"], a), a))')], (P.a_default_pool, P.a_pit_future)),
    "TX-w13_storozh_snyat": ([(GUARD, "if False:")], (P.a_guard_isolated,)),
    "TX-w14_zakryto_plus_1_i_storozh_snyat_v_prohode": ([(GUARD, "if False:"), (POOL, 'pool = pool or (lambda a: np.append(RL.pool_of("CK", None, D["x"], a), a))')], (P.a_guard_isolated, P.a_default_pool)),
}
SHIFT = {
    "TX-w15_U1ne_bez_sdviga_v_spec": ([('"wx1ne": dict(id="W9-U1ne", src="wu1e", z="shift")', '"wx1ne": dict(id="W9-U1ne", src="wu1e", z="main")')], (V.a_shift,)),
    "TX-w16_U1ne_b_ot_U1": ([('"wx1ne": dict(id="W9-U1ne", src="wu1e", z="shift")', '"wx1ne": dict(id="W9-U1ne", src="wu1", z="shift")')], (V.a_shift,)),
}
CONST = {
    "TX-w17_dopusk_const_bad_1e_3": ([("TOL_PROP, TOL_CONST = 1e-12, 1e-12", "TOL_PROP, TOL_CONST = 1e-12, 1e-3")], (V.a_const_bad,)),
    "TX-w18_const_bad_bez_urovnya": ([('abs(float(dlt.mean()) - (r["k"] - r["kU"]))', 'abs(float(dlt.mean()))')], (V.a_const_bad,)),
    "TX-w19_const_bad_bez_postoyanstva": ([("float(np.ptp(dlt)) <= TOL_CONST and ", "")], (V.a_const_bad,)),
}
ALL = {**OPER, **PIT, **SHIFT, **CONST}


def test_control_copy_is_clean(tmp_path):
    xw = mutant(tmp_path, "wx_walk", [], "ctl")           # контроль стенда: неизменённая копия проходит
    for c in (V.a_src_bitwise, V.a_expected, V.a_ws2n, V.a_const_h, V.a_empty_pool, V.a_const_bad, V.a_shift, a_assemble, P.a_default_pool, P.a_guard_isolated, P.a_guard_w9, P.a_fixed_b):
        c(xw)


@pytest.mark.parametrize("k", list(ALL), ids=list(ALL))
def test_walk_mutant_caught(tmp_path, k):
    pairs, checks = ALL[k]
    xw = mutant(tmp_path, "wx_walk", pairs, "m")
    hit = []
    for c in checks:
        try:
            c(xw)
        except CAUGHT as e:
            hit.append("%s: %s" % (c.__name__, str(e)[:70]))
    print("ПОЙМАН %d из %d проверок: %s" % (len(hit), len(checks), hit))
    assert hit, "мутант %s не пойман ни одной проверкой" % k


# мутанты с monkeypatch и временным каталогом
CHKW_OLD = "    bad = []\n    saved = {v: OUT"
EFFECT = [   # (id, замены, проверка, вид: "tmp" — check(xw, mp, tmp), "mp" — check(xw, mp))
    ("TX-w20_sha_istochnika_ne_proveryaetsya", [("if WFD.sha_file(f) != sha:", "if False:")], P.a_src_sha, "tmp"),
    ("TX-w21_src_bad_bez_sverki_lnA", [(' and rec.tobytes() == np.asarray(s["lnA"], float).tobytes()', "")], P.a_src_bad, "tmp"),
    ("TX-w22_run_bez_reestra", [('REG.require("X", spec(var)["id"])', "pass")], P.a_register, "tmp"),
    ("TX-w23_run_perezapisyvaet", [("if f.exists():", "if False:")], P.a_repeat, "tmp"),
    ("TX-w24_run_pishet_neizvestnyj_variant", [("if var not in VARS:", "if False:")], P.a_run_unknown, "mp"),
    ("TX-w25_check_pishet_fajl", [(CHKW_OLD, '    OUT.mkdir(parents=True, exist_ok=True)\n    (OUT / "x.txt").write_text("1")\n' + CHKW_OLD)], P.a_check_readonly, "tmp"),
    ("TX-w26_check_bez_svojstva_urovnya", [("b1 = SW._prop_bad(Ds, parts)", "b1 = []")], lambda xw, mp, t: P.a_check_flags(xw, mp, "lev", t), "tmp"),
    ("TX-w27_check_bez_razryva_s_U", [('b2 = const_bad(parts, _lnA(srcp, len(Ds["d"])), Ds["masks"][VARS[v]["z"]])', "b2 = []")], lambda xw, mp, t: P.a_check_flags(xw, mp, "const", t), "tmp"),
]


@pytest.mark.parametrize("k,pairs,check,kind", EFFECT, ids=[e[0] for e in EFFECT])
def test_walk_effect_mutant_caught(tmp_path, monkeypatch, k, pairs, check, kind):
    (tmp_path / "w").mkdir()
    xw = mutant(tmp_path / "w", "wx_walk", pairs, "m")
    (tmp_path / "o").mkdir()
    with pytest.raises(CAUGHT) as ei:
        check(xw, monkeypatch, tmp_path / "o") if kind == "tmp" else check(xw, monkeypatch)
    print("ПОЙМАН %s: %s" % (type(ei.value).__name__, str(ei.value)[:100]))


@pytest.mark.parametrize("name,pairs,check,kind", [(e[0], e[1], e[2], e[3]) for e in EFFECT], ids=[e[0] for e in EFFECT])
def test_effect_control_copy_clean(tmp_path, monkeypatch, name, pairs, check, kind):
    """Контроль стенда: та же проверка на неизменённой копии зелёная (мутант ловится именно подменой, не стендом)."""
    (tmp_path / "w").mkdir()
    xw = mutant(tmp_path / "w", "wx_walk", [], "ctl")
    (tmp_path / "o").mkdir()
    check(xw, monkeypatch, tmp_path / "o") if kind == "tmp" else check(xw, monkeypatch)


@pytest.mark.parametrize("name,f", [("w28_np_roll_vmesto_sdviga", lambda s, p, n: np.roll(s, 252)), ("w29_sdvig_251", lambda s, p, n: p - 251),
                                    ("w30_sdvig_po_strokam_D_M", lambda s, p, n: np.maximum(np.arange(len(s)) - 252, 0))])
def test_u1ne_source_mutants_caught(name, f, monkeypatch):
    """Подмена `src` кадра (источник сдвига): проверка тестировщика `a_shift` и собственная `wx_chk.k_shift` обязаны видеть неверный источник (wk_* код не правится)."""
    from models_v2.s18 import wx_chk as XC
    D = V.D0()
    Dm = dict(D, src=f(np.asarray(D["src"]), np.asarray(D["pos"]), len(D["sdates"])))
    with pytest.raises(CAUGHT):
        V.a_shift(V.XW, Dm)
    monkeypatch.setitem(XC._C, "D", Dm)
    assert XC.k_shift(), "wx_chk.k_shift не видит неверного источника сдвига"
