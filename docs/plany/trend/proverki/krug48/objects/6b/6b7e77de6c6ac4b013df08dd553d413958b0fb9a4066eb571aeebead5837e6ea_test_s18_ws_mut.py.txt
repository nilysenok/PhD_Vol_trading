"""W8-S, мутанты тестировщика: каждый — копия модуля `ws_*` в tmp_path с одной подменой текста (`mutate`); проверка `a_*` из `test_s18_ws_ver.py` обязана упасть (AssertionError / SystemExit / Failed).
Честный код проходит те же проверки в `test_s18_ws_ver.py`. Дерево, ADMIT.json и ADMIT.lock не правятся; допуск — только на tmp_path, seeds этого файла 66520 (синтетика ws_syn), остальные — в `test_s18_ws_ver.py` (≥ 66500).
Ловятся только AssertionError / SystemExit / Failed: случайная ошибка мутанта (ValueError и пр.) не засчёт (тест тогда падает как ошибка)."""
from __future__ import annotations

import numpy as np
import pytest

import test_s18_ws_ver as V
from test_s18_ws_ver import CH, QM, SM, SRC, SS, SW

CAUGHT = (AssertionError, SystemExit, pytest.fail.Exception)


def caught(fn, *a, **k):
    with pytest.raises(CAUGHT) as ei:
        fn(*a, **k)
    print("ПОЙМАН %s: %s" % (type(ei.value).__name__, str(ei.value)[:110]))


def srcs(name, repl):
    s = dict(SRC)
    for old, new in repl:
        assert s[name].count(old) == 1, old
        s[name] = s[name].replace(old, new)
    return s


# ---- ws_model: конечная функция и цель S1c (a_final, a_objc) ----------------------------------------------------------------------------------
FINAL = {
    "F1_mean_ln_A_vmesto_mean_A": ("    m = lme(hT)\n", "    m = float(hT.mean())\n"),
    "F2_srednij_prognoz_vzveshennyj": ("    m = lme(hT)\n", "    w = np.arange(1, len(hT) + 1.0)\n    m = float(np.log(np.sum(np.exp(hT) * w) / np.sum(w)))\n"),
    "F3_m_po_vsej_vyborke": ("    m = lme(hT)\n", "    m = lme(np.r_[hT, hR])\n"),
    "F4_obrezka_narushaet_svojstvo": ("    hc = np.clip(hR, float(hT.min()), float(hT.max()))\n", "    hc = np.clip(hR, float(np.quantile(hT, 0.02)), float(np.quantile(hT, 0.98)))\n"),
    "F5_znak_m": ("    return hc - m, m, int(np.sum(hc != hR))", "    return hc + m, m, int(np.sum(hc != hR))"),
}
OBJC = {
    "O1_uroven_ne_zakreplyon": ("    h = X1 @ b\n    m = lme(h)\n", "    h = X1 @ b\n    m = 0.0\n"),
    "O2_gradient_shtrafa_bez_2": ("+ 2.0 * lam1 * b\n    S =", "+ lam1 * b\n    S ="),
    "O3_shtraf_modul": ("+ np.mean(h - m) + lam1 @ (b * b))", "+ np.mean(h - m) + lam1 @ np.abs(b))"),
    "O4_gessian_bez_chlena_urovnya": ("- float(np.mean(1.0 - q)) * S", "+ 0.0 * S"),
    "O5_ravenstvo_celej_beryot_posledni_start": ("        if s[0] < sols[best][0] - TOL_TIE:", "        if s[0] < sols[best][0] + TOL_TIE:"),
    "O6_dopusk_gradienta_1e-4": ("TOL_G, TOL_TIE, MAXIT = 1e-10, 1e-12, 50", "TOL_G, TOL_TIE, MAXIT = 1e-4, 1e-12, 50"),
}


@pytest.mark.parametrize("k", list(FINAL), ids=list(FINAL))
def test_final_mutants(tmp_path, k):
    S = V.mutate(tmp_path, "ws_model", [FINAL[k]])
    caught(V.a_final, S)


@pytest.mark.parametrize("k", list(OBJC), ids=list(OBJC))
def test_objc_mutants(tmp_path, k):
    S = V.mutate(tmp_path, "ws_model", [OBJC[k]])
    caught(V.a_objc, S)


# ---- ws_walk: проход (a_level, a_nest, a_s1c, a_pit, a_shift) ---------------------------------------------------------------------------------
GUARD = 'if len(P) and D["tp"][P].max() > D["d"][a]:'
POOL = 'pool = pool or (lambda a: RL.pool_of("CK", None, x, a))'
POOLP = 'pool = pool or (lambda a: np.append(RL.pool_of("CK", None, x, a), a))'
ST = 'starts=(th[1:], np.zeros(QT.shape[1] - 1))'
WALK = {
    "W01_S1n_lambda_x1.001": ([("QM.fit_point(QT, UT, lam)", "QM.fit_point(QT, UT, lam * 1.001)")], "nest"),
    "W02_S1n_pereobuchena_pod_ogranicheniem": ([('"ws1n": dict(id="W8-S1n", z="main", fit="point", shape="keep")', '"ws1n": dict(id="W8-S1n", z="main", fit="point", shape="refit")')], "nest"),
    "W03_S1n_grebyon_ln_vmesto_QLIKE": ([('"ws1n": dict(id="W8-S1n", z="main", fit="point", shape="keep")', '"ws1n": dict(id="W8-S1n", z="main", fit="ln", shape="keep")')], "nest"),
    "W04_lambda_Q_0.25": ([("QM.lam_vec(QM.LAM_L, QM.LAM_Q, QT.shape[1])", "QM.lam_vec(QM.LAM_L, 0.25, QT.shape[1])")], "nest"),
    "W05_S2n_grebyon_po_U_ne_ln_U": ([("QM.fit_ln(QT, np.log(UT), lam)", "QM.fit_ln(QT, UT, lam)")], "nest"),
    "W06_S2n_mnozhitel_sigma2": ([("QM.fit_ln(QT, np.log(UT), lam)", "QM.fit_ln(QT, np.log(UT), lam * float(np.var(np.log(UT))))")], "nest"),
    "W07_S1c_lambda_x2": ([("lam[1:], starts=", "lam[1:] * 2, starts=")], "s1c"),
    "W08_S1c_lambda_L_Q_pereputany": ([("lam[1:], starts=", "np.r_[lam[4:], lam[1:4]], starts=")], "s1c"),
    "W09_S1c_odin_start": ([(ST, "starts=(th[1:],)")], "s1c"),
    "W10_S1c_tretij_sluchajnyj_start": ([(ST, "starts=(th[1:], np.zeros(QT.shape[1] - 1), np.random.default_rng().standard_normal(QT.shape[1] - 1) * 0.01)")], "s1c"),
    "W11_S1c_start_0.1_vmesto_nulya": ([("np.zeros(QT.shape[1] - 1))", "np.full(QT.shape[1] - 1, 0.1))")], "s1c"),
    "W12_S1c_poryadok_startov": ([(ST, "starts=(np.zeros(QT.shape[1] - 1), th[1:])")], "s1c"),
    "W13_S1c_p0_ne_nol": ([("return np.r_[0.0, b], info", "return np.r_[th[0], b], info")], "s1c"),
    "W14_pul_zakryto_plus_1_po_umolchaniyu": ([(POOL, POOLP)], "pit"),
    "W14b_pul_plus_1_i_storozh_snyat": ([(POOL, POOLP), (GUARD, "if False:")], "pit"),
    "W15_storozh_pula_snyat": ([(GUARD, "if False:")], "pit"),
    "W16_vklyuchenie_300_vmesto_630": ([("len(P) >= RW.MIN_POOL", "len(P) >= 300")], "level"),
    "W17_S1ne_bez_sdviga": ([('"ws1ne": dict(id="W8-S1ne", z="shift"', '"ws1ne": dict(id="W8-S1ne", z="main"')], "shift"),
    "W18_maska_S1ne_ot_K1a": ([('"shift": "wk1e"}', '"shift": "wk1a"}')], "shift"),
    "W19_k_znak_m": ([("nT=len(T), k=-m,", "nT=len(T), k=m,")], "level"),
    "W20_U_s_F0_sdvinutym": ([('x, U = D["x"], D["rv"] / D["F0"]', 'x, U = D["x"], D["rv"] / np.roll(D["F0"], 1)')], "nest"),
    "W21_T_bez_isklyucheniya_maski": ([("T = P[~mask[P]]", "T = P")], "nest"),
    "W22_m_po_RV_kak_k_T_u_Q": ([("            lnA[okR], m, nclip = SM.final(hT, hR)\n",
                                   "            lnA[okR], m, nclip = SM.final(hT, hR)\n            m2 = -float(np.log(np.mean(U[T] * np.exp(-hT))))\n            lnA[okR] = lnA[okR] + m - m2\n            m = m2\n")], "level"),
}
CHK = {"nest": V.a_nest, "s1c": V.a_s1c, "pit": V.a_pit, "level": V.a_level, "shift": V.a_shift}


@pytest.mark.parametrize("k", list(WALK), ids=list(WALK))
def test_walk_mutants(tmp_path, k):
    repl, chk = WALK[k]
    W = V.mutate(tmp_path, "ws_walk", repl)
    caught(CHK[chk], W)


def _shift_mut(d, k):
    n = len(d["pos"])
    if k == "src_251":
        return dict(d, src=d["pos"] - 251)
    if k == "src_253":
        return dict(d, src=d["pos"] - 253)
    if k == "perenos_np_roll":
        return dict(d, src=(d["pos"] - 252) % n)
    return dict(d, masks=dict(d["masks"], shift=d["masks"]["main"]))


@pytest.mark.parametrize("k", ["src_251", "src_253", "perenos_np_roll", "maska_K1a_vmesto_K1e"])
def test_shift_data_mutants(k):
    """S1ne: сдвиг ≠ 252 сессий / с переносом (np.roll) / маска не K1e — проверка сдвига обязана падать."""
    V.a_shift(SW)
    caught(V.a_shift, SW, _shift_mut(V.D(), k))


def test_w23_level_not_cited_to_M_blind_gate_and_clip(tmp_path, monkeypatch):
    """F6: модуль ws_model без обрезки (F4) и со слепой `prop` — свойство уровня нигде не видно; проверка запуска с нарушенным свойством обязана падать (на честном `prop` — отказ записи)."""
    S = V.mutate(tmp_path, "ws_model", [("    return float(np.mean(np.exp(lT)) - 1.0), nc", "    return 0.0, 0")])
    W = V.mutate(tmp_path, "ws_walk", [])
    W.SM = S
    caught(V.a_run_gate, W, monkeypatch, tmp_path)


# ---- ws_walk.run / check ---------------------------------------------------------------------------------------------------------------------
REQ = '    REG.require("S", spec(var)["id"])\n'
RUN = {
    "R1_registraciya_ne_trebuetsya": ([(REQ, "")], "order"),
    "R2_registraciya_posle_chteniya_sklada": ([(REQ, ""), ("    parts = walk(D, var)\n    bad = _prop_bad(D, parts)", '    REG.require("S", spec(var)["id"])\n    parts = walk(D, var)\n    bad = _prop_bad(D, parts)')], "order"),
    "R3_povtornaya_zapis_razreshena": ([('    if f.exists():\n        raise SystemExit("%s уже есть — повторная запись отказана" % f.name)\n', "")], "write"),
    "R4_zapis_pri_narushennom_svojstve": ([("    bad = _prop_bad(D, parts)\n    if bad:", "    bad = []\n    if bad:")], "gate"),
    "R5_check_pishet_na_disk": ([("    D, bad = WK.load(st=WKD.load(WKD.OUT)), []\n", "    D, bad = WK.load(st=WKD.load(WKD.OUT)), []\n    OUT.mkdir(parents=True, exist_ok=True)\n")], "check"),
    "R6_check_ne_vidit_narushenie": ([('bad += ["[%s] %s %s" % (name, v, b) for b in _prop_bad(Ds, parts)]', "bad += []")], "check"),
    "R7_check_vsegda_kod_0": ([("return 1 if bad else 0", "return 0")], "check"),
}
RCHK = {"order": V.a_run_order, "write": V.a_run_write, "gate": V.a_run_gate, "check": V.a_check_readonly}


@pytest.mark.parametrize("k", list(RUN), ids=list(RUN))
def test_run_mutants(tmp_path, monkeypatch, k):
    repl, chk = RUN[k]
    W = V.mutate(tmp_path, "ws_walk", repl)
    caught(RCHK[chk], W, monkeypatch, tmp_path)


def test_q2_svobodnyj_chlen_shtrafuetsya(monkeypatch):
    """Лемма Q2 ломается, если свободный член штрафуется (ε + c меняет наклоны)."""
    orig = QM.lam_vec
    monkeypatch.setattr(QM, "lam_vec", lambda lL, lQ, p: orig(lL, lQ, p) + 0.05)
    caught(V.a_q2, SW)


# ---- ws_chk: допуск --------------------------------------------------------------------------------------------------------------------------
LOCK = '    lock.write_text(json.dumps({"v": "ws-lock-1"'
PREC = '    bad = _pre()\n    print("ДОПУСК'
ADM = {
    "A1_zamok_posle_rascheta": [(LOCK, '    (lambda *a, **k: None)(json.dumps({"v": "ws-lock-1"'), (PREC, '    bad = _pre()\n    lock.write_text("late", encoding="utf-8")\n    print("ДОПУСК')],
    "A2_otkaz_tolko_pri_rezultate": [("if out.exists() or lock.exists():", "if out.exists():")],
    "A3_zamok_snimaetsya_pri_sboe": [(PREC, '    try:\n        bad = _pre()\n    except SystemExit:\n        lock.unlink()\n        raise\n    print("ДОПУСК')],
    "A4_admitted_ne_uchityvaet_provaly": [('"admitted": ok,', '"admitted": ro,')],
    "A5_uslovia_syn_ne_uchityvayutsya": [('    bad["syn"] = b\n', "    pass\n")],
}


@pytest.mark.parametrize("k", list(ADM), ids=list(ADM))
def test_admit_mutants(tmp_path, k):
    caught(V.a_admit, V.mutate(tmp_path, "ws_chk", ADM[k]), tmp_path)


# ---- статические: seeds, запись, изоляция -----------------------------------------------------------------------------------------------------
SEED = {
    "S1_smoke_v_diapazone_dopuska": ("ws_chk", [('"smoke": dict(null=tuple(range(61710, 61760))', '"smoke": dict(null=tuple(range(53000, 53050))')]),
    "S2_PRE_NULL_v_diapazone_dopuska": ("ws_syn", [("PRE_NULL, PRE_RED, PRE_PIT, PRE_BIAS = 61700,", "PRE_NULL, PRE_RED, PRE_PIT, PRE_BIAS = 53010,")]),
    "S3_literal_55123_v_proverke_PIT": ("ws_chk", [("SS.redist(D, SS.PRE_PIT)", "SS.redist(D, 55123)")]),
    "S4_dopusk_shire_53000_54049": ("ws_chk", [("null=tuple(range(53000, 53050))", "null=tuple(range(53000, 54050))")]),
    "S5_dopusk_red_v_diapazone_T": ("ws_chk", [("red=tuple(range(53100, 53120))", "red=tuple(range(54100, 54120))")]),
}


@pytest.mark.parametrize("k", list(SEED), ids=list(SEED))
def test_seed_mutants(k):
    caught(V.a_seeds, srcs(*SEED[k]))


def test_writer_mutants():
    caught(V.a_writers, srcs("ws_chk", [('    b = GU.team_scan("S")\n', '    b = GU.team_scan("S")\n    (OUTD / "x.txt").write_text("x")\n')]))
    caught(V.a_writers, srcs("ws_syn", [("    return g - (c + float(np.log(np.mean(np.exp(g[ok] - c)))))", '    __import__("pathlib").Path("x").write_text("x")\n    return g - (c + float(np.log(np.mean(np.exp(g[ok] - c)))))')]))
    caught(V.a_writers, srcs("ws_walk", [("def check() -> list:\n", 'def check() -> list:\n    OUT.mkdir(exist_ok=True)\n')]))


def test_isolation_mutants():
    caught(V.a_isolation, srcs("ws_walk", [("from models_v2.s18 import ws_syn as SS  # noqa: E402", "from models_v2.s18 import ws_syn as SS  # noqa: E402\nfrom models_v2.s18 import wt_form as TF  # noqa: E402")]))
    caught(V.a_isolation, srcs("ws_model", [("import numpy as np\n", "import numpy as np\nimport pandas as pd\n")]))


# ---- ws_syn: миры допуска --------------------------------------------------------------------------------------------------------------------
def a_syn(S) -> None:
    """Мир перераспределения: mean e^{g} = 1 по строкам генератора; смещение = e^{−0,05} точно (тот же ξ); средняя цена отношения в мирах; оракул F⁰·e^{δ+g}."""
    d = V.D()
    ok, g = ~d["mask"], S.g_red(d)
    assert abs(np.mean(np.exp(g[ok])) - 1.0) <= 1e-12, "mean e^g ≠ 1"
    r, b = S.redist(d, 66520), S.bias(d, 66520)
    assert np.allclose(b / r, np.exp(-0.05), rtol=1e-12), "смещение δ = −0,05"
    assert abs(np.mean(r[ok] / d["F0"][ok]) - 1.0) < 0.04 and abs(np.mean(b[ok] / d["F0"][ok]) - np.exp(-0.05)) < 0.04, "E U = 1 / e^δ"
    assert np.allclose(S.oracle(d, -0.05), d["F0"] * np.exp(-0.05 + g), rtol=1e-14)


SYN = {
    "Y1_g_normirovano_po_srednemu_log": [("    return g - (c + float(np.log(np.mean(np.exp(g[ok] - c)))))", "    return g - float(g[ok].mean())")],
    "Y2_znak_smeshcheniya": [("DELTA = -0.05", "DELTA = 0.05")],
    "Y3_oracul_bez_g": [("    return D[\"F0\"] * np.exp(delta + g_red(D))", "    return D[\"F0\"] * np.exp(delta)")],
}


def test_syn_honest():
    a_syn(SS)


@pytest.mark.parametrize("k", list(SYN), ids=list(SYN))
def test_syn_mutants(tmp_path, k):
    caught(a_syn, V.mutate(tmp_path, "ws_syn", SYN[k]))
