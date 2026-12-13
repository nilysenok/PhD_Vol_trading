"""W12-AG, мутанты (копии исходников в tmp_path; боевые файлы и `data/regen/harj_struct/W12/` не трогаются) и слепые места собственных проверок `wag_chk --pre` (xfail strict).
Каждый мутант — по своей причине; контроль стенда — неизменённая копия проходит ту же проверку. Seeds 80500…80999 (`GATES_TEST.md`)."""
from __future__ import annotations

import numpy as np
import pytest

import test_s18_wag_chk as C
import test_s18_wag_model as M
import test_s18_wag_pit as P
import test_s18_wag_ver as V
from models_v2.s18 import r_walk as RW
from models_v2.s18 import wag_chk as CH
from models_v2.s18 import wag_data as WD
from models_v2.s18 import wag_model as WM
from models_v2.s18 import wag_walk as W
from test_s18_wag_ver import CAUGHT, ROOT, mutant

# ---- правила прохода: известные ответы и сверка со случайными G (независимая реализация)


def a_decide(Wm=W):
    L = Wm.LAMS
    cases = [({L[0]: [-1, -1, -1], L[1]: [-1, -1, -1], L[2]: [-1, -1, -1]}, L[0]), ({L[0]: [1, 1, -1], L[1]: [1, 1, 1], L[2]: [-1, -1, 1]}, L[2]),
             ({L[0]: [1, 1, 1], L[1]: [1, -1, 1], L[2]: [1, 1, 1]}, 0.0), ({L[0]: [-1, -1, 1], L[1]: [-1, -1, -1], L[2]: [-1, -1, -1]}, L[1]),
             ({L[0]: [-1, -1, 1], L[1]: [-1, -1, 1], L[2]: [1, 1, 1]}, L[0])]
    for G, e in cases:
        assert Wm.decide(G)[0] == e, "правило выбора λ: %s -> %s, ожидалось %s" % (G, Wm.decide(G)[0], e)
    rng = np.random.default_rng(80503)
    for _ in range(500):
        g = rng.normal(0, 1, (3, 3))
        G = {L[i]: list(g[i]) for i in range(3)}
        w = [int((g[i] < 0).sum()) for i in range(3)]
        ok = [i for i in range(3) if w[i] >= 2]
        exp = 0.0 if not ok else L[min(i for i in ok if w[i] == max(w[k] for k in ok))]      # сетка по убыванию: ничья — больший λ = меньший индекс
        assert Wm.decide(G)[0] == exp


def a_snapshot(ch, mp, d):
    """snapshot видит появление и изменение файла в каталоге документов (иначе «только чтение» не проверяется)."""
    d.mkdir(exist_ok=True)
    s0 = ch.snapshot(d, ())
    (d / "x.md").write_text("1", encoding="utf-8")
    s1 = ch.snapshot(d, ())
    (d / "x.md").write_text("2", encoding="utf-8")
    assert s0 != s1 and s1 != ch.snapshot(d, ()), "snapshot не видит запись в каталог документов"


CHK = (ROOT / "models_v2/s18/wag_chk.py").read_text(encoding="utf-8")
LOCKW = 'lock.write_text(json.dumps({"v": "wag-lock-1"'
PRE = "    bad = (pre or _pre)()"
NZL = 'bad += [] if out["share_ag1"] >= NZ_MIN and out["q_ag1"] < m0 else ["A-NZ: доля %.3f < %.2f или не лучше F⁰" % (out["share_ag1"], NZ_MIN)]'
SHL = 'bad += [] if out["sd_ratio_min"] >= SD_MIN else ["A-SH0: min sd-доля %.3f < %.2f (обнуление поправки)" % (out["sd_ratio_min"], SD_MIN)]'
B8 = 'bad += [] if r["b8"] <= B8_MAX else ["A-B8: %.3f %% > %.2f %%" % (r["b8"], B8_MAX)]'
B8W = 'bad += [] if r["mean_all"] <= B8_MAX else ["A-B8w: %.3f %% > %.2f %%" % (r["mean_all"], B8_MAX)]'
B8L = 'bad += [] if r["b8L"] <= B8_MAX else ["A-B8L: %.3f %% > %.2f %%" % (r["b8L"], B8_MAX)]'
THR = "B8_MAX, NZ_MIN, SH_MIN, SD_MIN, N_B8 = 0.50, 0.40, 0.50, 0.25, 5"
FIN = 'bad += [] if _fin(df) else ["F не конечен или ≤ 0 (нуль, seed %d)" % sd]'
SNP = "if p.is_file() and p.name not in skip]"
D_, K_, N_, S_ = "d", "k", "n", "s"
# id: (модуль, пары замен, проверка(m, mp, d))
MUT = {
    # --- модель
    "AG-m01_znamenatel_softmax_otcepleny": ("wag_model", [("torch.logsumexp(s + sub.lnq, 1) - torch.logsumexp(s, 1)", "torch.logsumexp(s + sub.lnq, 1) - torch.logsumexp(s, 1).detach()")], lambda m, mp, d: M.a_grad(m)),
    "AG-m02_znak_poteri": ("wag_model", [("- sub.lnF0 - sub.pi0 * forward(a, sub)", "- sub.lnF0 + sub.pi0 * forward(a, sub)")], lambda m, mp, d: M.a_sign(m)),
    "AG-m03_znak_poteri_lovitsya_gradientom": ("wag_model", [("- sub.lnF0 - sub.pi0 * forward(a, sub)", "- sub.lnF0 + sub.pi0 * forward(a, sub)")], lambda m, mp, d: M.a_grad(m)),
    "AG-m04_lag_beret_bar_k_plyus_l": ("wag_model", [("np.concatenate([np.zeros((S, l, NCTX)), seq[:, :-l]], 1)", "np.concatenate([seq[:, l:], np.zeros((S, l, NCTX))], 1)")], lambda m, mp, d: V.a_causal(m)),
    "AG-m05_znamenatel_bez_maski": ("wag_model", [("- torch.logsumexp(s, 1)\n", "- torch.logsumexp(torch.where(sub.M, s, torch.zeros_like(s)), 1)\n")], lambda m, mp, d: V.a_weights_own(m)),
    "AG-m06_maska_pos_vsya_edinitsy": ("wag_model", [('"pos": np.r_[np.zeros(9), np.ones(3)]', '"pos": np.ones(12)')], lambda m, mp, d: P.a_pos_mask(m)),
    # --- склад
    "AG-d01_polnovyborochnaya_standartizatsiya": ("wag_data", [("    return np.where(M[:, None, :], X, 0.0)", "    X[:, :3] = (X[:, :3] - X[:, :3].mean()) / X[:, :3].std()\n    return np.where(M[:, None, :], X, 0.0)")], lambda m, mp, d: V.a_feat_pit(m)),
    "AG-d02_uroven_s_dnyom_s": ("wag_data", [("out = (c[s] - c[lo]) / np.maximum(s - lo, 1)", "out = (c[s + 1] - c[np.maximum(s - LEVEL_WIN + 1, 0)]) / np.minimum(s + 1, LEVEL_WIN)")], lambda m, mp, d: V.a_level_own(m)),
    # --- проход (walk): подстановка d + 1, n_t, «закрыто + 1», T_b ∋ V_b, правило выбора, контроль порядка
    "AG-w01_Vtilde_dnya_d_plus_1": ("wag_walk", [("i=t(i, torch.long)", "i=t(np.minimum(i + 1, len(prep[\"days\"]) - 1), torch.long)")], lambda m, mp, d: P.a_pit(m)),
    "AG-w02_n_t_vmesto_chisla_barov": ("wag_walk", [('n=t(prep["n"].astype(float))', 'n=t(np.full(len(prep["n"]), 53.0))')], lambda m, mp, d: V.a_n_is_present_count(m.frame()["T"])),
    "AG-w03_n_t_lomaet_vlozhenie": ("wag_walk", [('n=t(prep["n"].astype(float))', 'n=t(np.full(len(prep["n"]), 53.0))')], lambda m, mp, d: M.a_nest(m)),
    "AG-w04_zakryto_plus_1_storozh_stoit": ("wag_walk", [('P = RL.pool_of("CK", None, Fr["x"], a)', 'P = RL.pool_of("CK", None, Fr["x"], a + 1)')], lambda m, mp, d: P.a_closed_plus_one_refused(m)),
    "AG-w05_zakryto_plus_1_bez_storozha": ("wag_walk", [('P = RL.pool_of("CK", None, Fr["x"], a)', 'P = RL.pool_of("CK", None, Fr["x"], a + 1)'),
                                                      ('if len(P) and not (Fr["tp"][P] <= np.datetime64(Fr["d"][a])).all():', "if False:")], lambda m, mp, d: P.a_pit(m)),
    "AG-w06_obuchenie_vmeste_s_proverkoj_Tb_vhodit_Vb": ("wag_walk", [('a, _ = WM.fit(st, Fr["Yt"], lam, mode)', 'a, _ = WM.fit(WM.Sub(T, P, Z), Fr["Yt"], lam, mode)')], lambda m, mp, d: P.a_blocks(m, mp)),
    "AG-w07_nichya_lambda_menshij": ("wag_walk", [("(max(l for l in ok if w[l] == max(w[k] for k in ok))", "(min(l for l in ok if w[l] == max(w[k] for k in ok))")], lambda m, mp, d: a_decide(m)),
    "AG-w08_dopusk_odin_vyigrysh": ("wag_walk", [("ok = [lam for lam in LAMS if w[lam] >= RW.MIN_W]", "ok = [lam for lam in LAMS if w[lam] >= 1]")], lambda m, mp, d: a_decide(m)),
    "AG-w09_AGo_po_iskhodnomu_poryadku": ("wag_walk", [('return "ord" if mode == "ord" else "main"', 'return "main"')], lambda m, mp, d: P.a_ago_path(m)),
    # --- скрипт допуска
    "AG-c01_zamok_posle_rascheta": ("wag_chk", [(LOCKW, '(lambda s, **k: None)(json.dumps({"v": "wag-lock-1"'), (PRE, PRE + '\n    lock.write_text("x")')], lambda m, mp, d: C.a_admit_order(m, mp, d)),
    "AG-c02_otkaz_snyat": ("wag_chk", [("if out.exists() or lock.exists():", "if False:")], lambda m, mp, d: C.a_admit_refuse(m, mp, d)),
    "AG-c03_otkaz_tolko_po_zamku": ("wag_chk", [("if out.exists() or lock.exists():", "if lock.exists():")], lambda m, mp, d: C.a_admit_refuse(m, mp, d)),
    "AG-c04_bez_podklyucheniya_dopusk_idyot": ("wag_chk", [("if pre is None and not connected():", "if False:")], lambda m, mp, d: C.a_admit_unconnected(m, mp, d)),
    "AG-c05_zamok_snimaetsya_pri_isklyuchenii": ("wag_chk", [(PRE, "    try:\n        bad = (pre or _pre)()\n    except Exception:\n        lock.unlink()\n        raise")], lambda m, mp, d: C.a_admit_exception(m, mp, d)),
    "AG-c06_porog_B8_090": ("wag_chk", [(THR, THR.replace("0.50, 0.40", "0.90, 0.40"))], lambda m, mp, d: C.a_card_table(m)),
    "AG-c07_porog_NZ_030": ("wag_chk", [(THR, THR.replace("0.40", "0.30"))], lambda m, mp, d: C.a_card_table(m)),
    "AG-c08_porog_SD_000": ("wag_chk", [(THR, THR.replace("0.25", "0.0"))], lambda m, mp, d: C.a_card_table(m)),
    "AG-c09_dopusk_tozhdestv_1e-3": ("wag_chk", [("TOL = 1e-12", "TOL = 1e-3")], lambda m, mp, d: C.a_card_table(m)),
    "AG-c10_porog_NZ_ne_deistvuet": ("wag_chk", [(THR, THR.replace("0.40", "0.01"))], lambda m, mp, d: C.a_nz_sh(m, mp)),
    "AG-c11_B8w_ne_uslovie": ("wag_chk", [(B8W, "pass")], lambda m, mp, d: C.a_null_conditions(m, mp)),
    "AG-c12_B8L_ne_uslovie": ("wag_chk", [(B8L, "pass")], lambda m, mp, d: C.a_null_conditions(m, mp)),
    "AG-c13_B8_ne_uslovie": ("wag_chk", [(B8, "pass")], lambda m, mp, d: C.a_null_conditions(m, mp)),
    "AG-c14_B8_po_vsem_20": ("wag_chk", [("b8=float(c[:nb].mean())", "b8=float(c.mean())")], lambda m, mp, d: C.a_null_conditions(m, mp)),
    "AG-c15_B8_strogo_menshe": ("wag_chk", [(B8, B8.replace("<= B8_MAX", "< B8_MAX"))], lambda m, mp, d: C.a_null_conditions(m, mp)),
    "AG-c16_AF_ne_uslovie_v_nule": ("wag_chk", [(FIN, "pass")], lambda m, mp, d: C.a_null_conditions(m, mp)),
    "AG-c17_NZ_ne_uslovie": ("wag_chk", [(NZL, "pass")], lambda m, mp, d: C.a_nz_sh(m, mp)),
    "AG-c18_SH0_ne_uslovie_obnulenie_prohodit": ("wag_chk", [(SHL, "pass")], lambda m, mp, d: C.a_nz_sh(m, mp)),
    "AG-c19_SH_obyazatelnoe": ("wag_chk", [('out["sd_ratio_min"] >= SD_MIN else ["A-SH0', 'out["sd_ratio_min"] >= SD_MIN and out["r2_shape"] >= SH_MIN else ["A-SH0')], lambda m, mp, d: C.a_nz_sh(m, mp)),
    "AG-c20_sd_dolya_po_srednemu": ("wag_chk", [("sd_ratio_min=float(np.min(sdr))", "sd_ratio_min=float(np.mean(sdr))")], lambda m, mp, d: C.a_nz_sh(m, mp)),
    "AG-c21_AF_ne_uslovie_v_mire": ("wag_chk", [('bad += [] if _fin(df) else ["%s: F не конечен или ≤ 0 (%s, seed %d)" % (v, wn, sd)]', "pass")], lambda m, mp, d: C.a_simple_and_finite(m, mp)),
    "AG-c22_chtenie_ne_proveryaetsya_v_main": ("wag_chk", [("    ro = snapshot() == before", "    ro = True")], lambda m, mp, d: C.a_readonly_main(m, mp, d)),
    "AG-c23_chtenie_ne_proveryaetsya_v_admit": ("wag_chk", [("ro = snapshot(out.parent, (out.name, lock.name)) == before", "ro = True")], lambda m, mp, d: C.a_readonly_main(m, mp, d)),
    "AG-c24_snapshot_ne_vidit_dokumenty": ("wag_chk", [(SNP, "if False]")], lambda m, mp, d: a_snapshot(m, mp, d)),
    "AG-c25_zamyKanie_bez_RCK": ("wag_chk", [("for p in (W.RCK, *W.K1_SRC, ROOT", "for p in (*W.K1_SRC, ROOT")], lambda m, mp, d: C.a_lock_content(m, mp, d)),
}
PYMODS = {"wag_model", "wag_data", "wag_walk", "wag_chk"}


def build(tmp_path, mod, pairs, tag):
    (tmp_path / tag).mkdir()
    return mutant(tmp_path / tag, mod, pairs, tag)


@pytest.mark.parametrize("k", list(MUT), ids=list(MUT))
def test_mutant_caught(tmp_path, monkeypatch, k):
    mod, pairs, f = MUT[k]
    m = build(tmp_path, mod, pairs, "m")
    (tmp_path / "d").mkdir()
    with pytest.raises(CAUGHT) as ei:
        f(m, monkeypatch, tmp_path / "d")
    print("ПОЙМАН %s: %s" % (type(ei.value).__name__, str(ei.value)[:110]))


@pytest.mark.parametrize("k", list(MUT), ids=list(MUT))
def test_control_copy_clean(tmp_path, monkeypatch, k):
    """Контроль стенда: та же проверка на неизменённой копии зелёная (мутант отличается только заменой)."""
    mod, _, f = MUT[k]
    m = build(tmp_path, mod, [], "c")
    (tmp_path / "d").mkdir()
    f(m, monkeypatch, tmp_path / "d")


def test_decide_known_answers_honest():
    a_decide(W)


# ---------------------------------------------------------------- слепые места собственных проверок `--pre` (классы № 195–197)

PRE_CHECKS = ("k_nest", "k_mask", "k_pit", "k_grad", "k_causal", "k_decide", "k_starts", "k_scan")


def run_pre(monkeypatch, wm=None, walk=None):
    """Собственные проверки `wag_chk --pre` (кроме rv/feat/iso: без реальной RV и долгих прогонов) на мутантных модулях; -> список замечаний (исключение — тоже замечание)."""
    if wm is not None:
        monkeypatch.setattr(CH, "WM", wm)
        monkeypatch.setattr(W, "WM", wm)
    if walk is not None:
        monkeypatch.setattr(CH, "W", walk)
    bad = []
    for name in PRE_CHECKS:
        try:
            bad += getattr(CH, name)()
        except (Exception, SystemExit) as e:   # noqa: BLE001
            bad.append("%s: %r" % (name, e)[:80])
    return bad


def test_pre_honest_is_clean_on_selected_checks(monkeypatch):
    """Стенд: на честном коде выбранные проверки `--pre` зелёные (иначе xfail ниже ничего не доказывают)."""
    assert run_pre(monkeypatch) == []


@pytest.mark.xfail(strict=True, reason="слепое место --pre (№ 195–197): k_grad сверяет автоград с численным градиентом ТОЙ ЖЕ цели — знак потери (u = ln Y − ln F⁰ + π ΔH вместо −) согласован с собой; "
                   "k_nest, k_pit, k_starts, k_causal, k_decide, k_mask знак не затрагивают; ловится только восстановлением известного g* (тест тестировщика) и в --smoke по A-NZ")
def test_pre_blind_to_loss_sign(tmp_path, monkeypatch):
    m = build(tmp_path, "wag_model", [("- sub.lnF0 - sub.pi0 * forward(a, sub)", "- sub.lnF0 + sub.pi0 * forward(a, sub)")], "s")
    assert run_pre(monkeypatch, wm=m), "собственные проверки --pre не видят знак потери"


@pytest.mark.xfail(strict=True, reason="слепое место --pre: ни одна проверка не проверяет, что блок валидации V_b не входит в обучение T_b внутри `choose` (класс № 99 / 181): k_pit сравнивает только данные до/после D, "
                   "k_decide — правило на подложенных G; ловится только тестом тестировщика (запись fit-вызовов) и косвенно завышением выигрыша в --smoke")
def test_pre_blind_to_validation_in_training(tmp_path, monkeypatch):
    w = build(tmp_path, "wag_walk", [('a, _ = WM.fit(st, Fr["Yt"], lam, mode)', 'a, _ = WM.fit(WM.Sub(T, P, Z), Fr["Yt"], lam, mode)')], "w")
    assert run_pre(monkeypatch, walk=w), "собственные проверки --pre не видят T_b ∋ V_b"


@pytest.mark.xfail(strict=True, reason="слепое место --pre: режим AGp (`mode='pos'`, закрепление нулём столбцов контекста границами L-BFGS-B) ни одной проверкой `--pre` не исполняется: "
                   "мутант MASK['pos'] = единицы (контроль положения с полным контекстом) неотличим; ловится только a_pos_mask тестировщика и диагностикой A-MECH в --smoke")
def test_pre_blind_to_position_control_mask(tmp_path, monkeypatch):
    m = build(tmp_path, "wag_model", [('"pos": np.r_[np.zeros(9), np.ones(3)]', '"pos": np.ones(12)')], "p")
    assert run_pre(monkeypatch, wm=m), "собственные проверки --pre не видят контроль положения с контекстом"


@pytest.mark.xfail(strict=True, reason="слепое место --pre: k_causal проверяет `design(X, perm)` как таковой, но не то, что боевой проход AGo берёт Z['ord'] (`zkey`): мутант zkey('ord') = 'main' "
                   "делает AGo ≡ AG1 и неотличим; ловится только a_ago_path тестировщика")
def test_pre_blind_to_ago_using_main_design(tmp_path, monkeypatch):
    w = build(tmp_path, "wag_walk", [('return "ord" if mode == "ord" else "main"', 'return "main"')], "z")
    assert run_pre(monkeypatch, walk=w), "собственные проверки --pre не видят AGo ≡ AG1"
