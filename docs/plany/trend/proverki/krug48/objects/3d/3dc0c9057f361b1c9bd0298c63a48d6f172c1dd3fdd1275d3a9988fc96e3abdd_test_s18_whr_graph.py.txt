"""W15-HR, тестировщик: `whr_graph` — сверка архива (рабочий путь копии при опоре K1 = архив побитно), слепота сверки, копия при опоре RV (известный ответ cfg8′, заморозка π и β,
y_ok = 0 → C′, RV t⁺ не читается, опора = RV сессии d), PIT копии. Мутанты — копии модуля в tmp_path (общий кэш архива), основное дерево не меняется.
Seeds 85500…85599: PIT-порча 85501. Реальная RV для новых рядов не считается (сверка архива — разрешена); допуск 95500…95599 не вызывается."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import s18_whr_helpers as H
from models_v2.s18 import whr_graph as GR0
from models_v2.s18 import whr_pre as P0
from models_v2.s18 import wk_data as WKD

guard = H.guard
CAUGHT = H.CAUGHT + (ValueError, KeyError, IndexError)
NEXT = "min(a + 25, len(ctx.x) - 1)"


def _zero(d):
    assert all(v == 0 for v in d.values()), {k: v for k, v in d.items() if v}


def h_recon_k1(G, tmp, mp):
    _zero(G.recon_copy())


def h_cfg8_known(G, tmp, mp):
    A = G.arch()
    x, c8 = A["x"], A["c8"]
    c = G.copy(A, "RV")
    ell1 = np.log(np.sqrt(x["K2"].to_numpy(float) * x["K3"].to_numpy(float)) / A["rvd"])
    want = c8["H"] * np.exp(c8["G"] + c8["w"] * (ell1 - c8["ell"]))
    assert np.allclose(c["cfg8"], want, rtol=1e-12, atol=0), "cfg8′ ≠ H·exp(G + w·(ℓ′ − ℓ)) (роутер архивный)"
    assert np.abs(c["cfg8"] / x["C"].to_numpy(float) - 1).max() > 1e-3, "стенд: опора RV не меняет cfg8′"


def h_frozen(G, tmp, mp):
    A = G.arch()
    seen = {}
    orig = G.combine

    def spy(M, C, pi):
        seen["pi"] = np.asarray(pi, float).copy()
        return orig(M, C, pi)
    mp.setattr(G, "combine", spy)
    c = G.copy(A, "RV")
    w1 = A["w1a"]
    assert seen["pi"].tobytes() == w1["pi"].to_numpy(float).tobytes(), "π копии ≠ выпущенному W1-A1 (заморозка)"
    on = (A["gap"] == 1) & ~np.isnat(w1["refit_date"].to_numpy("datetime64[ns]"))
    assert on.any()
    want = np.where(on, c["X1"] * np.exp(w1["beta_gap"].to_numpy(float)), c["X1"])
    assert want.tobytes() == c["FA"].tobytes(), "β копии ≠ выпущенному W1-A1 (заморозка)"


def h_yok(G, tmp, mp):
    A = G.arch()
    n = len(A["x"])
    A2 = dict(A, F={Y: dict(f, ok=f["ok"] & (np.arange(len(f["ok"])) % 7 != 0)) for Y, f in A["F"].items()})
    c = G.copy(A2, "RV")
    w1, dp = A["w1a"], np.asarray(A["ctx"].dp, int)
    act = w1["active"].to_numpy(bool) & (w1["lam"].to_numpy(float) > 0)
    ok_row = np.array([A2["F"][pd.Timestamp(A["x"]["d"].iloc[i]).year]["ok"][dp[i]] for i in range(n)])
    bad = act & ~ok_row
    assert bad.any(), "стенд: нет строк с y_ok = 0 в активных месяцах W1-A"
    assert c["CA"][bad].tobytes() == c["C"][bad].tobytes(), "y_ok = 0: C^A ≠ C′ копии (подмена C_S-RCK архива)"
    off = ~act
    assert off.any() and c["CA"][off].tobytes() == c["cfg8"][off].tobytes(), "λ* = 0 / неактивный месяц W1-A: C^A ≠ cfg8′"


def h_rv_spy(G, tmp, mp):
    A = G.arch()
    rec = {"rv": []}
    ob, ow = G.CMM.build_data, G.WX.walk

    def sb(x, feat):
        rec["rv"].append(np.asarray(x["rv"], float).copy())
        return ob(x, feat)

    def sw(Dq, name, src=None):
        rec["dq"] = Dq
        return ow(Dq, name, src=src)
    mp.setattr(G.CMM, "build_data", sb)
    mp.setattr(G.WX, "walk", sw)
    G.copy(A, "RV")
    assert rec["rv"] and all((r == 1.0).all() for r in rec["rv"]), "в данных C-K rv ≠ 1 (читается RV t⁺)"
    Dq = rec["dq"]
    assert np.isnan(Dq["rv"]).all() and Dq["x"]["rv"].isna().all(), "в ступени W9 rv не NaN (читается RV t⁺)"


def h_w9_saved(G, tmp, mp):
    """Ступень W9 копии идёт по СОХРАНЁННЫМ p0…p6 (`params_saved`), не переоценивается (№ 168, 181 m7)."""
    A = G.arch()
    rec = {}
    op, ow = G.WX.params_saved, G.WX.walk

    def sp(Dq, name):
        rec["src"] = op(Dq, name)
        return rec["src"]

    def sw(Dq, name, src=None):
        rec["got"] = src
        return ow(Dq, name, src=src)
    mp.setattr(G.WX, "params_saved", sp)
    mp.setattr(G.WX, "walk", sw)
    G.copy(A, "RV")
    assert rec.get("got") is not None and rec["got"] is rec["src"], "b̂ ступени W9 не сохранённые p0…p6 (переоценка)"


def h_anchor_rv(G, tmp, mp):
    A = G.arch()
    sk = WKD.load(WKD.OUT)
    pos = pd.DatetimeIndex(sk["dates"]).get_indexer(pd.DatetimeIndex(A["x"]["d"]))
    rv = np.asarray(sk["rv"], float)
    a, z1 = G.anchor(A, "RV")
    assert a.tobytes() == rv[pos].tobytes(), "опора RV ≠ RV сессии d склада"
    ok = np.isfinite(z1) & (pos > 0)
    assert np.allclose(z1[ok], np.log(rv[pos][ok] / rv[pos - 1][ok]), rtol=1e-9, atol=1e-12), "z1′ ≠ ln(RV_d/RV_{d−1})"


def h_pit(G, tmp, mp):
    A, D = G.arch(), H.frame()
    act = H.active_months(D)
    base = G.copy(A, "RV")["F"]
    rng = np.random.default_rng(H.SEED_PIT)
    for i in (act[10][0] + 5, act[40][0] + 3, act[70][0] + 9):
        c = G.copy(A, "RV", P0._over(A, i, rng))["F"]
        assert c[: i + 1].tobytes() == base[: i + 1].tobytes(), "порча входов после d* меняет F_копия ≤ d*"
        o2 = dict(a=G.anchor(A, "RV")[0].copy())
        o2["a"][i] *= 3.0
        assert G.copy(A, "RV", o2)["F"][i] != base[i], "проверка PIT слепа к опоре дня d*"


# ---- сверка не слепа: 1 ulp, θ ×(1 + 1e-9), знак θ_A, пул следующего месяца
def s_ulp(G, tmp, mp):
    A = G.arch()
    old = pd.DataFrame({"F": A["rck"]["F"].to_numpy(float).copy(), "d": A["rck"]["d"].to_numpy()})
    new = old.copy()
    new.loc[700, "F"] = np.nextafter(new.loc[700, "F"], np.inf)
    d = G.diff_cols(new, old)
    assert d["F"] == 1 and d["d"] == 0, "1 ulp ячейки не замечен: %s" % d
    new.loc[5, "F"] = np.nan
    assert G.diff_cols(new, old)["F"] == 2, "NaN вместо числа не замечен"


def s_theta(G, tmp, mp):
    r = G.arch()["rck"].copy()
    for c in G.CK:
        r[c] = r[c] * (1 + 1e-9)
    G._A["rck"] = r
    assert sum(G.recon_copy().values()) > 0, "θ_C-K ×(1 + 1e-9) не замечен"


def s_theta_a(G, tmp, mp):
    w = G.arch()["w1a"].copy()
    w["th_a"] = -w["th_a"]
    G._A["w1a"] = w
    assert sum(G.recon_copy().values()) > 0, "знак θ_A не замечен"


def s_pool(G, tmp, mp):
    orig, n = G.pool_wa, len(G.arch()["x"])
    G.pool_wa = lambda ctx, a: orig(ctx, min(a + 25, n - 1))
    assert sum(G.recon_copy().values()) > 0, "пул W1-A следующего месяца не замечен"


HONEST = [h_recon_k1, h_cfg8_known, h_frozen, h_yok, h_rv_spy, h_w9_saved, h_anchor_rv, h_pit, s_ulp, s_theta, s_theta_a, s_pool]
_TH = '        if r["active"] and r["lam"] > 0.0:\n            ck[a_:b_] = np.exp(RL.predict_lnc([r["theta"]], V, "CK"))'
_ROW = '        r, q = _month_rows(A["rck"], a_, b_), _month_rows(A["w1a"], a_, b_)\n'
_ANC = '        return A["rvd"], A["D9"]["Z"]["har"][:, 0]'
MUT = {
    "GM01_opora_K1_podmenena_na_RV": ([('        return A["c8"]["H"], A["D9"]["Z"]["main"][:, 0]', '        return A["rvd"], A["D9"]["Z"]["main"][:, 0]')], h_recon_k1),
    "GM02_z1_K1_podmenen": ([('        return A["c8"]["H"], A["D9"]["Z"]["main"][:, 0]', '        return A["c8"]["H"], A["D9"]["Z"]["har"][:, 0]')], h_recon_k1),
    "GM03_pi_iz_S-RCK_vmesto_W1-A1": ([('o.get("pi", w1["pi"].to_numpy(float))', 'o.get("pi", A["rck"]["pi"].to_numpy(float))')], h_frozen),
    "GM04_beta_iz_S-RCK": ([('o.get("beta", w1["beta_gap"].to_numpy(float))', 'o.get("beta", A["rck"]["beta_gap"].to_numpy(float))')], h_frozen),
    "GM05_pi_ne_zamorozhen_pereschet": ([('o.get("pi", w1["pi"].to_numpy(float))', 'o.get("pi", np.full(n, 0.5))')], h_frozen),
    "GM06_router_m_ne_G_minus_w_ell": ([("c8p = H * np.exp(G + w * (np.log(np.sqrt(K2 * K3) / a) - ell))", "c8p = H * np.exp(G + w * (np.log(np.sqrt(K2 * K3) / a) - ell) + 0.01 * w)")], h_cfg8_known),
    "GM07_router_w_pereobuchen": ([('    H, G, w, ell = (o.get(k, c8[k]) for k in ("H", "G", "w", "ell"))\n', '    H, G, w, ell = (o.get(k, c8[k]) for k in ("H", "G", "w", "ell"))\n    w = np.full(n, float(np.mean(w)))\n')], h_cfg8_known),
    "GM08_router_G_pereschitan": ([('    H, G, w, ell = (o.get(k, c8[k]) for k in ("H", "G", "w", "ell"))\n', '    H, G, w, ell = (o.get(k, c8[k]) for k in ("H", "G", "w", "ell"))\n    G = G * 0.9\n')], h_cfg8_known),
    "GM09_theta_CK_mesyaca_plus_1": ([(_ROW, '        _bb = list(RW.month_bounds(ctx))\n        _nx = _bb[min(_bb.index((a_, b_)) + 1, len(_bb) - 1)]\n        r, q = _month_rows(A["rck"], *_nx), _month_rows(A["w1a"], *_nx)\n')], h_recon_k1),
    "GM10_theta_CK_pereobuchen": ([('ck[a_:b_] = np.exp(RL.predict_lnc([r["theta"]], V, "CK"))', 'ck[a_:b_] = np.exp(RL.predict_lnc([r["theta"] * 0.9], V, "CK"))')], h_recon_k1),
    "GM11_theta_W1A_pereobuchen": ([('th = np.concatenate([q["theta"], [float(A["w1a"]["th_a"].iloc[a_])]])', 'th = np.concatenate([q["theta"] * 0.9, [float(A["w1a"]["th_a"].iloc[a_])]])')], h_recon_k1),
    "GM12_th_a_mesyaca_plus_1": ([('[float(A["w1a"]["th_a"].iloc[a_])]', '[float(A["w1a"]["th_a"].iloc[min(a_ + 25, n - 1)])]')], h_recon_k1),
    "GM13_pul_W1A_zakryto_plus_1": ([('    return RL.pool_of("CK", ctx.D, ctx.x, a)', '    return RL.pool_of("CK", ctx.D, ctx.x, %s)' % NEXT)], h_pit),
    "GM14_pul_W1A_zakryto_plus_1_sverka": ([('    return RL.pool_of("CK", ctx.D, ctx.x, a)', '    return RL.pool_of("CK", ctx.D, ctx.x, %s)' % NEXT)], h_recon_k1),
    "GM15_yok0_C_arhiva_vmesto_Cshtrih": ([("ca[a_:b_] = np.where(okd, np.exp(lnc), ck[a_:b_])", 'ca[a_:b_] = np.where(okd, np.exp(lnc), A["rck"]["C"].to_numpy(float)[a_:b_])')], h_yok),
    "GM16_RV_v_dannyh_CK": ([("A[\"x\"].assign(C=c8p, rv=1.0)", 'A["x"].assign(C=c8p)')], h_rv_spy),
    "GM17_RV_v_stupeni_W9": ([('rv=nan, x=D9["x"].assign(rv=nan))', 'rv=D9["rv"], x=D9["x"])')], h_rv_spy),
    "GM18_opora_RV_s_dnyom_tplus": ([(_ANC, '        return np.r_[A["rvd"][1:], A["rvd"][-1]], A["D9"]["Z"]["har"][:, 0]')], h_anchor_rv),
    "GM19_z1_RV_tplus": ([(_ANC, '        return A["rvd"], np.r_[A["D9"]["Z"]["har"][1:, 0], A["D9"]["Z"]["har"][-1, 0]]')], h_anchor_rv),
    "GM23_b_stupeni_W9_pereotsenyeny": ([('WX.walk(Dq, "wx1n", src=WX.params_saved(Dq, "wx1n"))', 'WX.walk(Dq, "wx1n", src=None)')], h_w9_saved),
    "GM24_z1_standartizovan_po_vsej_vyborke": ([("    Z[:, 0] = z1\n", "    Z[:, 0] = (z1 - np.nanmean(z1)) / np.nanstd(z1)\n")], h_pit),
    "GM20_sverka_dopusk_1e-6": ([('np.sum(np.asarray(u, float).view("i8") != np.asarray(v, float).view("i8"))', 'np.sum(~np.isclose(np.asarray(u, float), np.asarray(v, float), rtol=1e-6, atol=0))')], s_theta),
    "GM21_diff_cols_dopusk": ([("out[c] = int(np.sum(a != b)) if len(a) == len(b) else -1", "out[c] = int(np.sum(np.abs(a - b) > 1000)) if len(a) == len(b) else -1")], s_ulp),
    "GM22_sverka_ne_vidit_zvenyev_W1A_i_W9": ([('(c["CA"], A["w1a"]["C"])', '(c["CA"], c["CA"])'), ('(c["X1"], A["w1a"]["X1_R"])', '(c["X1"], c["X1"])'), ('(c["FA"], A["w1a"]["F"])', '(c["FA"], c["FA"])'),
                                               ('(c["lnA"], w9["lnA"])', '(c["lnA"], c["lnA"])'), ('(c["F"], w9["F"])', '(c["F"], c["F"])')], s_theta_a),
}


@pytest.fixture(scope="module", autouse=True)
def _arch():
    GR0.arch()


@pytest.mark.parametrize("c", HONEST, ids=lambda f: f.__name__)
def test_honest_graph(tmp_path, monkeypatch, c):
    c(H.graph_mutant(tmp_path, [], "h"), tmp_path, monkeypatch)


@pytest.mark.parametrize("k", list(MUT), ids=list(MUT))
def test_graph_mutant_caught(tmp_path, monkeypatch, k):
    pairs, check = MUT[k]
    G = H.graph_mutant(tmp_path, pairs, "x")
    with pytest.raises(CAUGHT):
        check(G, tmp_path, monkeypatch)


def test_copy_with_anchor_rv_changes_delta_and_k1_is_identity():
    """Известный ответ: Δ = ln F(RV) − ln F(K1) ≠ 0 на активных датах; F(K1) = W9 побитно (опора K1 сохраняется)."""
    A = GR0.arch()
    d = GR0.delta(A, "RV")
    w9 = pd.read_parquet(GR0.FILES["w9"], columns=["F"])["F"].to_numpy(float)
    assert GR0.copy(A, "K1")["F"].tobytes() == w9.tobytes(), "опора K1 копии ≠ W9 побитно"
    assert np.isfinite(d).all() and np.abs(d).max() > 0.1 and np.abs(d).mean() > 1e-3
    assert np.array_equal(d, np.log(GR0.copy(A, "RV")["F"]) - np.log(w9)), "Δ ≠ ln F(RV) − ln W9"


def test_unknown_anchor_refused_and_nonpositive_anchor_refused():
    A = GR0.arch()
    H.expect_refuse(lambda: GR0.anchor(A, "xx"), "неизвестная опора")
    bad = A["rvd"].copy()
    bad[3] = 0.0
    H.expect_refuse(lambda: GR0.copy(A, "RV", {"a": bad}), "опора ≤ 0 (подстановок нет, Д4)")
    z = A["D9"]["Z"]["main"].copy()
    z[900, 1] = np.nan
    H.expect_refuse(lambda: GR0.copy(A, "RV", {"Z": z}), "z не конечен вне маски W9")


def test_norv_honest_on_real_path():
    """Порча RV t⁺ (окно M, данные C-K, кадр W9) не меняет Δ побитно (`whr_pre.k_norv`, seed 84502 — разработка; здесь только честный путь)."""
    assert P0.k_norv() == []


def test_sha_inputs_refused_on_foreign_file(tmp_path, monkeypatch):
    """`arch()` отказывает при чужом sha входа (S-RCK / W1-A1)."""
    G = H.mutant(tmp_path, "whr_graph", [], "sha")
    G._A.clear()
    monkeypatch.setitem(G.SHA, "rck", "0" * 12)
    H.expect_refuse(G.arch, "чужой sha S-RCK")
