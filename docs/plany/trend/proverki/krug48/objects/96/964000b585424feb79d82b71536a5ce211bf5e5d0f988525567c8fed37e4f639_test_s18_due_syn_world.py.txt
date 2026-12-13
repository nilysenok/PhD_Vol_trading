"""UE, Т-Б (не автор): миры и путь выпуска `due_syn` на seeds 49400…49499 — неподвижная точка A-FP (DRe мира пересчитан `wdr_walk` на синтетическом Y, метка — `drg_rule`; классы № 187, 198),
истина на пути выпуска (независимые оракулы `ref_x`, `lab_oracle`), показатели из массивов F, которые вернул `build` (№ 205), PIT генератора, A-RG, мутанты (копии в scratchpad ut_b/).
Реальная RV не читается; архивный DRe читается только для сравнения «мир ≠ архив»."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import s18_due_syn_helpers as H
from models_v2.s18 import due_rule as DU
from models_v2.s18 import due_syn as SY
from models_v2.s18 import wdr_walk as DW
from models_v2.s18 import wk_syn as KS

guard = H.guard
D = H.frame()
KINDS = dict(null=(0.0, 0.0), ue=(0.35, 0.0), rev=(-0.35, 0.0), c=(0.0, 0.05))
_ARCH = '__import__("pandas").read_parquet(r"%s", columns=["F"])["F"].to_numpy(float)' % H.ARCH_DRE


def c_fp(M, kinds=tuple(KINDS)):
    for kind in kinds:
        r = M.evaluate(D, kind, H.SEEDS[kind])
        assert all(r["fp"].values()), (kind, r["fp"])
        assert r["fin"] and not r["rg"], (kind, r["rg"])
        assert r["n_S"] == H.N_S and r["n_xfin"] == H.N_S, (kind, r["n_S"], r["n_xfin"])


def c_truth(M):
    W9 = D["F0"]
    for kind, (beta, c) in KINDS.items():
        seed = H.SEEDS[kind]
        Y, mu, g = M.world(D, kind, seed)
        xi = np.random.default_rng(seed).standard_normal(len(W9))
        lab, x = H.lab_oracle(D["d"], D["tp"], Y), H.ref_x(D["d"], D["tp"], Y, W9, g["DRe"])
        assert np.array_equal(lab, g["lab"]), (kind, "ℓ ≠ метке правила по синтетическому Y")
        assert np.array_equal(np.isnan(x), np.isnan(g["x"])) and np.allclose(x, g["x"], rtol=1e-13, atol=0, equal_nan=True), (kind, "x^gen ≠ независимому x")
        RG = np.where(lab, g["DRe"], W9)
        assert H.same(RG, g["RG"]), kind
        up = np.isfinite(x)
        exp_mu = np.where(up, RG * np.exp(beta * np.where(up, x, 0.0)), RG) * np.exp(c)
        assert np.allclose(mu, exp_mu, rtol=1e-12, atol=0), (kind, "μ ≠ RG·exp(β*·x)·e^c")
        assert np.allclose(Y, mu * np.exp(-0.5 * H.S0 ** 2 + H.S0 * xi), rtol=1e-12, atol=0), (kind, "Y ≠ μ·exp(−σ²/2 + σξ)")
        if beta:
            hit = up & (x > 0)
            assert hit.sum() > 200 and (np.sign(mu[hit] - RG[hit]) == np.sign(beta)).all(), (kind, "знак или число строк повышения")


def c_path(M):
    Y = H.world("ue", H.SEEDS["ue"])["Y"]
    P = M.path(D, Y)
    Ds = KS.with_rv(D, Y)
    de = DW.assemble(Ds, "wdre", DW.walk(Ds, "wdre"))["F"].to_numpy(float)
    top = H.lab_oracle(D["d"], D["tp"], Y)
    assert H.same(P["DRe"], de), "DRe пути ≠ пересчёту wdr_walk на синтетическом Y"
    assert np.array_equal(P["top"], top) and 100 < top.sum() < 1500
    assert H.same(P["RG"], np.where(top, de, D["F0"])), "RG пути ≠ switch(метка по Y, DRe^syn, W9)"
    arch = pd.read_parquet(H.ARCH_DRE, columns=["F"])["F"].to_numpy(float)
    assert int((np.abs(arch - de) > 1e-12).sum()) > 1000, "DRe мира совпал с архивным (мир читает архив, № 198)"
    ue = DU.build(D["d"], D["tp"], Y, D["F0"], de, P["RG"])
    for i in DU.IDS:
        assert H.same(P["UE"][i]["F"], ue[i]["F"]), "ряд %s пути ≠ build на (Y, W9, DRe^syn, RG^syn)" % i


def c_q(M):
    keep = {}
    r = M.evaluate(D, "ue", H.SEEDS["ue"], keep=keep)
    Y, mu, P, S = keep["Y"], keep["mu"], keep["P"], D["S"]
    assert int(S.sum()) == H.N_S
    Fb = {"W9": D["F0"], "DRe": P["DRe"], "RG": P["RG"], "x": P["UE"]["UE-x"]["F"], "c": P["UE"]["UE-c"]["F"], "k": P["UE"]["UE-k"]["F"]}
    for k, F in Fb.items():
        assert abs(r["q"][k] - H.qlike(Y, np.asarray(F, float), S)) < 1e-14, "q[%s] не из массива F, который вернул build" % k
    assert abs(r["q_mu"] - H.qlike(Y, mu, S)) < 1e-14, "оракул считан не по μ (видит Y?)"
    assert r["q_mu"] < r["q"]["RG"] and r["q"]["x"] < r["q"]["RG"], "мир W-ue: нет доступного эффекта"


def c_pit(M):
    xi = SY.xi_of(H.SEEDS["pit"])
    for m in (700, 1500):
        xi2 = xi.copy()
        xi2[m:] = np.random.default_rng(H.SEEDS["pit2"]).standard_normal(len(xi) - m)
        a, b = M.gen(D, xi, 0.35), M.gen(D, xi2, 0.35)
        for k in ("Y", "mu", "DRe", "RG", "x"):
            assert H.feq(a[k][:m], b[k][:m]), "ξ_j (j ≥ %d) изменил %s строк < %d" % (m, k, m)
        assert np.array_equal(a["lab"][:m], b["lab"][:m])
        assert H.feq(a["mu"][:m + 1], b["mu"][:m + 1]) and H.feq(a["x"][:m + 1], b["x"][:m + 1]), "μ или x строки m зависят от ξ_m"
        assert not H.same(a["Y"][m:], b["Y"][m:])


def c_state(M):
    xi, d, tp, moved = SY.xi_of(H.SEEDS["pit"]), D["d"], D["tp"], 0
    base = M.gen(D, xi, 0.35)
    for i in (1000, 1200, 1500):
        xi2 = xi.copy()
        xi2[i] += 8.0
        b = M.gen(D, xi2, 0.35)
        assert H.feq(base["mu"][:i + 1], b["mu"][:i + 1]) and H.feq(base["x"][:i + 1], b["x"][:i + 1]) and np.array_equal(base["lab"][:i + 1], b["lab"][:i + 1]), "Y строки %d вошёл в состояние дня ≤ d_i" % i
        assert b["Y"][i] != base["Y"][i]
        j = np.flatnonzero(d == tp[i])
        moved += int(len(j) > 0 and j[0] > i and not H.feq(base["x"][j[0]:j[0] + 1], b["x"][j[0]:j[0] + 1]))
    assert moved >= 2, "порча Y пары не двигает x сессии d (тест слеп)"


def c_w0w(M):
    Y, mu, g = M.world(D, "w0w", H.SEEDS["w0w"])
    assert g is None and H.same(Y, KS.null(D, H.SEEDS["w0w"])) and H.same(mu, D["F0"])
    r = M.evaluate(D, "w0w", H.SEEDS["w0w"])
    assert r["fp"] is None and r["fin"] and r["rg"] == []


CH = dict(fp=c_fp, truth=c_truth, path=c_path, q=c_q, pit=c_pit, state=c_state, w0w=c_w0w)


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_afp_honest(kind):
    c_fp(SY, (kind,))


@pytest.mark.parametrize("name", ["truth", "path", "q", "pit", "state", "w0w"])
def test_honest(name):
    CH[name](SY)


def test_worlds_not_vacuous():
    ue = H.world("ue", H.SEEDS["ue"])["rec"]
    assert ue["mb_pos"] > 0.1 and ue["months"] > 50, ue
    top = H.lab_oracle(D["d"], D["tp"], H.world("ue", H.SEEDS["ue"])["Y"])
    assert 100 < top.sum() < 1500


def _doctored(P, i, row, colname="F"):
    fr = {k: v.copy() for k, v in P["UE"].items()}
    fr[i].iloc[row, fr[i].columns.get_loc(colname)] *= 1.0 + 1e-12
    return fr


def test_arg_honest_and_catches_doctored_series():
    P, S, W9 = H.world("ue", H.SEEDS["ue"])["P"], D["S"], D["F0"]
    bad = lambda fr: SY.rg_bad(fr, P["RG"], S, W9, P["DRe"])      # noqa: E731
    assert bad(P["UE"]) == []
    x, c = P["UE"]["UE-x"], P["UE"]["UE-c"]
    x_rg = np.flatnonzero((x["src"] == "RG").to_numpy() & S)
    c_up, x_up, out = np.flatnonzero((c["src"] == "UE").to_numpy()), np.flatnonzero((x["src"] == "UE").to_numpy()), int(np.flatnonzero(~S)[0])
    assert len(x_rg) > 100 and len(c_up) > 10 and len(x_up) > 10
    for i, row in (("UE-x", x_rg[5]), ("UE-k", x_rg[5]), ("UE-c", out), ("UE-x", x_up[3]), ("UE-c", c_up[3]), ("UE-k", x_up[3]), ("UE-x", out)):
        assert bad(_doctored(P, i, row)), "порча одной строки %s[%d] на 1e-12 не поймана A-RG" % (i, row)


def c_flags(M):
    """A-RG через `evaluate`: при подмене `due_rule` (копия RG не побитная) запись реализации обязана нести непустой `rg` (мир ue)."""
    assert M.evaluate(D, "ue", H.SEEDS["ue"])["rg"], "A-RG не отметила подложенную копию"


_DU_ASM = [
    ("rg_copy_x_not_bitwise", "    Fx = np.where(upx, RG * np.exp(np.where(upx, h, 0.0)), RG)", "    Fx = np.where(upx, RG * np.exp(np.where(upx, h, 0.0)), RG * (1.0 + 1e-12))"),
    ("rg_copy_c_not_bitwise", "    Fc = np.where(upc, RG * np.exp(np.where(upc, f[\"c\"], 0.0)), RG)", "    Fc = np.where(upc, RG * np.exp(np.where(upc, f[\"c\"], 0.0)), RG * (1.0 + 1e-12))"),
    ("rg_copy_k_not_bitwise", "    Fk = np.where(upx, np.minimum(Fx, cmax), RG)", "    Fk = np.where(upx, np.minimum(Fx, cmax), RG * (1.0 + 1e-12))"),
]


@pytest.mark.parametrize("tag,old,new", _DU_ASM, ids=[m[0] for m in _DU_ASM])
def test_arg_flags_copy_not_bitwise(tag, old, new, monkeypatch):
    monkeypatch.setattr(SY, "DU", H.mutant("due_rule", [(old, new)], tag=tag))
    c_flags(SY)


@pytest.mark.parametrize("tag,old,new", _DU_ASM, ids=[m[0] for m in _DU_ASM])
def test_mutant_arg_neutered_in_evaluate_caught(tag, old, new):
    """Мутант «A-RG выключена в evaluate» (`rg=[]`) вместе с подложенной копией ряда: тест `c_flags` обязан упасть."""
    M = H.mutant("due_syn", [('rg=[] if kind == "w0w" else rg_bad(fr, P["RG"], S, W9, P["DRe"]))', "rg=[])")], tag="neut_" + tag)
    M.DU = H.mutant("due_rule", [(old, new)], tag="neut_du_" + tag)
    assert H.caught(lambda: c_flags(M)), "выключенная A-RG не поймана"


A = 'DRe[a:b] = DW.assemble(Ds, "wdre", parts)["F"].to_numpy()[a:b]'
PARTS = '        parts = DW.walk(Ds, "wdre", pool=lambda a_, P=P, a=a: P if a_ == a else empty)'
XK = 'm = np.flatnonzero((tp == d[i]) & (np.arange(len(d)) < i))'
XDEN = "np.maximum(np.float64(w9[k]), np.float64(dre[k]))"
MUT = [
    ("archive_dre_in_world", "fp", [(A, "DRe[a:b] = " + _ARCH + "[a:b]")]),
    ("archive_dre_in_path", "path", [('    de = DW.assemble(Ds, "wdre", DW.walk(Ds, "wdre"))["F"].to_numpy(np.float64)', "    de = " + _ARCH)]),
    ("labels_by_real_rv_gen", "fp", [("lab[i] = RS._lab_i(d, tp, Y, i)", 'lab[i] = RS._lab_i(d, tp, np.asarray(D["x"]["rv"], float), i)')]),
    ("archive_rg_in_world", "fp", [("S0, BETA_UE, C_C = KS.S0, 0.35, 0.05", 'S0, BETA_UE, C_C = KS.S0, 0.35, 0.05\n_ARCHRG = __import__("pandas").read_parquet(r"%s", columns=["F"])["F"].to_numpy(float)' % (H.ROOT / "data/regen/harj_struct/DRE/RG/RG-e.parquet")),
                                   ("RGg[i] = DRe[i] if lab[i] else w9[i]", "RGg[i] = _ARCHRG[i]")]),
    ("labels_by_real_rv_path", "fp", [('L = GR.labels(D["d"], D["tp"], Y)', 'L = GR.labels(D["d"], D["tp"], D["x"]["rv"])')]),
    ("mu_without_beta", "truth", [("np.exp(beta * X[i])", "1.0")]),
    ("kind_c_const_zero", "truth", [('"c": (0.0, C_C)}', '"c": (0.0, 0.0)}')]),
    ("kind_rev_sign", "truth", [('"rev": (-BETA_UE, 0.0)', '"rev": (BETA_UE, 0.0)')]),
    ("no_ito_correction", "truth", [("np.exp(-0.5 * S0 ** 2 + S0 * xi[i])", "np.exp(S0 * xi[i])")]),
    ("x_gen_min_den", "fp", [(XDEN, XDEN.replace("maximum", "minimum"))]),
    ("x_gen_only_w9", "fp", [(XDEN, "np.float64(w9[k])")]),
    ("x_gen_pair_next_day", "fp", [(XK, "m = np.flatnonzero((tp == d[min(i + 1, len(d) - 1)]) & (np.arange(len(d)) <= i))")]),
    ("x_gen_no_floor", "fp", [("np.maximum(0.0, np.log(np.float64(y[k])", "(np.log(np.float64(y[k])")]),
    ("gen_uses_next_xi", "pit", [("S0 * xi[i])", "S0 * xi[min(i + 1, n - 1)])")]),
    ("gen_uses_next_xi", "truth", [("S0 * xi[i])", "S0 * xi[min(i + 1, n - 1)])")]),
    ("gen_pool_with_future", "fp", [(PARTS, "        P = np.arange(n)\n" + PARTS)]),
    ("gen_pool_closed_plus_one", "fp", [(PARTS, "        P = np.append(P, a)\n" + PARTS)]),
    ("gen_dre_not_refit", "fp", [("P if a_ == a else empty", "empty")]),
    ("path_pool_not_refit", "fp", [('DW.walk(Ds, "wdre"))["F"].to_numpy(np.float64)', 'DW.walk(Ds, "wdre", pool=lambda a: np.array([], int)))["F"].to_numpy(np.float64)')]),
    ("path_rg_switch_swapped", "fp", [('rg = GR.switch(L["top"], de, D["F0"])[0]', 'rg = GR.switch(L["top"], D["F0"], de)[0]')]),
    ("path_build_w9_for_dre", "path", [('np.asarray(Y, np.float64), D["F0"], de, rg))', 'np.asarray(Y, np.float64), D["F0"], D["F0"], rg))')]),
    ("q_x_from_RG", "q", [('"x": fr["UE-x"]["F"].to_numpy(np.float64)', '"x": P["RG"]')]),
    ("oracle_sees_Y", "q", [("q_mu=cost(Y, mu, S)", "q_mu=cost(Y, Y, S)")]),
    ("S_wrong", "q", [('fr, S, W9 = P["UE"], D["S"], D["F0"]', 'fr, S, W9 = P["UE"], D["S_act"], D["F0"]')]),
    ("w0w_other_seed", "w0w", [("return KS.null(D, seed), D", "return KS.null(D, seed + 1), D")]),
    ("w0w_truth_not_w9", "w0w", [('D["F0"].copy(), None', 'D["F0"] * 1.01, None')]),
    ("rg_bad_empty", "fp_rg", [("        if not ok:\n            out.append(nm)\n    return out + DU.series_bad(", "        pass\n    return [] and DU.series_bad(")]),
]


def _run(M, check):
    if check == "fp_rg":
        P, S, W9 = H.world("ue", H.SEEDS["ue"])["P"], D["S"], D["F0"]
        fr = _doctored(P, "UE-x", int(np.flatnonzero((P["UE"]["UE-x"]["src"] == "RG").to_numpy() & S)[5]))
        assert M.rg_bad(fr, P["RG"], S, W9, P["DRe"]), "порча не поймана"
    else:
        CH[check](M)


def test_honest_fp_rg():
    _run(SY, "fp_rg")


@pytest.mark.parametrize("tag,check,pairs", MUT, ids=["%s[%s]" % (m[0], m[1]) for m in MUT])
def test_mutant_caught(tag, check, pairs):
    M = H.mutant("due_syn", pairs, tag=tag + "_" + check)
    assert H.caught(lambda: _run(M, check)), "мутант %s не пойман проверкой %s" % (tag, check)


RULE_MUT = [
    ("rule_quantile_half", "drg_rule", [("60, 2 / 3, 252", "60, 1 / 2, 252")], "GR"),
    ("rule_history_with_day_d", "drg_rule", [('side="left"', 'side="right"')], "GR"),
    ("xd_den_min", "due_rule", [("np.maximum(W9[kc], DRe[kc])", "np.minimum(W9[kc], DRe[kc])")], "DU"),
    ("xd_den_only_w9", "due_rule", [("np.maximum(W9[kc], DRe[kc])", "W9[kc]")], "DU"),
    ("xd_no_floor", "due_rule", [("np.maximum(0.0, np.log(np.where(ok, rv_d, 1.0) / np.where(ok, den, 1.0)))", "np.log(np.where(ok, rv_d, 1.0) / np.where(ok, den, 1.0))")], "DU"),
    ("xd_lag2", "due_rule", [('k, rv_d = L["k"], L["rv_d"]', 'k, rv_d = np.r_[-1, L["k"][:-1]], np.r_[np.nan, L["rv_d"][:-1]]')], "DU"),
    ("xd_rv_of_own_row", "due_rule", [('k, rv_d = L["k"], L["rv_d"]', 'k, rv_d = L["k"], np.asarray(rv, np.float64)')], "DU"),
]


@pytest.mark.parametrize("tag,mod,pairs,attr", RULE_MUT, ids=[m[0] for m in RULE_MUT])
def test_blind_generator_afp_catches_rule_mutants(tag, mod, pairs, attr, monkeypatch):
    """Генератор — собственная реализация (не `drg_rule.labels`, не `due_rule.xd`; № 196): ошибка правила на пути выпуска не повторяется в мире, и A-FP падает."""
    monkeypatch.setattr(SY, attr, H.mutant(mod, pairs, tag=tag))
    assert H.caught(lambda: c_fp(SY)), "A-FP не поймала мутант правила %s" % tag
