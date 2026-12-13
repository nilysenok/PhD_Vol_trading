"""RG, T2 (не автор): миры и путь выпуска `drg_syn` на seeds 42200…42299 — неподвижная точка (DRe мира пересчитан `wdr_walk` на синтетическом Y, метка — `drg_rule`), истина на пути выпуска,
оракул и доля на конечном прогнозе, знаменатель по сценарию (№ 187, 198), PIT генератора, scan, мутанты (копии в scratchpad rgt2/).
Независимые оракулы: метка `lab_oracle` на чистом Python, сборка `np.where`, QLIKE и оракул переключателя — формулами теста. Реальная RV не читается; архивный DRe читается только для сравнения «мир ≠ архив»."""
from __future__ import annotations

import ast

import numpy as np
import pandas as pd
import pytest

import s18_drg_syn_helpers as H
from models_v2.s18 import drg_rule as RULE
from models_v2.s18 import drg_syn as SYN
from models_v2.s18 import drg_syn_chk as C
from models_v2.s18 import wdr_walk as DW
from models_v2.s18 import wk_syn as KS

guard = H.guard
D = H.frame()
S0, BETA = 0.5, SYN.BETA
_I = {}


def qlike(Y, F, S):
    u = np.asarray(Y, float)[S] / np.asarray(F, float)[S]
    return float(np.mean(u - np.log(u) - 1.0))


def ind_path(seed):
    """Независимый пересчёт DRe^syn, DRr^syn на Y нулевого мира seed (тот же `wdr_walk`, вызванный тестом)."""
    if seed not in _I:
        Y = KS.null(D, seed)
        Ds = KS.with_rv(D, Y)
        _I[seed] = (Y, DW.assemble(Ds, "wdre", DW.walk(Ds, "wdre"))["F"].to_numpy(), DW.assemble(Ds, "wdrr", DW.walk(Ds, "wdrr"))["F"].to_numpy())
    return _I[seed]


def x_ind():
    z, ok = D["Z"]["er"][:, 0], ~D["mask"]
    return np.where(ok, np.clip((np.nan_to_num(z) - z[ok].mean()) / z[ok].std(ddof=1), -4, 4), 0.0)


def c_ind():
    x = BETA * x_ind()[~D["mask"]]
    return float(np.log(np.mean(np.exp(x))))


def same(a, b):
    return np.ascontiguousarray(a, float).tobytes() == np.ascontiguousarray(b, float).tobytes()


def c_fp(M):
    for kind, seed in (("null", 42200), ("hi", 42201), ("lat", 42202), ("all", 42203)):
        r = M.evaluate(D, kind, seed)
        assert r["fp_gen"] and r["fp_feat"] and r["fp_build"] and r["fp_star"] in (None, True), (kind, r)
        assert r["fin"] and not r["prop"], (kind, r["prop"])


def c_path(M):
    Y, de, dr = ind_path(42200)
    P = M.path(D, Y)
    top = H.lab_oracle(D["d"], D["tp"], Y)
    assert same(P["DRe"]["F"], de) and same(P["DRr"]["F"], dr), "DRe/DRr мира ≠ пересчёту wdr_walk на синтетическом Y"
    assert top.sum() > 100
    R, w9 = P["RG"], D["F0"]
    assert np.array_equal(R["RG-e"]["label"].to_numpy() == "верх", top), "метка RG-e ≠ метке правила по синтетическому Y"
    sh = np.r_[np.zeros(252, bool), top[:-252]]
    for k, v in (("RG-e", np.where(top, de, w9)), ("RG-r", np.where(top, dr, w9)), ("RG-s", np.where(sh, de, w9))):
        assert same(R[k]["F"], v), k
    assert same(R["RG-e"]["rv"], Y), "колонка rv RG-e ≠ синтетическому Y"
    arch = pd.read_parquet(H.ARCH_DRE, columns=["F"])["F"].to_numpy()
    assert int((np.abs(arch - de) > 1e-12).sum()) > 1000, "DRe мира совпал с архивным (мир читает архив)"


def c_truth(M):
    Y, lab, mu = M.world_hi(D, 42201)
    xi = np.random.default_rng(42201).standard_normal(len(D["F0"]))
    li = H.lab_oracle(D["d"], D["tp"], Y)
    g = np.where(li, BETA * x_ind() - c_ind(), 0.0)
    assert np.array_equal(lab, li) and 100 < li.sum() < 1500, "ℓ* ≠ метке правила по синтетическому Y"
    assert np.allclose(mu, D["F0"] * np.exp(g), rtol=1e-12, atol=0) and np.allclose(Y, mu * np.exp(-0.5 * S0 ** 2 + S0 * xi), rtol=1e-12, atol=0), "истина мира ≠ W9·e^g или Y ≠ μ·e^(−σ²/2+σξ)"
    Yl, h, mul = M.world_lat(D, 42202)
    hi = H.lab_oracle(D["d"], D["tp"], mul)
    gl = np.where(hi, BETA * x_ind() - c_ind(), 0.0)
    assert np.array_equal(h, hi) and np.allclose(mul, D["F0"] * np.exp(gl), rtol=1e-12, atol=0), "W-lat: режим по скрытому μ"
    assert np.allclose(Yl, mul * np.exp(-0.5 * S0 ** 2 + S0 * np.random.default_rng(42202).standard_normal(len(Yl))), rtol=1e-12, atol=0)
    assert not np.array_equal(h, H.lab_oracle(D["d"], D["tp"], Yl)), "W-lat совпал с метками по зашумлённому Y (скрытый режим не отличим)"
    assert same(M.world_null(D, 42200), KS.null(D, 42200))


def c_pit_gen(M):
    xi = SYN.xi_of(42204)
    xi2 = xi.copy()
    xi2[1000:] = np.random.default_rng(42205).standard_normal(len(xi) - 1000)
    a, b = M.gen_hi(D, xi), M.gen_hi(D, xi2)
    assert same(a[0][:1000], b[0][:1000]) and same(a[2][:1000], b[2][:1000]) and np.array_equal(a[1][:1000], b[1][:1000]), "ξ_j (j ≥ 1000) изменил Y/μ/ℓ* строк < 1000"
    assert not same(a[0][1000:], b[0][1000:])


def _gate(mu, a, b):
    return np.where(mu / a + np.log(a) < mu / b + np.log(b), a, b)


def c_oracle(M):
    keep = {}
    r = M.evaluate(D, "hi", 42201, keep=keep)
    Y, mu, P, S = keep["Y"], keep["mu"], keep["P"], D["S"]
    de, dr = P["DRe"]["F"].to_numpy(), P["DRr"]["F"].to_numpy()
    G, GR = _gate(mu, de, D["F0"]), _gate(mu, dr, D["F0"])
    assert abs(r["q_G"] - qlike(Y, G, S)) < 1e-14 and abs(r["q_GR"] - qlike(Y, GR, S)) < 1e-14, "оракул считан не на конечном прогнозе DRe^syn / не без Y"
    el = lambda F: float(np.sum((mu / F + np.log(F))[S]))      # noqa: E731
    assert el(G) <= min(el(de), el(D["F0"])) + 1e-9, "оракул хуже одного из двух прогнозов по ожидаемой QLIKE"
    assert abs(r["q_mu"] - qlike(Y, mu, S)) < 1e-14
    R = P["RG"]
    for k, F in (("RGe", R["RG-e"]["F"]), ("RGr", R["RG-r"]["F"]), ("RGs", R["RG-s"]["F"]), ("DRe", de), ("W9", D["F0"])):
        assert abs(r["q"][k] - qlike(Y, np.asarray(F, float), S)) < 1e-14, k


def _recs():
    if "recs" not in _I:
        _I["recs"] = [SYN.evaluate(D, "hi", s) for s in range(42200, 42220)]
    return _I["recs"]


def test_scenario_denominator_on_real_replications():
    """Знаменатель — по сценарию (среднее по 20 реализациям), не по повтору: на этих seeds в части повторов q_DRe − q_G* ≤ 0, а вывод — по сценарию."""
    rs = _recs()
    res = {}
    bad = SYN._hi(rs, res)
    qe, qr = np.mean([r["q"]["DRe"] for r in rs]), np.mean([r["q"]["RGe"] for r in rs])
    qg = np.mean([r["q_G"] for r in rs])
    assert abs(res["hi"]["share"] - (qe - qr) / (qe - qg)) < 1e-12
    dens = np.array([r["q"]["DRe"] - r["q_G"] for r in rs])
    per = np.mean([(r["q"]["DRe"] - r["q"]["RGe"]) / d for r, d in zip(rs, dens)])
    assert (dens <= 0).any() and abs(per - res["hi"]["share"]) > 1e-3, "повторы не различают сценарий и среднее долей: тест слеп"
    assert not np.isnan(res["hi"]["share"]) and not any("A-NZ" in b for b in bad), bad


def test_syn_wrapper_and_admit_pass_scenario_not_replication(monkeypatch):
    res = {}
    SYN._hi(_recs(), res)
    got = []
    monkeypatch.setitem(C._C, "D", D)
    b, r = C.syn(dict(hi=tuple(range(42200, 42220))))
    assert abs(r["hi"]["share"] - res["hi"]["share"]) < 1e-15 and r["hi"]["q_G"] == res["hi"]["q_G"], (b, got)


CHECKS = dict(fp=c_fp, path=c_path, truth=c_truth, pit_gen=c_pit_gen, oracle=c_oracle)


@pytest.mark.parametrize("name", sorted(CHECKS))
def test_honest(name):
    CHECKS[name](SYN)


PATH_BUILD = 'np.asarray(Y, float), Ds["F0"], de["F"].to_numpy(), dr["F"].to_numpy())'
MUT = [
    ("archive_dre_in_world", "path", "drg_syn", [(PATH_BUILD, 'np.asarray(Y, float), Ds["F0"], __import__("pandas").read_parquet("%s")["F"].to_numpy(), dr["F"].to_numpy())' % H.ARCH_DRE)]),
    ("labels_by_real_rv", "path", "drg_syn", [(PATH_BUILD, PATH_BUILD.replace("np.asarray(Y, float)", 'np.asarray(D["x"]["rv"], float)'))]),
    ("dre_dr_swapped", "path", "drg_syn", [(PATH_BUILD, 'np.asarray(Y, float), Ds["F0"], dr["F"].to_numpy(), de["F"].to_numpy())')]),
    ("w9_for_dre", "path", "drg_syn", [(PATH_BUILD, 'np.asarray(Y, float), Ds["F0"], Ds["F0"], dr["F"].to_numpy())')]),
    ("dre_not_refit", "path", "drg_syn", [('pe, pr = DW.walk(Ds, "wdre"), DW.walk(Ds, "wdrr")', 'pe, pr = DW.walk(Ds, "wdre", pool=lambda a: __import__("numpy").array([], int)), DW.walk(Ds, "wdrr")')]),
    ("truth_without_g_in_Y", "truth", "drg_syn", [("Y[i] = w9[i] * np.exp(g - 0.5", "Y[i] = w9[i] * np.exp(0.0 - 0.5")]),
    ("mu_without_g", "truth", "drg_syn", [("mu[i] = w9[i] * np.exp(g)", "mu[i] = w9[i]")]),
    ("hi_labels_by_hidden_mu", "truth", "drg_syn", [('return _tri(D, xi, "Y")', 'return _tri(D, xi, "mu")')]),
    ("hi_labels_by_hidden_mu", "fp", "drg_syn", [('return _tri(D, xi, "Y")', 'return _tri(D, xi, "mu")')]),
    ("xi_shifted", "truth", "drg_syn", [("S0 * xi[i])", "S0 * xi[i - 1])")]),
    ("gen_history_with_day_d", "fp", "drg_syn", [("cur, hist = v[tp == d[i]], v[tp < d[i]]", "cur, hist = v[tp == d[i]], v[tp <= d[i]]")]),
    ("gen_quantile_half", "fp", "drg_syn", [("DW.BETA, 60, 2.0 / 3.0", "DW.BETA, 60, 0.5")]),
    ("oracle_sees_Y", "oracle", "drg_syn", [('cost(Y, gate(mu, F["DRe"], F["W9"]), S)', 'cost(Y, gate(Y, F["DRe"], F["W9"]), S)')]),
    ("share_on_truth_oracle", "oracle", "drg_syn", [('cost(Y, gate(mu, F["DRe"], F["W9"]), S), ', "cost(Y, mu, S), ")]),
    ("oracle_before_layers", "oracle", "drg_syn", [('cost(Y, gate(mu, F["DRe"], F["W9"]), S)', 'cost(Y, gate(mu, D["F0"] * 1.01, F["W9"]), S)')]),
    ("gen_uses_next_xi", "pit_gen", "drg_syn", [("S0 * xi[i])", "S0 * xi[min(i + 1, n - 1)])")]),
]


@pytest.mark.parametrize("tag,check,mod,pairs", MUT, ids=["%s[%s]" % (m[0], m[1]) for m in MUT])
def test_mutant_caught(tag, check, mod, pairs):
    M = H.mutant(mod, pairs, tag=tag + "_" + check)
    assert H.caught(lambda: CHECKS[check](M)), "мутант %s не пойман проверкой %s" % (tag, check)


RULE_MUT = [
    ("rule_quantile_half", [("60, 2 / 3, 252", "60, 1 / 2, 252")]),
    ("rule_history_with_day_d", [('side="left"', 'side="right"')]),
]


@pytest.mark.parametrize("tag,pairs", RULE_MUT, ids=[m[0] for m in RULE_MUT])
def test_blind_generator_afp_catches_rule_mutants(tag, pairs, monkeypatch):
    """Ошибка правила `drg_rule` не повторяется генератором (собственная реализация) → A-FP (метка правила = генератор) падает."""
    R = H.mutant("drg_rule", pairs, tag=tag)
    monkeypatch.setattr(SYN, "RULE", R)
    assert H.caught(lambda: c_fp(SYN)), "A-FP не поймала мутант правила %s" % tag


TOY = [
    ("rule_min_hist_59", [("60, 2 / 3, 252", "59, 2 / 3, 252")]),
    ("rule_min_hist_61", [("60, 2 / 3, 252", "61, 2 / 3, 252")]),
    ("rule_ge_instead_of_gt", [("rv_d[i] > q[i]", "rv_d[i] >= q[i]")]),
]   # квантиль 1/3, 1/2 на коротком ряду из единиц не различим (q = 1 при любом уровне): его ловит A-FP на мирах (RULE_MUT)


def toy_check(R):
    d, tp, Y = C._toy()
    L, g = R.labels(d, tp, Y), SYN.gen_labels(d, tp, Y)
    assert np.array_equal(g, L["top"]) and g.nonzero()[0].tolist() == [62, 64]
    assert L["lab"][61] == "мало истории" and L["lab"][63] == "не верх" and int(L["n_hist"][62]) == 60


def test_toy_honest():
    toy_check(RULE)


@pytest.mark.parametrize("tag,pairs", TOY, ids=[m[0] for m in TOY])
def test_toy_known_answer_links_generator_and_rule(tag, pairs):
    assert H.caught(lambda: toy_check(H.mutant("drg_rule", pairs, tag="toy_" + tag))), tag


def _scan(monkeypatch, pairs):
    src = H.mutant_src("drg_syn", pairs)
    orig = C._tree
    monkeypatch.setattr(C, "_tree", lambda name: ast.parse(src) if name == "drg_syn.py" else orig(name))
    return C.k_scan()


def test_scan_honest():
    assert C.k_scan() == []


SCAN = [
    ("x_rv_in_path", [("    Ds = KS.with_rv(D, Y)\n", '    Ds = KS.with_rv(D, Y)\n    _r = D["x"]["rv"]\n')]),
    ("generator_calls_rule", [("    d, tp, v = np.asarray(d), np.asarray(tp), np.asarray(v, float)\n", "    d, tp, v = np.asarray(d), np.asarray(tp), np.asarray(v, float)\n    RULE.labels(d, tp, v)\n")]),
    ("reads_w15_dre", [("    Ds = KS.with_rv(D, Y)\n", '    Ds = KS.with_rv(D, Y)\n    pd.read_parquet("data/W15-DRe.parquet")\n')]),
    ("np_roll", [("    return np.random.default_rng(seed).standard_normal(n)", "    np.roll(np.arange(3), 1)\n    return np.random.default_rng(seed).standard_normal(n)")]),
]


@pytest.mark.parametrize("tag,pairs", SCAN, ids=[m[0] for m in SCAN])
def test_scan_catches_mutant(tag, pairs, monkeypatch):
    assert _scan(monkeypatch, pairs), "scan не поймал %s" % tag
