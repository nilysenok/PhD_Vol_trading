"""RG, T2 (не автор): агрегаторы условий допуска `drg_syn` на записях с известным ответом — B8 по 5 и по 50, знаменатель доли по сценарию (№ 187), оракул `gate`, `cost`, `price`, сторож seeds.
Записи — `rec(...)` (вид `evaluate`), без расчёта путей; каждая проверка прогоняется на настоящем модуле и на мутантах-копиях (scratchpad rgt2/)."""
from __future__ import annotations

import numpy as np
import pytest

import s18_drg_syn_helpers as H
from models_v2.s18 import drg_syn as SYN

guard = H.guard
rec = H.rec


def _nulls(pe):
    return [rec(42200 + i, q=dict(RGe=1.0 + p / 100.0)) for i, p in enumerate(pe)]


def _run_null(M, pe):
    res = {}
    return M._null(_nulls(pe), res), res


def c_b8_first5(M):
    bad, res = _run_null(M, [0.9] * 5 + [0.0] * 45)           # B8 по первым 5 = 0,9 > 0,5; среднее по 50 = 0,09
    assert any("A-B8 RG-e" in b for b in bad) and not any("A-B8w" in b for b in bad), bad
    r = res["null_RGe"]
    assert abs(r["b8"] - 0.9) < 1e-9 and abs(r["mean_all"] - 0.09) < 1e-9 and r["groups"] == 10 and r["groups_over"] == 1, r


def c_b8w(M):
    bad, res = _run_null(M, [0.0] * 5 + [0.6] * 45)           # B8 = 0; среднее по 50 = 0,54 > 0,5
    assert any("A-B8w RG-e" in b for b in bad) and not any(b.startswith("A-B8 RG-e") for b in bad), bad
    assert abs(res["null_RGe"]["mean_all"] - 0.54) < 1e-9 and res["null_RGe"]["groups_over"] == 9


def c_b8_ok(M):
    bad, _ = _run_null(M, [0.3] * 50)
    assert bad == [], bad


def c_common(M):
    assert M._common([rec(1, fin=False)], "W0") and any("A-F " in b for b in M._common([rec(1, fin=False)], "W0"))
    for k in ("fp_gen", "fp_feat", "fp_build"):
        r = rec(1)
        r[k] = False
        assert any("A-FP" in b for b in M._common([r], "W0")), k
    h = rec(1, kind="hi")
    h["fp_star"] = False
    assert any("A-FP" in b for b in M._common([h], "W-hi"))
    assert M._common([rec(1), rec(2, kind="hi")], "W0") == []


def _hi(M, reps, q_mu=1.0, w9=1.0):
    rs = [rec(42210 + i, q=dict(DRe=a, RGe=b, W9=w9), q_G=g, kind="hi", q_mu=q_mu) for i, (a, b, g) in enumerate(reps)]
    res = {}
    return M._hi(rs, res), res["hi"]


def c_scn_plain(M):
    bad, h = _hi(M, [(1.0, 0.8, 0.7), (1.0, 1.0, 0.9)], q_mu=0.5, w9=1.2)   # сценарий: числитель 0,1, знаменатель 0,2 → 0,5
    assert abs(h["share"] - 0.5) < 1e-12 and bad == [], (h, bad)


def c_scn_neg_rep(M):
    # в одной реализации знаменатель < 0 (оракул хуже DRe на шуме), по сценарию > 0: вывод — по сценарию 0,05/0,075, не среднее долей по повторам
    bad, h = _hi(M, [(1.0, 0.9, 0.8), (1.0, 1.0, 1.05)])
    assert abs(h["share"] - 0.05 / 0.075) < 1e-12 and not any("A-NZ" in b for b in bad), (h, bad)
    assert abs(h["q_G"] - 0.925) < 1e-12 and abs(h["q_RGe"] - 0.95) < 1e-12


def c_scn_nodenom(M):
    bad, h = _hi(M, [(1.0, 1.0, 1.0), (1.0, 1.0, 1.0)])
    assert np.isnan(h["share"]) and any("доступного эффекта нет" in b for b in bad), (h, bad)
    bad, h = _hi(M, [(1.0, 1.0, 1.01)])                       # оракул хуже базы: делить нечего, не отрицательная «доля»
    assert np.isnan(h["share"]) and any("доступного эффекта нет" in b for b in bad)


def c_nz_threshold(M):
    bad, _ = _hi(M, [(1.0, 0.7, 0.5)])                        # 0,6 ≥ 0,4
    assert bad == [], bad
    bad, _ = _hi(M, [(1.0, 0.7, 0.2)])                        # 0,375 < 0,4
    assert any("A-NZ RG-e" in b for b in bad), bad


def c_share(M):
    assert abs(M.share(1.0, 0.8, 0.6) - 0.5) < 1e-15 and abs(M.share(1.0, 1.0, 0.0)) < 1e-15
    for a in ((1.0, 1.0, 1.0), (1.0, 0.9, 1.1)):
        assert np.isnan(M.share(*a)), a


def c_gate(M):
    mu = np.array([1.0, 1.0, 1.0])
    out = M.gate(mu, np.array([1.0, 2.0, 0.5]), np.array([2.0, 1.0, 1.0]))
    assert out.tolist() == [1.0, 1.0, 1.0], out
    assert M.gate(np.array([1.0]), np.array([1.0]), np.array([1.0])).tolist() == [1.0]
    assert M.gate(np.array([4.0]), np.array([3.0]), np.array([1.0])).tolist() == [3.0]      # 4/3 + ln 3 < 4/1 + 0


def c_cost(M):
    Y, F, S = np.array([1.0, 2.0, 4.0]), np.ones(3), np.array([True, False, True])
    exp = (0.0 + (4.0 - np.log(4.0) - 1.0)) / 2.0
    assert abs(M.cost(Y, F, S) - exp) < 1e-12


def c_price(M):
    assert abs(M.price(1.01, 1.0) - 1.0) < 1e-9 and M.price(0.99, 1.0) < 0


def c_guard(M):
    for s in (42400, 42450, 42499):
        H.expect_refuse(lambda: M.guard(s), "guard %d" % s)
        H.expect_refuse(lambda: M.guard(s, False), "guard %d admit=False" % s)
        M.guard(s, True)
    for s in (42399, 42200, 42299, 42100):
        M.guard(s)


def c_worlds_guard(M):
    for f in (M.world_null, M.world_all, M.world_hi, M.world_lat):
        for s in (42400, 42450, 42499):
            H.expect_refuse(lambda: f(None, s), f.__name__)


def c_xgen_c(M):
    D = H.frame()
    z, ok = D["Z"]["er"][:, 0], ~D["mask"]
    x = np.where(ok, np.clip((np.nan_to_num(z) - z[ok].mean()) / z[ok].std(ddof=1), -4, 4), 0.0)
    assert np.array_equal(M.xgen(D), x)
    c = float(np.log(np.mean(np.exp(SYN.BETA * x[ok]))))
    assert abs(M.c_hi(D) - c) < 1e-12 and abs(M.c_hi(D) - SYN.c_hi(D)) < 1e-15            # c не зависит от меток и реализации


CHECKS = dict(b8_first5=c_b8_first5, b8w=c_b8w, b8_ok=c_b8_ok, common=c_common, scn_plain=c_scn_plain, scn_neg_rep=c_scn_neg_rep, scn_nodenom=c_scn_nodenom, nz=c_nz_threshold,
              share=c_share, gate=c_gate, cost=c_cost, price=c_price, guard=c_guard, worlds_guard=c_worlds_guard, xgen_c=c_xgen_c)


@pytest.mark.parametrize("name", sorted(CHECKS))
def test_honest(name):
    CHECKS[name](SYN)


NZ = 'sh = share(q["DRe"], q["RGe"], qg)'
MUTANTS = [
    ("b8_all_instead_of_first5", "b8_first5", [('bad += [] if r["b8"] <= B8_MAX else ["A-B8', 'bad += [] if r["mean_all"] <= B8_MAX else ["A-B8')]),
    ("b8w_first5_instead_of_all", "b8w", [('bad += [] if r["mean_all"] <= B8_MAX else ["A-B8w', 'bad += [] if r["b8"] <= B8_MAX else ["A-B8w')]),
    ("b8_mean_instead_of_groups", "b8_first5", [("g = c[: len(c) // nb * nb].reshape(-1, nb).mean(1)", "g = np.array([c.mean()])")]),
    ("common_without_feat", "common", [('r["fp_gen"] and r["fp_feat"] and r["fp_build"]', 'r["fp_gen"] and r["fp_build"]')]),
    ("common_without_fin", "common", [('if not r["fin"]]', "if False]")]),
    ("share_by_replication", "scn_neg_rep", [(NZ, 'sh = float(np.mean([share(r["q"]["DRe"], r["q"]["RGe"], r["q_G"]) for r in rs]))')]),
    ("share_by_replication", "scn_plain", [(NZ, 'sh = float(np.mean([share(r["q"]["DRe"], r["q"]["RGe"], r["q_G"]) for r in rs]))')]),
    ("share_on_truth_oracle", "scn_plain", [(NZ, 'sh = share(_mq(rs, "W9"), q["RGe"], float(np.mean([r["q_mu"] for r in rs])))')]),
    ("share_base_w9", "scn_plain", [(NZ, 'sh = share(_mq(rs, "W9"), q["RGe"], qg)')]),
    ("share_den_zero_divides", "share", [("return float(\"nan\") if not den > 0 else", "return float(\"nan\") if den < 0 else")]),
    ("nz_threshold_removed", "nz", [("sh >= NZ_MIN and", "True and")]),
    ("nz_message_removed", "scn_nodenom", [('if np.isnan(sh):\n        return bad + ["A-NZ: доступного', 'if False:\n        return bad + ["A-NZ: доступного')]),
    ("gate_reversed", "gate", [("mu / a + np.log(a) < mu / b + np.log(b)", "mu / a + np.log(a) > mu / b + np.log(b)")]),
    ("gate_without_log", "gate", [("mu / a + np.log(a) < mu / b + np.log(b)", "mu / a < mu / b")]),
    ("cost_all_dates", "cost", [("KS.qlike(np.asarray(Y, float)[S], np.asarray(F, float)[S])", "KS.qlike(np.asarray(Y, float), np.asarray(F, float))")]),
    ("price_sign", "price", [("100.0 * (q / q_base - 1.0)", "100.0 * (1.0 - q / q_base)")]),
    ("guard_range_shifted", "guard", [("SEEDS_ADMIT = (42400, 42499)", "SEEDS_ADMIT = (42500, 42599)")]),
    ("guard_ignores_flag", "guard", [("and not admit:", "and False:")]),
    ("guard_flag_default_true", "guard", [("def guard(seed: int, admit: bool = False)", "def guard(seed: int, admit: bool = True)")]),
    ("world_hi_guard_bypassed", "worlds_guard", [("guard(seed, admit)\n    return gen_hi", "guard(seed, True)\n    return gen_hi")]),
    ("world_lat_guard_bypassed", "worlds_guard", [("guard(seed, admit)\n    return gen_lat", "guard(seed, True)\n    return gen_lat")]),
    ("world_null_no_guard", "worlds_guard", [("guard(seed, admit)\n    return KS.null", "return KS.null")]),
    ("world_all_no_guard", "worlds_guard", [("guard(seed, admit)\n    return DW.eff", "return DW.eff")]),
    ("c_by_labels", "xgen_c", [('g = beta * xgen(D)[~D["mask"]]', 'g = beta * xgen(D)[(~D["mask"]) & (xgen(D) > 0)]')]),
]


@pytest.mark.parametrize("tag,check,pairs", MUTANTS, ids=["%s[%s]" % (m[0], m[1]) for m in MUTANTS])
def test_mutant_caught(tag, check, pairs):
    M = H.mutant("drg_syn", pairs, tag=tag + "_" + check)
    assert H.caught(lambda: CHECKS[check](M)), "мутант %s не пойман проверкой %s" % (tag, check)
