"""UE, Т-Б (не автор): оракул, доля, цена, B8 и агрегаторы условий допуска `due_syn` на известных ответах (CARD разд. 7–8): знаменатель доли — по сценарию, не по повтору (№ 187, 198);
пороги A-B8 / A-B8w ≤ 0,50 %, A-NZ ≥ 0,40; A-FP, A-RG, A-F, |S| = 1548 в `_common`; `syn` собирает миры и передаёт `admit`. Записи реализаций — `s18_due_syn_helpers.rec`; мутанты — копии `due_syn` (scratchpad ut_b/)."""
from __future__ import annotations

import numpy as np
import pytest

import s18_due_syn_helpers as H
from models_v2.s18 import due_syn as SY

guard = H.guard
D = H.frame()
SEEDS_SYN = dict(null=(49410, 49411, 49412), ue=(49413, 49414), rev=(49415,), c=(49416,), w0w=(49417,))


def _null(prices):
    return [H.rec(49420 + i, q=dict(RG=1.0, x=1.0 + p / 100.0)) for i, p in enumerate(prices)]


def _ue(qrg, qx, qmu, n=20):
    return [H.rec(49430 + i, q=dict(RG=qrg, x=qx, c=qrg, k=qrg), q_mu=qmu, kind="ue") for i in range(n)]


def _has(bad, prefix):
    return any(b.startswith(prefix) for b in bad)


def c_share(M):
    assert abs(M.share(1.0, 0.6, 0.2) - 0.5) < 1e-15 and abs(M.share(1.0, 1.0, 0.2)) < 1e-15 and abs(M.share(1.0, 0.2, 0.2) - 1.0) < 1e-15 and abs(M.share(1.0, 1.2, 0.2) + 0.25) < 1e-15
    assert np.isnan(M.share(0.2, 0.1, 0.2)) and np.isnan(M.share(0.2, 0.1, 0.5)), "знаменатель ≤ 0 обязан давать NaN (провал), не деление"
    assert abs(M.price(1.01, 1.0) - 1.0) < 1e-12 and abs(M.price(0.99, 1.0) + 1.0) < 1e-12 and M.price(1.0, 1.0) == 0.0
    Y, F, S = np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 3.0]), np.array([True, True, False])
    exp = float(np.mean([0.0, 2.0 - np.log(2.0) - 1.0]))
    assert abs(M.cost(Y, F, S) - exp) < 1e-14, "cost: среднее QLIKE только на S"
    F2 = F.copy()
    F2[2] = 9.0
    assert M.cost(Y, F2, S) == M.cost(Y, F, S), "строка вне S влияет на цену"


def c_null(M):
    for p, ok in ((0.1, True), (0.49, True), (0.51, False)):
        res = {}
        bad = M._null(_null([p] * 50), res)
        assert (bad == []) == ok, (p, bad)
        assert abs(res["null_x"]["b8"] - p) < 1e-9 and res["null_x"]["n_all"] == 50 and res["null_x"]["groups"] == 10
    bad = M._null(_null([0.9] * 5 + [0.0] * 45), {})
    assert _has(bad, "A-B8 UE-x") and not _has(bad, "A-B8w"), "B8 — первые 5: сильная цена в первых пяти при малом среднем: " + str(bad)
    res = {}
    bad = M._null(_null([0.1] * 5 + [0.7] * 45), res)
    assert _has(bad, "A-B8w UE-x") and not _has(bad, "A-B8 UE-x"), "B8w — по всем 50: " + str(bad)
    assert res["null_x"]["groups_over"] == 9 and abs(res["null_x"]["mean_all"] - 0.64) < 1e-9 and abs(res["null_x"]["b8"] - 0.1) < 1e-9
    assert abs(res["null_c"]["b8"]) < 1e-12 and abs(res["null_k"]["b8"]) < 1e-12


def c_ue(M):
    for (qx, sh, ok) in ((0.6, 0.5, True), (0.672, 0.41, True), (0.688, 0.39, False), (0.7, 0.375, False), (1.1, -0.125, False)):
        res = {}
        bad = M._ue(_ue(1.0, qx, 0.2), res)
        assert abs(res["ue"]["share"] - sh) < 1e-12 and (bad == []) == ok, (qx, bad)
        assert ok or _has(bad, "A-NZ"), bad
    for qmu in (1.0, 1.1):
        bad = M._ue(_ue(1.0, 0.9, qmu), {})
        assert _has(bad, "A-NZ: доступного эффекта нет"), "знаменатель ≤ 0 не провалил A-NZ: " + str(bad)
    # по сценарию, не по повтору: в первой половине повторов знаменатель отрицателен, среднее по сценарию (1 − 0,75)/(1 − 0,775) = 10/9
    rs = [H.rec(49440 + i, q=dict(RG=1.0, x=0.9 if i % 2 == 0 else 0.6, c=1.0, k=1.0), q_mu=1.05 if i % 2 == 0 else 0.5, kind="ue") for i in range(20)]
    res = {}
    bad = M._ue(rs, res)
    assert abs(res["ue"]["share"] - 10.0 / 9.0) < 1e-12 and bad == [], (res["ue"]["share"], bad)
    assert abs(res["ue"]["q_mu"] - 0.775) < 1e-12 and abs(res["ue"]["share_c"]) < 1e-12 and abs(res["ue"]["share_k"]) < 1e-12


def c_common(M):
    ok = [H.rec(49450), H.rec(49451, fp=None)]
    assert M._common(ok, "W0") == []
    for nm, r, key in (("fin", H.rec(49452, fin=False), "A-F"), ("fp_x", H.rec(49453, fp=dict(DRe=True, lab=True, x=False, RG=True)), "A-FP"), ("fp_RG", H.rec(49454, fp=dict(DRe=True, lab=True, x=True, RG=False)), "A-FP"),
                       ("rg", H.rec(49455, rg=["UE-x вне повышения ≠ RG"]), "A-RG"), ("xfin", H.rec(49456, n_xfin=1547), "S "), ("nS", H.rec(49457, n_S=1549, n_xfin=1549), "S ")):
        bad = M._common(ok + [r], "W0")
        assert len(bad) == 1 and bad[0].startswith(key) and ("seed %d" % r["seed"]) in bad[0], (nm, bad)


def c_diag(M):
    res = {}
    bad = M._rev([H.rec(49460, q=dict(RG=1.0, x=1.02), mb_pos=0.2), H.rec(49461, q=dict(RG=1.0, x=1.02), mb_pos=0.2)], res)
    assert bad == [] and abs(res["rev"]["price_x"] - 2.0) < 1e-9 and abs(res["rev"]["mb_zero"] - 0.8) < 1e-12, res
    res = {}
    assert M._c([H.rec(49462, q=dict(RG=1.0, x=0.9, c=0.8, k=0.95), q_mu=0.6)], res) == []
    assert abs(res["c"]["share_x"] - 0.25) < 1e-12 and abs(res["c"]["share_c"] - 0.5) < 1e-12 and abs(res["c"]["share_k"] - 0.125) < 1e-12, res
    res = {}
    assert M._w0w([H.rec(49463, q=dict(W9=1.0, RG=1.01, x=1.02), kind="w0w", fp=None)], res) == []
    assert abs(res["w0w"]["price_x"] - 2.0) < 1e-9 and abs(res["w0w"]["price_RG"] - 1.0) < 1e-9, res
    assert _has(M._w0w([H.rec(49464, fin=False, kind="w0w", fp=None)], {}), "A-F w0w")


def c_syn_wiring(M):
    """`syn` собирает миры по ключам cfg, пропускает пустые и передаёт `admit` в `evaluate` (на seeds теста: записи — заглушка)."""
    calls = []
    M.evaluate = lambda D_, kind, s, admit=False, keep=None: calls.append((kind, s, admit)) or H.rec(s, kind=kind, fp=None if kind == "w0w" else True)
    for admit in (False, True):
        calls.clear()
        M.syn(D, dict(null=(49470,), ue=(49471,), rev=(49472,), c=(49473,), w0w=(49474,), x=()), admit=admit)
        assert calls == [("null", 49470, admit), ("ue", 49471, admit), ("rev", 49472, admit), ("c", 49473, admit), ("w0w", 49474, admit)], calls
    calls.clear()
    M.syn(D, dict(ue=(49475,), null=()))
    assert calls == [("ue", 49475, False)], "пустой мир не пропущен или admit по умолчанию не False"


CH = dict(share=c_share, null=c_null, ue=c_ue, common=c_common, diag=c_diag)


@pytest.mark.parametrize("name", sorted(CH))
def test_honest(name):
    CH[name](SY)


def test_syn_wiring_honest(monkeypatch):
    monkeypatch.setattr(SY, "evaluate", SY.evaluate)
    c_syn_wiring(SY)


def test_syn_real_worlds_equals_independent_aggregation():
    cfg = SEEDS_SYN
    bad, res = SY.syn(D, cfg)
    q = {k: [H.world(k, s)["rec"]["q"] for s in v] for k, v in cfg.items() if k != "w0w"}
    for k, v in cfg.items():
        if k != "w0w":
            assert all(abs(H.world(k, s)["rec"]["q"][t] - r) < 1e-14 for s in v for t, r in H.world(k, s)["rec"]["q"].items())
    mq = lambda k, t: float(np.mean([r[t] for r in q[k]]))        # noqa: E731
    qmu = float(np.mean([H.world("ue", s)["rec"]["q_mu"] for s in cfg["ue"]]))
    assert abs(res["ue"]["share"] - (mq("ue", "RG") - mq("ue", "x")) / (mq("ue", "RG") - qmu)) < 1e-12
    p = [100.0 * (r["x"] / r["RG"] - 1.0) for r in q["null"]]
    assert abs(res["null_x"]["b8"] - float(np.mean(p))) < 1e-9 and abs(res["null_x"]["mean_all"] - float(np.mean(p))) < 1e-9
    assert abs(res["rev"]["price_x"] - 100.0 * (mq("rev", "x") / mq("rev", "RG") - 1.0)) < 1e-9
    assert set(res) == {"null_x", "null_c", "null_k", "ue", "rev", "c", "w0w"} and isinstance(bad, list)


@pytest.mark.skipif(not __import__("os").environ.get("DUE_SLOW"), reason="медленный (> 60 с на полном размере); DUE_SLOW=1")
def test_scale_honest_conditions():
    """Условия допуска на seeds теста (не допуск): 20 + 20 реализаций, честный код проходит A-FP / A-RG / A-F, B8 мал, доля UE-x ≥ 0,40 (диагностика масштаба кода условий)."""
    bad, res = SY.syn(D, dict(null=tuple(range(49460, 49480)), ue=tuple(range(49480, 49500))))
    assert bad == [], bad
    assert res["ue"]["share"] >= 0.4 and res["null_x"]["mean_all"] <= 0.5


MUT = [
    ("share_den_sign", "share", [("den = q_base - q_orc", "den = q_orc - q_base")]),
    ("share_nan_removed", "share", [('return float("nan") if not den > 0 else (q_base - q_x) / den', 'return (q_base - q_x) / den if den != 0 else float("nan")')]),
    ("share_numerator_swapped", "share", [("else (q_base - q_x) / den", "else (q_x - q_base) / den")]),
    ("price_ratio_inverted", "share", [("100.0 * (q / q_base - 1.0)", "100.0 * (q_base / q - 1.0)")]),
    ("cost_ignores_S", "share", [("return KS.qlike(np.asarray(Y, float)[S], np.asarray(F, float)[S])", "return KS.qlike(np.asarray(Y, float), np.asarray(F, float))")]),
    ("nz_threshold_030", "ue", [("0.50, 0.40, 5", "0.50, 0.30, 5")]),
    ("nz_threshold_050", "ue", [("0.50, 0.40, 5", "0.50, 0.50, 5")]),
    ("b8_threshold_100", "null", [("0.50, 0.40, 5", "1.00, 0.40, 5")]),
    ("b8_threshold_030", "null", [("0.50, 0.40, 5", "0.30, 0.40, 5")]),
    ("b8_first_ten", "null", [("0.50, 0.40, 5", "0.50, 0.40, 10")]),
    ("b8_over_all", "null", [("b8=float(c[:nb].mean())", "b8=float(c.mean())")]),
    ("b8w_over_first_five", "null", [("mean_all=float(c.mean())", "mean_all=float(c[:nb].mean())")]),
    ("b8w_not_checked", "null", [('bad += [] if r["mean_all"] <= B8_MAX else [', 'bad += [] if True else [')]),
    ("share_per_replication", "ue", [('    sh = share(q["RG"], q["x"], qm)', '    sh = float(np.mean([share(r["q"]["RG"], r["q"]["x"], r["q_mu"]) for r in rs]))')]),
    ("oracle_first_replication", "ue", [('float(np.mean([r["q_mu"] for r in rs]))', 'rs[0]["q_mu"]')]),
    ("nan_denominator_passes", "ue", [('return bad + ["A-NZ: доступного эффекта нет (q̄_RG − q̄_μ = %.3e ≤ 0)" % (q["RG"] - qm)]', "return bad")]),
    ("common_fp_ignored", "common", [('for r in rs if r["fp"] is not None and not all(r["fp"].values())]', "for r in rs if False]")]),
    ("common_rg_ignored", "common", [('r["rg"][:3]) for r in rs if r["rg"]]', 'r["rg"][:3]) for r in rs if False]')]),
    ("common_fin_ignored", "common", [('for r in rs if not r["fin"]]', "for r in rs if False]")]),
    ("common_S_ignored", "common", [('for r in rs if r["n_xfin"] != r["n_S"] or r["n_S"] != N_S]', "for r in rs if False]")]),
    ("common_NS_1549", "common", [("N_D, N_S, N_ACT = 2198, 1548, 75", "N_D, N_S, N_ACT = 2198, 1549, 75")]),
    ("rev_mb_zero_sign", "diag", [('1.0 - float(np.nanmean([r["mb_pos"] for r in rs]))', 'float(np.nanmean([r["mb_pos"] for r in rs]))')]),
    ("rev_price_inverted", "diag", [('price_x=price(q["x"], q["RG"]), mb_zero', 'price_x=price(q["RG"], q["x"]), mb_zero')]),
    ("c_share_swapped", "diag", [('share(q["RG"], q[k], qm) for k in ("x", "c", "k")}', 'share(q[k], q["RG"], qm) for k in ("x", "c", "k")}')]),
    ("w0w_price_base_RG", "diag", [('price_x=price(_mq(rs, "x"), _mq(rs, "W9"))', 'price_x=price(_mq(rs, "x"), _mq(rs, "RG"))')]),
    ("w0w_fin_ignored", "diag", [('% r["seed"] for r in rs if not r["fin"]]', '% r["seed"] for r in rs if False]')]),
    ("syn_skips_rev", "wiring", [("if cfg.get(kind):", 'if cfg.get(kind) and kind != "rev":')]),
    ("syn_admit_dropped", "wiring", [("evaluate(D, kind, s, admit) for s in cfg[kind]", "evaluate(D, kind, s) for s in cfg[kind]")]),
    ("syn_admit_default_true", "wiring", [("def syn(D: dict, cfg: dict, admit: bool = False)", "def syn(D: dict, cfg: dict, admit: bool = True)")]),
]
CH["wiring"] = c_syn_wiring


@pytest.mark.parametrize("tag,check,pairs", MUT, ids=["%s[%s]" % (m[0], m[1]) for m in MUT])
def test_mutant_caught(tag, check, pairs):
    M = H.mutant("due_syn", pairs, tag=tag)
    assert H.caught(lambda: CH[check](M)), "мутант %s не пойман проверкой %s" % (tag, check)
