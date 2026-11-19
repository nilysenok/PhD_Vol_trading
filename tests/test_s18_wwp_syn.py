"""W15-WP, тестировщик: условия допуска `wwp_syn` на ИЗВЕСТНЫХ ОТВЕТАХ (проход подменён готовыми рядами F; расчёт модели не вызывается): A-B8 / A-B8w, A-NZ (доля оракула), A-WP (доля снятого вреда в
обращённых блоках), A-F (F > 0 и конечен), порог t ≥ 3. Мутанты (RISKS.md № 23, 24 и общие): знак доли, знаменатель от оракула W9·e^{g} вместо уровня W9 (d = 0), блоки не те (необращённые), слабые блоки
по основному ряду, пороги, B8 по последним 5 вместо первых 5, B8w снят, t-порог снят, A-F снят. Seeds: 86010…86014 (миры), 86030… (нуль).
Независимые оракулы — свой счёт (np) по тем же формулам: d = L(Y, F) − L(Y, W9), L(Y, F) = Y/F − ln(Y/F) − 1."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import s18_wwp_helpers as H
import test_s18_wwp_walk as TW
from models_v2.s18 import wk_syn as KS
from models_v2.s18 import wwp_syn as S
from models_v2.s18 import wwp_walk as PW

guard = H.guard
V1, VC = "wwp1", "ctl"
SEEDS = (86010, 86011, 86012, 86013, 86014)
NULL_SEEDS = tuple(range(86030, 86040))


def frame(Ds, F):
    n = len(F)
    return pd.DataFrame({"active": np.arange(n) >= 100, "masked": Ds["mask"], "F": F, "lnA": np.log(F / Ds["F0"]), "path": 2.0, "refit": Ds["d"].astype("datetime64[M]"), "p1": 1.0})


def fake_run(spec):
    """spec(Ds, v, k) -> F; k — номер реализации (вызовы идут парами V1, VC на seed)."""
    cnt = {}

    def run(Ds, v):
        k = cnt.get("n", 0) // 2
        cnt["n"] = cnt.get("n", 0) + 1
        return frame(Ds, spec(Ds, v, k))
    return run


def L(rv, F):
    u = rv / F
    return u - np.log(u) - 1.0


def own_het(D, seeds, spec):
    """Независимый счёт A-WP: D̄_rev(γ = 0), D̄_rev(WP1), доля."""
    rv_ = PW.rev(len(D["F0"]))
    dc, dw = [], []
    for k, sd in enumerate(seeds):
        Ds = KS.with_rv(D, PW.het(D, sd))
        a = ~Ds["mask"] & (np.arange(len(rv_)) >= 100)
        l0 = L(Ds["rv"], Ds["F0"])
        dc.append(float((L(Ds["rv"], spec(Ds, VC, k)) - l0)[a & rv_].mean()))
        dw.append(float((L(Ds["rv"], spec(Ds, V1, k)) - l0)[a & rv_].mean()))
    dc, dw = np.array(dc), np.array(dw)
    t = float(dc.mean() / (dc.std(ddof=1) / np.sqrt(len(dc)))) if dc.std(ddof=1) > 0 else np.inf
    return float(dc.mean()), float(dw.mean()), (dc.mean() - dw.mean()) / dc.mean(), t


def run_het(Sm, spec, seeds=SEEDS):
    D, res = TW.D0(), {}
    with H.patched_ctx(Sm, _run=fake_run(spec)):      # подмена снимается всегда (класс № 43 / 52: не оставлять подмену модуля)
        bad = Sm.het(D, seeds, res)
    return bad, res.get("het")


# ---------------------------------------------------------------- A-WP
SPECS_WP = {
    "wp1_equals_w9": lambda Ds, v, k: Ds["F0"] * (np.exp(0.5) if v == VC else 1.0),                                  # доля = 1
    "wp1_equals_ctl": lambda Ds, v, k: Ds["F0"] * np.exp(0.5),                                                       # доля = 0
    "wp1_half": lambda Ds, v, k: Ds["F0"] * np.exp(0.5 if v == VC else 0.25),                                        # 0 < доля < 1
    "rev_only": lambda Ds, v, k: Ds["F0"] * np.exp(np.where(PW.rev(len(Ds["F0"])), 0.0 if v == V1 else 0.5, 0.5)),    # лучше только в обращённых блоках
    "small_gain": lambda Ds, v, k: Ds["F0"] * np.exp(0.5 if v == VC else 0.43),                                      # доля ≈ 0,24 ∈ (0,10; 0,40): порог 0,40 различим
}


def chk_wp_known(Sm):
    D = TW.D0()
    for name, spec in SPECS_WP.items():
        bad, r = run_het(Sm, spec)
        dc, dw, share, t = own_het(D, SEEDS, spec)
        assert abs(r["D_rev_ctl"] - dc) < 1e-12 and abs(r["D_rev_wp"] - dw) < 1e-12 and abs(r["share_rev"] - share) < 1e-12, "[%s] доля снятого вреда ≠ независимому счёту (%.6f против %.6f)" % (name, r["share_rev"], share)
        assert abs(r["t_ctl"] - t) < 1e-9, "[%s] t ≠ независимому" % name
        assert (bad == []) == (share >= 0.40 and t >= 3.0), "[%s] вердикт условия ≠ ожидаемому: %s" % (name, bad)
    bad, r = run_het(Sm, SPECS_WP["wp1_equals_w9"])
    assert abs(r["share_rev"] - 1.0) < 1e-12 and bad == [], "WP1 ≡ W9 ⇒ доля 1"
    assert abs(run_het(Sm, SPECS_WP["wp1_equals_ctl"])[1]["share_rev"]) < 1e-12, "WP1 ≡ контроль ⇒ доля 0"
    bad, _ = run_het(Sm, SPECS_WP["rev_only"])
    assert bad == [], "лучше только в обращённых блоках ⇒ доля 1: условие выполнено"
    bad, r = run_het(Sm, SPECS_WP["small_gain"])
    assert 0.10 < r["share_rev"] < 0.40 and bad, "доля %.3f < 0,40 обязана быть отказана (порог 0,40, не ниже)" % r["share_rev"]


def chk_wp_t_threshold(Sm):
    """D̄_rev(γ = 0) > 0, но t < 3 (смесь c = 0,5 и 0 по реализациям): условие обязано отказывать (знаменатель недостаточен)."""
    spec = lambda Ds, v, k: Ds["F0"] * np.exp((0.5 if k % 2 == 0 else 0.0) if v == VC else 0.0)  # noqa: E731
    bad, r = run_het(Sm, spec)
    assert r["t_ctl"] < 3.0 and r["D_rev_ctl"] > 0 and bad, "t = %.2f < 3 при D̄ > 0: условие не отказало (%s)" % (r["t_ctl"], bad)


def test_honest_a_wp_known_answers():
    chk_wp_known(S)
    chk_wp_t_threshold(S)


def test_honest_a_wp_nonpositive_denominator_refuses():
    spec = lambda Ds, v, k: Ds["F0"] * (np.exp(-0.0) if v == VC else np.exp(0.5))  # noqa: E731      контроль ≡ W9 ⇒ D̄(γ = 0) = 0: знаменатель не > 0
    bad, r = run_het(S, spec)
    assert bad and not np.isfinite(r["share_rev"]) or r["D_rev_ctl"] == 0.0, "знаменатель = 0 не отказан"
    assert bad, "знаменатель D̄_rev(γ = 0) = 0: условие обязано отказывать"


HET_OLD = "    share = float((dc.mean() - dw.mean()) / dc.mean()) if dc.mean() > 0 else np.nan"
MUT_WP = {
    "sign_flipped": (HET_OLD, "    share = float((dw.mean() - dc.mean()) / dc.mean()) if dc.mean() > 0 else np.nan"),
    "denominator_wp": (HET_OLD, "    share = float((dc.mean() - dw.mean()) / dw.mean()) if dc.mean() > 0 else np.nan"),
    "oracle_baseline_instead_of_w9": ("        l0 = PW._loss(Ds[\"rv\"], Ds[\"F0\"])", "        l0 = PW._loss(Ds[\"rv\"], PW.oracle_het(Ds))"),
    "unreversed_blocks": ("            Dr[v].append(float(dd[a & rv_].mean()))", "            Dr[v].append(float(dd[a & ~rv_].mean()))"),
    "series_swapped": ("    dc, dw = np.array(Dr[VC]), np.array(Dr[V1])", "    dc, dw = np.array(Dr[V1]), np.array(Dr[VC])"),
    "threshold_lowered": ("B8_MAX, NZ_MIN, WP_MIN, T_MIN, N_B8 = 0.50, 0.40, 0.40, 3.0, 5", "B8_MAX, NZ_MIN, WP_MIN, T_MIN, N_B8 = 0.50, 0.40, 0.10, 3.0, 5"),
    "t_threshold_removed": ("    bad += [] if dc.mean() > 0 and tc >= T_MIN else", "    bad += [] if dc.mean() > 0 else"),
}


@pytest.mark.parametrize("name", sorted(MUT_WP))
def test_mutants_a_wp_caught(name, tmp_path):
    Sm = H.mutant(tmp_path, "wwp_syn", [MUT_WP[name]], tag=name)
    assert H.is_caught(chk_wp_known, Sm) or H.is_caught(chk_wp_t_threshold, Sm), "мутант A-WP %s не пойман известным ответом" % name


# ---------------------------------------------------------------- A-NZ
def run_eff(Sm, spec, seeds=SEEDS):
    D, res = TW.D0(), {}
    with H.patched_ctx(Sm, _run=fake_run(spec)):
        bad = Sm.eff(D, seeds, res)
    return bad, res["eff_" + V1]


def own_share(D, seeds, spec):
    go = np.log(PW.oracle(D) / D["F0"])
    q0, qo, q = [], [], []
    for k, sd in enumerate(seeds):
        Ds = KS.with_rv(D, PW.eff(D, sd))
        a = ~Ds["mask"] & (np.arange(len(go)) >= 100)
        q0.append(L(Ds["rv"], Ds["F0"])[a].mean())
        qo.append(L(Ds["rv"], (D["F0"] * np.exp(go)))[a].mean())
        q.append(L(Ds["rv"], spec(Ds, V1, k))[a].mean())
    return (np.mean(q0) - np.mean(q)) / (np.mean(q0) - np.mean(qo)), float(np.mean(q)) < float(np.mean(q0))


SPECS_NZ = {
    "oracle": lambda Ds, v, k: PW.oracle(TW.D0()),
    "w9": lambda Ds, v, k: Ds["F0"],
    "half_oracle": lambda Ds, v, k: Ds["F0"] * np.exp(0.5 * np.log(PW.oracle(TW.D0()) / TW.D0()["F0"])),
    "wrong_sign": lambda Ds, v, k: Ds["F0"] * np.exp(-np.log(PW.oracle(TW.D0()) / TW.D0()["F0"])),
    "quarter_oracle": lambda Ds, v, k: Ds["F0"] * np.exp(0.2 * np.log(PW.oracle(TW.D0()) / TW.D0()["F0"])),         # лучше W9, доля ≈ 0,36 < 0,40
}


def chk_nz_known(Sm):
    D = TW.D0()
    for name, spec in SPECS_NZ.items():
        bad, r = run_eff(Sm, spec)
        share, better = own_share(D, SEEDS, spec)
        assert abs(r["share_oracle"] - share) < 1e-10, "[%s] доля оракула %.6f ≠ независимой %.6f" % (name, r["share_oracle"], share)
        assert (bad == []) == (share >= 0.40 and better), "[%s] вердикт A-NZ ≠ ожидаемому: %s" % (name, bad)
    assert abs(run_eff(Sm, SPECS_NZ["oracle"])[1]["share_oracle"] - 1.0) < 1e-12, "F = оракул ⇒ доля 1"
    assert abs(run_eff(Sm, SPECS_NZ["w9"])[1]["share_oracle"]) < 1e-12, "F = W9 ⇒ доля 0"
    bad, r = run_eff(Sm, SPECS_NZ["quarter_oracle"])
    assert 0.0 < r["share_oracle"] < 0.40 and r["q"] < r["q_W9"] and bad, "лучше W9, но доля %.3f < 0,40: A-NZ обязан отказать" % r["share_oracle"]


def test_honest_a_nz_known_answers():
    chk_nz_known(S)


MUT_NZ = {
    "sign_flipped": ("share_oracle=(m0 - mv) / (m0 - mor)", "share_oracle=(mv - m0) / (m0 - mor)"),
    "denominator_w9_level": ("share_oracle=(m0 - mv) / (m0 - mor)", "share_oracle=(m0 - mv) / m0"),
    "threshold_lowered": ("B8_MAX, NZ_MIN, WP_MIN, T_MIN, N_B8 = 0.50, 0.40, 0.40, 3.0, 5", "B8_MAX, NZ_MIN, WP_MIN, T_MIN, N_B8 = 0.50, -9.0, 0.40, 3.0, 5"),
}
# Условие «q̄ < q̄_W9» при доле ≥ 0,40 > 0 и q̄_orc < q̄_W9 выполнено автоматически: снятие `mv < m0` — ЭКВИВАЛЕНТНЫЙ мутант (не подкладывается).


@pytest.mark.parametrize("name", sorted(MUT_NZ))
def test_mutants_a_nz_caught(name, tmp_path):
    Sm = H.mutant(tmp_path, "wwp_syn", [MUT_NZ[name]], tag=name)
    assert H.is_caught(chk_nz_known, Sm), "мутант A-NZ %s не пойман известным ответом" % name


# ---------------------------------------------------------------- A-B8 / A-B8w / A-F
def run_null(Sm, spec, seeds=NULL_SEEDS):
    D, res = TW.D0(), {}
    with H.patched_ctx(Sm, _run=fake_run(spec)):
        bad = Sm.null(D, seeds, res)
    return bad, res["null_" + V1]


def own_cost(D, seeds, spec):
    out = []
    for k, sd in enumerate(seeds):
        Ds = KS.with_rv(D, KS.null(D, sd))
        a = ~Ds["mask"] & (np.arange(len(D["F0"])) >= 100)
        out.append(100.0 * (L(Ds["rv"], spec(Ds, V1, k))[a].mean() / L(Ds["rv"], Ds["F0"])[a].mean() - 1.0))
    return np.array(out)


SPECS_B8 = {
    "w9": lambda Ds, v, k: Ds["F0"],                                          # цена 0 — допуск
    "c005": lambda Ds, v, k: Ds["F0"] * np.exp(0.05),                          # ≈ 0,98 % > 0,50 — отказ
    "c003": lambda Ds, v, k: Ds["F0"] * np.exp(0.02),                          # ≈ 0,27 % ≤ 0,50 — допуск (c = 0,03 даёт 0,60 % на этих seeds)
    "late_bad": lambda Ds, v, k: Ds["F0"] * np.exp(0.0 if k < 5 else 0.1),     # первые 5 хороши, остальные плохи: B8 ок, B8w — отказ
    "early_bad": lambda Ds, v, k: Ds["F0"] * np.exp(0.1 if k < 5 else 0.0),    # первые 5 плохи: B8 — отказ
}


def chk_b8_known(Sm):
    D = TW.D0()
    for name, spec in SPECS_B8.items():
        bad, r = run_null(Sm, spec)
        c = own_cost(D, NULL_SEEDS, spec)
        assert abs(r["b8"] - c[:5].mean()) < 1e-9 and abs(r["mean_all"] - c.mean()) < 1e-9, "[%s] B8 / B8w ≠ независимому счёту: %.4f / %.4f" % (name, r["b8"], c[:5].mean())
        want_b8, want_b8w = c[:5].mean() <= 0.50, c.mean() <= 0.50
        assert (not any("A-B8 W15" in b for b in bad)) == want_b8 and (not any("A-B8w" in b for b in bad)) == want_b8w, "[%s] вердикт B8 / B8w: %s" % (name, bad)
    assert run_null(Sm, SPECS_B8["w9"])[0] == [] and run_null(Sm, SPECS_B8["c003"])[0] == [], "честные ряды отказаны"
    assert any("A-B8 W15" in b for b in run_null(Sm, SPECS_B8["c005"])[0]), "цена ≈ 1 % не отказана"


def chk_finite_known(Sm):
    def spec(Ds, v, k):
        F = Ds["F0"].copy()
        F[500] = -1.0 if k == 0 else F[500]
        return F
    bad, _ = run_null(Sm, spec, NULL_SEEDS[:5])
    assert any("не конечен или ≤ 0" in b for b in bad), "A-F: F ≤ 0 не отказан"


def test_honest_a_b8_a_f_known_answers():
    chk_b8_known(S)
    chk_finite_known(S)


MUT_B8 = {
    "threshold_5": ("B8_MAX, NZ_MIN, WP_MIN, T_MIN, N_B8 = 0.50,", "B8_MAX, NZ_MIN, WP_MIN, T_MIN, N_B8 = 5.0,"),
    "b8_by_last_five": ("b8=float(c[:nb].mean())", "b8=float(c[-nb:].mean())"),
    "b8w_dropped": ("            bad += [] if r[\"mean_all\"] <= B8_MAX else", "            bad += [] if True else"),
    "b8_dropped": ("            bad += [] if r[\"b8\"] <= B8_MAX else", "            bad += [] if True else"),
    "cost_ratio_inverted": ("100.0 * (KS.qlike(Ds[\"rv\"][a], F[a]) / KS.qlike(Ds[\"rv\"][a], Ds[\"F0\"][a]) - 1.0)", "100.0 * (KS.qlike(Ds[\"rv\"][a], Ds[\"F0\"][a]) / KS.qlike(Ds[\"rv\"][a], F[a]) - 1.0)"),
}


@pytest.mark.parametrize("name", sorted(MUT_B8))
def test_mutants_a_b8_caught(name, tmp_path):
    Sm = H.mutant(tmp_path, "wwp_syn", [MUT_B8[name]], tag=name)
    assert H.is_caught(chk_b8_known, Sm), "мутант A-B8 %s не пойман известным ответом" % name


def test_mutant_a_f_finite_check_dropped_caught(tmp_path):
    Sm = H.mutant(tmp_path, "wwp_syn", [("            bad += [] if fin else [\"%s: F не конечен или ≤ 0 (нуль, seed %d)\" % (v, sd)]", "            bad += []")], tag="fin")
    assert H.is_caught(chk_finite_known, Sm), "снятая проверка F > 0 и конечен не поймана"


def test_constants_declared_before_run():
    """Пороги условий — константы модуля (объявлены до запуска, SEEDS.md): B8 ≤ 0,50 %, A-NZ ≥ 0,40, A-WP ≥ 0,40, t ≥ 3, B8 по первым 5."""
    assert (S.B8_MAX, S.NZ_MIN, S.WP_MIN, S.T_MIN, S.N_B8) == (0.50, 0.40, 0.40, 3.0, 5), "пороги допуска ≠ объявленным"
