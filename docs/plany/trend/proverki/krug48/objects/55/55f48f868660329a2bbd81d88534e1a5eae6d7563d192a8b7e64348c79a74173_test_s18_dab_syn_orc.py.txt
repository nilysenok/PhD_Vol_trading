"""AB, Т-Б (не автор): цены, оракулы и доли `dab_syn` (CARD разд. 7–8; № 198, 205). Известные ответы `share`, `price`, `cost`; оракул 1-D — истина F(a*, 0) / F(0, b*) возвращает a* / b* и сверяется с независимым поиском теста;
O_ab = μ; оракул не видит Y; показатели — из массивов F, которые вернул `build` (одна реализация wab, ≈ 30 с); знаменатель доли — по сценарию, не по повтору (№ 198); Δ_co — по оракулам, не по оценённым AB-a / AB-b;
`_w0`: A-B8 (первые 5) и A-B8w (все). Мутанты — копии `dab_syn` (`s18_dab_helpers.mutant`), якорь единственный. Seeds 49900…49999; реальная rv не читается."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

import s18_dab_syn_helpers as S
from models_v2.s18 import dab_syn as SY

guard = S.guard
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


def scen_known(M) -> None:
    assert M.share(1.0, 0.6, 0.2) == pytest.approx(0.5, rel=1e-14) and M.share(1.0, 1.0, 0.2) == 0.0 and M.share(1.0, 0.2, 0.2) == pytest.approx(1.0, rel=1e-14)
    assert M.share(1.0, 1.1, 0.2) == pytest.approx(-0.125, rel=1e-12)
    for qb, qo in ((1.0, 1.0), (1.0, 1.2)):
        assert np.isnan(M.share(qb, 0.5, qo)), "знаменатель ≤ 0 — NaN (провал «эффекта нет»), не деление"
    assert M.price(1.005, 1.0) == pytest.approx(0.5, rel=1e-9) and M.price(0.99, 1.0) == pytest.approx(-1.0, rel=1e-9)
    Y, F, Sm = np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 1.0, 1.0, 4.0]), np.array([True, True, False, True])
    assert M.cost(Y, F, Sm) == pytest.approx((2.0 - np.log(2.0) - 1.0) / 3.0, rel=1e-14), "цена — только на S"
    assert M.cost(Y, F, np.ones(4, bool)) != M.cost(Y, F, Sm)


def test_share_price_cost_known_answers():
    scen_known(SY)


@pytest.mark.parametrize("tag, pairs", [("share_den_sign", [("    den = q_base - q_orc\n", "    den = q_orc - q_base\n")]),
                                        ("share_no_nan_guard", [('    return float("nan") if not den > 0 else (q_base - q_x) / den', "    return (q_base - q_x) / den if den else float('nan')")]),
                                        ("price_sign", [("    return 100.0 * (q / q_base - 1.0)", "    return 100.0 * (q_base / q - 1.0)")])])
def test_known_answer_mutants_caught(tag, pairs):
    S.caught(scen_known, pairs, "orc_" + tag)


def oracle_ref(D: dict, mu, top, which: str) -> tuple:
    """Независимый оракул 1-D: сетка 401 точка + уточнение `minimize_scalar` вокруг лучшей; F(a, 0) или F(0, b) на S — свой `ref_ln`, e(F; μ) = μ/F − ln(μ/F) − 1."""
    Ms, FA, Sm = D["Ms"], D["FA"], D["S"]
    lw0, lm0 = S.ref_ln(Ms, 0.0, 0.0)

    def F(x):
        lw, lm = S.ref_ln(Ms, x, 0.0) if which == "a" else S.ref_ln(Ms, 0.0, x)
        return np.exp(np.log(FA) + (lw if which == "a" else lw0) + top * (lm0 if which == "a" else lm))

    def f(x):
        u = mu / F(x)
        return float(np.mean((u - np.log(u) - 1.0)[Sm]))
    grid = np.linspace(-1.0, 1.0, 401)
    v = [f(x) for x in grid]
    k = int(np.argmin(v))
    r = minimize_scalar(f, bounds=(max(-1.0, grid[k] - 0.01), min(1.0, grid[k] + 0.01)), method="bounded", options=dict(xatol=1e-13))
    return (float(r.x), float(r.fun), F(r.x)) if r.fun <= v[k] else (float(grid[k]), v[k], F(grid[k]))


def test_oracle_known_answer_recovers_a_star_and_b_star():
    """Истина лежит в классе оракула: μ = F(a*, 0) → a_o = a*, μ = F(0, b*) → b_o = b*; на S оракул воспроизводит μ."""
    D, xi = S.frame(), SY.xi_of(S.SEEDS["orc"])
    for which, (a, b) in (("a", (0.5, 0.0)), ("b", (0.0, 0.3))):
        g = SY.gen(D, xi, a, b, 0.0)
        xo, Fo = SY.oracle_1d(D, g["mu"], g["lab"], which)
        assert abs(xo - (a if which == "a" else b)) < 1e-6, (which, xo)
        assert np.allclose(Fo[D["S"]], g["mu"][D["S"]], rtol=1e-6, atol=0.0)
        assert np.isnan(Fo[~D["S"]]).all(), "оракул определён только на S"


def test_oracle_equals_independent_search_on_wab():
    D = S.frame()
    Y, mu, g = S.world("wab")
    for which in "ab":
        xo, Fo = SY.oracle_1d(D, mu, g["lab"], which)
        xr, fr, Fr = oracle_ref(D, mu, g["lab"], which)
        u = mu / Fo
        f_syn = float(np.mean((u - np.log(u) - 1.0)[D["S"]]))
        assert -1.0 <= xo <= 1.0 and abs(f_syn - fr) <= 1e-9 and abs(xo - xr) <= 1e-4, (which, xo, xr, f_syn, fr)
        assert np.allclose(Fo[D["S"]], Fr[D["S"]], rtol=1e-3, atol=0.0)
        rg = np.exp(np.log(D["FA"]) + S.ref_ln(D["Ms"], 0.0, 0.0)[0] + g["lab"] * S.ref_ln(D["Ms"], 0.0, 0.0)[1])
        u0 = mu / rg
        assert f_syn <= float(np.mean((u0 - np.log(u0) - 1.0)[D["S"]])) + 1e-12, "оракул не хуже нейтральной точки по e(F; μ)"


def test_evaluate_wab_prices_from_build_arrays_and_oracles():
    """`evaluate` на wab: q — из массивов F, которые вернул `build`; O_ab = μ; q_Oa, q_Ob — независимый оракул; оценки по 44 месяцам в пределах."""
    D = S.frame()
    rec, keep = S.evaluated("wab", S.SEEDS["evab"])
    Y, mu, P, fr, Sm = keep["Y"], keep["mu"], keep["P"], keep["P"]["fr"], D["S"]
    q = lambda F: float(np.mean((Y[Sm] / F[Sm] - np.log(Y[Sm] / F[Sm]) - 1.0)))   # noqa: E731
    assert rec["q"]["RG"] == q(P["RG"]) and rec["q_mu"] == q(mu), "q_μ = цена истины (O_ab = μ)"
    for i in "jabc":
        assert rec["q"][i] == q(fr["AB-" + i]["F"].to_numpy(float)), "q из массива F build, AB-" + i
    for w in "ab":
        xr, fr_, Fr = oracle_ref(D, mu, P["top"], w)
        assert abs(rec["x_O" + w] - xr) <= 1e-4 and abs(rec["q_O" + w] - q(np.where(Sm, Fr, P["RG"]))) <= 1e-6
    assert all(rec["fp"].values()) and rec["rg"] == [] and rec["fin"] and rec["n_S"] == S.N_S
    est = rec["est"]
    assert len(est["a"]) == len(est["b"]) == len(est["a_a"]) == len(est["b_b"]) == len(est["c_c"]) == 44
    assert all(np.abs(est[k]).max() <= 1.0 for k in ("a", "b", "a_a", "b_b")) and np.abs(est["c_c"]).max() <= 0.5


def scen_oracle_pure(M) -> None:
    """Оракулы знают μ и метки, не видят Y: поля `evaluate` на закэшированном пути равны честному прогону (путь подменён тем же `P`)."""
    rec0, keep = S.evaluated("wab", S.SEEDS["evab"])
    orig = M.path
    M.path = lambda D, Y: keep["P"]
    try:
        r = M.evaluate(S.frame(), "wab", S.SEEDS["evab"])
    finally:
        M.path = orig
    for k in ("x_Oa", "x_Ob", "q_Oa", "q_Ob", "q_mu"):
        assert r[k] == rec0[k], "%s: оракул / цена истины зависят от Y" % k
    assert r["q"] == rec0["q"]


def test_oracle_does_not_see_y_and_mutants_caught():
    scen_oracle_pure(SY)
    S.caught(scen_oracle_pure, [('xo, Fo = oracle_1d(D, mu, P["top"], w)', 'xo, Fo = oracle_1d(D, Y, P["top"], w)')], "orc_sees_y")
    S.caught(scen_oracle_pure, [("q_mu=cost(Y, mu, S)", "q_mu=cost(Y, RG, S)")], "orc_qmu_not_mu")


def _wab_recs(RG, j, a, b, c, mu, Oa, Ob):
    return S.fake_recs(len(RG), 49920, dict(RG=RG, j=j, a=a, b=b, c=c, mu=mu, Oa=Oa, Ob=Ob))


def scen_shares(M) -> None:
    """Доли по сценарию: q̄ — средние по реализациям; Δ_co — по оракулам. Известные ответы на подложенных реализациях."""
    rs = _wab_recs([1.0, 2.0], [0.9, 1.4], [1.0, 1.8], [0.95, 1.7], [1.0, 1.9], [0.8, 1.0], [1.0, 1.5], [1.1, 1.6])
    res: dict = {}
    bad = M._wab(rs, res)
    w = res["wab"]
    assert bad == [], bad
    assert w["d_av"] == pytest.approx(0.6, rel=1e-12) and w["d_co"] == pytest.approx(0.35, rel=1e-12), "Δ_av = q̄_RG − q̄_μ; Δ_co = min(q̄_Oa, q̄_Ob) − q̄_μ (оракулы)"
    assert w["co"] == pytest.approx(0.35 / 0.6, rel=1e-12) and w["share_j"] == pytest.approx(0.35 / 0.6, rel=1e-12), "знаменатель — по сценарию, не среднее долей по повторам (0,55)"
    assert w["share_co"] == pytest.approx(0.5, rel=1e-12) and w["share_a"] == pytest.approx(0.1 / 0.6, rel=1e-12) and w["share_b"] == pytest.approx(0.175 / 0.6, rel=1e-12)
    bad2 = M._wab(_wab_recs([1.0, 2.0], [1.0, 1.55], [1.0, 1.8], [0.95, 1.7], [1.0, 1.9], [0.8, 1.0], [1.0, 1.5], [1.1, 1.6]), {})
    assert any(x.startswith("A-NZ") for x in bad2) and any(x.startswith("A-CJ") for x in bad2) and not any(x.startswith("A-CO") for x in bad2), bad2
    bad3 = M._wab(_wab_recs([1.0, 2.0], [0.9, 1.4], [1.0, 1.8], [0.95, 1.7], [1.0, 1.9], [0.8, 1.0], [0.82, 1.02], [0.83, 1.03]), {})
    assert any(x.startswith("A-CO") for x in bad3), "Δ_co/Δ_av < 0,10 → A-CO: %s" % bad3
    bad4 = M._wab(_wab_recs([1.0, 2.0], [0.9, 1.4], [1.0, 1.8], [0.95, 1.7], [1.0, 1.9], [1.0, 2.1], [1.0, 2.0], [1.0, 2.0]), {})
    assert any(x.startswith("A-CO") for x in bad4), "Δ_av ≤ 0 — провал «эффекта нет»: %s" % bad4


def test_shares_by_scenario_known_answer():
    scen_shares(SY)


SJ = 'sj, sco = share(q["RG"], q["j"], qm), (min(q["a"], q["b"]) - q["j"]) / dco if dco > 0 else float("nan")'


@pytest.mark.parametrize("tag, pairs", [
    ("denominator_by_repeat", [(SJ, 'sj, sco = float(np.mean([share(r["q"]["RG"], r["q"]["j"], r["q_mu"]) for r in rs])), (min(q["a"], q["b"]) - q["j"]) / dco if dco > 0 else float("nan")')]),
    ("co_by_estimated_controls", [('dav, dco = q["RG"] - qm, min(qOa, qOb) - qm', 'dav, dco = q["RG"] - qm, min(q["a"], q["b"]) - qm')]),
    ("co_threshold_dropped", [('bad += [] if co >= CO_MIN else ["A-CO:', 'bad += [] if True else ["A-CO:')]),
    ("nz_threshold_lowered", [('bad += [] if sj >= NZ_MIN and q["j"] < q["RG"] else', 'bad += [] if sj >= 0.3 and q["j"] < q["RG"] else')]),   # условие q̄_j < q̄_RG при sj ≥ 0,4 следует из Δ_av > 0 — эквивалентно, не засчитывается
    ("cj_threshold_lowered", [('return bad + ([] if sco >= CJ_MIN and', 'return bad + ([] if sco >= 0.1 and')]),
])
def test_share_mutants_caught(tag, pairs):
    """Знаменатель доли по повтору; Δ_co по оценённым контролям; пороги A-CO, A-NZ — ловятся известным ответом."""
    S.caught(scen_shares, pairs, "orc_sh_" + tag)


def _w0_recs(j_first: float, j_rest: float, k: int = 50) -> list:
    return S.fake_recs(k, 49930, dict(RG=[1.0] * k, j=[j_first] * 5 + [j_rest] * (k - 5), a=[1.0] * k, b=[1.0] * k, c=[1.0] * k, mu=[1.0] * k, Oa=[1.0] * k, Ob=[1.0] * k))


def scen_b8(M) -> None:
    """A-B8 — первые 5 реализаций, A-B8w — все 50; порог 0,50 %; AB-j хуже RG^syn — положительная цена."""
    res: dict = {}
    bad = M._w0(_w0_recs(1.0005, 1.0080), res)
    assert res["w0_j"]["b8"] == pytest.approx(0.05, abs=1e-9) and res["w0_j"]["mean_all"] == pytest.approx(0.725, abs=1e-9)
    assert [x[:5] for x in bad] == ["A-B8w"], bad
    bad = M._w0(_w0_recs(1.0070, 1.0), {})
    assert [x[:5] for x in bad] == ["A-B8:"], bad
    assert M._w0(_w0_recs(1.0, 1.0), {}) == [] and M._w0(_w0_recs(0.99, 0.99), {}) == [], "улучшение против RG^syn — не провал"


def test_a_b8_first_five_and_a_b8w_all():
    scen_b8(SY)


@pytest.mark.parametrize("tag, pairs", [("b8_over_all", [("b8=float(c[:nb].mean())", "b8=float(c.mean())")]), ("b8w_over_first_five", [("mean_all=float(c.mean())", "mean_all=float(c[:nb].mean())")]),
                                        ("b8_max_dropped", [('bad += ([] if r["b8"] <= B8_MAX else', 'bad += ([] if True else')])])
def test_b8_mutants_caught(tag, pairs):
    S.caught(scen_b8, pairs, "orc_b8_" + tag)
