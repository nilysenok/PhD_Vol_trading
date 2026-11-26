"""L0-T: статистика (stats): DM три варианта, лаги, бутстрап, Холм, MCS; известные ответы и мутанты."""
from __future__ import annotations

import gl3v_helpers as H
import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps


def lrv_oracle(x, lag):
    """Независимая запись долгосрочной дисперсии (Бартлетт, подвыборки центрируются отдельно, ddof=1)."""
    x = np.asarray(x, float)
    out = x.var(ddof=1)
    for k in range(1, lag + 1):
        a, b = x[k:], x[:-k]
        out += 2 * (1 - k / (lag + 1)) * ((a - a.mean()) * (b - b.mean())).sum() / (len(a) - 1)
    return out


def boot_oracle(L, a, b, h, n_boot, seed):
    """Независимая запись блочного бутстрапа (тот же поток rng, циклический блок max(h, 10))."""
    g = L.groupby("date")
    sa, sb, n = g[a].sum().to_numpy(), g[b].sum().to_numpy(), g[a].size().to_numpy().astype(float)
    T, block = len(n), max(h, 10)
    rng = np.random.default_rng(seed)
    rel, diff = [], []
    for _ in range(n_boot):
        starts = rng.integers(0, T, -(-T // block))
        ix = np.concatenate([(s + np.arange(block)) % T for s in starts])[:T]
        qa, qb = sa[ix].sum() / n[ix].sum(), sb[ix].sum() / n[ix].sum()
        rel.append((1 - qa / qb) * 100)
        diff.append(qb - qa)
    return np.array(rel), np.array(diff)


def props_dm(st):
    L = H.loss_frame(T=150, n=3, seed=3, shift=0.15, rho=0.6)
    L["alt"] = L["alt"].where(L["ticker"] != "T2", L["alt"] + 0.4)  # разные бумаги — разные разности
    d = (L["base"] - L["alt"]).to_numpy()
    x = (L["base"] - L["alt"]).groupby(L["date"]).mean().sort_index().to_numpy()
    # лаги
    assert [st.lag_for(h) for h in (1, 2, 5, 22)] == [1, 1, 4, 21], "лаг NW = max(h−1, 1)"
    assert [st.auto_lag(T) for T in (100, 1000, 3000)] == [4, 6, 8]
    # простое t: известный ответ и ddof=1
    t = st.t_simple(np.array([1.0, 2.0, 3.0, 4.0]))
    assert abs(t["t"] - 2.5 / (np.std([1, 2, 3, 4], ddof=1) / 2)) < 1e-12 and abs(t["t"] - 3.872983346207417) < 1e-12
    assert abs(t["p2"] - 2 * sps.norm.sf(t["t"])) < 1e-15 and abs(t["p1"] - sps.norm.sf(t["t"])) < 1e-15
    assert t["p2"] > t["p1"] > 0 and abs(t["p2"] - 2 * t["p1"]) < 1e-12
    # t NW против независимой LRV; лаг 0 = простое t; лаг меняет t при автокорреляции
    for lag in (0, 1, 4, 21):
        r = st.t_nw(x, lag)
        assert abs(r["t"] - x.mean() / np.sqrt(lrv_oracle(x, lag) / len(x))) < 1e-10 and r["lag"] == lag
    assert abs(st.t_nw(x, 0)["t"] - st.t_simple(x)["t"]) < 1e-10
    assert abs(st.t_nw(x, 4)["t"] - st.t_nw(x, 0)["t"]) > 1e-3
    # знак: d = base − alt, alt лучше → t > 0, p1 мал; обратно — p1 близок к 1
    assert st.dm(L, "base", "alt", 1)["simple"]["t"] > 0 and st.dm(L, "alt", "base", 1)["simple"]["t"] < 0
    r = st.dm(L, "base", "alt", 5)
    assert r["nw"]["p1"] < 0.5 < st.dm(L, "alt", "base", 5)["nw"]["p1"]
    assert abs(r["nw"]["t"] + st.dm(L, "alt", "base", 5)["nw"]["t"]) < 1e-10
    # дневной ряд = среднее по бумагам, а не сумма
    dd = st.daily_diff(L, "base", "alt")
    assert np.allclose(dd.to_numpy(), x) and dd.index.is_monotonic_increasing and len(dd) == 150
    assert abs(dd.iloc[0] - (L["base"] - L["alt"])[L["date"] == L["date"].min()].mean()) < 1e-12
    # сводка dm
    assert r["n"] == len(d) == 450 and r["T"] == 150 and abs(r["mean_diff"] - d.mean()) < 1e-12
    assert r["nw"]["lag"] == 4 and r["dk"]["lag"] == 4 and r["nw_auto"]["lag"] == st.auto_lag(150)
    assert abs(r["simple"]["t"] - d.mean() / (d.std(ddof=1) / np.sqrt(450))) < 1e-10
    assert abs(r["nw"]["t"] - x.mean() / np.sqrt(lrv_oracle(x, 4) / 150)) < 1e-10, "основной DM — NW по дневному ряду"
    assert abs(r["nw_auto"]["t"] - st.t_nw(x, st.auto_lag(150))["t"]) < 1e-12
    assert abs(r["simple"]["t"] - r["nw"]["t"]) > 0.05, "простое t и NW различаются (иначе тест слеп к подмене)"
    assert st.dm(L, "base", "alt", 1)["nw"]["lag"] == 1, "лаг при h=1 равен 1, не 0"
    # Дрисколл–Края: независимая запись; на сбалансированной панели равен NW дневного среднего
    mu = d.mean()
    g = pd.Series(d - mu).groupby(L["date"].to_numpy()).sum().sort_index().to_numpy()
    t_dk = mu / np.sqrt(len(g) * lrv_oracle(g, 4) / len(d) ** 2)
    assert abs(r["dk"]["t"] - t_dk) < 1e-10 and abs(r["dk"]["t"] - r["nw"]["t"]) < 1e-9
    U = L.drop(L.index[[3, 40, 41, 90, 200]]).reset_index(drop=True)  # неполная панель: DK ≠ NW, но по формуле
    du = (U["base"] - U["alt"]).to_numpy()
    gu = pd.Series(du - du.mean()).groupby(U["date"].to_numpy()).sum().sort_index().to_numpy()
    assert abs(st.t_dk(U, "base", "alt", 4)["t"] - du.mean() / np.sqrt(len(gu) * lrv_oracle(gu, 4) / len(du) ** 2)) < 1e-10


def props_boot(st):
    L = H.loss_frame(T=130, n=3, seed=5, shift=0.1, rho=0.5)
    L = L.drop(L.index[[7, 8, 100, 200, 300]]).reset_index(drop=True)  # число бумаг по датам разное
    L["a"], L["b"] = L["alt"].abs() + 0.5, L["base"].abs() + 0.5
    for h, blk in ((1, 10), (5, 10), (22, 22)):
        o = st.boot_ci(L, "a", "b", h, n_boot=80, seed=7)
        rel, diff = boot_oracle(L, "a", "b", h, 80, 7)
        assert o["block"] == blk and o["n_boot"] == 80
        for nm, arr in (("rel", rel), ("diff", diff)):
            for lvl in (90, 95):
                lo, hi = np.percentile(arr, [(100 - lvl) / 2, 100 - (100 - lvl) / 2])
                assert abs(o[f"{nm}_lo{lvl}"] - lo) < 1e-12 and abs(o[f"{nm}_hi{lvl}"] - hi) < 1e-12, f"{nm}{lvl} h={h}"
    qa, qb = L["a"].mean(), L["b"].mean()
    assert abs(o["rel"] - (1 - qa / qb) * 100) < 1e-10 and abs(o["diff"] - (qb - qa)) < 1e-12
    assert o["rel_lo95"] <= o["rel_lo90"] <= o["rel_hi90"] <= o["rel_hi95"] and o["rel_lo95"] < o["rel_hi95"]
    assert st.boot_ci(L, "a", "b", 5, 80, 7) == st.boot_ci(L, "a", "b", 5, 80, 7), "seed → воспроизводимо"
    # известный ответ: A = половина B построчно → rel = 50, интервал схлопнут, diff = Q_B/2
    K = L.copy()
    K["a"] = K["b"] / 2
    z = st.boot_ci(K, "a", "b", 5, 50, 1)
    assert abs(z["rel"] - 50) < 1e-9 and abs(z["rel_lo95"] - 50) < 1e-9 and abs(z["rel_hi95"] - 50) < 1e-9
    assert abs(z["diff"] - K["b"].mean() / 2) < 1e-12
    # блок: индексы идут подряд по модулю T, длина T, при блоке 10 серии длины 10
    rng = np.random.default_rng(0)
    ix = st._circ_idx(95, 10, rng)
    assert len(ix) == 95 and ix.min() >= 0 and ix.max() < 95
    step = np.diff(ix) % 95
    assert (step[np.arange(94) % 10 != 9] == 1).all(), "внутри блока индексы подряд (с оборотом по кругу)"
    assert len(st._circ_idx(100, 100, np.random.default_rng(1))) == 100
    # блок в бутстрапе — именно max(h, 10): шпион на _circ_idx
    seen = []
    orig = st._circ_idx
    st._circ_idx = lambda T, block, rng: (seen.append(block), orig(T, block, rng))[1]
    try:
        for h in (1, 22):
            st.boot_ci(L, "a", "b", h, 3, 0)
    finally:
        st._circ_idx = orig
    assert set(seen[:3]) == {10} and set(seen[3:]) == {22}, "блоки не короче max(h, 10)"


def props_holm(st):
    got = st.holm([0.01, 0.04, 0.03])
    assert np.allclose(got, [0.03, 0.06, 0.06]), got  # m = число p
    assert np.allclose(st.holm([0.01, 0.04, 0.03], m=10), [0.10, 0.32, 0.27]), st.holm([0.01, 0.04, 0.03], m=10)
    assert np.allclose(st.holm([0.01, 0.011]), [0.02, 0.02]), "cummax: выше нижнего соседа"
    assert np.allclose(st.holm([0.6, 0.9]), [1.0, 1.0]), "потолок 1"
    assert np.allclose(st.holm([0.5, 0.001, 0.2, 0.04], m=4), [0.5, 0.004, 0.4, 0.12]), "исходный порядок"
    assert np.allclose(st.holm([0.02]), [0.02]) and np.allclose(st.holm([0.02], m=5), [0.10])
    try:
        st.holm([0.1, 0.2, 0.3], m=2)
        raise AssertionError("m < числа p обязан бросать ValueError")
    except ValueError:
        pass
    r = np.random.default_rng(0).uniform(size=40)
    adj = st.holm(r)
    assert (adj >= r - 1e-15).all() and (adj <= 1).all() and np.allclose(adj, np.maximum.accumulate(
        np.minimum(1, (40 - np.arange(40)) * np.sort(r)))[np.argsort(np.argsort(r))])
    assert (st.holm(r, m=60) >= adj - 1e-15).all(), "m > k — поправка не слабее"
    assert not np.allclose(st.holm([0.01, 0.04, 0.03], m=10), st.holm([0.01, 0.04, 0.03])), "N семейства, не число строк (№ 103)"


def props_mcs(st):
    rng = np.random.default_rng(11)
    T = 400
    base = rng.normal(size=(T, 1))
    X = pd.DataFrame({"A": rng.normal(size=T) * 0.5, "B": rng.normal(size=T) * 0.5,
                      "C": 0.5 + rng.normal(size=T) * 0.5, "D": 1.2 + rng.normal(size=T) * 0.5}) + base
    r = st.mcs(X, block=10, n_boot=300, seed=2)
    assert list(r.index) == list(X.columns) and list(r.columns) == ["p_mcs", "order"]
    assert r.loc["D", "order"] == 0 and r.loc["C", "order"] == 1, "хуже всех исключены первыми"
    assert r.loc["D", "p_mcs"] < 0.05 and r.loc["C", "p_mcs"] < 0.05
    assert r.loc[["A", "B"], "order"].max() == 3 and sorted(r["order"]) == [0, 1, 2, 3]
    assert r["p_mcs"].loc[["A", "B"]].max() == 1.0 and r["p_mcs"].loc[["A", "B"]].min() >= 0.1, "лучшая и равная ей — в множестве"
    ordered = r.sort_values("order")["p_mcs"].to_numpy()
    assert (np.diff(ordered) >= -1e-12).all(), "p_mcs не убывает по порядку исключения"
    assert (st.mcs(X, 10, 300, 2).equals(r)), "seed → воспроизводимо"
    rg = np.random.default_rng(1)  # набор, где сырой p по шагам падает: p_mcs обязан быть кумулятивным максимумом
    Z = pd.DataFrame({"A": rg.normal(size=300), "B": rg.normal(size=300) + 0.15,
                      "C": rg.normal(size=300) + 0.3, "D": rg.normal(size=300) + 0.1})
    rz = st.mcs(Z, 10, 200, 0)
    assert (np.diff(rz.sort_values("order")["p_mcs"].to_numpy()) >= -1e-12).all(), "p_mcs монотонен по порядку исключения"
    eq = pd.DataFrame({"A": rng.normal(size=T), "B": rng.normal(size=T)})
    assert st.mcs(eq, 10, 300, 3)["p_mcs"].min() > 0.05


def test_stats_dm_real():
    props_dm(H.real("stats"))


def test_stats_boot_real():
    props_boot(H.real("stats"))


def test_stats_holm_real():
    props_holm(H.real("stats"))


def test_stats_mcs_real():
    props_mcs(H.real("stats"))


M = {
    "ddof0_simple": ("dm", [("d.std(ddof=1)", "d.std(ddof=0)")]),
    "lrv_gamma0_ddof0": ("dm", [("v = float(np.var(x, ddof=1))", "v = float(np.var(x, ddof=0))")]),
    "lrv_weight_not_bartlett": ("dm", [("(1 - k / (lag + 1))", "(1 - k / (lag + 2))")]),
    "lrv_no_autocov": ("dm", [("v += 2 * (1 - k / (lag + 1)) * cov", "v += 0 * cov")]),
    "lag_zero_for_h1": ("dm", [("return max(h - 1, 1)", "return max(h - 1, 0)")]),
    "lag_is_h": ("dm", [("return max(h - 1, 1)", "return max(h, 1)")]),
    "auto_lag_exponent": ("dm", [("(2.0 / 9.0)", "(1.0 / 3.0)")]),
    "dm_nw_is_simple_no_nw": ("dm", [('"nw": t_nw(x, lag_for(h)),', '"nw": t_simple(x),')]),
    "dm_nw_lag_zero": ("dm", [('"nw": t_nw(x, lag_for(h)),', '"nw": t_nw(x, 0),')]),
    "dm_dk_lag_zero": ("dm", [('"dk": t_dk(L, base, alt, lag_for(h))', '"dk": t_dk(L, base, alt, 0)')]),
    "daily_diff_sign": ("dm", [("return (L[base] - L[alt]).groupby", "return (L[alt] - L[base]).groupby")]),
    "dm_simple_sign": ("dm", [('d = (L[base] - L[alt]).to_numpy()\n    x = daily_diff', 'd = (L[alt] - L[base]).to_numpy()\n    x = daily_diff')]),
    "daily_diff_sum": ("dm", [(').groupby(L["date"]).mean().sort_index()', ').groupby(L["date"]).sum().sort_index()')]),
    "p1_wrong_tail": ("dm", [('"p1": float(sps.norm.sf(t))', '"p1": float(sps.norm.cdf(t))')]),
    "p2_not_doubled": ("dm", [('"p2": float(2 * sps.norm.sf(abs(t)))', '"p2": float(sps.norm.sf(abs(t)))')]),
    "dk_wrong_n": ("dm", [("len(g) * _lrv(g, lag) / len(d) ** 2", "len(g) * _lrv(g, lag) / len(g) ** 2")]),
    "dk_no_centering": ("dm", [("pd.Series(d - mu)", "pd.Series(d)")]),
    "boot_block_below_10": ("boot", [("max(h, 10)", "max(h, 5)")]),
    "boot_block_is_min": ("boot", [("max(h, 10)", "min(h, 10)")]),
    "boot_resamples_with_block_1": ("boot", [("ix = _circ_idx(T, block, rng)", "ix = _circ_idx(T, 1, rng)")]),
    "boot_rel_inverted": ("boot", [("rel[i], diff[i] = (1 - qa / qb) * 100, qb - qa", "rel[i], diff[i] = (1 - qb / qa) * 100, qb - qa")]),
    "boot_point_rel_inverted": ("boot", [("out = {\"rel\": (1 - qa0 / qb0) * 100", "out = {\"rel\": (1 - qb0 / qa0) * 100")]),
    "boot_pool_by_dates_mean": ("boot", [("qa, qb = sa[ix].sum() / n[ix].sum(), sb[ix].sum() / n[ix].sum()", "qa, qb = sa[ix].mean() / n.mean(), sb[ix].mean() / n.mean()")]),
    "boot_ci_levels": ("boot", [("(100 - lvl) / 2, 100 - (100 - lvl) / 2", "(100 - lvl), 100 - (100 - lvl)")]),
    "boot_diff_sign": ("boot", [("rel[i], diff[i] = (1 - qa / qb) * 100, qb - qa", "rel[i], diff[i] = (1 - qa / qb) * 100, qa - qb")]),
    "circ_no_wrap": ("boot", [("+ np.arange(block)[None, :]) % T)", "+ np.arange(block)[None, :]) % (T + 7))")]),
    "circ_floor_blocks": ("boot", [("nb = -(-T // block)", "nb = T // block")]),
    "holm_no_cummax": ("holm", [("    adj = np.maximum.accumulate(adj)\n", "")]),
    "holm_no_cap": ("holm", [("adj = np.minimum(1.0, (m - np.arange(k)) * p[order])", "adj = (m - np.arange(k)) * p[order]")]),
    "holm_n_is_row_count": ("holm", [("(m - np.arange(k)) * p[order]", "(k - np.arange(k)) * p[order]")]),
    "holm_order_not_restored": ("holm", [("    out[order] = adj\n", "    out[:] = adj\n")]),
    "holm_bonferroni": ("holm", [("(m - np.arange(k)) * p[order]", "m * p[order]")]),
    "holm_m_less_allowed": ("holm", [('    if m < k:\n        raise ValueError("m меньше числа p")\n', "")]),
    "mcs_eliminates_best": ("mcs", [("worst = int(np.argmax(t))", "worst = int(np.argmin(t))")]),
    "mcs_p_not_cummax": ("mcs", [("p_run = max(p_run, p)", "p_run = p")]),
    "mcs_tmax_min": ("mcs", [("tmax_star = ((boot - dbar) / se).max(axis=1)", "tmax_star = ((boot - dbar) / se).min(axis=1)")]),
    "mcs_p_direction": ("mcs", [("p = float((tmax_star >= t.max()).mean())", "p = float((tmax_star < t.max()).mean())")]),
    "mcs_best_p_not_one": ("mcs", [("order[names[alive[0]]] = 1.0, step", "order[names[alive[0]]] = 0.5, step")]),
}
PROP = {"dm": props_dm, "boot": props_boot, "holm": props_holm, "mcs": props_mcs}


@pytest.mark.parametrize("tag", sorted(M))
def test_stats_mutant_caught(tag):
    kind, repl = M[tag]
    mod = H.mutant("stats", *repl, tag=tag)
    with pytest.raises(Exception):
        PROP[kind](mod)
