"""Р5-C6H5, G5: AG — известный ответ рекурсии, пять шагов (мутант 11), будущее не входит в окна (9), импульс D1 дня d (10), PIT m_it и m₀ (12), вложение."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c6 import h5_ag as AG, h5_run as R, h5_syn as SY


def ref_path(hist, coef, ic, imp, steps=5):
    """Независимая рекурсия на списках: hist — 22 последних RV до d включительно; возврат ln R̂_{d+steps}."""
    h = list(hist)
    ln = None
    for k in range(steps):
        x = np.log(np.clip([h[-1], np.mean(h[-5:]), np.mean(h[-22:])], 1e-10, None))
        ln = float(x @ coef + ic) + (imp if k == 0 else 0.0)
        h.append(float(np.exp(ln)))
    return ln


def test_path_known_answer_vs_independent_reference():
    rng = np.random.default_rng(0)
    W = np.exp(-9 + 0.4 * rng.normal(size=(6, 22)))
    models = {2019: (np.array([0.3, 0.3, 0.2]), -1.4), 2020: (np.array([0.4, 0.2, 0.1]), -1.0)}
    years = np.array([2019, 2019, 2019, 2020, 2020, 2020])
    imp = rng.normal(0, 0.1, 6)
    X1 = np.log(np.column_stack([W[:, -1], W[:, -5:].mean(1), W.mean(1)]))
    got = AG.ag_path(X1, W, years, models, imp)
    for i in range(6):
        c, ic = models[years[i]]
        assert got[i] == pytest.approx(ref_path(W[i], c, ic, imp[i]), abs=1e-12)
    full = AG.ag_path(X1, W, years, models, imp, full=True)
    assert len(full) == AG.STEPS == 5 and np.array_equal(full[-1], got)


def test_mutant11_steps_4_or_6_caught():
    rng = np.random.default_rng(1)
    W = np.exp(-9 + 0.4 * rng.normal(size=(4, 22)))
    models = {2019: (np.array([0.3, 0.3, 0.2]), -1.4)}
    years = np.full(4, 2019)
    X1 = np.log(np.column_stack([W[:, -1], W[:, -5:].mean(1), W.mean(1)]))
    want = np.array([ref_path(W[i], models[2019][0], models[2019][1], 0.0, 5) for i in range(4)])
    assert np.allclose(AG.ag_path(X1, W, years, models, np.zeros(4)), want, atol=1e-12)
    for steps in (4, 6):
        assert not np.allclose(AG.ag_path(X1, W, years, models, np.zeros(4), steps=steps), want, atol=1e-6)


@pytest.fixture(scope="module")
def det():
    """Детерминированная рекурсия HAR (σ = 0): ln R̂_{d+5} обязан совпасть с ln RV_{d+5}."""
    p = SY.make_panel(n_tick=3, n_days=120, sigma=0.0, seed=4)
    fr = SY.make_frame(p, lambda f: np.full(len(f), -9.0))
    return p, fr, SY.models_for(p)


def test_known_answer_deterministic_world_equals_future_rv(det):
    p, fr, models = det
    ln_it = R.ag_lnit(fr, p, models, None)
    ok = np.isfinite(ln_it)
    assert ok.sum() > 200 and not ok[fr.groupby("ticker").cumcount().to_numpy() >= 21].__invert__().any()  # NaN — только пока истории < 22 строк
    ly = np.log(fr["y"].to_numpy())
    assert np.allclose(ln_it[ok], ly[ok], atol=1e-9)  # путь = истинный ln RV_{d+5}
    for steps in (4, 6):
        alt = R.ag_lnit(fr, p, models, None, steps=steps)
        assert not np.allclose(alt[ok], ly[ok], atol=1e-6)  # мутант 11 на боевом пути


@pytest.fixture(scope="module")
def noisy():
    p = SY.make_panel(n_tick=6, n_days=200, sigma=0.4, seed=8)
    fr = SY.make_frame(p, lambda f: np.full(len(f), -9.0))
    return p, fr, SY.models_for(p)


def _imp(p, seed=0):
    mi = pd.MultiIndex.from_arrays([p["date"].to_numpy(), p["ticker"].to_numpy()], names=["date", "ticker"])
    return pd.Series(np.random.default_rng(seed).normal(0, 0.1, len(p)), index=mi)


CUR = {}  # панель, с которой сейчас считается путь (для мутанта 9, которому нужны наблюдённые будущие RV)


def _leaks_future_rv(world, patch=None, d_idx=100):
    """True, если ln F_it на датах ≤ d изменился после порчи RV на датах > d."""
    p, fr, models = world
    d = np.sort(p["date"].unique())[d_idx]
    q = p.copy()
    q.loc[q["date"] > d, "rv"] *= 3.0
    frq = fr[fr["date"] <= d]
    imp = _imp(p)
    CUR["p"] = p
    a = R.ag_lnit(frq, p, models, imp)
    CUR["p"] = q
    b = R.ag_lnit(frq, q, models, imp)
    return not np.array_equal(a, b, equal_nan=True)


def test_no_future_rv_in_windows_honest(noisy):
    assert not _leaks_future_rv(noisy)


def test_mutant9_observed_future_rv_in_windows_caught(noisy, monkeypatch):
    """Мутант 9: на шагах 2…5 в окна кладётся наблюдённая RV дней d + 1…d + 4 вместо R̂."""
    p, fr, models = noisy
    real = AG.ag_path

    def leaky(X1, W, years, mods, imp, steps=5, full=False):
        # будущая наблюдённая RV по строкам панели (порядок строк = порядок W)
        fut = np.column_stack([CUR["p"].groupby("ticker", sort=False)["rv"].shift(-j).to_numpy() for j in range(1, steps)])
        cur = real(X1, W, years, mods, imp, 1)
        Wc, out = W.copy(), cur
        for k in range(2, steps + 1):
            Wc = np.concatenate([Wc[:, 1:], fut[:, k - 2][:, None]], axis=1)
            Xk = np.log(np.clip(np.column_stack([Wc[:, -1], Wc[:, -5:].mean(1), Wc.mean(1)]), 1e-10, None))
            out = np.full(len(X1), np.nan)
            for y, (c, ic) in mods.items():
                r = years == y
                out[r] = Xk[r] @ c + ic
        return out

    monkeypatch.setattr(AG, "ag_path", leaky)
    assert _leaks_future_rv(noisy)


def test_impulse_of_day_d_only_and_mutant10_caught(noisy, monkeypatch):
    p, fr, models = noisy
    d = np.sort(p["date"].unique())[100]
    imp = _imp(p)
    late = imp.index.get_level_values("date") > d
    imp2 = imp.copy()
    imp2[late] += 0.5
    frq = fr[fr["date"] <= d]
    eq = lambda a, b: np.array_equal(a, b, equal_nan=True)
    assert eq(R.ag_lnit(frq, p, models, imp), R.ag_lnit(frq, p, models, imp2))  # импульс дат > d не влияет на прогноз дат ≤ d
    shift_next = lambda s: s.groupby(level="ticker", sort=False).shift(-1)  # мутант 10: импульс дня d + 1
    assert not eq(R.ag_lnit(frq, p, models, shift_next(imp)), R.ag_lnit(frq, p, models, shift_next(imp2)))


def test_impulse_raises_path_and_ag0_is_no_impulse(noisy):
    p, fr, models = noisy
    zero = pd.Series(0.0, index=_imp(p).index)
    a0 = R.ag_lnit(fr, p, models, None)
    assert np.array_equal(a0, R.ag_lnit(fr, p, models, zero), equal_nan=True)  # AG0 ≡ AG с нулевым импульсом побитно
    up = R.ag_lnit(fr, p, models, zero + 0.2)
    assert (up[np.isfinite(up)] > a0[np.isfinite(a0)]).all()  # положительные наклоны: импульс вверх поднимает путь


def _centered_whole_sample(fr, ln_it, min_m=AG.MIN_M):
    """Мутант 12: m_it и m₀ — по всей выборке бумаги (включая будущее)."""
    lf = fr["lf"].to_numpy(float)
    both = np.isfinite(ln_it) & np.isfinite(lf)
    out = np.full(len(lf), np.nan)
    for t in fr["ticker"].unique():
        r = (fr["ticker"] == t).to_numpy() & both
        out[r] = (ln_it[r] - ln_it[r].mean()) - (lf[r] - lf[r].mean())
    return out


def _leaks_future_m(fn, fr, ln_it, j=400):
    a = fn(fr, ln_it)
    ln2, fr2 = ln_it.copy(), fr.copy()
    late = np.arange(len(fr)) > j * 6
    ln2[late] += 5.0
    fr2.loc[late, "lf"] += 3.0
    b = fn(fr2, ln2)
    early = ~late
    return not np.array_equal(a[early], b[early], equal_nan=True)


def test_m_it_and_m0_pit_and_mutant12_caught():
    p = SY.make_panel(n_tick=6, n_days=700, sigma=0.4, seed=9)
    rng = np.random.default_rng(3)
    fr = SY.make_frame(p, lambda f: -9.0 + 0.2 * rng.normal(size=len(f)))
    ln_it = fr["lf"].to_numpy() + 0.3 * rng.normal(size=len(fr))
    assert not _leaks_future_m(AG.centered_diff, fr, ln_it)
    assert _leaks_future_m(_centered_whole_sample, fr, ln_it)


def test_centered_diff_known_answer_min250():
    p = SY.make_panel(n_tick=3, n_days=400, sigma=0.4, seed=2)
    rng = np.random.default_rng(1)
    fr = SY.make_frame(p, lambda f: -9.0 + 0.2 * rng.normal(size=len(f)))
    x = AG.centered_diff(fr, fr["lf"].to_numpy() + 0.7)
    ok = np.isfinite(x)
    assert np.abs(x[ok]).max() < 1e-12  # ln F_it = ln F⁰ + c → c − c = 0
    first = fr.groupby("ticker").cumcount().to_numpy()
    assert not ok[first < AG.MIN_M - 1].any() and ok[first >= AG.MIN_M - 1].all()  # ≥ 250 значений по бумаге


def test_walk_nesting_beta_zero_is_b0_bitwise(noisy):
    p, fr, models = noisy
    lnF, gam = AG.walk_ag(fr, np.full(len(fr), np.nan))
    assert np.array_equal(lnF, fr["lf"].to_numpy())
    ln_it = R.ag_lnit(fr, p, models, None)
    lnF2, gam2 = AG.walk_ag(fr, ln_it, min_sess=10 ** 6)
    assert np.array_equal(lnF2, fr["lf"].to_numpy()) and set(gam2.values()) == {0.0}
