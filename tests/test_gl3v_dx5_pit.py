"""Р5-DX: пороги режимов и смещение уровня — только прошлое. Мутанты «пороги по всей выборке», «будущее окно в смещении» ловятся."""
import numpy as np
import pandas as pd

from models_v2.gl3v.dx5 import diag, oracle as O, regime as R

N_T = 17


def panel(months=30, per=40, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2016-01-04", periods=months * 21, freq="B")
    d = np.repeat(dates, 1)
    x = rng.normal(0, 1, len(d))
    return pd.Series(d), x


def test_thresholds_use_only_strictly_earlier_months():
    d, x = panel()
    base = R.pit_thresholds(d, x, (1 / 3, 2 / 3), min_n=50)
    cut = d.iloc[400]
    x2 = x.copy()
    x2[(d >= cut).to_numpy()] += 100.0  # будущее и сам месяц среза
    mod = R.pit_thresholds(d, x2, (1 / 3, 2 / 3), min_n=50)
    m0 = cut.to_period("M").to_timestamp()
    early = (d < m0).to_numpy()
    ok = ~np.isnan(base[:, 0])
    assert (early & ok).sum() > 100
    assert np.allclose(base[early & ok], mod[early & ok]), "пороги раннего периода зависят от будущего"


def test_mutation_thresholds_on_whole_sample_are_caught():
    d, x = panel()
    cut = d.iloc[400]
    x2 = x.copy()
    x2[(d >= cut).to_numpy()] += 100.0
    a = R.pit_thresholds(d, x, (1 / 3, 2 / 3), min_n=50, future=True)
    b = R.pit_thresholds(d, x2, (1 / 3, 2 / 3), min_n=50, future=True)
    early = (d < cut.to_period("M").to_timestamp()).to_numpy()
    assert not np.allclose(a[early], b[early]), "мутант (вся выборка) обязан зависеть от будущего — тест его ловит"


def test_known_answer_thresholds_and_labels():
    d = pd.Series(pd.to_datetime(["2020-01-02"] * 3 + ["2020-02-03"] * 3))
    x = np.array([1.0, 2.0, 3.0, 5.0, 0.0, 2.5])
    thr = R.pit_thresholds(d, x, (0.5,), min_n=3)
    assert np.isnan(thr[:3]).all() and np.allclose(thr[3:], 2.0)  # медиана прошлого месяца
    assert list(R.label(x[3:], thr[3:])) == [1, 0, 1]


def test_pit_c_known_answer_closed_pairs_only():
    n, h = 30, 1
    d = pd.date_range("2020-01-01", periods=n, freq="D").to_numpy()
    tp = np.append(d[h:], np.datetime64("NaT")).astype("datetime64[ns]")
    tp[-1] = d[-1] + np.timedelta64(1, "D")
    r = np.arange(1, n + 1, dtype=float)
    c = diag.pit_c(d, tp, r, win=5, min_n=2)
    for i in range(n):
        k = i - 1  # пары j с tp_j = d_{j+1} < d_i, т.е. j ≤ i − 2 → k = i − 1 пар
        exp = r[max(k - 5, 0):k].mean() if k >= 2 else 1.0
        assert abs(c[i] - exp) < 1e-12, i


def test_pit_c_ignores_future_and_mutation_is_caught():
    n = 60
    d = pd.date_range("2020-01-01", periods=n, freq="D").to_numpy()
    tp = np.append(d[1:], d[-1] + np.timedelta64(1, "D"))
    r = np.random.default_rng(2).uniform(0.5, 2, n)
    r2 = r.copy()
    r2[30:] *= 10
    a, b = diag.pit_c(d, tp, r), diag.pit_c(d, tp, r2)
    assert np.allclose(a[:31], b[:31]), "смещение зависит от будущих пар"
    fa, fb = diag.pit_c(d, tp, r, future=True), diag.pit_c(d, tp, r2, future=True)
    assert not np.allclose(fa[:31], fb[:31]), "мутант с будущим окном обязан отличаться"


def synth_table(n=120, seed=4):
    rng = np.random.default_rng(seed)
    rows = []
    d = pd.date_range("2020-01-01", periods=n, freq="B")
    for k in range(N_T):
        lnrv = rng.normal(-8, 0.4, n)
        rows.append(pd.DataFrame({"date": d, "ticker": f"T{k:02d}", "rv": np.exp(lnrv), "tp": list(d[1:]) + [d[-1] + pd.Timedelta(days=1)],
                                  "year": d.year, "lnF_A": lnrv + rng.normal(0.2, 0.3, n)}))
    return pd.concat(rows, ignore_index=True)


def test_level_vs_dyn_ignores_future_rows_and_mutation_is_caught():
    T = synth_table()
    cut = T["date"].iloc[80]
    mask = (T["date"] <= cut).to_numpy()
    base, _ = diag.level_vs_dyn(T, ["A"], mask)
    T2 = T.copy()
    late = (T2["date"] > cut + pd.Timedelta(days=5)).to_numpy()
    T2.loc[late, "rv"] = T2.loc[late, "rv"] * 7.0
    mod, _ = diag.level_vs_dyn(T2, ["A"], mask)
    assert np.isclose(base["М17_после_PIT_уровня"].iloc[0], mod["М17_после_PIT_уровня"].iloc[0], rtol=0, atol=1e-12)
    fb, _ = diag.level_vs_dyn(T, ["A"], mask, future=True)
    fm, _ = diag.level_vs_dyn(T2, ["A"], mask, future=True)
    assert not np.isclose(fb["М17_после_PIT_уровня"].iloc[0], fm["М17_после_PIT_уровня"].iloc[0], atol=1e-12), "мутант не пойман"


def test_regimes_do_not_look_at_future_values():
    d, x = panel(months=40)
    V = pd.DataFrame({"date": d.to_numpy(), "ticker": "T00", "ln_sig": x, "jshare": np.abs(x)})
    T = pd.DataFrame({"date": d.to_numpy(), "ticker": "T00"})
    a = R.add_regimes(T, V.copy())
    V2 = V.copy()
    V2.loc[V2["date"] >= d.iloc[600], ["ln_sig", "jshare"]] = 50.0
    b = R.add_regimes(T, V2)
    early = (d < d.iloc[600].to_period("M").to_timestamp()).to_numpy()
    assert (a.loc[early, "reg"].to_numpy() == b.loc[early, "reg"].to_numpy()).all()
    c = R.add_regimes(T, V.copy(), future=True)
    e = R.add_regimes(T, V2, future=True)
    assert (c.loc[early, "reg"].to_numpy() != e.loc[early, "reg"].to_numpy()).any(), "мутант (вся выборка) не пойман"


def test_ideal_level_not_used_as_pit():
    """Идеальный уровень (знание будущего) не меньше PIT-уровня по потере: sanity на синтетике со смещением 0,2."""
    T = synth_table()
    t, _ = diag.level_vs_dyn(T, ["A"], np.ones(len(T), bool))
    assert t["М17_идеальный_уровень_бумага_год"].iloc[0] <= t["М17_после_PIT_уровня"].iloc[0] + 1e-9
    assert O.m17(np.zeros(3), np.ones(3)) == 0.0
