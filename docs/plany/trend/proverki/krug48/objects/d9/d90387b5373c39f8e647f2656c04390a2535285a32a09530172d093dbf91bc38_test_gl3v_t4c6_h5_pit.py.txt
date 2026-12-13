"""Р5-C6H5, G4 и G9: PIT обучения RB/RBlin (мутанты 3, 4), init_score = ln F⁰ (мутант 5), без ранней остановки и подбора (мутант 6), детерминизм, граница dev."""
import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c5 import h1_core as C
from models_v2.gl3v.t4c6 import h5_ag as AG, h5_rb as B, h5_run as R, h5_syn as SY


@pytest.fixture(scope="module")
def world():
    p = SY.make_panel(n_tick=14, n_days=600, seed=21)
    rng = np.random.default_rng(1)
    fr = SY.make_frame(p, lambda f: -9.0 + 0.05 * rng.normal(size=len(f)))
    X = R.rb_matrix(fr, p)
    fr["y"] = np.exp(fr["lf"].to_numpy() + 0.3 * np.nan_to_num(X[:, 0]) + 0.2 * rng.normal(size=len(fr)))
    return dict(p=p, fr=fr, X=X)


def _corrupt_future(fr, month_start):
    """Порча y всех пар с t⁺ ≥ начала месяца (их нет в законном пуле месяца)."""
    f = fr.copy()
    late = f["tp"] >= month_start
    f.loc[late, "y"] = f.loc[late, "y"] * 40.0
    return f


def _month_rows(fr, month):
    return ((fr["date"].dt.year * 12 + fr["date"].dt.month - 1) == month).to_numpy()


def _leaks(world, month_start="2017-06-01"):
    """True, если прогноз месяца изменился от порчи y пар с t⁺ ≥ начала месяца (утечка будущего в обучение)."""
    fr, X = world["fr"], world["X"]
    ms = pd.Timestamp(month_start)
    rows = _month_rows(fr, ms.year * 12 + ms.month - 1)
    a, _ = B.run_rblin(fr, X)
    b, _ = B.run_rblin(_corrupt_future(fr, ms), X)
    assert (a[rows] != fr["lf"].to_numpy()[rows]).any(), "месяц не обучался: тест пуст"
    return not np.array_equal(a[rows], b[rows])


def test_pit_closed_pairs_honest(world):
    assert not _leaks(world)


def test_mutant3_pool_with_tplus_after_cut_caught(world, monkeypatch):
    """Мутант 3: пул берёт пары с t⁺ позже конца прошлого месяца («закрыто + 1», № 102)."""
    monkeypatch.setattr(C, "pool_mask", lambda tp, start: tp < start + np.timedelta64(7, "D"))
    assert _leaks(world)


def test_mutant4_closed_by_date_instead_of_tplus_caught(world, monkeypatch):
    """Мутант 4: закрытая пара — по d ≤ cut вместо t⁺ ≤ cut (№ 142): пары с d < старта, но t⁺ ≥ старта (последние 5 сессий месяца) попадают в пул."""
    date = world["fr"]["date"].to_numpy("datetime64[ns]")
    monkeypatch.setattr(C, "pool_mask", lambda tp, start: date < start)
    assert _leaks(world)


def test_pit_boost_same_property(world):
    """То же свойство у бустинга: порча y пар с t⁺ ≥ начала месяца не меняет прогноз месяца (побитно: deterministic, 1 зерно)."""
    fr, X = world["fr"], world["X"]
    ms = pd.Timestamp("2017-09-01")
    rows = _month_rows(fr, ms.year * 12 + ms.month - 1)
    a, _ = B.run_rb(fr, X)
    b, _ = B.run_rb(_corrupt_future(fr, ms), X)
    assert (a[rows] != fr["lf"].to_numpy()[rows]).any()
    assert np.array_equal(a[rows], b[rows])


def test_qlike_objective_known_answer():
    class D:
        def get_label(self):
            return np.log(np.array([2.0, 0.5, 1e-9]))

    g, h = B.qlike_obj(np.zeros(3), D())
    assert g[0] == pytest.approx(1 - 2.0) and h[0] == pytest.approx(2.0)  # r = y/F = 2
    assert g[1] == pytest.approx(1 - 0.5) and h[1] == pytest.approx(0.5)
    assert h[2] == pytest.approx(np.exp(-B.CLIP_R)) and g[2] == pytest.approx(1 - np.exp(-B.CLIP_R))  # |ln y − ln F| ≤ 8


def _first_preds(monkeypatch):
    """Счёт, который видит цель QLIKE на первой итерации, и ln F⁰ обучения: старт должен быть ln F⁰ (init_score), иначе база не HAR-C."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 7))
    lf = -9.0 + 0.3 * rng.normal(size=2000)
    seen, orig = [], B.qlike_obj

    def spy(preds, data):
        seen.append(np.array(preds))
        return orig(preds, data)

    monkeypatch.setattr(B, "qlike_obj", spy)
    gT, _ = B.fit_boost(X, np.exp(lf) * np.exp(0.2 * X[:, 0]), lf, X[:3])
    return seen[0], lf, gT


def test_init_score_is_lnF0_known_answer(monkeypatch):
    first, lf, gT = _first_preds(monkeypatch)
    assert np.array_equal(first, lf)  # старт счёта — ln F⁰ построчно
    assert np.corrcoef(gT, 0.2 * np.random.default_rng(0).normal(size=(2000, 7))[:, 0])[0, 1] > 0.9  # учит отклонение от ln F⁰


def test_mutant5_init_score_zero_or_constant_caught(monkeypatch):
    """Мутант 5: init_score = 0 (или константа) вместо ln F⁰ — старт счёта не равен ln F⁰."""
    orig = lgb.Dataset
    monkeypatch.setattr(lgb, "Dataset", lambda *a, **k: orig(*a, **dict(k, init_score=np.zeros_like(k["init_score"]))))
    first, lf, _ = _first_preds(monkeypatch)
    assert not np.array_equal(first, lf)
    monkeypatch.setattr(lgb, "Dataset", lambda *a, **k: orig(*a, **dict(k, init_score=np.full_like(k["init_score"], k["init_score"].mean()))))
    first, lf, _ = _first_preds(monkeypatch)
    assert not np.array_equal(first, lf)


def _train_calls(fit_fn, world):
    calls, orig = [], lgb.train

    def spy(params, train_set, *a, **k):
        calls.append((dict(params), a, k))
        return orig(params, train_set, *a, **k)

    lgb.train = spy
    try:
        fr, X = world["fr"], world["X"]
        m = (fr["tp"] < "2017-03-01").to_numpy() & np.isfinite(X).all(axis=1)
        fit_fn(X[m], fr["y"].to_numpy()[m], fr["lf"].to_numpy()[m], X[:5])
    finally:
        lgb.train = orig
    return calls


def _clean(calls):
    (params, a, k), = calls
    bad = {"valid_sets", "callbacks", "early_stopping_rounds", "feval", "init_model"}
    return not (bad & set(k)) and k.get("num_boost_round", a[0] if a else None) == 200 and all(params[n] == v for n, v in B.BOOST.items())


def test_no_early_stopping_constants_declared(world):
    calls = _train_calls(B.fit_boost, world)
    assert _clean(calls)
    p = calls[0][0]
    assert (p["num_leaves"], p["learning_rate"], p["min_data_in_leaf"], p["lambda_l2"], p["max_bin"]) == (4, 0.02, 500, 10.0, 63)
    assert p["num_threads"] == 2 and p["deterministic"] is True and p["seed"] == 42 and p["bagging_freq"] == 0 and p["feature_fraction"] == 1.0


def test_mutant6_early_stopping_or_tuned_rounds_caught(world):
    def with_es(XT, yT, lfT, XR):
        ds = lgb.Dataset(XT, label=np.log(yT), init_score=lfT)
        va = lgb.Dataset(XT[:300], label=np.log(yT[:300]), init_score=lfT[:300], reference=ds)
        b = lgb.train(dict(B.BOOST, objective=B.qlike_obj, metric="l2"), ds, 200, valid_sets=[va], callbacks=[lgb.early_stopping(5, verbose=False)])
        return b.predict(XT, raw_score=True), b.predict(XR, raw_score=True)

    def tuned(XT, yT, lfT, XR):
        ds = lgb.Dataset(XT, label=np.log(yT), init_score=lfT)
        b = lgb.train(dict(B.BOOST, objective=B.qlike_obj), ds, 137)
        return b.predict(XT, raw_score=True), b.predict(XR, raw_score=True)

    assert not _clean(_train_calls(with_es, world))
    assert not _clean(_train_calls(tuned, world))


def test_boost_deterministic_bitwise(world):
    fr, X = world["fr"], world["X"]
    m = (fr["tp"] < "2017-03-01").to_numpy() & np.isfinite(X).all(axis=1)
    args = (X[m], fr["y"].to_numpy()[m], fr["lf"].to_numpy()[m], X[:50])
    a, b = B.fit_boost(*args), B.fit_boost(*args)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_dev_guard_load_h5_and_impulse(tmp_path):
    key = pd.DataFrame({"date": pd.to_datetime(["2021-12-20", "2021-12-30"]), "ticker": "A", "y": [1.0, 1.0],
                        "tp": pd.to_datetime(["2021-12-28", "2022-01-06"])})
    f = tmp_path / "u.pkl"
    f.write_bytes(pickle.dumps({"key": key, "series": {"B0": np.array([-8.0, -8.0])}}))
    with pytest.raises(RuntimeError):
        R.load_h5(f)
    d = pd.DataFrame({"date": pd.to_datetime(["2021-12-30", "2022-01-03"]), "ticker": "A", "tp": pd.to_datetime(["2021-12-31", "2022-01-04"]),
                      "f_F": [2.0, 3.0], "f_L": [1.0, 1.0]})
    d.to_parquet(tmp_path / "i.parquet")
    imp = AG.load_impulse(tmp_path / "i.parquet")
    assert len(imp) == 1 and imp.iloc[0] == pytest.approx(np.log(2.0))
