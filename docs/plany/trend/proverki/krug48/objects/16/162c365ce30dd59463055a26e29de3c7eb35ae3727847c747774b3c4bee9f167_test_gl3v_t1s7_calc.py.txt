"""T1S7 (расчёт): известные ответы (EWMA, сумма трёх ln, состав блоков, группы свободных членов), PIT, вложение по остаточной сумме квадратов; мутанты — исходный текст функции правится и исполняется
заново, тест на мутанте обязан упасть: «окно с днём d + 1» (EWMA сдвинут вперёд), «группы по всей выборке». Реестр не трогается."""
from __future__ import annotations

import inspect
import textwrap
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t1 import engine, feat, fit
from models_v2.gl3v.t1s7 import calc as C, spec as S


def mutant(fn, old: str, new: str):
    src = textwrap.dedent(inspect.getsource(fn))
    assert old in src, f"в {fn.__name__} нет {old!r}"
    live = fn.__globals__

    class Ns(dict):
        def __missing__(self, key):
            return live[key]

    ns = Ns()
    exec(src.replace(old, new, 1), ns)  # noqa: S102
    return ns[fn.__name__]


def synth(n: int = 2300, seed: int = 1, tickers=tuple("ABCDEFGH"), bump: tuple | None = None) -> pd.DataFrame:
    """Панель из AR(1)-логарифма RV с уровнем бумаги; bump = (бумага, год, множитель) — RV одной бумаги с этого года умножен (меняет её место в рейтинге уровней)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-01", periods=n)
    parts = []
    for k, t in enumerate(tickers):
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = 0.8 * x[i - 1] + 0.3 * rng.standard_normal()
        rv = np.exp(x - 6 + 0.3 * k)
        j = np.where(rng.random(n) < 0.4, 0.2 * rv * rng.random(n), 0.0)
        if bump is not None and bump[0] == t:
            rv = np.where(dates.year >= bump[1], rv * bump[2], rv)
        d = pd.DataFrame({"date": dates, "ticker": t, "rv": rv, "jump": j})
        d["jump_annualized"] = d["jump"] * 252
        for lag in (1, 5, 22):
            d[f"jump_lag{lag}"] = d["jump"].shift(lag)
        parts.append(d)
    return data._add_targets(pd.concat(parts).sort_values(["ticker", "date"]).reset_index(drop=True))


def early_equal(a: pd.DataFrame, b: pd.DataFrame, last_year: int) -> bool:
    ka, kb = (x[x["date"].dt.year <= last_year].sort_values(["ticker", "date"])["lnf"].to_numpy() for x in (a, b))
    return len(ka) == len(kb) > 0 and bool(np.array_equal(ka, kb))


# ---- EWMA ----
def naive_ewma(x: np.ndarray, lam: float) -> np.ndarray:
    return np.array([sum(lam ** k * x[t - k] for k in range(t + 1)) / sum(lam ** k for k in range(t + 1)) for t in range(len(x))])


@pytest.mark.parametrize("lam", [0.94, 0.80])
def test_ewma_known_answer_per_ticker(lam):
    rng = np.random.default_rng(3)
    rv = np.exp(rng.standard_normal(60) - 5)
    p = pd.DataFrame({"ticker": ["A"] * 30 + ["B"] * 30, "rv": rv})
    got = C.ewma_rv(p, lam)
    exp = np.concatenate([naive_ewma(rv[:30], lam), naive_ewma(rv[30:], lam)])  # бумаги не смешиваются
    assert np.allclose(got, exp, rtol=1e-12, atol=0)
    assert not np.allclose(got, C.ewma_rv(p, 0.5))  # λ действует


def test_ewma_nonpositive_rv_replaced_by_last_positive_d4():
    rv = np.array([0.01, 0.02, 0.0, 0.04, 0.03])
    p = pd.DataFrame({"ticker": "A", "rv": rv})
    fixed = np.array([0.01, 0.02, 0.02, 0.04, 0.03])
    assert np.allclose(C.ewma_rv(p, 0.9), naive_ewma(fixed, 0.9), rtol=1e-12)


def test_ewma_uses_only_days_up_to_t_and_mutant_with_day_t_plus_1_is_caught():
    rng = np.random.default_rng(5)
    rv = np.exp(rng.standard_normal(80) - 5)
    p0 = pd.DataFrame({"ticker": "A", "rv": rv})
    p1 = p0.copy()
    p1.loc[50:, "rv"] = p1.loc[50:, "rv"] * 7  # будущее с индекса 50
    assert np.array_equal(C.ewma_rv(p0, 0.94)[:50], C.ewma_rv(p1, 0.94)[:50])  # прошлое не меняется
    bad = mutant(C.ewma_rv, "adjust=True).mean()", "adjust=True).mean().shift(-1)")  # окно с днём d + 1
    assert not np.array_equal(bad(p0, 0.94)[:50], bad(p1, 0.94)[:50])  # мутант видит будущее: тест на PIT его ловит


def test_series_of_g94_ignores_future_and_mutant_is_caught(monkeypatch):
    sp = replace(S.build(1, "G94"), kls=("KL0",))
    a, b = synth(), synth(bump=("A", 2019, 30.0))
    fa, fb = C.forecast(a, sp, "dev"), C.forecast(b, sp, "dev")
    assert early_equal(fa, fb, 2018)  # до 2019 прогнозы одинаковы
    monkeypatch.setattr(C, "ewma_rv", mutant(C.ewma_rv, "adjust=True).mean()", "adjust=True).mean().shift(-1).fillna(x.iloc[-1])"))  # EWMA дня t + 1 (последний день — свой)
    assert not early_equal(C.forecast(a, sp, "dev"), C.forecast(b, sp, "dev"), 2018)


# ---- блок RV ----
def test_blocks_known_answer_columns_and_control():
    p = synth(n=300)
    d, w, m = feat.rv_block(p, "d0")
    L = feat.lg(np.column_stack([d, w, m]))
    ok = np.isfinite(np.column_stack([d, w, m])).all(axis=1)
    X1, o1 = C.x_of(p, S.base_spec(5))  # E1: d, w + m, J
    X2, _ = C.x_of(p, S.build(5, "E2"))  # E2: d + w + m, J
    Xc, _ = C.x_of(p, S.build(5, S.CONTROL))  # без J
    Jc = feat.lg(p[feat.JB].to_numpy())[:, 0]
    assert np.array_equal(o1, ok) and X1.shape[1] == 3 and X2.shape[1] == 2 and Xc.shape[1] == 2
    assert np.array_equal(X1[ok, 0], L[ok, 0]) and np.array_equal(X1[ok, 1], L[ok, 1] + L[ok, 2]) and np.array_equal(X1[ok, 2], Jc[ok])
    assert np.array_equal(X2[ok, 0], L[ok, 0] + L[ok, 1] + L[ok, 2]) and np.array_equal(X2[ok, 1], Jc[ok])
    assert np.array_equal(Xc[ok], X1[ok][:, :2])
    assert not np.array_equal(X2[ok, 0], np.log(np.exp(L[ok, 0]) + np.exp(L[ok, 1]) + np.exp(L[ok, 2])))  # сумма логарифмов, не логарифм суммы


def test_ewma_block_same_training_mask_as_base():
    p = synth(n=300)
    _, ok_base = C.x_of(p, S.base_spec(5))
    X, ok = C.x_of(p, S.build(5, "G94"))
    assert np.array_equal(ok, ok_base) and X.shape[1] == 2 and np.isfinite(X[ok]).all()


# ---- группы свободных членов ----
def test_groups_known_answer_sizes_labels_and_ties():
    t = np.array([c for c in "ABCDEFGHIJKLMNOPQ" for _ in range(2)])
    means = {c: v for c, v in zip("ABCDEFGHIJKLMNOPQ", [5, 3, 9, 1, 7, 2, 8, 4, 6, 0, 17, 16, 15, 14, 13, 12, 11])}
    yl = np.array([means[c] for c in t], float)
    g6 = C.groups(t, yl, 6)
    sizes = sorted(pd.Series(g6).value_counts().tolist(), reverse=True)
    assert sizes == [3, 3, 3, 3, 3, 2] and set(g6) == set("ABCDEFGHIJKLMNOPQ")
    lowest = [c for c, v in sorted(means.items(), key=lambda kv: kv[1])][:3]  # J (0), D (1), F (2) — нижние три по уровню
    assert {g6[c] for c in lowest} == {min(lowest)} and min(lowest) == "D"  # метка — первая по алфавиту бумага группы
    assert len(set(C.groups(t, yl, 3).values())) == 3 and sorted(pd.Series(C.groups(t, yl, 3)).value_counts().tolist()) == [5, 6, 6]
    g17 = C.groups(t, yl, 17)
    assert g17 == {c: c for c in "ABCDEFGHIJKLMNOPQ"}  # k = числу бумаг: группа = бумага
    assert C.groups(t, yl, 40) == g17  # больше групп, чем бумаг — тоже бумага
    tie = C.groups(np.array(["B", "B", "A", "A"]), np.array([1.0, 1.0, 1.0, 1.0]), 2)
    assert tie == {"A": "A", "B": "B"}  # равные уровни — порядок по имени


def test_labels_unseen_ticker_goes_to_pool_and_pool_het_keeps_tickers():
    tk = np.array(["A", "A", "B", "B", "C"])
    tr = np.array([0, 1, 2, 3])  # C вне обучения
    yt = np.array([1.0, 1.0, 5.0, 5.0])
    lab = C._labels(replace(S.base_spec(5), het="grp", ng=1), tk, tr, yt)
    assert list(lab) == ["A", "A", "A", "A", "?"]
    assert np.array_equal(C._labels(S.base_spec(5), tk, tr, yt), tk)


def test_group_composition_uses_training_pairs_only_and_mutant_all_pairs_is_caught(monkeypatch):
    """Рейтинг уровней бумаги A после 2019 меняется (RV × 30); до 2019 прогнозы обязаны быть одинаковы: состав групп — по обучающим парам якоря."""
    sp = replace(S.base_spec(5), kls=("KL0",), het="grp", ng=2)
    a, b = synth(), synth(bump=("A", 2019, 30.0))
    assert early_equal(C.forecast(a, sp, "dev"), C.forecast(b, sp, "dev"), 2018)
    bad = mutant(C._model, "lab = _labels(sp, tk, tr, yt)", "lab = _labels(sp, tk, pr.index.to_numpy(), np.log(pr['y'].to_numpy() + 1e-10))")  # группы по всей выборке пар
    monkeypatch.setattr(C, "_model", bad)
    assert not early_equal(C.forecast(a, sp, "dev"), C.forecast(b, sp, "dev"), 2018)


# ---- вложение по остаточной сумме квадратов обучения ----
def train_rss(p: pd.DataFrame, sp: S.Spec, a: int) -> float:
    cfg = engine.cfg_full({"timing": "d0", "jump": "none", "het": "fe" if sp.het == "grp" else sp.het})
    X, ok = C.x_of(p, sp)
    pr, tk = data.pairs(p, sp.h), p["ticker"].to_numpy()
    mod, lab, _, _ = C._model(pr, X, ok, tk, cfg, a, sp)
    st = wf.split(pr, a, 0, cfg["rule"], cfg["freq"], cfg["window"], 0)
    tr, _ = engine._train_idx(cfg, st, pr, None, a)
    tr = tr[ok[tr]]
    yt = np.log(pr.loc[tr, "y"].to_numpy() + 1e-10)
    return float(((yt - fit.predict(mod, X[tr], lab[tr])) ** 2).sum())


def test_training_rss_is_monotone_under_constraints():
    p = synth()
    base = replace(S.base_spec(5), kls=("KL0",))
    r_e1, r_e2 = train_rss(p, base, 2019), train_rss(p, replace(base, rv="dwm_sum"), 2019)
    assert r_e1 <= r_e2 + 1e-9  # E2 — частный случай E1 (β_d = β_wm): ограничение не снижает RSS
    r17, r4, r2 = (train_rss(p, replace(base, het="grp", ng=g), 2019) for g in (8, 4, 2))
    r_fe = train_rss(p, base, 2019)
    assert r17 == r_fe and r_fe <= r4 + 1e-9 <= r2 + 2e-9  # 8 групп = 8 бумаг; сливать группы — не снижать RSS
    assert r2 > r_fe  # на синтетике с разными уровнями объединение что-то стоит


def test_k1_with_individual_intercepts_is_refused():
    with pytest.raises(ValueError):
        C.forecast(synth(n=300), replace(S.base_spec(5), sig=True), "dev")
