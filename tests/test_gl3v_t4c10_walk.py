"""Р7-K10, K10-2: годовой проход `walk10` — PIT (прошлое не видит будущего), блоки без утечки (T ∩ V = ∅, эмбарго h), правило выбора, вложение g ≡ 0 и мутации (в памяти, monkeypatch).
Синтетика: 4 бумаги × сессии 2016–2020, цель с известной зависимостью от признака. Боевых данных и реестра не касается."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c10 import form10 as F, walk10 as WK
from models_v2.gl3v.t4c7 import walk as W


def synth(h=1, nt=4, seed=5, signal=0.6):
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2016-01-04", "2020-12-31")
    n = len(cal)
    parts = []
    for t in range(nt):
        x = rng.normal(size=(n - h, 2))
        off = -8.0 + 0.2 * t + 0.1 * rng.normal(size=n - h)
        y = np.exp(off + signal * x[:, 0]) * rng.gamma(20.0, 1 / 20.0, n - h)
        parts.append(dict(d=cal[: n - h].to_numpy(), tp=cal[h:].to_numpy(), tk=np.full(n - h, t), y=y, off=off, X=x))
    c = {k: np.concatenate([p[k] for p in parts]) for k in ("d", "tp", "tk", "y", "off")} | {"X": np.vstack([p["X"] for p in parts])}
    o = np.lexsort((c["d"], c["tk"]))
    return {k: v[o] for k, v in c.items()}


def run(s, h=1, kind="lin", **kw):
    return WK.walk_g(s["d"], s["tp"], s["tk"], s["y"], s["off"], s["X"], h, kind, range(2016, 2021), **kw)


def test_signal_found_and_point_chosen():
    s = synth()
    eta, sn = run(s)
    assert np.isfinite(eta).all()                                       # предупреждения matmul на macOS (Accelerate) ложные: ряд конечен
    assert [x["active"] for x in sn] == [False, True, True, True, True]
    assert all(x["point"] > 0 for x in sn[1:]), [x["point"] for x in sn]
    assert W.m17(s["y"], eta, s["tk"]) < W.m17(s["y"], s["off"], s["tk"]) - 0.01
    k = (s["d"] >= np.datetime64("2016-01-01")) & (s["d"] < np.datetime64("2017-01-01"))
    assert np.array_equal(eta[k], s["off"][k])                         # год без пула: g ≡ 0 побитно


def test_noise_gives_nesting_off_support_bitwise():
    s = synth(signal=0.0, seed=9)
    eta, sn = run(s)
    off_years = [x["year"] for x in sn if x["point"] == 0]
    assert off_years, "на чистом шуме хотя бы один год обязан остаться на g ≡ 0"
    for y in off_years:
        k = (s["d"] >= np.datetime64(f"{y}-01-01")) & (s["d"] < np.datetime64(f"{y + 1}-01-01"))
        assert np.array_equal(eta[k], s["off"][k])


def future_independent(s=None, years=(2018,)):
    s = synth() if s is None else s
    base, _ = run(s)
    t = {k: v.copy() for k, v in s.items()}
    fut = s["d"] >= np.datetime64("2019-01-01")                         # пары с t⁺ ≥ 1.1.2019 недоступны году 2018 и ранее
    t["y"][fut] *= 3.0
    t["X"][fut] = -t["X"][fut]
    new, _ = run(t)
    k = (s["d"] >= np.datetime64("2018-01-01")) & (s["d"] < np.datetime64("2018-12-30"))
    return bool(np.array_equal(base[k], new[k]))


def test_future_does_not_change_past_years():
    assert future_independent()


def test_mutation_future_pool_caught(monkeypatch):
    assert future_independent()
    orig = W.closed
    monkeypatch.setattr(W, "closed", lambda tp, D: orig(tp, np.datetime64(D, "ns") + np.timedelta64(400, "D")))      # «закрыто + 400 дней»: пул видит будущее
    assert not future_independent()


def blocks_ok(h):
    """Свойство блоков: T ∩ V = ∅ и все t⁺ обучения раньше первой даты d валидационного блока (эмбарго h)."""
    s = synth(h=h)
    seen = []
    cur = W.blocks_of                                                   # на момент вызова — возможно, уже подменён мутантом

    def spy(d, tp, P, spec):
        out = cur(d, tp, P, spec)
        seen.extend((T, V, d, tp) for T, V in out)
        return out

    W.blocks_of = spy
    try:
        run(s, h=h)
    finally:
        W.blocks_of = cur
    assert seen
    return all(len(np.intersect1d(T, V)) == 0 and len(T) > 0 and tp[T].max() < d[V].min() for T, V, d, tp in seen)


@pytest.mark.parametrize("h", [1, 5, 22])
def test_blocks_have_embargo_h(h):
    assert blocks_ok(h)


def test_mutation_embargo_one_at_h5_caught(monkeypatch):
    assert blocks_ok(5)
    orig = W.RSpec
    monkeypatch.setattr(W, "RSpec", lambda embargo=None, **k: orig(embargo=1, **k))                 # «эмбарго 1 при h > 1»
    assert not blocks_ok(5)


def test_mutation_validation_in_training_caught(monkeypatch):
    assert blocks_ok(1)
    orig = W.blocks_of
    monkeypatch.setattr(W, "blocks_of", lambda d, tp, P, spec: [(P, V) for _, V in orig(d, tp, P, spec)])   # «утечка остатка ядра: блок и в обучении, и в оценке»
    assert not blocks_ok(1)


def test_decide_mean_known_answer_and_mutation(monkeypatch):
    keys = (10.0, 1.0, 0.1)
    G = {10.0: [-1.0, -1.0, 0.5], 1.0: [-2.0, -2.0, 1.0], 0.1: [1.0, 1.0, -9.0]}
    key, w = WK.decide_mean(G, keys)
    assert key == 1.0 and w == {10.0: 2, 1.0: 2, 0.1: 1}                  # допущены 10 и 1 (2 из 3); наибольший средний выигрыш — у 1
    assert WK.decide_mean({10.0: [1, 1, 1], 1.0: [1, 1, -1], 0.1: [-1, 1, 1]}, keys)[0] == 0.0     # допущенных нет — g ≡ 0
    assert WK.decide_mean({10.0: [-1, -1, -1], 1.0: [-1, -1, -1], 0.1: [0.5, 0.5, 0.5]}, keys)[0] == 10.0   # ничья по среднему — более сильное сжатие
    from models_v2.gl3v.common import proc_r as PR
    alt = PR.decide(G, "blocks", 2, keys)[0]
    assert alt != 1.0, "мутант «больше выигранных блоков, ничья — сильнее сжатие» обязан отличаться от правила карточки"


def test_gbm_walk_runs_and_nests():
    s = synth(signal=0.9, seed=11)
    eta, sn = run(s, kind="gbm")
    assert all(x["point"] in (0.0, 50.0, 100.0, 200.0, 400.0) for x in sn)
    assert np.isfinite(eta).all()
    k = s["d"] < np.datetime64("2017-01-01")
    assert np.array_equal(eta[k], s["off"][k])


def test_grids_declared():
    assert F.LAMS == (10.0, 1.0, 1e-1, 1e-2, 1e-3) and F.TREES == (50, 100, 200, 400) and WK.MIN_DATES == 200
