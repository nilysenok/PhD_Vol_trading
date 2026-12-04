"""Лист В2-H22A: слои «срез» и «пол» — известный ответ, вложение, сохранение рыночной части, PIT против прямого перебора, мутант «d ≤ D вместо t⁺ ≤ D».

Мутанты печатают строку MUTANT-CAUGHT (видна при `pytest -rA`). Файлов не пишут.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq
from models_v2.gl3v.lgbm_h22a import layers as Ly

N_T = 17


def arrays(nd: int = 160, seed: int = 0, h: int = 22) -> dict:
    """Строки дата-мажорно: 17 бумаг × nd−h дат; tp = дата на h сессий позже; rv — цель (constant по бумаге + шум)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2016-01-04", periods=nd).to_numpy("datetime64[ns]")
    ni = nd - h
    date, tp = np.repeat(dates[:ni], N_T), np.repeat(dates[h:], N_T)
    c = np.exp(rng.normal(-8, 0.4, N_T))
    rv = np.tile(c, ni) * np.exp(0.2 * rng.normal(size=ni * N_T))
    f = np.tile(c, ni) * np.exp(-0.4 + 0.3 * rng.normal(size=ni * N_T))
    return {"date": date, "tp": tp, "c": np.tile(c, ni), "rv": rv, "f": f, "dt": Ly.Dates(date), "pr": Ly.Pairs(date, tp, rv)}


def test_floor_known_answer_kappa_one_and_off_before_sixty_pairs():
    A = arrays()
    A["pr"] = Ly.Pairs(A["date"], A["tp"], A["c"])  # цель = якорь
    f = 0.5 * A["c"]
    out, k = Ly.floor_pit(A["pr"], f, A["c"])
    late, early = A["pr"].n >= Ly.MINP, A["pr"].n < Ly.MINP
    assert early.any() and late.any()
    assert np.array_equal(out[early], f[early]) and (k[early] == 0).all()  # до 60 пар слой выключен
    assert (k[late] == 1.0).all() and np.allclose(out[late], A["c"][late], rtol=1e-12)


def test_slice_known_answer_w_one_gives_anchor_level():
    A = arrays()
    ni = len(A["date"]) // N_T
    eta = np.linspace(-1, 1, N_T) - np.linspace(-1, 1, N_T).mean()
    sgn = np.where(np.random.default_rng(1).random(ni) < 0.5, -1.0, 1.0)
    lc = np.log(A["c"])
    f = np.exp(lc[:N_T].mean() + (sgn[:, None] * eta[None, :]).ravel())  # рынок верный, отн. часть — чистый шум с нулевой суммой
    A["pr"] = Ly.Pairs(A["date"], A["tp"], A["c"])
    out, w = Ly.slice_pit(A["pr"], A["dt"], f, lc)
    late, early = A["pr"].n >= Ly.MINP, A["pr"].n < Ly.MINP
    assert np.array_equal(out[early], f[early])
    assert (w[late] == 1.0).all() and np.allclose(out[late], A["c"][late], rtol=1e-12)


def test_nesting_bitwise_and_early_rows_equal_input():
    A = arrays(seed=3)
    la, g = np.log(A["c"]) + 0.1, A["c"]
    assert np.array_equal(Ly.xs(A["f"], la, 0.0, A["dt"]), A["f"]) and np.array_equal(Ly.floor(A["f"], 0.0, g), A["f"])
    r = Ly.three_stages(A["pr"], A["dt"], A["f"], la, g)
    early = A["pr"].n < Ly.MINP
    assert all(np.array_equal(r[k][early], A["f"][early]) for k in ("S1", "S2", "S3"))


def test_market_part_preserved_and_dates_with_few_anchors_untouched():
    A = arrays(seed=4)
    rng = np.random.default_rng(5)
    la = np.log(A["c"]) + 0.2 * rng.normal(size=len(A["f"]))
    nd = len(A["date"]) // N_T
    few = rng.choice(nd, 10, replace=False)
    for d in few:  # на этих датах якорь есть только у 11 бумаг из 17
        la[d * N_T + rng.choice(N_T, 6, replace=False)] = np.nan
    w = np.repeat(rng.random(nd), N_T)
    out = Ly.xs(A["f"], la, w, A["dt"])
    m = lambda x: np.bincount(A["dt"].codes, weights=np.log(x), minlength=A["dt"].k) / N_T  # noqa: E731
    assert np.abs(m(out) - m(A["f"])).max() <= 1e-12
    rows = np.isin(np.arange(len(A["f"])) // N_T, few)
    assert np.array_equal(out[rows], A["f"][rows]) and not np.array_equal(out[~rows], A["f"][~rows])


def test_pit_equals_bruteforce_loop():
    A = arrays(seed=7)
    la = np.log(A["c"]) + 0.1 * np.random.default_rng(8).normal(size=len(A["f"]))
    w = Ly.pit(A["pr"], lambda v: Ly.xs(A["f"], la, v, A["dt"]), Ly.GW)
    for i in np.random.default_rng(9).choice(len(A["f"]), 25, replace=False):
        closed = [j for j in range(len(A["f"])) if A["tp"][j] <= A["date"][i]]
        if len(closed) < Ly.MINP:
            assert w[i] == 0.0
            continue
        sums = [sum(float(evalq.qlike(A["rv"][j], Ly.xs(A["f"], la, v, A["dt"])[j])) for j in closed) for v in Ly.GW]
        assert w[i] == Ly.GW[int(np.argmin(sums))]


def test_tie_between_grid_values_takes_the_smaller_one():
    A = arrays(seed=13)
    late = A["pr"].n >= Ly.MINP
    out, _ = Ly.slice_pit(A["pr"], A["dt"], A["f"], np.log(A["f"]))  # якорь = ln f: срез не меняет ряд при любом w (до шума в последнем бите exp∘ln)
    assert np.allclose(out, A["f"], rtol=1e-12, atol=0)
    assert (Ly.floor_pit(A["pr"], A["f"], np.zeros_like(A["f"]))[1] == 0.0).all()  # пол с нулевым якорем не действует: потери равны точно, берётся κ = 0


def _closed_by_date(date, tp):  # мутант «d ≤ D вместо t⁺ ≤ D»: пара считается закрытой по дате наблюдения
    o = np.argsort(date, kind="stable")
    return o, np.searchsorted(date[o], date, side="right")


def _outputs(A: dict, y: np.ndarray) -> dict:
    pr = Ly.Pairs(A["date"], A["tp"], y)
    return Ly.three_stages(pr, A["dt"], A["f"], np.log(A["c"]), A["c"])


def _future_change_visible(A: dict) -> bool:
    """Портим цель пар с t⁺ > d0: выходы строк с датой ≤ d0 обязаны остаться прежними побитно; True — изменились (утечка)."""
    d0 = A["date"][len(A["date"]) // 2]
    bad = np.where(A["tp"] > d0, A["rv"] * 9.0, A["rv"])
    a, b = _outputs(A, A["rv"]), _outputs(A, bad)
    rows = A["date"] <= d0
    return any(not np.array_equal(a[k][rows], b[k][rows]) for k in ("S1", "S2", "S3"))


def test_pit_ignores_pairs_not_yet_closed_and_mutant_by_date_is_caught(monkeypatch):
    A = arrays(seed=11, nd=200)
    assert not _future_change_visible(A)
    monkeypatch.setattr(Ly, "closed_index", _closed_by_date)
    assert _future_change_visible(A)
    print("MUTANT-CAUGHT: d≤D вместо t⁺≤D в выборе w, κ (слои)")
