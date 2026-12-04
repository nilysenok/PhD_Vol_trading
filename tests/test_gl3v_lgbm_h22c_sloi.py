"""Лист В5-H22C: слои потолка (H22-8) и календаря (H22-9) на массивах — известный ответ, вложение, сохранение относительной части, PIT против прямого перебора,
мутант «d ≤ D вместо t⁺ ≤ D». Файлов не пишет. Мутанты печатают MUTANT-CAUGHT (видно при `pytest -rA`)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import layers as Ly
from models_v2.gl3v.lgbm_h22c import sloi

N_T, ND, H = 17, 220, 22
LEV = -8.0  # уровень, к которому относится потолок


def world(shift_at: int | None = None, drop: float = 0.0) -> dict:
    """Строки дата-мажорно; рыночная часть цели = LEV + ln 2 (до shift_at по номеру цели), далее LEV + ln 2 − drop; прогноз — LEV + ln 4 (потолок β = 2 снимает ровно излишек до падения)."""
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2016-01-04", periods=ND + H).to_numpy("datetime64[ns]")
    ni = ND
    date, tp = np.repeat(dates[:ni], N_T), np.repeat(dates[H:], N_T)
    rel = np.tile(rng.normal(0, 0.3, N_T) - 0.0, ni)
    rel -= np.repeat(rel.reshape(ni, N_T).mean(1), N_T)
    tgt = np.full(ni, LEV + np.log(2.0))
    if shift_at is not None:
        tgt[shift_at - H:] -= drop  # номер цели t⁺ = индекс даты + H
    lt = np.repeat(tgt, N_T) + rel
    rv, f = np.exp(lt), np.exp(LEV + np.log(4.0) + rel)  # прогноз не знает падения цели
    dt = Ly.Dates(date)
    return {"date": date, "tp": tp, "rv": rv, "f": f, "rel": rel, "dt": dt, "pr": sloi.pairs(date, tp, rv), "lev": np.full(len(date), LEV), "on": np.ones(len(date), bool)}


def cap_pit(W, pr=None):
    return sloi.cap_pit(pr or W["pr"], W["f"], W["dt"].codes, W["dt"].k, W["on"], W["lev"])


def test_cap_known_answer_market_part_is_min_of_forecast_and_cap_relative_part_unchanged():
    W = world()
    out = sloi.cap(W["f"], W["dt"].codes, W["dt"].k, W["on"], W["lev"], 1.5)
    mk = lambda v: sloi.mean_by_date(W["dt"].codes, W["dt"].k, np.log(v))  # noqa: E731
    assert np.allclose(mk(out), np.minimum(mk(W["f"]), np.log(1.5) + LEV), rtol=0, atol=1e-12)
    rel = lambda v: np.log(v) - mk(v)  # noqa: E731
    assert np.abs(rel(out) - rel(W["f"])).max() <= 1e-12  # относительная часть не меняется
    off = np.zeros(len(out), bool)
    assert np.array_equal(sloi.cap(W["f"], W["dt"].codes, W["dt"].k, off, W["lev"], 1.5), W["f"])  # режима нет — вход побитно


def test_cap_beta_inf_and_unknown_level_give_input_bitwise():
    W = world()
    a = sloi.cap(W["f"], W["dt"].codes, W["dt"].k, W["on"], W["lev"], np.inf)
    b = sloi.cap(W["f"], W["dt"].codes, W["dt"].k, W["on"], np.full(len(W["f"]), np.nan), 1.25)  # уровень не определён — слой выключен, подстановок нет
    assert np.array_equal(a, W["f"]) and np.array_equal(b, W["f"])


def test_cap_pit_picks_beta_two_after_sixty_closed_pairs_and_is_off_before():
    W = world()
    out, beta = cap_pit(W)
    late, early = W["pr"].n >= sloi.MINP, W["pr"].n < sloi.MINP
    assert early.any() and late.any()
    assert np.isinf(beta[early]).all() and np.array_equal(out[early], W["f"][early])
    assert (beta[late] == 2.0).all()
    assert np.allclose(out[late], W["rv"][late], rtol=1e-9)  # цель = прогноз после потолка


def brute_beta(W) -> np.ndarray:
    """Независимый перебор: для каждой строки — β с минимальной суммой QLIKE по строкам с t⁺ ≤ d (явное сравнение дат), ничья — меньший номер сетки."""
    out = np.full(len(W["f"]), np.inf)
    dts = np.unique(W["date"])
    for d in dts:
        m = W["date"] == d
        closed = W["tp"] <= d
        if closed.sum() < sloi.MINP:
            continue
        sc = []
        for b in sloi.GB:
            o = sloi.cap(W["f"], W["dt"].codes, W["dt"].k, W["on"], W["lev"], b)
            r = W["rv"][closed] / o[closed]
            sc.append(float((r - np.log(r) - 1).sum()))
        out[m] = sloi.GB[int(np.argmin(sc))]
    return out


def test_cap_pit_equals_brute_force_on_closed_pairs_and_mutant_d_le_D_is_caught(monkeypatch):
    W = world(shift_at=110, drop=3.0)  # с даты цели 110 рынок падает на 3: оптимальный β меняется во времени
    beta = cap_pit(W)[1]
    assert np.array_equal(beta, brute_beta(W)) and len(np.unique(beta)) >= 3
    with monkeypatch.context() as m:  # мутант: пара закрыта по дате d (d ≤ D) вместо даты цели (t⁺ ≤ D)
        m.setattr(sloi, "pairs", lambda date, tp, y: Ly.Pairs(date, date, y))
        Wm = dict(W, pr=sloi.pairs(W["date"], W["tp"], W["rv"]))
        mut = cap_pit(Wm)[1]
        assert not np.array_equal(mut, beta) and not np.array_equal(mut, brute_beta(W))
    print("MUTANT-CAUGHT: d ≤ D вместо t⁺ ≤ D (выбор β)")


def test_calendar_known_answer_gamma_zero_bitwise_and_pit_gamma_one():
    W = world()
    coef = np.repeat(np.random.default_rng(5).normal(0, 0.2, ND), N_T)
    assert np.array_equal(sloi.calendar(W["f"], coef, 0.0), W["f"])
    assert np.array_equal(sloi.calendar(W["f"], np.zeros_like(coef), 1.0), W["f"])  # коэффициент 0 (категория неизвестна) — вход побитно
    pr = sloi.pairs(W["date"], W["tp"], W["f"] * np.exp(coef))  # цель = прогноз × exp(коэффициент): верная доля γ = 1
    out, gam = sloi.calendar_pit(pr, W["f"], coef)
    late, early = pr.n >= sloi.MINP, pr.n < sloi.MINP
    assert (gam[late] == 1.0).all() and (gam[early] == 0.0).all()
    assert np.array_equal(out[early], W["f"][early]) and np.allclose(out[late], W["f"][late] * np.exp(coef[late]), rtol=1e-12)


def test_calendar_pit_equals_brute_force_over_closed_pairs():
    W = world()
    rng = np.random.default_rng(8)
    coef = np.repeat(rng.normal(0, 0.3, ND), N_T)
    y = W["f"] * np.exp(0.5 * coef + 0.05 * rng.normal(size=len(coef)))
    pr = sloi.pairs(W["date"], W["tp"], y)
    gam = sloi.calendar_pit(pr, W["f"], coef)[1]
    for d in np.unique(W["date"])[::7]:
        closed = W["tp"] <= d
        if closed.sum() < sloi.MINP:
            continue
        sc = [float(((y[closed] / (W["f"][closed] * np.exp(g * coef[closed]))) - np.log(y[closed] / (W["f"][closed] * np.exp(g * coef[closed]))) - 1).sum()) for g in sloi.GG]
        assert (gam[W["date"] == d] == sloi.GG[int(np.argmin(sc))]).all()
