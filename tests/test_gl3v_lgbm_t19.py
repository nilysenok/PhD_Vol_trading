"""Лист В9-T19: границы теста 2019, заморозка параметров, мутанты. Синтетика в tmp_path, сети и реальных данных нет."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.kal import pit
from models_v2.gl3v.lgbm_h22a import layers as Ly
from models_v2.gl3v.lgbm_t19 import calib, cut, h1, h5, h22, score

SP = {"split": "P", "esy": 1, "hp": {}}
SP2 = {"split": "P", "esy": 2, "hp": {}}


def _pairs(n_tick: int = 2) -> pd.DataFrame:
    d = pd.bdate_range("2014-01-01", "2019-12-30")
    out = []
    for k in range(n_tick):
        out.append(pd.DataFrame({"ticker": f"T{k}", "date": d, "tp": list(d[1:]) + [pd.NaT], "y": 1.0}))
    return pd.concat(out, ignore_index=True).dropna(subset=["tp"]).reset_index(drop=True)


# ---- границы чтения -------------------------------------------------------------------------------------------------------------------------------------------
def test_check_max_refuses_late_row():
    cut.check_max(pd.DataFrame({"date": [pd.Timestamp("2019-12-30")]}))
    with pytest.raises(cut.CutError):
        cut.check_max(pd.DataFrame({"date": [pd.Timestamp("2019-12-31")]}))


def test_read_dated_predicate_and_refusal(tmp_path):
    d = pd.date_range("2019-12-25", "2020-01-10")
    p = tmp_path / "x.parquet"
    pd.DataFrame({"date": d, "ticker": "A", "f": 1.0}).to_parquet(p)
    log: list = []
    got = cut.read_dated(p, ["date", "f"], log=log)
    assert got["date"].max() == pd.Timestamp("2019-12-30") and log[0]["max_date"] == "2019-12-30"
    assert cut.reads_problems(log) == []
    with pytest.raises(cut.CutError):
        cut.read_dated(p, ["date", "f"], until=pd.Timestamp("2020-01-02"))
    assert cut.reads_problems([{"file": "z", "until": "2020-01-02"}]) and cut.reads_problems([("z", "2022-01-01")]) and cut.reads_problems([{"file": "z", "max_date": "2020-01-03"}])


# ---- заморозка слоёв (h22): пары 2019 года не входят в оценку параметра ----------------------------------------------------------------------------------------
def _layer_frame():
    d = pd.date_range("2018-01-01", periods=500)
    y = np.where(d.year == 2018, 1.0, np.exp(3.0))  # 2018: оптимален сдвиг 0; 2019: оптимален сдвиг 3
    return d.to_numpy("datetime64[ns]"), (d + pd.Timedelta(days=1)).to_numpy("datetime64[ns]"), y


def test_frozen_pairs_equal_value_at_dstar_and_mutant_caught():
    date, tp, y = _layer_frame()
    make, grid = (lambda v: np.ones(len(y)) * np.exp(v)), (0.0, 3.0)
    live = Ly.pit(Ly.Pairs(date, tp, y), make, grid)  # мутант: пары 2019 года входят по мере закрытия
    frozen = Ly.pit(calib.frozen_pairs(date, tp, y), make, grid)
    m19 = pd.DatetimeIndex(date).year == 2019
    at_dstar = live[np.flatnonzero(pd.DatetimeIndex(date) == cut.D_STAR)[0]]
    assert (frozen[m19] == at_dstar).all() and at_dstar == 0.0
    assert (live[m19] == 3.0).any(), "мутант (без заморозки) обязан выбрать параметр по парам 2019 года"
    assert (frozen[~m19] == live[~m19]).all()


def test_freeze_matrix_holds_row_of_dstar():
    du = pd.date_range("2018-12-20", periods=30).to_numpy("datetime64[ns]")
    M = np.random.default_rng(1).normal(size=(30, 8))
    F = calib.freeze_matrix(M, du)
    k = int(np.searchsorted(du, np.datetime64(cut.D_STAR, "ns"), side="right")) - 1
    assert (F[:k + 1] == M[:k + 1]).all() and (F[k + 1:] == M[k]).all() and not (M[k + 1:] == M[k]).all()
    with pytest.raises(ValueError):
        calib.freeze_matrix(M, pd.date_range("2019-02-01", periods=30).to_numpy("datetime64[ns]"))


# ---- КЛ1 (h5): множитель на 2018-12-31 по парам t⁺ ≤ 2018-12-31 --------------------------------------------------------------------------------------------------
def _series():
    d = pd.bdate_range("2017-01-02", "2019-06-28")
    g = np.random.default_rng(3)
    s = np.where(d.year == 2019, 1.2, 0.3)
    f = np.exp(g.normal(0, 1, len(d)) * s)
    return pd.DataFrame({"date": d, "ticker": "A", "rv": 1.0, "f": f, "tp": list(d[1:]) + [pd.NaT]}).dropna(subset=["tp"]).reset_index(drop=True)


def test_frozen_factor_matches_pit_value_at_dstar_and_refuses_2019_pair():
    df = _series()
    live = pit.factor(df, "KL1")
    row = np.flatnonzero(df["date"] == cut.D_STAR)[0]
    assert calib.frozen_factor(df[df["date"] <= cut.D_STAR]) == pytest.approx(live[row], rel=0, abs=0)
    assert live[-1] != pytest.approx(live[row]), "PIT-множитель внутри 2019 года меняется: пары 2019 года влияют"
    with pytest.raises(ValueError):
        calib.frozen_factor(df)  # мутант: пара 2019 года в пуле оценки


def test_apply_frozen_scales():
    df = pd.DataFrame({"f": [1.0, 2.0]})
    assert (calib.apply_frozen(df, 1.5)["f"] == [1.5, 3.0]).all()


# ---- протокол h1: обучение ≤ 2017, остановка по 2018, финальная (а) ≤ 2018 --------------------------------------------------------------------------------------
def test_h1_protocol_ok_on_clean_split():
    assert h1.protocol_problems(_pairs(), SP) == []


_REAL_SPLIT = h1.eng.make_split  # до подмены monkeypatch


def _fake_split(pr, fit=None, es=None, ref=None, test=None):
    f0, e0, t0, r0 = _REAL_SPLIT(pr, 2019, SP)
    return (f0 if fit is None else fit, e0 if es is None else es, t0 if test is None else test, r0 if ref is None else ref)


def test_mutant_es_block_with_2019_pairs(monkeypatch):
    pr = _pairs()
    bad_es = pr.index[(pr["date"].dt.year >= 2018)].to_numpy()  # блок остановки заходит в 2019
    monkeypatch.setattr(h1.eng, "make_split", lambda p, Y, sp: _fake_split(p, es=bad_es))
    assert any("блок остановки" in b for b in h1.protocol_problems(pr, SP))


def test_mutant_fit_with_2018_pairs(monkeypatch):
    pr = _pairs()
    bad_fit = pr.index[pr["tp"] <= pd.Timestamp("2018-12-31")].to_numpy()
    monkeypatch.setattr(h1.eng, "make_split", lambda p, Y, sp: _fake_split(p, fit=bad_fit))
    assert any("обучение первой модели" in b for b in h1.protocol_problems(pr, SP))


def test_mutant_final_with_2019_pairs(monkeypatch):
    pr = _pairs()
    bad_ref = pr.index[pr["date"] <= pd.Timestamp("2019-03-01")].to_numpy()
    monkeypatch.setattr(h1.eng, "make_split", lambda p, Y, sp: _fake_split(p, ref=bad_ref))
    assert any("финальная модель" in b for b in h1.protocol_problems(pr, SP))


def test_variant_b_training_must_not_include_2018():
    from models_v2.gl3v.t3 import eng
    pr = _pairs()
    fit, _, _, _ = eng.make_split(pr, 2019, SP)
    assert h1.b_problems(pr, fit, 2019) == []
    mutant = pr.index[pr["tp"] <= pd.Timestamp("2018-12-31")].to_numpy()  # (б) дообучен на 2018
    assert h1.b_problems(pr, mutant, 2019)


def test_k1p_es_block_must_not_contain_2019():
    ok = pd.DataFrame({"date": pd.to_datetime(["2017-12-29", "2018-12-28"])})
    assert h1.k1p_problems(ok) == []
    assert h1.k1p_problems(pd.DataFrame({"date": pd.to_datetime(["2018-12-28", "2019-03-01"])}))


# ---- h5 и h22: обучение только по t⁺ ≤ 2017-12-31 ------------------------------------------------------------------------------------------------------------
def test_h5_anchor_problems_clean_and_mutant(monkeypatch):
    pr = _pairs()
    assert h5.anchor_problems(pr, SP2, 2019) == []
    mutant = pr.index[pr["tp"] <= pd.Timestamp("2018-12-31")].to_numpy()
    monkeypatch.setattr(h5.eng, "make_split", lambda p, Y, sp: (mutant, mutant[:5], mutant[:5], mutant))
    assert h5.anchor_problems(pr, SP2, 2019)


def test_h22_fit_problems_clean_and_mutant(monkeypatch):
    pr = _pairs()
    assert h22.fit_problems(pr) == []
    from models_v2.gl3v.t3 import eng
    mutant = pr.index[pr["tp"] <= pd.Timestamp("2018-12-31")].to_numpy()
    monkeypatch.setattr(eng, "make_split", lambda p, Y, sp: (mutant, mutant[:5], mutant[:5], mutant))
    assert h22.fit_problems(pr)


# ---- оценка: известный ответ, пустая лента, нулевой объём, знак -------------------------------------------------------------------------------------------------
def _frame(f_mult: float, n: int = 20, tickers: int = 17) -> pd.DataFrame:
    d = pd.bdate_range("2019-01-09", periods=n)
    return pd.concat([pd.DataFrame({"date": d, "ticker": f"T{k}", "rv": 1.0, "f": f_mult}) for k in range(tickers)], ignore_index=True)


def test_score_known_answer():
    L = score.loss_rows(_frame(2.0))
    v, pool, n, by = score.m17(L)
    assert v == pytest.approx(0.5 - np.log(0.5) - 1.0) and pool == pytest.approx(v) and n == 17 * 20 and len(by) == 17
    assert score.m17(score.loss_rows(_frame(1.0)))[0] == pytest.approx(0.0, abs=1e-15)


def test_score_seeds_average_losses_not_forecasts():
    a, b = _frame(0.5), _frame(2.0)
    v = score.m17(score.loss_rows([a, b]))[0]
    q = lambda f: 1 / f - np.log(1 / f) - 1  # noqa: E731
    assert v == pytest.approx((q(0.5) + q(2.0)) / 2)


def test_score_refuses_empty_and_wrong_ticker_count():
    with pytest.raises(Exception):
        score.m17(score.loss_rows(_frame(1.0).iloc[0:0]))
    with pytest.raises(ValueError):
        score.m17(score.loss_rows(_frame(1.0, tickers=16)))


def test_score_zero_rv_rows_excluded_not_nan():
    df = _frame(1.0)
    df.loc[df.index[:5], "rv"] = 0.0
    assert np.isfinite(score.m17(score.loss_rows(df))[0])


def test_vs_goal_sign_owner_convention():
    assert score.vs_goal_pct(0.27, 0.30) == pytest.approx(-10.0) and score.vs_goal_pct(0.33, 0.30) == pytest.approx(10.0)


def test_goal_sign_and_bars():
    assert score.to_goal_pct(0.27, 0.30) == pytest.approx(10.0) and score.to_goal_pct(0.33, 0.30) == pytest.approx(-10.0)
    assert score.bar(0.4, "5") == pytest.approx(0.42) and score.bar(0.4, "2") == pytest.approx(0.408) and score.bar(0.4, "0") == 0.4
