"""T1 цикл 4 (лист Р3-T1H): признаки H1/H3, контроли со сдвигом только добавленного блока, сильный контроль HAR-C (ADD1). Реальная dev-панель, без сети.
Подложенные ошибки (mutations.md № 8, 142, 164, 219 е) собраны внутри тестов: каждая обязана быть поймана тем же свойством, что проверяет честный путь."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t1 import engine, feat
from models_v2.gl3v.t1c3b import ad_engine, cb_feat
from models_v2.gl3v.t1c4 import c4_feat, c4_spec as S


@pytest.fixture(scope="module")
def p():
    return engine.panel("dev")


def _tamper(p: pd.DataFrame, day: str) -> pd.DataFrame:
    """Копия панели, где RV строго после `day` заменён (будущее относительно day)."""
    q = p.copy()
    q.loc[q["date"] > pd.Timestamp(day), "rv"] = q.loc[q["date"] > pd.Timestamp(day), "rv"] * 7.0 + 1e-3
    return q


def test_market_block_ignores_future(p):
    B0, _ = c4_feat.market_block(p)
    B1, _ = c4_feat.market_block(_tamper(p, "2019-06-28"))
    cut = (p["date"] <= pd.Timestamp("2019-06-28")).to_numpy()
    assert np.array_equal(B0[cut], B1[cut])
    assert not np.array_equal(B0[~cut], B1[~cut])


def test_market_block_mutation_with_lead_is_caught(p):
    """Мутант: рыночный ряд взят с днём t + 1 (shift(-1)) — проверка «будущее не влияет» обязана упасть."""
    def lead(q):
        rv = feat.rv_pos(q)[0]
        mk = rv.groupby(q["date"]).mean().sort_index().shift(-1)
        raw = pd.DataFrame({"d": mk, "w": mk.rolling(5).mean(), "m": mk.rolling(22).mean()}).reindex(q["date"]).to_numpy()
        return feat.lg(raw)
    cut = (p["date"] <= pd.Timestamp("2019-06-28")).to_numpy()
    assert not np.array_equal(lead(p)[cut], lead(_tamper(p, "2019-06-28"))[cut])


def test_market_block_known_answer():
    """2 бумаги, 30 дат: RV бумаги a = 1, бумаги b = 3 → MRV ≡ 2; ln MRV во всех трёх столбцах = ln 2."""
    d = pd.bdate_range("2020-01-01", periods=30)
    q = pd.concat([pd.DataFrame({"date": d, "ticker": t, "rv": v}) for t, v in (("a", 1.0), ("b", 3.0))], ignore_index=True)
    B, ok = c4_feat.market_block(q)
    assert ok.sum() == 2 * (30 - 21) and np.allclose(B[ok], np.log(2.0))


def test_quarter_block_window_is_66_rows():
    """RV бумаги = номер строки: окно 66 → среднее (n−65 … n)/…; первая пригодная строка — 66-я."""
    d = pd.bdate_range("2020-01-01", periods=100)
    q = pd.DataFrame({"date": d, "ticker": "a", "rv": np.arange(1.0, 101.0)})
    B, ok = c4_feat.quarter_block(q)
    assert ok.sum() == 100 - 65 and not ok[64] and ok[65]
    assert np.isclose(B[65, 0], np.log(np.arange(1.0, 67.0).mean()))
    assert np.isclose(B[99, 0], np.log(np.arange(35.0, 101.0).mean()))


@pytest.mark.parametrize("v,c", [("H1", "C1"), ("H3", "C3")])
def test_control_shifts_only_added_block(p, v, c):
    X0, ok0 = c4_feat.build(p, v)
    X1, ok1 = c4_feat.build(p, c, 3)
    k = X0.shape[1] - (3 if v == "H1" else 1)
    assert np.array_equal(ok0, ok1) and np.array_equal(X0[:, :k], X1[:, :k]), "столбцы B0 тронуты"
    assert not np.array_equal(X0[:, k:], X1[:, k:])
    assert cb_feat.check_shift(X0[:, k:], X1[:, k:], ok0, p["ticker"].to_numpy()) == []


def test_control_mutation_shift_of_all_columns_is_caught(p):
    """Мутант: сдвинут весь X (а не только добавленный блок) — столбцы B0 разошлись с честным путём."""
    X0, ok = c4_feat.build(p, "H1")
    lags = c4_feat.lags_of(p, "C1")
    bad = cb_feat.shift_block(X0, ok, p["ticker"].to_numpy(), {t: int(v[3]) for t, v in lags.items()})
    Xc, _ = c4_feat.build(p, "C1", 3)
    assert not np.array_equal(bad[:, :8], Xc[:, :8])


def test_lags_in_range_and_distinct(p):
    lags = c4_feat.lags_of(p, "C1")
    X, ok = c4_feat.build(p, "H1")
    n = cb_feat.valid_counts(p, ok)
    assert set(lags) == set(n) and all(len(set(v)) == S.K_DRAWS for v in lags.values())
    assert all(S.MARGIN <= x <= n[t] - S.MARGIN for t, v in lags.items() for x in v)


def test_add1_sc_shifts_only_c_block(p):
    X0, ok0 = ad_engine.build(p, "RC")
    X1, ok1 = ad_engine.build(p, "SC", 5)
    assert np.array_equal(ok0, ok1) and np.array_equal(X0[:, :3], X1[:, :3]), "ln RV сдвинут"
    assert not np.array_equal(X0[:, 3:], X1[:, 3:])
    assert cb_feat.check_shift(X0[:, 3:], X1[:, 3:], ok0, p["ticker"].to_numpy()) == []


def test_add1_mutation_shift_all_six_columns_is_caught(p):
    """Мутант: сдвиг всех шести столбцов (= основной контроль C3B с ln RV) — ln RV не совпадает с RC."""
    X0, ok = ad_engine.build(p, "RC")
    lags = ad_engine.cb_spec.draw_lags(cb_feat.valid_counts(p, ok))
    bad = cb_feat.shift_block(X0, ok, p["ticker"].to_numpy(), {t: int(v[5]) for t, v in lags.items()})
    assert not np.array_equal(bad[:, :3], X0[:, :3])
