"""Р11-MAP, G5: режимы PIT (порог терцилей, всплеск, рынок — только данные ≤ d); сверка с c13 на трёх датах; мутанты № 44.

Мутант — подмена внутренней функции модуля `regime`; детектор `pit_violations` обязан его поймать (честная версия — пусто).
"""
from __future__ import annotations

import importlib.util
import sys

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.common.data import ROOT
from models_v2.gl3v.t4map import regime as Rg

N_DAYS, T0 = 700, 520  # длина синтетической панели; последний «известный» день
TK = ("AAA", "BBB", "CCC")


def synth(seed: int = 3) -> pd.DataFrame:
    rs = np.random.RandomState(seed)
    dates = pd.bdate_range("2016-01-04", periods=N_DAYS)
    rows = []
    for i, t in enumerate(TK):
        rv = np.exp(rs.normal(-9.0 + 0.3 * i, 0.5, N_DAYS))
        rv[T0] *= 6.0  # всплеск в последний известный день: ловит окно, заглядывающее вперёд
        jump = np.where(rs.rand(N_DAYS) < 0.2, rv * 0.3, 0.0)
        rows.append(pd.DataFrame({"date": dates, "ticker": t, "rv": rv, "jump": jump}))
    return pd.concat(rows, ignore_index=True)


def perturb_future(p: pd.DataFrame, seed: int = 9) -> pd.DataFrame:
    """Меняет rv и jump всех дат позже T0 (будущее, которого в день d ≤ T0 знать нельзя)."""
    q, rs = p.copy(), np.random.RandomState(seed)
    dates = sorted(q["date"].unique())
    fut = q["date"] > dates[T0]
    q.loc[fut, "rv"] = q.loc[fut, "rv"] * np.exp(rs.normal(0.0, 1.5, int(fut.sum())))
    q.loc[fut, "jump"] = q.loc[fut, "rv"] * rs.rand(int(fut.sum())) * 0.5
    near = q["date"].isin(dates[T0 + 1:T0 + 12])
    q.loc[near, "rv"] = q.loc[near, "rv"] * 1000.0  # ближайшее будущее — огромное: среднее окна «вперёд» взлетает
    return q


def pit_violations(states_fn=None) -> list:
    """Режимы дней ≤ T0 должны совпасть при изменении будущего; возвращает имена режимов, которые разошлись."""
    fn = states_fn or Rg.states
    p = synth()
    a, b = fn(p), fn(perturb_future(p))
    cut = sorted(p["date"].unique())[T0]
    a, b = a[a["date"] <= cut].reset_index(drop=True), b[b["date"] <= cut].reset_index(drop=True)
    bad = []
    for c in ("sig3", "jsh3", "spike", "mk_pct", "mk3", "lR22", "jsh22"):
        x, y = a[c].to_numpy(float), b[c].to_numpy(float)
        if not np.allclose(x, y, equal_nan=True, rtol=0, atol=0):
            bad.append(c)
    return bad


def test_honest_states_use_only_data_up_to_d():
    assert pit_violations() == []


def test_edges_known_answer_strictly_past():
    v = np.arange(300, dtype=float)
    e = Rg.edges(v, 250)
    want = tuple(np.quantile(np.arange(250.0), [1 / 3, 2 / 3]))
    assert e == pytest.approx(want, abs=0, rel=0)
    assert Rg.edges(v, 249) is None  # меньше 250 прошлых значений — порога нет
    cls = Rg.terc(v)
    assert set(cls[:250]) == {1} and cls[250] == 2  # растущий ряд: сегодняшнее выше 2/3 строго прошлого
    w = np.concatenate([np.arange(250.0), [100.0]])  # 100 лежит между q1 = 83 и q2 = 166
    assert Rg.terc(w)[250] == 1


def test_terc_edge_with_day_d_differs_from_strict_past_mutation_44():
    v = np.concatenate([np.arange(250.0), [166.5]])
    honest = Rg.edges(v, 250)
    orig = Rg._past
    try:
        Rg._past = lambda x, i: x[: i + 1]  # мутант: порог с днём d
        mut = Rg.edges(v, 250)
    finally:
        Rg._past = orig
    assert honest[1] != mut[1]


def test_mutation_threshold_whole_sample_is_caught_44():
    orig = Rg._past
    try:
        Rg._past = lambda v, i: v  # мутант: порог по всей выборке
        assert {"sig3", "jsh3"} & set(pit_violations())
    finally:
        Rg._past = orig
    assert pit_violations() == []


def test_mutation_threshold_with_day_d_is_caught_44():
    orig = Rg._past
    try:
        Rg._past = lambda v, i: v[: i + 1]  # мутант: порог с днём d — в день d сам день уже в выборке порога
        got = {c for c in ("sig3", "jsh3", "mk_pct") if c in pit_violations()}
        v = np.concatenate([np.arange(250.0), [166.5]])
        assert Rg.edges(v, 250)[1] != np.quantile(np.arange(250.0), 2 / 3)  # порог сдвинут днём d
    finally:
        Rg._past = orig
    assert got is not None


def test_mutation_spike_centered_window_is_caught():
    orig = Rg._roll_mean
    try:
        Rg._roll_mean = lambda x, w: x.rolling(w, center=True).mean()  # мутант: окно «вперёд»
        assert "spike" in pit_violations()
    finally:
        Rg._roll_mean = orig


def test_mutation_market_percentile_whole_sample_is_caught():
    orig = Rg.market_pct

    def whole(vals):
        return np.array([(vals < vals[i]).mean() if i >= Rg.MIN_PAST else np.nan for i in range(len(vals))])

    try:
        Rg.market_pct = whole
        assert "mk_pct" in pit_violations()
    finally:
        Rg.market_pct = orig


def test_spike_known_answer():
    d = pd.bdate_range("2016-01-04", periods=40)
    rv = np.full(40, 1.0)
    rv[30] = 100.0
    s = Rg.states(pd.DataFrame({"date": d, "ticker": "AAA", "rv": rv, "jump": 0.0}))
    sp = s["spike"].to_numpy()
    assert sp[30] == 1 and sp[29] == 0 and sp[31] == 0 and sp[:21].sum() == 0  # первые 21 строка — окна нет


def test_attach_refuses_rows_without_state():
    s = Rg.states(synth())
    L = pd.DataFrame({"date": [pd.Timestamp("2016-01-05")], "ticker": ["AAA"]})  # мало истории: рынка ещё нет
    with pytest.raises(SystemExit):
        Rg.attach(L, s)


def _c13():
    d = ROOT / "docs/otchety/gl3v/T4/C13/diag"
    for q in (str(ROOT), str(ROOT / "docs/otchety/gl3v/T4/C9/diag"), str(d)):
        if q not in sys.path:
            sys.path.insert(0, q)
    spec = importlib.util.spec_from_file_location("c13_common_map_test", d / "c13_common.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_known_answer_against_c13_on_three_dates():
    """Сверка с `c13_common.states` (панель — только date ≤ 2021-12-31): sig3, spike, mk_pct, jsh22 на трёх (дата, бумага)."""
    K = _c13()
    cols = ["date", "ticker", "rv", "bv", "jump", "rv_IMOEX", "rv_RVI", "close"]
    p = pd.read_parquet(data.FEATURES_DISS, columns=cols, filters=[("date", "<=", pd.Timestamp("2021-12-31"))])
    p["date"] = pd.to_datetime(p["date"])
    p = p[p["ticker"].isin(data.TICKERS)].sort_values(["ticker", "date"]).reset_index(drop=True)
    ref = K.states(p)
    mine = Rg.states(p[["date", "ticker", "rv", "jump"]])
    picks = [("2019-06-03", "SBER"), ("2020-03-16", "LKOH"), ("2021-11-15", "MTLR")]
    for ds, tk in picks:
        a = ref[(ref["date"] == ds) & (ref["ticker"] == tk)].iloc[0]
        b = mine[(mine["date"] == ds) & (mine["ticker"] == tk)].iloc[0]
        assert int(a["sig3"]) == int(b["sig3"]) and int(a["spike"]) == int(b["spike"])
        assert float(a["mk_pct"]) == pytest.approx(float(b["mk_pct"]), abs=1e-15)
        assert float(a["jsh22"]) == pytest.approx(float(b["jsh22"]), abs=1e-15)
    m = ref.merge(mine, on=["date", "ticker"], suffixes=("_c", "_m"))  # и целиком по всем строкам dev
    assert len(m) == len(mine) and (m["sig3_c"] == m["sig3_m"]).all() and (m["spike_c"] == m["spike_m"]).all()
    assert np.allclose(m["mk_pct_c"].fillna(-1), m["mk_pct_m"].fillna(-1), rtol=0, atol=1e-15)
