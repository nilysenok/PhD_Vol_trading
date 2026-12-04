"""Л4: напечатанный Шарп — известный ответ на синтетике, мутации и сверка с кодом stage5c (без сети)."""
import sys
import tempfile
import types
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "trend"))
import sharpe_pech as P  # noqa: E402
import sharpe_pech_lib as L  # noqa: E402

RF_D = 0.10 / 365.0


def _alt(n, amp=0.005):
    return np.array([amp if i % 2 == 0 else -amp for i in range(n)]).reshape(-1, 1)


def test_known_answer_interest_on_free_capital():
    """pos=0,5 всё время, g=±0,005, ставка 10 %: excess = g − 0,5·rf_d → Шарп = −0,5·rf_d·√252 / std(g)."""
    n = 200
    pos = np.full((n, 1), 0.5)
    exp = -0.5 * RF_D * sqrt(252) / (0.005 * sqrt(n / (n - 1)))
    got = L.pech_excess_sharpe(_alt(n), pos, np.array([1.0]), np.full(n, 0.10), np.ones(n), comm=0.0)
    assert got == pytest.approx(exp, rel=1e-9)


def _mutant(old, new):
    """Мутант — копия кода боевой функции с одной текстовой заменой (боевая функция флагов мутаций не имеет)."""
    src = Path(L.__file__).read_text(encoding="utf-8")
    assert src.count(old) == 1, old
    mod = types.ModuleType("sharpe_pech_lib_mutant")
    mod.__file__ = L.__file__
    exec(compile(src.replace(old, new), "sharpe_pech_lib_mutant", "exec"), mod.__dict__)
    return mod.pech_excess_sharpe


MUTANTS = {
    "interest": ("fdr = np.maximum(0.0, 1.0 - expo) * rf_d * cal_days", "fdr = 0.0"),
    "margin": ("mg = np.maximum(0.0, expo - 1.0) * (np.asarray(rf_ann, float) + 0.02) / 365.0", "mg = 0.0"),
    "ddof": ("sd = np.std(total, ddof=1)", "sd = np.std(total, ddof=0)"),
}


def test_boevaya_funktsiya_bez_flagov_mutatsiy():
    import inspect
    assert list(inspect.signature(L.pech_excess_sharpe).parameters) == ["gross", "pos", "w", "rf_ann", "cal_days", "comm"]


def test_mutation_interest_not_accrued_is_caught():
    n = 200
    pos = np.full((n, 1), 0.5)
    args = (_alt(n), pos, np.array([1.0]), np.full(n, 0.10), np.ones(n), 0.0)
    ok = L.pech_excess_sharpe(*args)
    bad = _mutant(*MUTANTS["interest"])(*args)
    assert abs(bad - ok) > 0.3  # без процента на свободный капитал Шарп вдвое ниже


def test_mutation_margin_dropped_is_caught_on_leverage_above_one():
    """Позиция 1,5: плечо стоит (ставка + 2 %)/365 в день. При |позиция| ≤ 1 мутант эквивалентен — там он и не проверяется."""
    n = 200
    pos = np.full((n, 1), 1.5)
    args = (_alt(n), pos, np.array([1.0]), np.full(n, 0.10), np.ones(n), 0.0)
    ok = L.pech_excess_sharpe(*args)
    assert ok == pytest.approx(_loop_sharpe(_alt(n)[:, 0], pos[:, 0], [0.10] * n, 0.0), rel=1e-9)
    assert abs(_mutant(*MUTANTS["margin"])(*args) - ok) > 0.3
    flat = (_alt(n), np.full((n, 1), 0.5), np.array([1.0]), np.full(n, 0.10), np.ones(n), 0.0)
    assert _mutant(*MUTANTS["margin"])(*flat) == pytest.approx(L.pech_excess_sharpe(*flat), rel=1e-12)  # эквивалентен при |p| ≤ 1


def test_mutation_ddof0_is_caught():
    n = 200
    args = (_alt(n), np.full((n, 1), 0.5), np.array([1.0]), np.full(n, 0.10), np.ones(n), 0.0)
    assert abs(_mutant(*MUTANTS["ddof"])(*args) - L.pech_excess_sharpe(*args)) > 1e-4


def _loop_sharpe(gross, pos, rf, comm):
    """Независимый поэлементный расчёт для одной бумаги, w=1, cal_days=1."""
    tot, prev = [], 0.0
    for g, p, r in zip(gross, pos, rf):
        net = g - abs(p - prev) * comm
        prev = p
        e = abs(p)
        t = net + max(0.0, 1.0 - e) * r / 365.0 - max(0.0, e - 1.0) * (r + 0.02) / 365.0
        tot.append(t)
    tot = np.array(tot)
    ex = tot - np.array(rf) / 365.0
    return ex.mean() * sqrt(252) / tot.std(ddof=1)


def _path(n=240):
    pos = np.array([1.0 if (i // 10) % 2 else 0.0 for i in range(n)])
    g = pos * np.array([0.01 if i % 3 else -0.007 for i in range(n)])
    rf = np.array([0.08] * (n // 2) + [0.12] * (n - n // 2))
    return g, pos, rf


def test_known_answer_commission_and_rate_series():
    g, pos, rf = _path()
    exp = _loop_sharpe(g, pos, rf, 0.0005)
    got = L.pech_excess_sharpe(g.reshape(-1, 1), pos.reshape(-1, 1), np.array([1.0]), rf, np.ones(len(g)), 0.0005)
    assert got == pytest.approx(exp, rel=1e-9)


def test_mutation_commission_not_taken_is_caught():
    g, pos, rf = _path()
    a = (g.reshape(-1, 1), pos.reshape(-1, 1), np.array([1.0]), rf, np.ones(len(g)))
    assert abs(L.pech_excess_sharpe(*a, comm=0.0) - L.pech_excess_sharpe(*a, comm=0.0005)) > 0.05


def test_mutation_flat_016_instead_of_series_is_caught():
    g, pos, rf = _path()
    a = (g.reshape(-1, 1), pos.reshape(-1, 1), np.array([1.0]))
    ok = L.pech_excess_sharpe(*a, rf, np.ones(len(g)), 0.0005)
    bad = L.pech_excess_sharpe(*a, np.full(len(g), 0.16), np.ones(len(g)), 0.0005)
    assert abs(ok - bad) > 0.05
    assert abs(ok - _loop_sharpe(g, pos, rf, 0.0005)) < 1e-9
    assert (L.kr_series("flat016") == 0.16).all() and L.kr_series("macro").max() < 0.25


def _synthetic_pos(seed=1):
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2022-01-03", "2025-12-30")
    rows = []
    for t in L.TICKERS:
        pos = np.repeat(rng.choice([-1.0, 0.0, 1.0], size=len(dates) // 7 + 1), 7)[: len(dates)]
        rows.append(pd.DataFrame({"date": dates, "ticker": t, "strategy": "S3", "year": dates.year, "position": pos,
                                  "daily_gross_return": pos * rng.normal(0, 0.015, len(dates))}))
    return pd.concat(rows, ignore_index=True)


def test_my_definition_equals_stage5c_on_synthetic():
    d = _synthetic_pos()
    kr = pd.Series(np.where(d["date"].drop_duplicates() < "2024-01-01", 0.09, 0.17),
                   index=pd.DatetimeIndex(d["date"].drop_duplicates()))
    with tempfile.TemporaryDirectory() as td:
        m = L.load_stage5c(td)
        m.STRATEGIES = ["S3"]
        res, _ = m.run_part1({"A": d}, kr)
    row = res[(res.selection == "ALL") & (res.weight_scheme == "EW") & (res.comm_label == "inst")].iloc[0]
    g = d.pivot(index="date", columns="ticker", values="daily_gross_return")[L.TICKERS]
    p = d.pivot(index="date", columns="ticker", values="position")[L.TICKERS]
    cal = np.r_[1.0, np.diff(g.index.values).astype("timedelta64[D]").astype(float)]
    mine = L.pech_excess_sharpe(g.values, p.values, np.full(17, 1 / 17), kr.reindex(g.index).values, cal, 0.0005)
    assert mine == pytest.approx(row["sharpe_excess"], abs=6e-4)  # stage5c округляет до 3 знаков
    assert abs(mine - L.pech_excess_sharpe(g.values, p.values, np.full(17, 1 / 17), np.full(len(g), 0.16), cal,
                                           0.0005)) > 0.01


def test_trade_stats_known_answer():
    n = 40
    pos = np.zeros(n)
    g = np.zeros(n)
    pos[10:15], g[10:15] = 1.0, 0.01
    pos[30:35], g[30:35] = 1.0, -0.01
    d = pd.DataFrame({"date": pd.bdate_range("2023-01-02", periods=n), "ticker": "X", "strategy": "S3", "year": 2023,
                      "position": pos, "daily_gross_return": g})
    r = L.trade_stats(d).iloc[0]
    assert (r["n_trades"], r["n_win"]) == (2, 1) and r["wr"] == 50.0
    assert r["tpy"] == pytest.approx(2 / (n / 252))


def test_cutoff_boundary_and_real_inputs_end_before_march():
    df = pd.DataFrame({"date": pd.to_datetime(["2026-02-27", "2026-03-02", "2026-12-01"]), "v": [1, 2, 3]})
    assert list(L.clip_date(df)["v"]) == [1]
    for a in L.APPS:
        assert L.read_saved(a)["date"].max() <= L.CUTOFF
        assert L.read_c22a(a)["date"].max() <= L.CUTOFF


def test_unknown_flag_is_refused():
    with pytest.raises(SystemExit) as e:
        P.main(["--bogus"])
    assert e.value.code == 2
