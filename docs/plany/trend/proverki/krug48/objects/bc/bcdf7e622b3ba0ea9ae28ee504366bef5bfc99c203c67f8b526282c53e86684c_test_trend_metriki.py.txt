"""Тесты Л2 (метрики S3/S4): известный ответ на синтетике для каждого показателя + мутации.

Мутации: комиссия не взята; ddof=0; строки после 27.02.2026 не отрезаны — тест обязан на них падать.
Схема: проверка `ok(f)` принимает честную функцию и отклоняет мутанта.
"""
import subprocess
import sys
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/trend"))
import metriki_effect as ME  # noqa: E402
import metriki_lib as L  # noqa: E402

D = pd.bdate_range("2026-02-02", periods=6)  # пн..пн, без выходных внутри


def frame(pos, gross):
    return pd.DataFrame({"position": pos, "daily_gross_return": gross, "test_year": 2026}, index=D[: len(pos)])


def test_net_returns_known_answer_and_mutation_no_commission():
    x = frame([0.0, 1.0, 1.0, 0.0], [0.0, 0.01, 0.02, 0.0])
    got = L.net_returns(x, 0.001)
    assert np.allclose(got, [0.0, 0.01 - 0.001, 0.02, 0.0 - 0.001])  # вход и выход платят |Δpos|*comm

    def ok(f):
        return np.allclose(f(x, 0.001), [0.0, 0.009, 0.02, -0.001])

    mutant = lambda x, c: x["daily_gross_return"].to_numpy(float)  # noqa: E731  комиссия не взята
    assert ok(L.net_returns) and not ok(mutant)


def test_net_returns_short_and_flip_pays_double():
    x = frame([-1.0, 1.0], [0.0, 0.0])
    assert np.allclose(L.net_returns(x, 0.01), [-0.01, -0.02])  # вход шорта 1, переворот 2


def test_sharpe_plain_known_answer_and_mutation_ddof0():
    r = np.array([0.01, -0.01, 0.01, -0.01])
    exp = 0.0  # среднее 0
    assert L.sharpe_plain(r) == pytest.approx(exp)
    r = np.array([0.02, 0.0, 0.02, 0.0])
    s1 = np.sqrt(((r - 0.01) ** 2).sum() / 3)
    assert L.sharpe_plain(r) == pytest.approx(0.01 / s1 * sqrt(252))
    ok = lambda f: abs(f(r) - 0.01 / s1 * sqrt(252)) < 1e-9  # noqa: E731
    assert ok(L.sharpe_plain) and not ok(lambda a: L.sharpe_plain(a, ddof=0))


def test_sharpe_plain_zero_variance_is_zero_not_inf():
    assert L.sharpe_plain(np.full(10, 0.001)) == 0.0


def test_unified_sharpe_known_answer():
    n = 252
    tot = np.tile([0.01, 0.0], n // 2)
    ar = 1.01 ** (n / 2) - 1
    vol = tot.std(ddof=1) * sqrt(252)
    assert L.sharpe_unified(tot, np.zeros(n)) == pytest.approx(ar / vol)
    rf = np.full(n, 0.0001)
    ar_rf = np.prod(1 + rf) - 1
    assert L.sharpe_unified(tot, rf) == pytest.approx((ar - ar_rf) / vol)


def test_excess_ch4_flat_position_gets_only_fdr_so_zero():
    cal = np.full(50, 0.0004)
    # весь капитал в ФДР: итог = ставка, дисперсия 0 -> Шарп 0 (не inf и не NaN)
    assert L.sharpe_excess_ch4(np.zeros(50), np.zeros(50), cal) == 0.0


def test_excess_ch4_known_answer_full_exposure():
    net = np.array([0.01, -0.01, 0.02, -0.02] * 10)
    cal = np.full(40, 0.0002)
    pos = np.ones(40)  # ФДР не начисляется
    exp = (net - cal).mean() * sqrt(252) / net.std(ddof=1)
    assert L.sharpe_excess_ch4(net, pos, cal) == pytest.approx(exp)


def test_calendar_factor_weekend_counts_three_days():
    idx = pd.DatetimeIndex(["2026-02-05", "2026-02-06", "2026-02-09"])
    kr = pd.Series([36.5, 36.5], index=pd.DatetimeIndex(["2026-02-01", "2026-02-07"]))
    f = L.calendar_factor(idx, kr)
    assert np.allclose(f, [0.001, 0.001, 0.003])  # 36,5 % /365 = 0,1 %/день; пт→пн = 3 дня; ставка по ffill


def test_max_dd_known_answers():
    r = np.array([0.1, -0.2, 0.05])
    assert L.max_dd_cumsum(r) == pytest.approx(-0.2)
    assert L.max_dd_cumprod(r) == pytest.approx(0.88 / 1.1 - 1)
    assert L.max_dd_cumsum(np.array([0.1, 0.1])) == 0.0


def test_trades_known_answer_and_flip_rule():
    pos = np.array([0, 1, 1, 0, -1, -1, 0, 1, -1, -1.0])
    net = np.array([0, 0.01, 0.02, 0, 0.03, -0.01, 0, 0.1, 0.1, 0.1])
    a = L.trades(pos, net)  # смена знака без нуля — та же сделка (chapter4_master.py:96-107)
    assert a == pytest.approx([0.03, 0.02, 0.3])
    b = L.trades(pos, net, flip_new=True)
    assert b == pytest.approx([0.03, 0.02, 0.1, 0.2])
    assert L.trades(np.zeros(5), np.zeros(5)) == []  # пустая лента


def test_exposure_trades_per_year_and_win_rate_from_synthetic():
    s = {"X": frame([0, 1, 1, 0, -1, 0], [0, 0.02, 0.01, 0, -0.03, 0])}
    r = L.net_returns(s["X"], 0.0)
    tr = L.trades(s["X"]["position"].to_numpy(float), r)
    assert len(tr) == 2 and sum(v > 0 for v in tr) == 1  # одна прибыльная из двух: 50 %
    assert abs(s["X"]["position"]).mean() * 100 == pytest.approx(50.0)
    assert len(tr) / (6 / 252) == pytest.approx(84.0)


def _write_tmp(tmp_path, dates):
    rows = [dict(date=pd.Timestamp(d), strategy="S3_Donchian", tf="daily", ticker="X", approach="A", test_year=2026,
                 position=1.0, daily_gross_return=0.001) for d in dates]
    p = tmp_path / "daily_positions.parquet"
    pd.DataFrame(rows).to_parquet(p)
    return p


def test_cut_drops_rows_after_27_feb_2026_and_mutation_without_cut_caught(tmp_path, monkeypatch):
    _write_tmp(tmp_path, ["2026-02-26", "2026-02-27", "2026-03-02", "2026-03-03"])
    monkeypatch.setattr(L, "WF", tmp_path)

    def ok(loader):
        d = loader()
        return d.date.max() <= pd.Timestamp("2026-02-27") and len(d) == 2

    mutant = lambda: L.load_positions(cut=pd.Timestamp("2099-01-01"))  # noqa: E731  срез не применён
    assert ok(L.load_positions) and not ok(mutant)


def test_real_positions_never_after_cut_and_two_files_consistent():
    pos = L.load_positions()
    assert pos.date.max() <= L.CUT and pos.date.max() == pd.Timestamp("2026-02-03")
    key = ["date", "strategy", "tf", "ticker", "approach"]
    assert not pos.duplicated(key).any()
    pre, f26 = L.load_pre2026(), L.load_positions_2026()
    assert len(pos) == len(pre) + len(f26)
    assert (pos.date.dt.hour == 0).all()  # дневной ТФ: одна метка на день


def test_ew_frame_missing_ticker_day_counts_as_zero():
    a = frame([1, 1, 1], [0.01, 0.01, 0.01])
    b = frame([1, 1], [0.03, 0.03])  # у бумаги b нет третьего дня
    f = L.ew_frame({"a": a, "b": b}, 0.0)
    assert f["net"].mean(axis=1).tolist() == pytest.approx([0.02, 0.02, 0.005])


def test_by_ticker_contribution_sums_to_gap_of_mean(monkeypatch):
    pos = L.load_positions()
    d = ME.by_ticker(pos, "S3_Donchian", L.PERIODS["2022-2025"], L.load_key_rate())
    assert len(d) == 17
    gap = d["ret"].mean() - ME.PRINT_A["S3_Donchian"]["ret"]
    assert d["вклад_в_расхождение_ret"].sum() == pytest.approx(gap)


def test_effect_segments_known_answer():
    assert ME._segments(np.array([0, 1, 1, 0, -1, 0, 1.0])) == [(1, 2), (4, 4), (6, 6)]
    assert ME._segments(np.zeros(3)) == []


def test_check_ok_and_unknown_flag_refuses_without_writing():
    f = ROOT / "docs/plany/trend/METRIKI.md"
    if not f.exists():
        pytest.skip("METRIKI.md ещё не записан")
    before = f.stat().st_mtime_ns
    r = subprocess.run([sys.executable, str(ROOT / "scripts/trend/metriki.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "OK", r.stdout + r.stderr
    bad = subprocess.run([sys.executable, str(ROOT / "scripts/trend/metriki.py"), "--bogus"], capture_output=True, text=True)
    assert bad.returncode != 0 and f.stat().st_mtime_ns == before
