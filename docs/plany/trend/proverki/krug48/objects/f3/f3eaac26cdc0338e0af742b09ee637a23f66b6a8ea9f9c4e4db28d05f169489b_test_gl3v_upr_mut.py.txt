"""Р2-TST: ревизия тестов Р2-U (`test_gl3v_upr_*.py`, писал автор) — мутанты, которых авторские тесты не ловят.

Каждый тест ниже проходит на текущем коде и падает на подложенной ошибке (мутации в `scratchpad/gl3v/R2T/`, список — `docs/otchety/gl3v/TEST_K2.md`).
Синтетика и tmp: реальный реестр и ряды не пишутся (расчёт T1 подменён заглушкой `c2_engine.forecast`).
"""
from __future__ import annotations

import dataclasses
import shutil

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.upr import calc, nums, series, spec as S

HAR, X5, X22 = S.CELLS


# ---------- nums: лаг DM следует горизонту; dev_equal видит расхождение вниз ----------
def _ar_pair(n=600, rho=0.9, seed=4):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2018-01-02", periods=n)
    e = np.empty(n)
    e[0] = rng.normal()
    for i in range(1, n):
        e[i] = rho * e[i - 1] + rng.normal()
    rv = np.ones(n * 2)
    f_a = np.repeat(np.exp(0.15 * e), 2)             # у точной ошибка в ln F автокоррелирована — разность потерь автокоррелирована
    mk = lambda f: pd.DataFrame({"date": np.repeat(d, 2), "ticker": np.tile(["A", "B"], n), "rv": rv, "f": f})  # noqa: E731
    return mk(f_a), mk(np.ones(n * 2))


@pytest.mark.parametrize("h,lag", [(1, 1), (5, 4), (22, 21)])
def test_dm_lag_is_max_h_minus_1_and_changes_p(h, lag):
    fa, fb = _ar_pair()
    L = nums.pair_L([fa], [fb])
    r = nums.dm_precise_better(L, h)
    assert r["lag"] == lag
    if h == 22:                                          # на автокоррелированной разности лаг 21 и лаг 1 дают разные p
        assert abs(nums.dm_precise_better(L, 1)["t"] / r["t"] - 1) > 0.2


@pytest.mark.parametrize("k", [1 + 1e-9, 1 - 1e-9])
def test_dev_equal_max_rel_is_absolute_both_directions(k):
    d = pd.bdate_range("2018-01-02", periods=30)
    base = pd.DataFrame({"date": np.repeat(d, 2), "ticker": np.tile(["A", "B"], 30), "rv": 1.0, "f": 1.0})
    assert nums.dev_equal([base.assign(f=base["f"] * k)], [base])["max_rel"] == pytest.approx(1e-9, rel=1e-3)


# ---------- calc: регистрация до счёта, ключи ----------
def test_compute_refuses_if_params_changed_after_registration(tmp_path, monkeypatch):
    reg = tmp_path / "REESTR.csv"
    calc.register_all(reg)
    monkeypatch.setattr(calc, "params_sha", lambda cell: "другие-параметры")
    with pytest.raises(SystemExit, match="изменены после регистрации"):
        calc.compute(HAR, out=tmp_path / "U", reg=reg)
    assert not (tmp_path / "U").exists()


def _stub_forecast(monkeypatch, calls):
    """Заглушка расчёта T1 full: 2016 (прогрев) и 2026 вне D1; в каждом году 2017–2025 отношение rv/f постоянно: r_y = 1 + 0,1·(y − 2016)."""
    d = pd.bdate_range("2016-01-04", "2026-03-31")
    r = np.where(d.year == 2016, 3.0, np.where(d.year == 2026, 5.0, 1 + 0.1 * (d.year - 2016)))

    def fc(sp, h, scope):
        calls.append((h, scope))
        n = len(d)
        return pd.DataFrame({"date": np.repeat(d, 2), "ticker": np.tile(["A", "B"], n), "y": 1.0, "f": np.repeat(1.0 / r, 2)})
    monkeypatch.setattr(calc.c2_engine, "forecast", fc)
    exp = np.mean([(1 + 0.1 * (y - 2016)) - np.log(1 + 0.1 * (y - 2016)) - 1 for y in range(2017, 2026)])
    return float(exp)


def test_res_row_is_d1_of_full_2017_2025_known_answer(tmp_path, monkeypatch):
    reg, out, calls = tmp_path / "REESTR.csv", tmp_path / "U", []
    exp = _stub_forecast(monkeypatch, calls)
    calc.register_all(reg)
    calc.compute(HAR, out=out, reg=reg)
    res = [r for r in reestr.read(reg) if r["kind"] == "res" and r["id"] == HAR.uid]
    assert len(res) == 1 and float(res[0]["qlike_dev"]) == pytest.approx(exp, rel=1e-12), "qlike_dev ≠ D1 full 2017–2025 (без 2016 и 2026)"


def test_existing_series_is_not_recomputed_or_rewritten(tmp_path, monkeypatch):
    reg, out, calls = tmp_path / "REESTR.csv", tmp_path / "U", []
    _stub_forecast(monkeypatch, calls)
    calc.register_all(reg)
    calc.compute(HAR, out=out, reg=reg)
    p = out / "T1U.K6x0_h1.parquet"
    before = (p.read_bytes(), p.stat().st_mtime_ns)
    calc.compute(HAR, out=out, reg=reg)
    assert calls == [(1, "full")] and (p.read_bytes(), p.stat().st_mtime_ns) == before, "готовый ряд пересчитан или перезаписан"


@pytest.mark.parametrize("name", ["spec.py", "series.py", "calc.py"])
def test_code_sha_covers_each_upr_module(tmp_path, monkeypatch, name):
    for n in ("spec.py", "series.py", "calc.py"):
        shutil.copy(calc.HERE / n, tmp_path / n)
    monkeypatch.setattr(calc, "HERE", tmp_path)
    a = calc.code_sha("T1")
    (tmp_path / name).write_text((tmp_path / name).read_text() + "\n# правка\n")
    assert calc.code_sha("T1") != a, f"{name} не входит в sha кода ряда (ключ кэша без кода, Д5)"


def test_params_sha_depends_on_years_and_dev_reference(monkeypatch):
    a = calc.params_sha(HAR)
    assert calc.params_sha(dataclasses.replace(HAR, simple_dev="T1-C2-K1r")) != a, "dev-ряд кандидата не входит в ключ"
    monkeypatch.setattr(calc, "YEARS", calc.YEARS[:-1])
    assert calc.params_sha(HAR) != a, "годы расчёта не входят в ключ"


# ---------- series: формат рядов ----------
def _put(path, years, **cols):
    d = pd.bdate_range(f"{years[0]}-01-04", f"{years[1]}-12-20")
    n = len(d)
    df = pd.DataFrame({"date": np.repeat(d, 1), "ticker": "A", "y": np.full(n, 2.0), **{k: np.full(n, v) for k, v in cols.items()}})
    df.to_parquet(path)
    return n


def test_series_load_t1_uses_f_drops_2016_and_renames_y(tmp_path):
    p = tmp_path / "T1U.K6x0_h1.parquet"
    _put(p, (2016, 2018), f=0.5, F=9.0)
    (fr,) = series.load("T1U.K6x0", 1, tmp_path)
    assert list(fr.columns) == ["date", "ticker", "rv", "f"] and fr["date"].dt.year.min() == 2017
    assert (fr["rv"] == 2.0).all() and (fr["f"] == 0.5).all(), "у T1 прогноз — столбец f (F — множитель К3)"


def test_series_load_t2_uses_capital_f_per_seed(tmp_path):
    for s in S.SEEDS:
        _put(tmp_path / f"T2U.Kv_h22_s{s}.parquet", (2016, 2018), f=0.5, F=0.25 * s / 42)
    frames = series.load("T2U.Kv", 22, tmp_path)
    assert len(frames) == 3 and all((fr["f"] == 0.25 * s / 42).all() for fr, s in zip(frames, S.SEEDS)), "у T2 прогноз — F, столбец f отброшен"
    assert all(fr["date"].dt.year.min() == 2017 and list(fr.columns) == ["date", "ticker", "rv", "f"] for fr in frames)
