"""Р4-H1: граница чтения баров склада M10 `c1_m10` — 2025-12-31 (Ж-314 п. 5, толкование (41)); бары 2026 не читаются.

Бары — синтетика во временном parquet; реальные бары и 2026 год не читаются. Мутанты — копии модуля в scratchpad.
Тест `test_bars_of_2022_to_2025_pass_the_boundary` падает без правки (старая граница 2022-01-01 не пускает 2022).
"""
import numpy as np
import pandas as pd
import pytest

from tests.gl3v_t4_helpers import caught, mutant, real

M = real("c1_m10")
DAYS = list(pd.bdate_range("2021-12-20", "2022-01-14")) + list(pd.bdate_range("2025-12-15", "2026-01-16"))


def _write(path, days=DAYS, seed=0):
    rng, p, out = np.random.default_rng(seed), 100.0, []
    for d in days:
        beg = pd.Timestamp(d) + pd.to_timedelta(600 + 10 * np.arange(53), unit="m")
        cl = p * np.exp(np.cumsum(rng.normal(0, 0.002, 53)))
        op = np.r_[p * 1.001, cl[:-1]]
        out.append(pd.DataFrame({"begin": beg, "open": op, "high": np.maximum(op, cl) * 1.0005, "low": np.minimum(op, cl) * 0.9995, "close": cl}))
        p = float(cl[-1])
    pd.concat(out, ignore_index=True).to_parquet(path, index=False)


@pytest.fixture
def bars_dir(tmp_path, monkeypatch):
    _write(tmp_path / "AAA.parquet")
    monkeypatch.setattr(M, "BARS", tmp_path)
    return tmp_path


def test_boundary_constants():
    assert M.END == pd.Timestamp("2025-12-31") and M.CUT == pd.Timestamp("2026-01-01")


def _check_pass(M_):
    main, allb = M_.load_main("AAA")
    assert allb["begin"].min() < pd.Timestamp("2022-01-01"), "бары до 2022 не прочитаны"
    assert ((allb["begin"] >= "2022-01-01") & (allb["begin"] < "2026-01-01")).any(), "бары 2022–2025 не прочитаны (старая граница)"
    assert (allb["begin"].dt.normalize() == pd.Timestamp("2025-12-31")).any(), "последняя сессия 2025 не прочитана"
    assert allb["begin"].max() < pd.Timestamp("2026-01-01"), "бар 2026 прошёл"
    assert main["begin"].max() < pd.Timestamp("2026-01-01")


def test_bars_of_2022_to_2025_pass_the_boundary(bars_dir):
    _check_pass(M)


@pytest.mark.parametrize("tag,repl", [
    ("bar_2026_passes", ("CUT = END + pd.Timedelta(days=1)", "CUT = pd.Timestamp('2027-01-01')")),
    ("old_boundary_2022", ("CUT = END + pd.Timedelta(days=1)", "CUT = pd.Timestamp('2022-01-01')")),
    ("last_day_2025_cut", ("CUT = END + pd.Timedelta(days=1)", "CUT = pd.Timestamp('2025-12-31')")),
])
def test_boundary_mutants_caught(bars_dir, tag, repl):
    assert caught(_check_pass, mutant("c1_m10", repl, tag="cut_" + tag, bind={"BARS": bars_dir})), tag


def test_day_table_has_2022_and_2025_sessions_and_no_2026(bars_dir):
    tab = M.day_table("AAA", 0)[0]
    d = pd.DatetimeIndex(tab["date"])
    assert (d.year == 2022).any() and (d == pd.Timestamp("2025-12-31")).any() and d.max() < pd.Timestamp("2026-01-01")


def test_scope_error_if_filter_lets_2026_through(bars_dir):
    """Страховка после чтения: если фильтр пропустил бар ≥ границы — `ScopeError` (мутант: фильтр снят)."""
    old = M.pd.read_parquet

    def no_filter(path, **kw):
        kw.pop("filters", None)
        return old(path, **kw)
    M.pd.read_parquet = no_filter
    try:
        with pytest.raises(M.data.ScopeError):
            M.load_main("AAA")
    finally:
        M.pd.read_parquet = old
