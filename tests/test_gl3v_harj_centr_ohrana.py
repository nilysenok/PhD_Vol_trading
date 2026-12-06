"""HARJ-CENTR, T7: охрана — отказ ДО счёта. (а) Панель с датой прогноза или цели позже 03.02.2026 — `HeldOutError` до первого вычисления (регрессия не вызывается); граница 03.02.2026 включается; (б) путь с `data/fwd*`, `OTL`,
`test_locked`, `.env` — `PathError` до чтения файла; загрузка панели идёт через эту проверку; (в) аудит открытий ловит чтение запрещённого пути (хук `open` и обёртка pandas). Мутанты: охрана панели снята; граница сдвинута
на день; охрана путей снята."""
from __future__ import annotations

import pandas as pd
import pytest

from models_v2.gl3v.harj_centr import ct_dvizhok as CD, ct_ohrana as OH, ct_shagi as SH
from tests.test_gl3v_harj_centr_kit import cell, killed_assert, load_mutant, must_raise, synth

CD_MOD, OH_MOD = "models_v2.gl3v.harj_centr.ct_dvizhok", "models_v2.gl3v.harj_centr.ct_ohrana"


@pytest.fixture(scope="module")
def panel():
    return synth(0.5, (1, 2), end="2019-12-31", tickers=("AFLT", "ALRS"))


def late(p: pd.DataFrame, col: str, when: str) -> pd.DataFrame:
    q = p.copy()
    q.loc[q.index[-1], col] = pd.Timestamp(when)
    return q


def check_guard(CDm, p: pd.DataFrame, col: str, when: str) -> None:
    """Счёт отказывает HeldOutError, и ни одна регрессия не начата."""
    calls = []
    orig = CDm.fit_ticker
    CDm.fit_ticker = lambda *a, **k: calls.append(1) or orig(*a, **k)
    try:
        must_raise(OH.HeldOutError, CDm.forecast, late(p, col, when), cell(0.5, (1, 2)), 5, "dev", tickers=("AFLT",))
        assert not calls, "счёт начался до отказа"
    finally:
        CDm.fit_ticker = orig


@pytest.mark.parametrize("col,when", [("date", "2026-02-04"), ("tp5", "2026-02-04"), ("tp1", "2026-03-02"), ("tp22", "2026-02-27"), ("date", "2026-03-02")])
def test_late_date_or_target_refused_before_counting(panel, col, when):
    check_guard(CD, panel, col, when)


@pytest.mark.parametrize("fn", [lambda p, c: CD.forecast(p, c, 5, "dev", tickers=("AFLT",)), lambda p, c: CD.run_test(p, c, 5, tickers=("AFLT",))])
def test_both_entry_points_guarded(panel, fn):
    must_raise(OH.HeldOutError, fn, late(panel, "tp22", "2026-02-04"), cell(0.5, (1, 2)))


def test_boundary_03_02_2026_included(panel):
    OH.guard_panel(late(panel, "tp22", "2026-02-03"))
    OH.guard_frame(pd.DataFrame({"date": [pd.Timestamp("2026-02-03")], "tp": [pd.Timestamp("2026-02-03")]}), "x")
    must_raise(OH.HeldOutError, OH.guard_frame, pd.DataFrame({"date": [pd.Timestamp("2026-02-03")], "tp": [pd.Timestamp("2026-02-04")]}), "x")


@pytest.mark.parametrize("path", ["data/fwd/models/x.parquet", "/a/b/data/fwd2/z", "/x/OTL/s.csv", "/x/test_locked/a", "/x/.env", "data/OTL_2026/a.csv"])
def test_forbidden_paths_refused(path):
    must_raise(OH.PathError, OH.check_path, path)


@pytest.mark.parametrize("path", ["/x/data/features/features_all.parquet", "moex_volatility/data/features/features_all.parquet", "/x/data/regen/gl3v/HARJ/CENTR/a.parquet"])
def test_allowed_paths_pass(path):
    assert OH.check_path(path) == path


def test_panel_loading_goes_through_path_check(monkeypatch):
    monkeypatch.setattr(SH.data, "FEATURES_DISS", "/x/data/fwd/features.parquet")
    must_raise(OH.PathError, SH.load_panel, "full")


def test_audit_reports_forbidden_open(tmp_path):
    f = tmp_path / "test_locked" / "a.csv"
    f.parent.mkdir()
    f.write_text("a\n1\n", encoding="utf-8")
    ok = tmp_path / "ok.csv"
    ok.write_text("a\n1\n", encoding="utf-8")
    OH.start()
    with OH.patches():
        pd.read_csv(f)
        open(f, encoding="utf-8").close()
    OH.stop()
    rep = OH.report()
    assert rep["n_forbidden"] == 1 and rep["forbidden"][0].endswith("a.csv")
    OH.start()
    with OH.patches():
        pd.read_csv(ok)
    OH.stop()
    assert OH.report()["n_forbidden"] == 0 and OH.report()["n_opened"] >= 1


def test_mutant_panel_guard_removed_is_caught(panel):
    m = load_mutant(CD_MOD, "    OH.guard_panel(p)\n    X, ok, yt, date, tp, tk, base = _inputs(p, c, h, excl)", "    X, ok, yt, date, tp, tk, base = _inputs(p, c, h, excl)", "noguard")
    assert killed_assert(check_guard, m, panel, "tp5", "2026-02-04")


def test_mutant_limit_shifted_by_a_day_is_caught(panel):
    m = load_mutant(OH_MOD, "lim = S.LIMIT if limit is None else limit", "lim = (S.LIMIT + pd.Timedelta(days=1)) if limit is None else limit", "lim")
    assert killed_assert(must_raise, m.HeldOutError, m.guard_panel, late(panel, "tp5", "2026-02-04"))


def test_mutant_path_guard_removed_is_caught():
    m = load_mutant(OH_MOD, "    if FORBID.search(p):\n        raise PathError", "    if False:\n        raise PathError", "nopath")
    assert killed_assert(must_raise, m.PathError, m.check_path, "data/fwd/a")
