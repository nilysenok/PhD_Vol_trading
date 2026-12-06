"""HARJ-OKNO, охрана отложенной выборки: дата прогноза или цели позже 03.02.2026 — отказ (граница включается); период А не принимает 2026; запрещённые пути (`data/fwd*`, `OTL`, `test_locked/`, `.env`) распознаются
и хук аудита их ловит; даты позже границы в тексте выходов находятся. Мутант M5: охрана снята (дата позже 03.02.2026 проходит) — проверки ниже падают."""
from __future__ import annotations

from unittest import mock

import pandas as pd

from models_v2.gl3v.harj_gl3 import g3_ohrana as O
from models_v2.gl3v.harj_okno import ok_metriki as MK, ok_ohrana as OH, ok_spec as S
from tests.s_harj_pod_kit import killed


def frame(dates, tps=None, year_ticker="AAA") -> pd.DataFrame:
    n = len(dates)
    tps = tps or dates
    return pd.DataFrame({"date": pd.to_datetime(dates), "ticker": year_ticker, "rv": 1e-3, "f": 1e-3, "tp": pd.to_datetime(tps), "repl": False, "step": 2026, "n_train": 300, "anchor": "2026-01-01", "f_nof": 1e-3}).iloc[:n]


def refuses(fn) -> bool:
    try:
        fn()
    except OH.HeldOutError:
        return True
    return False


def check_guard() -> None:
    """Известный ответ: 03.02.2026 проходит; 04.02.2026 (дата прогноза или цели) и 02.03.2026 — отказ."""
    OH.assert_frame(frame(["2026-02-03"]), "граница")
    for late in ("2026-02-04", "2026-03-02", "2026-06-01"):
        assert refuses(lambda late=late: OH.assert_frame(frame([late]), "дата")), late
        assert refuses(lambda late=late: OH.assert_frame(frame(["2026-01-05"], [late]), "цель")), late


def test_boundary_included_and_later_dates_refused():
    check_guard()


def test_period_frames_refuse_late_dates_and_period_a_refuses_2026():
    R = {"full": {1: frame(["2025-12-30"], ["2026-01-02"])}, "y2026": {1: frame(["2026-02-03"])}}
    assert len(MK.frames(R, 1, "B")) == 2 and len(MK.frames(R, 1, "A")) == 1
    late = {"full": R["full"], "y2026": {1: frame(["2026-02-04"], ["2026-02-04"])}}
    assert refuses(lambda: MK.frames(late, 1, "B")), "период Б принял дату 04.02.2026"
    bad_a = {"full": {1: frame(["2026-01-15"])}, "y2026": R["y2026"]}
    try:
        MK.frames(bad_a, 1, "A")
        raise AssertionError("период А принял строку 2026 года")
    except ValueError:
        pass


def test_m5_guard_removed_is_caught():
    with mock.patch.object(O, "assert_limit", lambda *a, **k: None):
        assert killed(check_guard), "мутант «дата позже 03.02.2026 проходит» не пойман"
    check_guard()


def test_forbidden_path_patterns():
    for p in ("/x/PhD/data/fwd/models/z.npz", "data/fwd_mkt/a.parquet", "/x/OTL/rehearsal/a.csv", "/x/test_locked/f.parquet", "/x/.env", "/x/.env.local"):
        assert OH.FORBID.search(p), p
    for p in ("/x/data/regen/gl3v/HARJ/OKNO/OK.W1.h1.full.parquet", "/x/moex_volatility/data/features/features_all.parquet", "/x/docs/plany/harj/OKNO/OKNO_M17.csv", "/x/models_v2/gl3v/harj_okno/ok_dm.py"):
        assert not OH.FORBID.search(p), p


def test_audit_hook_catches_forbidden_open_and_pandas_read():
    OH.start()
    try:
        for fn in (lambda: open("/nonexistent/data/fwd/x.csv"), lambda: pd.read_csv("/nonexistent/OTL/y.csv")):
            try:
                with OH.patches():
                    fn()
            except (FileNotFoundError, OSError):
                pass
        rep = OH.report()
    finally:
        OH.stop()
    assert rep["n_forbidden"] == 2 and any("data/fwd" in p for p in rep["forbidden"]) and any("OTL" in p for p in rep["forbidden"]), rep
    OH.start()
    try:
        with OH.patches():
            pd.read_csv(S.DOCS / "OKNO_M17.csv", comment="#") if (S.DOCS / "OKNO_M17.csv").exists() else None
        assert OH.report()["n_forbidden"] == 0
    finally:
        OH.stop()


def test_late_dates_in_text():
    assert OH.late_dates("до 03.02.2026 и 2026-02-03; 2014-06-09, 09.06.2014") == []
    assert OH.late_dates("2026-02-04") == ["2026-02-04"] and OH.late_dates("с 02.03.2026") == ["2026-03-02"]
    assert OH.late_dates("версия 2.0.2, число 12.34.5678") == []
