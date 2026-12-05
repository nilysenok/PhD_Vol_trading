"""Лист В13-T19K: тест 2019 с календарём «как известно на день d». Синтетика в tmp_path: сети и реальных данных нет (кроме одной проверки sha реального файла календаря, пропуск без файла).

Мутанты: календарь, знающий расписание, объявленное после d (`known_from` подменён) — тест-утверждение `_no_peek` падает; перепутанный знак флагов; полный ряд читается без фильтра года.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from models_v2.gl3v.lgbm_h22c import cal
from models_v2.gl3v.lgbm_h22g import window as WG
from models_v2.gl3v.lgbm_h22m import window as WM
from models_v2.gl3v.lgbm_t19 import cut, h22, pitk, t19k
from models_v2.gl3v.common.m17 import N_TICKERS

COLS = "date,trading,known_from,known_to,version,source,note\n"
LAST = pd.Timestamp("2019-12-30")


def _csv(path, rows) -> None:
    path.write_text(COLS + "".join(f"{d},{t},{kf},{kt},1,s,\n" for d, t, kf, kt in rows), encoding="utf-8")


def _bdays(a, b) -> list:
    return [(d.date().isoformat(), 1, "2019-01-01", "") for d in pd.bdate_range(a, b)]


def _pit_file(tmp_path):
    """Будни 2019-01-02…2019-12-30 (известны с 1 января), суббота 2019-11-23 — торговая версия, объявленная 2019-11-01; строки 2020 года (в память попасть не должны)."""
    p = tmp_path / "kalendar_pit.csv"
    rows = _bdays("2019-01-02", "2019-12-30") + [("2019-11-23", 1, "2019-11-01", "")] + _bdays("2020-01-09", "2020-01-31")
    _csv(p, sorted(rows))
    return p


def _expected_target(d: str, extra: list) -> pd.Timestamp:
    """t⁺ = d + 22 сессии: независимый счёт по списку будней и дополнительных торговых дней."""
    s = sorted(set(pd.bdate_range("2019-01-02", "2019-12-30")) | {pd.Timestamp(x) for x in extra})
    return s[s.index(pd.Timestamp(d)) + 22]


def _no_peek(days: pd.DataFrame) -> None:
    """До объявления (d = 2019-10-30) субботы 2019-11-23 в календаре нет; после (d = 2019-11-04) она — сессия."""
    t = cal.target_dates(days, np.array(["2019-10-30", "2019-11-04"], dtype="datetime64[ns]"))
    assert t[0] == _expected_target("2019-10-30", []), "календарь видит расписание, объявленное после d"
    assert t[1] == _expected_target("2019-11-04", ["2019-11-23"]), "объявленная версия не видна после объявления"


def test_pit_reader_predicate_and_visible_from(tmp_path):
    log: list = []
    days = pitk.read_days_pit(_pit_file(tmp_path), log, sha=None)
    assert days["date"].max() == LAST and (days["date"] < cut.LIMIT).all(), "строка календаря с датой ≥ 2019-12-31 попала в память"
    assert log[0]["max_date"] == "2019-12-30" and log[0]["until"] == str(cut.LIMIT.date()) and not cut.reads_problems(log)
    _no_peek(days)


def test_mutant_calendar_knowing_future_schedule_is_caught(tmp_path, monkeypatch):
    p = _pit_file(tmp_path)
    _no_peek(pitk.read_days_pit(p, sha=None))  # честный читатель проходит то же утверждение
    monkeypatch.setattr(pitk, "known_from_of", lambda d: pd.Series(pd.Timestamp("2000-01-01"), index=d.index))  # мутант: всё известно заранее
    with pytest.raises(AssertionError, match="объявленное после d"):
        _no_peek(pitk.read_days_pit(p, sha=None))


def test_pit_reader_refuses_wrong_sha_before_reading_rows(tmp_path):
    p = _pit_file(tmp_path)
    with pytest.raises(SystemExit, match="строки не читались"):
        pitk.read_days_pit(p, sha="0" * 64)


def test_pit_reader_refuses_row_after_limit_in_memory(tmp_path, monkeypatch):
    p = _pit_file(tmp_path)
    monkeypatch.setattr(pitk.Fr, "_read_csv_until", lambda path, lim, strict, **kw: pd.read_csv(path, **kw))  # мутант: предикат при чтении снят
    with pytest.raises(cut.CutError):
        pitk.read_days_pit(p, sha=None)


@pytest.mark.skipif(not WM.CAL_PIT.exists(), reason="нет data/ в копии")
def test_real_calendar_file_sha_and_2019_versions():
    d = pitk.read_days_pit()
    assert d["date"].max() == LAST and (d["known_from"] <= d["date"]).all()
    y = d[d["date"].dt.year == 2019]
    assert len(y) == 252 and (y["known_from"] == pd.Timestamp("2019-01-01")).all(), "2019: 252 сессии, расписание известно с 1 января"


def test_old_calendar_through_new_code_equals_h22_calendar(tmp_path):
    ext = tmp_path / "ext"
    (ext / "data/calendar").mkdir(parents=True)
    (ext / WG.CAL_DAYS).write_text("date\n" + "".join(f"{d.date()}\n" for d in pd.bdate_range("2019-01-02", "2020-01-31")), encoding="utf-8")
    (ext / WG.CAL_EXPS).write_text("date,event,known_from,vneplan,known_to\n2019-12-19,x,2019-01-01,,\n2020-03-19,x,2019-01-01,,\n", encoding="utf-8")
    d0, e0 = h22.calendar(ext)
    d1, e1 = pitk.days_exp("old", ext)
    pd.testing.assert_frame_equal(d0, d1)
    pd.testing.assert_frame_equal(e0, e1)
    assert d1["date"].max() == LAST and e1["date"].max() == pd.Timestamp("2019-12-19"), "строки 2020 года попали в память"
    with pytest.raises(SystemExit):
        pitk.days_exp("новый", ext)


def _run(tcal_new, f_new, coef_new=None, g2_new=None) -> tuple:
    """Две «прогонки» на 4 строках: старая и новая — для `flags`."""
    nat = np.datetime64("NaT")
    base = {"tcal": np.array([nat, "2019-02-01", "2019-02-02", "2019-02-03"], dtype="datetime64[ns]"), "tcat": np.array([-1, 3, 4, 5]), "coef": np.array([0.0, 0.1, 0.2, 0.3]),
            "g2": np.array([0.0, 0.0, 0.5, 0.0]), "ENSK1": {True: np.array([1.0, 2.0, 3.0, 4.0])}}
    new = {"tcal": tcal_new, "tcat": np.array([5, 3, 6, 5]), "coef": coef_new if coef_new is not None else base["coef"], "g2": g2_new if g2_new is not None else base["g2"], "ENSK1": {True: f_new}}
    return base, new


def test_flags_known_answer_and_swapped_sign_mutant():
    D = pd.DataFrame({"date": pd.to_datetime(["2018-12-20", "2019-01-10", "2019-01-11", "2019-01-14"])})
    t_new = np.array(["2019-01-21", "2019-02-01", np.datetime64("NaT"), "2019-02-04"], dtype="datetime64[ns]")  # строка 0 получила дату, 2 потеряла, 3 сменила
    old, new = _run(t_new, np.array([1.5, 2.0, 3.0, 4.2]), np.array([0.4, 0.1, 0.0, 0.3]), np.array([0.0, 0.0, 0.0, 0.6]))
    f = pitk.flags(old, new, D, "ENSK1").set_index("год_даты_d")
    a, b = f.loc[2018], f.loc[2019]
    assert (a["строк"], a["получили_дату_цели"], a["получили_поправку"], a["прогноз_изменён"]) == (1, 1, 1, 1)
    assert (b["строк"], b["потеряли_дату_цели"], b["сменили_дату_цели"], b["потеряли_поправку"], b["потеряли_K1"], b["получили_K1"], b["прогноз_изменён"]) == (3, 1, 1, 1, 1, 1, 1)
    sw = pitk.flags(new, old, D, "ENSK1").set_index("год_даты_d")  # мутант: старое и новое перепутаны
    assert sw.loc[2018, "потеряли_дату_цели"] == 1 and sw.loc[2018, "получили_дату_цели"] == 0, "знак флага получили/потеряли не различается"


def test_open_full_reader_returns_only_2019_rows(tmp_path):
    d = pd.to_datetime(["2018-12-28", "2019-01-09", "2019-12-30", "2020-01-09", "2026-03-03"])
    pq.write_table(pa.Table.from_pandas(pd.DataFrame({"date": d, "ticker": "AFLT", "rv": 1.0, "f": 2.0, "tcal": d, "tpan": d}), preserve_index=False), tmp_path / "H22-11.ENS.K.full.h22.parquet")
    log: list = []
    t = pitk.read_open_2019("H22-11.ENS", log, tmp_path)
    assert list(t["date"]) == [pd.Timestamp("2019-01-09"), pd.Timestamp("2019-12-30")] and log[0]["max_date"] == "2019-12-30" and not cut.reads_problems(log)


def _frame(f_mult: float) -> tuple:
    d = pd.to_datetime(["2018-06-01", "2019-03-01", "2019-03-04"])
    D = pd.DataFrame({"date": np.repeat(d, N_TICKERS), "ticker": list("ABCDEFGHIJKLMNOPQ") * 3, "rv": 1.0})
    return D, np.full(len(D), f_mult), (D["date"].dt.year == 2019).to_numpy()


def test_m17_known_answer_only_2019_rows():
    """f = 2·rv: r = 0,5 → QLIKE = 0,5 + ln 2 − 1; f = rv — 0; строка 2018 года в оценку не входит."""
    D, f, m = _frame(2.0)
    v, n, tab = t19k.m17_of(D, np.where(D["date"].dt.year == 2018, 1.0, f), m)
    assert n == 2 * N_TICKERS and v == pytest.approx(0.5 + np.log(2) - 1, abs=1e-12) and len(tab) == N_TICKERS
    D1, f1, m1 = _frame(1.0)
    assert t19k.m17_of(D1, f1, m1)[0] == 0.0
    with pytest.raises(ValueError):
        t19k.m17_of(D, f, m & (D["ticker"] != "A").to_numpy())  # в оценке 16 бумаг → отказ
