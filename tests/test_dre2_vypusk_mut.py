"""E5T / лист E4b, мутанты `dre2_vypusk` (копии модуля в DRE2_MUT_DIR): граница статуса, суббота, вечерняя сессия d, заморозка, пояс, sha входов (№ 178), валидация, запись."""
import copy
import datetime as dt
import tempfile
from pathlib import Path

import pytest

from dre2_helpers import IO, assert_caught, guard, refuses  # noqa: F401
import test_dre2_vypusk
from test_dre2_vypusk import FRI, MON, SAT, THU, WED, at, rec_args


def c_boundary(m):
    assert m.status_of(at(SAT, "09:50"), FRI, MON, True) == ("retro", False)
    assert m.status_of(at(THU, "06:50"), WED, THU, True) == ("retro", False)


def c_saturday(m):
    assert m.status_of(at(SAT, "10:00"), FRI, MON, True) == ("retro", False) and m.first_session_start(FRI, MON) == at(SAT, "09:50")


def _cal(rows):
    return test_dre2_vypusk.CAL(rows)


def c_cal_real_dates(m):
    """27.11 → 06:50 30.11 (28–29.11 без торгов), 20.11 → 09:50 21.11: по строкам r3."""
    from models_v2.s19 import dre2_cal as C
    p = C.load_pit_r3()
    assert m.first_session_start("2026-11-27", "2026-11-30", p) == at("2026-11-30", "06:50")
    assert m.first_session_start("2026-11-20", "2026-11-23", p) == at("2026-11-21", "09:50")
    assert m.status_of(at(SAT, "12:00"), FRI, MON, True, p) == ("prospective", True)


def c_cal_announced(m):
    assert m.first_session_start(FRI, MON, _cal([("2026-11-28", "weekend_trading", "2026-11-27 18:41")])) == at(MON, "06:50")


def c_cal_announced_boundary(m):
    assert m.first_session_start(FRI, MON, _cal([("2026-11-28", "weekend_trading", "2026-11-27 18:40")])) == at(SAT, "09:50")


def c_cal_kind(m):
    assert m.first_session_start(FRI, MON, _cal([("2026-11-28", "weekday_closed", "2026-11-01 10:00")])) == at(MON, "06:50")


def c_cal_date(m):
    assert m.first_session_start(FRI, MON, _cal([("2026-11-21", "weekend_trading", "2026-11-01 10:00")])) == at(MON, "06:50")


def c_cal_none(m):
    assert m.first_session_start(FRI, MON, None) == at(SAT, "09:50")


def c_cal_not_passed(m):
    assert m.build_record(**rec_args(issued_at=at(SAT, "10:00"), cal=_cal([])))["status"] == "prospective"


def c_started(m):
    r = m.build_record(**rec_args(issued_at=at(FRI, "19:14"), started_at=at(FRI, "19:00")))
    assert r["started_at"] == at(FRI, "19:00").isoformat() and r["issued_at"] == at(FRI, "19:14").isoformat()
    n = m.refusal_record(FRI, "x", at(FRI, "19:30"), started_at=at(FRI, "19:00"))
    assert n["started_at"] == at(FRI, "19:00").isoformat() and n["issued_at"] == at(FRI, "19:30").isoformat()


def c_started_core(m):
    a = m.build_record(**rec_args(started_at=at(FRI, "19:00")))
    b = m.build_record(**rec_args(started_at=at(FRI, "19:10")))
    assert m.core(a) == m.core(b)


def c_delay_from_started(m):
    assert m.build_record(**rec_args(issued_at=at(FRI, "19:14"), started_at=at(FRI, "19:00")))["delay_min"] == 24.0


def c_evening(m):
    assert m.status_of(at(FRI, "19:14"), FRI, MON, True) == ("prospective", True)


def c_freeze(m):
    assert m.status_of(at(FRI, "19:14"), FRI, MON, False) == ("retro", True)


def c_tz(m):
    refuses(IO.Refusal, m.status_of, dt.datetime(2026, 11, 27, 19, 14), FRI, MON, True)


def c_upto(m):
    got = m.inputs_upto({"data/fwd2/SBER/SBER_2026-11-27_main.parquet": "2", "data/fwd2/SBER/SBER_2026-11-30_main.parquet": "4"}, FRI)
    assert set(got) == {"data/fwd2/SBER/SBER_2026-11-27_main.parquet"}, "файл дня d + 1 вошёл в sha входов (№ 178)"


def c_nonfinite(m):
    r = m.build_record(**rec_args())
    r["F"]["DRe"] = float("nan")
    refuses(IO.Refusal, m.validate, r)
    r["F"]["DRe"] = 1.0
    r["F"]["K2"] = -1.0
    refuses(IO.Refusal, m.validate, r)


def c_keys(m):
    r = m.build_record(**rec_args())
    r["extra"] = 1
    refuses(IO.Refusal, m.validate, r)


def c_write(m):
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "d.jsonl"
        r = m.build_record(**rec_args())
        assert m.write_record(r, f) == "appended"
        o = copy.deepcopy(r)
        o["F"]["DRe"] += 1e-9
        refuses(IO.Refusal, m.write_record, o, f)
        assert len(m.read_rows(f)) == 1


def c_late_refusal(m):
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "d.jsonl"
        m.write_record(m.build_record(**rec_args()), f)
        refuses(IO.Refusal, m.write_record, m.refusal_record(FRI, "поздний отказ", at(FRI, "20:00")), f)


def c_core(m):
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "d.jsonl"
        r = m.build_record(**rec_args())
        m.write_record(r, f)
        assert m.write_record(m.build_record(**rec_args(issued_at=at(SAT, "11:00"))), f) == "noop"


def c_delay(m):
    assert m.build_record(**rec_args())["delay_min"] == 24.0


def c_runlog(m):
    with tempfile.TemporaryDirectory() as td:
        refuses(IO.Refusal, m.append_runlog, {"v": "x"}, Path(td) / "l.jsonl")


CASES = [
    ("status_boundary_inclusive", c_boundary, [("before = issued_at < first_session_start(d, t_plus_exp, cal)", "before = issued_at <= first_session_start(d, t_plus_exp, cal)")]),
    ("weekend_session_ignored", c_saturday, [("        if c.weekday() >= 5 and _weekend_session(c, _day(d), cal):", "        if False:")]),
    ("weekend_calendar_ignored", c_cal_real_dates, [("        if c.weekday() >= 5 and _weekend_session(c, _day(d), cal):", "        if c.weekday() >= 5:")]),
    ("weekend_announced_not_filtered", c_cal_announced, [("return bool((pd.to_datetime(r[\"announced_at\"]) <= d + pd.Timedelta(hours=18, minutes=40)).any())", "return bool(len(r))")]),
    ("weekend_announced_boundary_exclusive", c_cal_announced_boundary, [("announced_at\"]) <= d + pd.Timedelta(hours=18, minutes=40)", "announced_at\"]) < d + pd.Timedelta(hours=18, minutes=40)")]),
    ("weekend_announced_late_boundary", c_cal_announced, [("announced_at\"]) <= d + pd.Timedelta(hours=18, minutes=40)", "announced_at\"]) <= d + pd.Timedelta(hours=19, minutes=40)")]),
    ("weekend_kind_ignored", c_cal_kind, [(" & (cal[\"kind\"] == \"weekend_trading\")]", "]")]),
    ("weekend_date_ignored", c_cal_date, [("(pd.to_datetime(cal[\"date\"]) == c) & ", "")]),
    ("calendar_none_not_conservative", c_cal_none, [("    if cal is None:\n        return True", "    if cal is None:\n        return False")]),
    ("build_record_cal_not_passed", c_cal_not_passed, [("st, before = status_of(issued_at, d, t_plus_exp, freeze_ok, cal)", "st, before = status_of(issued_at, d, t_plus_exp, freeze_ok)")]),
    ("started_at_ignored", c_started, [('"started_at": (started_at or issued_at).isoformat(), "issued_at"', '"started_at": issued_at.isoformat(), "issued_at"')]),
    ("refusal_started_at_ignored", c_started, [("started_at=(started_at or issued_at).isoformat(), issued_at=issued_at.isoformat(), status=ST_N", "started_at=issued_at.isoformat(), issued_at=issued_at.isoformat(), status=ST_N")]),
    ("started_at_in_core", c_started_core, [('TIME_KEYS = ("started_at", "issued_at", ', 'TIME_KEYS = ("issued_at", ')]),
    ("delay_from_started_at", c_delay_from_started, [("(issued_at - dt.datetime(d0.year", "((started_at or issued_at) - dt.datetime(d0.year")]),
    ("evening_of_d_counts_as_session", c_evening, [("    c, t = _day(d) + pd.Timedelta(days=1), _day(t_plus_exp)", "    dd = _day(d)\n    return dt.datetime(dd.year, dd.month, dd.day, 19, 0, tzinfo=MSK)\n    c, t = _day(d) + pd.Timedelta(days=1), _day(t_plus_exp)")]),
    ("freeze_ignored_in_status", c_freeze, [("return (ST_P if before and freeze_ok else ST_R), bool(before)", "return (ST_P if before else ST_R), bool(before)")]),
    ("naive_time_accepted", c_tz, [("if issued_at.tzinfo is None:", "if False:")]),
    ("inputs_of_later_days_kept", c_upto, [("if m and max(m) > _day(d).date().isoformat():", "if False:")]),
    ("nonfinite_f_accepted", c_nonfinite, [('if set(rec["F"]) != set(F_KEYS) or not all(_finite(v) and v > 0 for v in rec["F"].values()):', 'if set(rec["F"]) != set(F_KEYS):')]),
    ("extra_keys_accepted", c_keys, [("if set(rec) != set(KEYS):", "if False:")]),
    ("repeat_d_other_content_appended", c_write, [('raise IO.Refusal("d=%s уже записан иным содержимым — инцидент; в критерий идёт первая строка" % rec["d"])', "return IO.append_line(path, rec)")]),
    ("refusal_after_issue_allowed", c_late_refusal, [('raise IO.Refusal("d=%s уже выпущен — строка «нет выпуска» запрещена" % rec["d"])', "pass")]),
    ("time_fields_in_core", c_core, [("if k not in TIME_KEYS}", "if True}")]),
    ("delay_from_18_40", c_delay, [("d0.day, 18, 50, tzinfo=MSK)", "d0.day, 18, 40, tzinfo=MSK)")]),
    ("runlog_version_unchecked", c_runlog, [('if row.get("v") != RUNLOG_VERSION:', "if False:")]),
]


@pytest.mark.parametrize("tag,check,edits", CASES, ids=[c[0] for c in CASES])
def test_vypusk_mutant_is_caught(tag, check, edits):
    assert_caught(check, "dre2_vypusk", edits, tag)
