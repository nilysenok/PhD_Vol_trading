"""E5T / лист E4b, `dre2_vypusk`: формат `dre-fwd-1` (ключи писателя = ключи спецификации, № 172), статус даты (prospective / retro), sha входов только по дням ≤ d (№ 178), запись только дописыванием."""
import copy
import datetime as dt
import re

import pandas as pd
import pytest

from dre2_helpers import DRE, IO, guard, refuses  # noqa: F401
from models_v2.s19 import dre2_vypusk as VY

MSK = VY.MSK
at = lambda day, hm: dt.datetime.fromisoformat("%sT%s:00+03:00" % (day, hm))  # noqa: E731
FRI, MON, SAT, WED, THU = "2026-11-27", "2026-11-30", "2026-11-28", "2026-12-02", "2026-12-03"


def rec_args(**kw):
    F = {k: 1.5 + i for i, k in enumerate(VY.F_KEYS)}
    a = dict(d=FRI, t_plus_exp=MON, t_plus_changed=False, issued_at=at(FRI, "19:14"), F=F, lnA={k: 0.01 for k in VY.TRIPLE}, active={k: True for k in VY.TRIPLE},
             masked={k: False for k in VY.TRIPLE}, window={"SBER": {}}, refit={k: "2026-11-02" for k in VY.REFIT_KEYS}, years={k: 2026 for k in VY.YEARS_KEYS}, sha_code="a" * 64, freeze="b" * 64,
             sha_inputs={"data/fwd2/SBER/SBER_2026-11-27_main.parquet": "c" * 64}, arx="ok", freeze_ok=True)
    a.update(kw)
    return a


def rec(**kw):
    return VY.build_record(**rec_args(**kw))


@pytest.mark.parametrize("d,tp,issued,freeze_ok,status,before", [
    (FRI, MON, at(FRI, "19:14"), True, "prospective", True),                  # пятница вечером → до субботней сессии
    (FRI, MON, at(FRI, "23:59"), True, "prospective", True),                  # вечерняя сессия самого d сессией «после d» не считается
    (FRI, MON, at(SAT, "09:49"), True, "prospective", True),
    (FRI, MON, at(SAT, "09:50"), True, "retro", False),                       # граница строгая: запись ровно в начале сессии — уже retro
    (FRI, MON, at(SAT, "09:51"), True, "retro", False),
    (FRI, MON, at(MON, "06:49"), True, "retro", False),                       # сессии выходного дня (09:50 сб) уже начались
    (WED, THU, at(WED, "22:00"), True, "prospective", True),
    (WED, THU, at(THU, "06:49"), True, "prospective", True),
    (WED, THU, at(THU, "06:50"), True, "retro", False),
    (WED, THU, at(THU, "06:51"), True, "retro", False),
    (FRI, MON, at(FRI, "19:14"), False, "retro", True),                       # код ≠ заморозке → retro, хотя до сессии
])
def test_status_of_table(d, tp, issued, freeze_ok, status, before):
    assert VY.status_of(issued, d, tp, freeze_ok) == (status, before)


def test_status_of_refusals_and_session_starts():
    refuses(IO.Refusal, VY.status_of, dt.datetime(2026, 11, 27, 19, 14), FRI, MON, True)            # без часового пояса
    refuses(IO.Refusal, VY.first_session_start, MON, FRI)                                          # t⁺ ≤ d
    refuses(IO.Refusal, VY.first_session_start, FRI, FRI)
    assert VY.first_session_start(FRI, MON) == at(SAT, "09:50")
    assert VY.first_session_start(WED, THU) == at(THU, "06:50")
    assert VY.first_session_start("2026-12-01", "2026-12-03") == at("2026-12-03", "06:50"), "закрытый будний день между d и t⁺ сессий не добавляет"
    assert VY.first_session_start("2026-12-04", "2026-12-08") == at("2026-12-05", "09:50"), "пт → вт (пн закрыт): суббота"
    assert VY.first_session_start("2026-11-26", "2026-11-30") == at("2026-11-28", "09:50")


def test_status_vs_real_r3_weekend_rows_and_conservative_case():
    import pandas as pd
    from models_v2.s19 import dre2_cal as C
    p = C.load_pit_r3()
    wt = p[(p["kind"] == "weekend_trading") & (p["date"] >= pd.Timestamp("2026-01-01"))]
    assert len(wt) and (wt["date"].dt.dayofweek >= 5).all()
    for s in wt["date"][wt["date"].dt.dayofweek == 5]:                         # торговая суббота календаря: пт-вечер → пн, сессия 09:50 в субботу
        fri = (s - pd.Timedelta(days=1)).date().isoformat()
        mon = (s + pd.Timedelta(days=2)).date().isoformat()
        assert VY.status_of(at(s.date().isoformat(), "10:00"), fri, mon, True) == ("retro", False)
        assert VY.status_of(at(fri, "19:10"), fri, mon, True) == ("prospective", True)
    # 28.11.2026 по r3 — выходной без торгов; код всё равно считает 09:50 субботы началом сессии (консервативно: честная запись сб 10:00 → пн 06:49 получит retro)
    assert VY.status_of(at(SAT, "12:00"), FRI, MON, True) == ("retro", False)


def test_build_record_keys_equal_spec_keys_and_units():
    r = rec()
    assert set(r) == set(VY.KEYS) and r["v"] == "dre-fwd-1" and r["status"] == "prospective" and r["half"] == "перспективная" and r["before_any_session"] is True
    assert r["delay_min"] == 24.0 and r["cut"] == "2026-11-27T18:40" and r["issued_at"] == "2026-11-27T19:14:00+03:00" and r["reason"] is None
    assert list(r["F"]) == list(VY.F_KEYS) and r["units"] == VY.UNITS
    assert rec(issued_at=at(SAT, "10:00"))["status"] == "retro" and rec(issued_at=at(SAT, "10:00"))["half"].startswith("ретро")


def _spec_top_keys():
    txt = (DRE / "SPEC_E2_E4.md").read_text(encoding="utf-8")
    block = txt.split("## 4. Формат записи выпуска")[1].split("```")[1]
    out, depth, i, instr = [], 0, 0, False
    while i < len(block):
        ch = block[i]
        if instr:
            if ch == "\\":
                i += 1
            elif ch == '"':
                instr = False
        elif ch == "#":
            i = block.index("\n", i)
            continue
        elif ch == '"':
            m = re.match(r'"(\w+)"\s*:', block[i:])
            if m and depth == 1:
                out.append(m.group(1))
            instr = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
        i += 1
    return out


def test_writer_keys_equal_reader_spec_keys_no172():
    """Писатель = формат SPEC разд. 4, кроме нового ключа `started_at` (добавлен 20.11 по VERIFY_E п. 5; SPEC не обновлён — см. следующий тест): порядок остальных ключей тот же."""
    assert [k for k in VY.KEYS if k != "started_at"] == _spec_top_keys(), "ключи писателя ≠ ключам формата в SPEC_E2_E4 разд. 4"
    assert VY.KEYS.index("started_at") == VY.KEYS.index("issued_at") - 1 and "started_at" in VY.TIME_KEYS


@pytest.mark.xfail(strict=True, reason="E5T-D3 (документ): `started_at` есть у писателя (`dre2_vypusk.KEYS`, TIME_KEYS), но не в блоке формата SPEC_E2_E4.md разд. 4 — читатель по SPEC не знает ключа; SPEC правит координатор/автор")
def test_spec_section4_lists_started_at():
    assert "started_at" in _spec_top_keys()


CAL = lambda rows: pd.DataFrame(rows, columns=["date", "kind", "announced_at"]).assign(date=lambda x: pd.to_datetime(x["date"]), announced_at=lambda x: pd.to_datetime(x["announced_at"]))  # noqa: E731
WT = "weekend_trading"


@pytest.mark.parametrize("d,tp,issued,status,before", [
    ("2026-11-20", "2026-11-23", at("2026-11-21", "09:49"), "prospective", True),      # сб 21.11 — сессия выходного дня (r3: weekend_trading, объявлено 2025-12-30)
    ("2026-11-20", "2026-11-23", at("2026-11-21", "09:50"), "retro", False),
    ("2026-11-20", "2026-11-23", at("2026-11-23", "06:49"), "retro", False),
    ("2026-11-27", "2026-11-30", at("2026-11-28", "12:00"), "prospective", True),     # 28–29.11 без торгов (r3) → граница 06:50 пн 30.11
    ("2026-11-27", "2026-11-30", at("2026-11-29", "23:00"), "prospective", True),
    ("2026-11-27", "2026-11-30", at("2026-11-30", "06:49"), "prospective", True),
    ("2026-11-27", "2026-11-30", at("2026-11-30", "06:50"), "retro", False),
    ("2026-12-04", "2026-12-07", at("2026-12-06", "20:00"), "prospective", True),     # 05–06.12 без торгов
    ("2026-12-04", "2026-12-07", at("2026-12-07", "06:50"), "retro", False),
    ("2026-12-11", "2026-12-14", at("2026-12-12", "09:49"), "prospective", True),     # 12–13.12 — weekend_trading
    ("2026-12-11", "2026-12-14", at("2026-12-12", "09:50"), "retro", False),
])
def test_status_on_real_dates_uses_r3_weekend_trading(d, tp, issued, status, before):
    from models_v2.s19 import dre2_cal as C
    assert VY.status_of(issued, d, tp, True, C.load_pit_r3()) == (status, before)
    assert VY.status_of(issued, d, tp, False, C.load_pit_r3())[1] is before and VY.status_of(issued, d, tp, False, C.load_pit_r3())[0] == "retro"


def test_first_session_start_real_dates():
    from models_v2.s19 import dre2_cal as C
    p = C.load_pit_r3()
    assert [VY.first_session_start(d, t, p) for d, t in (("2026-11-20", "2026-11-23"), ("2026-11-27", "2026-11-30"), ("2026-12-04", "2026-12-07"), ("2026-12-11", "2026-12-14"))] == [
        at("2026-11-21", "09:50"), at("2026-11-30", "06:50"), at("2026-12-07", "06:50"), at("2026-12-12", "09:50")]


def test_weekend_session_known_only_if_announced_by_d_18_40_and_kind_weekend_trading():
    F, M = "2026-11-27", "2026-11-30"
    base_row = ("2026-11-28", WT, "2026-11-27 18:40")
    assert VY.first_session_start(F, M, CAL([base_row])) == at(SAT, "09:50"), "объявлено ровно в d 18:40 — известно"
    assert VY.first_session_start(F, M, CAL([("2026-11-28", WT, "2026-11-27 18:41")])) == at(MON, "06:50"), "объявлено после d 18:40 — не известно"
    assert VY.first_session_start(F, M, CAL([("2026-11-28", WT, "2026-11-28 08:00")])) == at(MON, "06:50")
    assert VY.first_session_start(F, M, CAL([("2026-11-28", "weekday_closed", "2026-11-01 10:00")])) == at(MON, "06:50"), "иной kind сессией выходного не считается"
    assert VY.first_session_start(F, M, CAL([("2026-11-29", WT, "2026-11-01 10:00")])) == at("2026-11-29", "09:50"), "воскресенье тоже"
    assert VY.first_session_start(F, M, CAL([("2026-11-21", WT, "2026-11-01 10:00")])) == at(MON, "06:50"), "строка на другую дату — не сессия 28.11"
    assert VY.first_session_start(F, M, CAL([])) == at(MON, "06:50"), "пустой календарь: нет известных торгов"
    assert VY.first_session_start(F, M, None) == at(SAT, "09:50"), "календарь не передан — консервативно сессия"
    assert VY.first_session_start(F, M, CAL([("2026-11-28", WT, "2026-11-01 10:00"), ("2026-11-29", WT, "2026-11-01 10:00")])) == at(SAT, "09:50"), "первая из двух"


def test_status_boundary_with_calendar_is_strict():
    c = CAL([("2026-11-28", WT, "2026-11-01 10:00")])
    assert VY.status_of(at(SAT, "09:50"), FRI, MON, True, c) == ("retro", False)
    assert VY.status_of(at(SAT, "09:49"), FRI, MON, True, c) == ("prospective", True)
    assert VY.status_of(at(SAT, "10:00"), FRI, MON, True, CAL([])) == ("prospective", True), "без торгов суббота: запись в субботу 10:00 до пн 06:50 — перспективная"
    assert VY.status_of(at(MON, "06:50"), FRI, MON, True, CAL([])) == ("retro", False)


def test_build_and_refusal_record_started_at_and_issued_at_are_separate():
    s, i = at(FRI, "19:00"), at(FRI, "19:14")
    r = rec(issued_at=i, started_at=s)
    assert r["started_at"] == s.isoformat() and r["issued_at"] == i.isoformat() and r["delay_min"] == 24.0, "delay_min — от issued_at, не от started_at"
    assert rec(issued_at=i)["started_at"] == i.isoformat(), "started_at по умолчанию = issued_at"
    n = VY.refusal_record(FRI, "x", at(FRI, "19:30"), started_at=s)
    assert n["started_at"] == s.isoformat() and n["issued_at"] == at(FRI, "19:30").isoformat()
    assert VY.refusal_record(FRI, "x", at(FRI, "19:30"))["started_at"] == at(FRI, "19:30").isoformat()
    assert VY.core(rec(started_at=s)) == VY.core(rec(started_at=at(FRI, "19:10"))), "started_at — поле времени, в содержимое повтора не входит"


def test_build_record_status_uses_calendar():
    """Пт→пн: торговая суббота (известна) — запись в сб 10:00 retro; без торговой субботы — prospective."""
    assert rec(issued_at=at(SAT, "10:00"), cal=CAL([("2026-11-28", WT, "2026-11-01 10:00")]))["status"] == "retro"
    assert rec(issued_at=at(SAT, "10:00"), cal=CAL([]))["status"] == "prospective"


def test_refusal_record_shape():
    r = VY.refusal_record(FRI, "нет файла", at(FRI, "19:15"), "a" * 64, "b" * 64, MON)
    assert set(r) == set(VY.KEYS) and r["status"] == "нет выпуска" and r["F"] is None and r["reason"] == "нет файла" and r["t_plus_exp"] == MON and r["half"] is None
    refuses(IO.Refusal, VY.refusal_record, FRI, "", at(FRI, "19:15"))


@pytest.mark.parametrize("mut", [
    lambda r: r["F"].__setitem__("DRe", float("nan")), lambda r: r["F"].__setitem__("K2", 0.0), lambda r: r["F"].__setitem__("W9", -1.0),
    lambda r: r["F"].pop("FA"), lambda r: r["F"].__setitem__("EXTRA", 1.0), lambda r: r["lnA"].__setitem__("DRe", float("inf")), lambda r: r["lnA"].pop("W9"),
    lambda r: r["refit"].pop("W1A"), lambda r: r["years"].pop("theta_wa"), lambda r: r.pop("arx"), lambda r: r.__setitem__("extra", 1),
    lambda r: r.__setitem__("v", "dre-fwd-0"), lambda r: r.__setitem__("status", "ok"), lambda r: r.__setitem__("reason", "x"), lambda r: r.__setitem__("sha_code", ""),
    lambda r: r.__setitem__("freeze", None),
])
def test_validate_refuses_bad_records(mut):
    r = rec()
    mut(r)
    refuses(IO.Refusal, VY.validate, r)


def test_validate_refuses_int_f_and_refusal_with_forecasts():
    r = rec()
    r["F"]["DRe"] = 1                                     # не float: подмена типа не принимается
    refuses(IO.Refusal, VY.validate, r)
    n = VY.refusal_record(FRI, "x", at(FRI, "19:15"))
    n["F"] = {}
    refuses(IO.Refusal, VY.validate, n)


def test_inputs_upto_drops_files_of_later_days_no178():
    files = {"data/fwd2/SBER/SBER_2026-11-26_main.parquet": "1", "data/fwd2/SBER/SBER_2026-11-27_main.parquet": "2", "data/fwd2/SBER/SBER_2026-11-28_main.parquet": "3",
             "data/fwd2/SBER/SBER_2026-11-30_main.parquet": "4", "data/dre_fwd/nodes/k23.parquet[date<d]": "5", "docs/x/W5_CALENDAR_PIT_r3.csv": "6"}
    got = VY.inputs_upto(files, FRI)
    assert set(got) == {"data/fwd2/SBER/SBER_2026-11-26_main.parquet", "data/fwd2/SBER/SBER_2026-11-27_main.parquet", "data/dre_fwd/nodes/k23.parquet[date<d]", "docs/x/W5_CALENDAR_PIT_r3.csv"}
    assert list(got) == sorted(got)
    assert VY.inputs_upto({**files, "data/fwd2/SBER/SBER_2026-12-01_main.parquet": "9"}, FRI) == got


def test_write_record_append_noop_refusal_and_attempt_semantics(tmp_path):
    f = tmp_path / "v/dre_fwd.jsonl"
    r = rec()
    assert VY.write_record(r, f) == "appended"
    later = copy.deepcopy(r)
    later.update(issued_at=at(SAT, "11:00"), status="retro", before_any_session=False, delay_min=999.0, half="x", status_rule="y")
    assert VY.write_record(later, f) == "noop", "то же содержимое в иной момент — no-op (поля времени не в содержимом)"
    other = copy.deepcopy(r)
    other["F"]["DRe"] += 1e-9
    before = f.read_bytes()
    refuses(IO.Refusal, VY.write_record, other, f)
    assert f.read_bytes() == before
    refuses(IO.Refusal, VY.write_record, VY.refusal_record(FRI, "поздний отказ", at(FRI, "20:00")), f)   # после выпуска «нет выпуска» запрещена
    assert f.read_bytes() == before and len(VY.read_rows(f)) == 1


def test_write_record_refusal_then_issue_allowed_and_refusal_dedup(tmp_path):
    f = tmp_path / "dre_fwd.jsonl"
    n1 = VY.refusal_record(FRI, "нет файла", at(FRI, "19:00"))
    assert VY.write_record(n1, f) == "appended" and VY.write_record(VY.refusal_record(FRI, "нет файла", at(FRI, "19:30")), f) == "noop"
    assert VY.write_record(VY.refusal_record(FRI, "другая причина", at(FRI, "19:31")), f) == "appended"
    assert VY.write_record(rec(), f) == "appended"
    assert [x["status"] for x in VY.read_rows(f)] == ["нет выпуска", "нет выпуска", "prospective"]


def test_append_runlog_version_and_append_only(tmp_path):
    f = tmp_path / "run_log.jsonl"
    refuses(IO.Refusal, VY.append_runlog, {"v": "x"}, f)
    assert not f.exists()
    assert VY.append_runlog({"v": VY.RUNLOG_VERSION, "d": "a"}, f) == "appended" and VY.append_runlog({"v": VY.RUNLOG_VERSION, "d": "b"}, f) == "appended"
    assert [r["d"] for r in VY.read_rows(f)] == ["a", "b"]


def test_core_excludes_time_fields_only():
    a, b = rec(), rec(issued_at=at(SAT, "10:00"))
    assert VY.core(a) == VY.core(b)
    c = rec()
    c["sha_code"] = "z" * 64
    assert VY.core(a) != VY.core(c)
