"""E5T / лист E2, `dre2_cal` (К2): t⁺_ожид, issue_pair, календарь (PIT2, PIT3, № 94, 142, 167), r3 (префикс), ARX2. Синтетика — tmp; боевые файлы только читаются."""
import io

import pandas as pd

from dre2_helpers import DRE, IO, S, fwd2, fwd2_template, guard, make_fwd2, paths2, refuses, day_file  # noqa: F401
from models_v2.s16 import x1_w5_gap_cal as GC
from models_v2.s17 import fwd_cal as FC
from models_v2.s19 import dre2_cal as C

T = pd.Timestamp


def pit(rows):
    """rows: (date, announced_at, confirmed[, kind]) -> календарь как у `load_calendar`."""
    return pd.DataFrame([dict(date=T(r[0]), kind=(r[3] if len(r) > 3 else "weekday_closed"), reason="t", announced_at=GC._announced(r[1]), source_url="u", source_kind="k", confirmed=r[2]) for r in rows],
                        columns=["date", "kind", "reason", "announced_at", "source_url", "source_kind", "confirmed"])


EMPTY = pit([])


def test_t_plus_exp_friday_to_monday_and_weekend_never_canonical():
    assert C.t_plus_exp("2026-11-13", EMPTY) == T("2026-11-16") and C.t_plus_exp("2026-11-11", EMPTY) == T("2026-11-12")
    wk = pit([("2026-11-14", "2026-11-01", True, "weekend_trading")])          # торговая суббота календаря W5 день торговым НЕ делает
    assert C.t_plus_exp("2026-11-13", wk) == T("2026-11-16")


def test_t_plus_exp_sees_only_what_was_announced_by_d_18_40():
    p = pit([("2026-11-17", "2026-11-16 18:40", True), ("2026-11-18", "2026-11-16 18:41", True)])
    assert C.t_plus_exp("2026-11-16", p) == T("2026-11-18"), "17-е объявлено в 18:40 (известно), 18-е в 18:41 — нет"
    assert C.t_plus_exp("2026-11-16", p.assign(confirmed=[False, True])) == T("2026-11-17"), "неподтверждённая строка неизвестна"
    assert C.t_plus_exp("2026-11-17", p.assign(announced_at=T("2026-11-17 18:41"))) == T("2026-11-18"), "объявлено позже d — не видно"
    assert C.t_plus_exp("2026-11-16", pit([("2026-11-17", "2026-11-16", True)])) == T("2026-11-17"), "запись без времени — конец дня (известна только со следующего дня)"


def test_t_plus_exp_chain_of_closed_days_and_horizon():
    p = pit([("2026-12-31", "2026-12-01", True), ("2027-01-01", "2026-12-01", True), ("2027-01-04", "2026-12-01", True)])
    assert C.t_plus_exp("2026-12-30", p) == T("2027-01-05"), "31.12, 1.01, 4.01 закрыты; выходные пропущены"
    allclosed = pit([(str(T("2026-12-01") + pd.Timedelta(days=i))[:10], "2026-11-01", True) for i in range(1, 60) if (T("2026-12-01") + pd.Timedelta(days=i)).dayofweek < 5])
    refuses(IO.Refusal, C.t_plus_exp, "2026-12-01", allclosed)


def test_t_plus_exp_real_r3_skips_closed_31_dec_2026():
    p = C.load_pit_r3()
    assert C.t_plus_exp("2026-12-29", p) == T("2026-12-30") and C.t_plus_exp("2026-12-30", p) != T("2026-12-31"), "31.12.2026 — weekday_closed (r3)"
    assert C.t_plus_exp("2026-12-30", p.assign(announced_at=T("2026-12-31"))) == T("2026-12-31"), "объявление после d не учитывается"


def test_cal_at_pit_saturday_imoex_and_pairs(fwd2):
    s = S.Src2(paths2(fwd2, lock=True))
    cal = C.cal_at("2026-11-16", s)
    days = set(cal["date"])
    assert T("2026-11-14") not in days and T("2026-11-16") in days and T("2026-11-13") in days, "суббота с баром 18:40 не канонический день (weekend_2025)"
    assert C.cal_at("2026-11-12", s)["date"].max() == T("2026-11-12"), "cal_at не должен видеть дни > cut"
    cp = FC.closed_pairs(cal, T("2026-11-13"))
    assert cp["t_plus"].max() == T("2026-11-13") and cp["date"].max() == T("2026-11-12") and not (cp["date"] == T("2026-11-13")).any(), "закрытые пары — по t⁺ ≤ cut (№ 142)"


def test_imoex_without_main_session_day_not_canonical(tmp_path):
    make_fwd2(tmp_path, days=["2026-11-11", "2026-11-12"])
    p = day_file(tmp_path, "IMOEX", "2026-11-12")
    df = pd.read_parquet(p)
    df[df["begin"] >= T("2026-11-12 18:50")].reset_index(drop=True).to_parquet(p, index=False)      # только бар вне основной сессии
    from dre2_helpers import resync_manifest
    resync_manifest(tmp_path)
    s = S.Src2(paths2(tmp_path, lock=True))
    assert T("2026-11-12") not in s.index_days("2026-11-12") and T("2026-11-12") not in set(C.cal_at("2026-11-12", s)["date"]), "№ 167"


def test_issue_pair_known_and_refusals(fwd2):
    s = S.Src2(paths2(fwd2, lock=True))
    p = pit([("2026-11-17", "2026-11-16 18:40", True), ("2026-11-18", "2026-11-16 18:41", True)])
    assert C.issue_pair("2026-11-16", s, p) == (T("2026-11-16"), T("2026-11-18"))
    assert C.issue_pair("2026-11-12", s, EMPTY) == (T("2026-11-12"), T("2026-11-13"))
    for bad in ("2026-11-14", "2026-11-17"):        # суббота; день без данных
        refuses(IO.Refusal, C.issue_pair, bad, s, EMPTY)


def test_canon_at_equals_saved_saturdays_on_archive():
    assert C.canon_at(S.R2_END, S.Src2()) == GC.canonical_saturdays(), "субботы календаря cal_at = canonical_saturdays (файл calendar.parquet)"


def test_arx2_cal_at_equals_saved_calendar_bitwise():
    pd.testing.assert_frame_equal(pd.read_parquet(C.ROOT / "data/fwd/models/calendar.parquet"), C.cal_at(S.R2_END, S.Src2()), check_exact=True)


def test_r3_prefix_synthetic(tmp_path):
    old = DRE.parent.parent / "harj_x1/W5_CALENDAR_PIT.csv"
    raw, new = old.read_bytes(), tmp_path / "r3.csv"
    add = b"2026-12-31,weekday_closed,test,2026-11-01,http://x,law,yes\n"
    new.write_bytes(raw + add)
    assert len(C.load_pit_r3(new, old)) == len(GC.load_calendar(old)) + 1
    new.write_bytes(raw)
    assert len(C.load_pit_r3(new, old)) == len(GC.load_calendar(old)), "равный файл принят"
    for bad in (raw.replace(b"yes", b"no", 1) + add, raw[:-5] + b"\n", raw[: len(raw) // 2]):
        new.write_bytes(bad)
        refuses(IO.Refusal, C.load_pit_r3, new, old)
    refuses(IO.Refusal, C.load_pit_r3, tmp_path / "нет.csv", old)


def test_r3_prefix_glued_first_new_row_refused(tmp_path):
    a, b = tmp_path / "old.csv", tmp_path / "new.csv"
    a.write_bytes(b"x,y")
    b.write_bytes(b"x,y2026-12-31,z\n")
    refuses(IO.Refusal, C.check_prefix, a, b)


def test_r3_real_file_old_rows_are_byte_prefix_and_parse():
    C.check_prefix(GC.CAL, C.PIT_R3)
    p = C.load_pit_r3()
    assert len(p) > len(GC.load_calendar(GC.CAL)) and p["date"].is_unique and p["date"].max() >= T("2026-12-31")


def test_real_r3_kinds_follow_weekday_rule():
    p = C.load_pit_r3()
    wc, wt = p[p["kind"] == "weekday_closed"], p[p["kind"] == "weekend_trading"]
    assert (wc["date"].dt.dayofweek < 5).all() and (wt["date"].dt.dayofweek >= 5).all()
