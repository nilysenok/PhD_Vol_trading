"""E2 / К2 (`SPEC_E2_E4.md` разд. 3): календарь канонических дней, t⁺_ожид, строка выпуска, календарь расписания r3. Цен не читает (только begin).

- `cal_at(cut, src)` = `fwd_cal.build_cal` без изменений (cut — параметр);
- `load_pit_r3(path)` = `x1_w5_gap_cal.load_calendar`, но только если байты прежнего `W5_CALENDAR_PIT.csv` — префикс файла r3 (старые строки не переписаны);
- `t_plus_exp(d, pit)` — следующий будний день, не `weekday_closed`, известный к d 18:40 (`x1_w5_gap_cal.known`); сб и вс каноническими не бывают;
- `issue_pair(cut, src, pit)` -> (d, t⁺_ожид); cut обязан быть последним каноническим днём календаря;
- `canon_at(cut, src)` — субботы/воскресенья календаря (аргумент `canon` для `pit_table`).
Запуск: `python3 -m models_v2.s19.dre2_cal --check` (ARX2 + префикс r3 + снимок).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from models_v2.s16 import x1_w5_gap_cal as GC
from models_v2.s17 import fwd_cal as FC
from models_v2.s19.dre2_io import ROOT, Refusal, diff_snapshots, snapshot
from models_v2.s19.dre2_src import R2_END, Src2

DRE = ROOT / "docs/otchety/harj_struct/DRE"
PIT_R3 = DRE / "W5_CALENDAR_PIT_r3.csv"
HORIZON = 40  # дней вперёд для поиска t⁺; закрыто подряд больше — отказ


def cal_at(cut, src) -> pd.DataFrame:
    return FC.build_cal(cut, src)


def check_prefix(old: Path, new: Path) -> None:
    """Байты старого календаря — префикс нового; граница на конце строки."""
    a, b = Path(old).read_bytes(), Path(new).read_bytes()
    if not b.startswith(a):
        raise Refusal(f"календарь r3: строки {old.name} не байтовый префикс {new.name} (прежние строки изменены)")
    if len(b) > len(a) and a and not a.endswith(b"\n") and not b[len(a):].startswith(b"\n"):
        raise Refusal("календарь r3: первая новая строка склеена с последней старой")


def load_pit_r3(path: Path = PIT_R3, old: Path = GC.CAL) -> pd.DataFrame:
    if not Path(path).is_file():
        raise Refusal(f"календарь r3: файла нет: {path}")
    check_prefix(old, path)
    return GC.load_calendar(path)


def t_plus_exp(d, pit: pd.DataFrame) -> pd.Timestamp:
    d = pd.Timestamp(d).normalize()
    rows = {r["date"]: r for _, r in pit.iterrows()}
    for k in range(1, HORIZON + 1):
        n = d + pd.Timedelta(days=k)
        if n.dayofweek >= 5:
            continue
        r = rows.get(n)
        if r is not None and r["kind"] == "weekday_closed" and GC.known(r, d):
            continue
        return n
    raise Refusal(f"t_plus_exp: {HORIZON} дней подряд закрыты по календарю после {d.date()}")


def issue_pair(cut, src, pit: pd.DataFrame) -> tuple:
    cal = cal_at(cut, src)
    c = pd.Timestamp(cut).normalize()
    if cal.empty or cal["date"].iloc[-1] != c:
        last = cal["date"].iloc[-1].date() if len(cal) else None
        raise Refusal(f"issue_pair: cut {c.date()} — не канонический день (последний канонический {last})")
    return c, t_plus_exp(c, pit)


def canon_at(cut, src) -> set:
    """Субботы/воскресенья календаря cut (как `canonical_saturdays`, но по cal_at, а не по файлу data/fwd/models/calendar.parquet)."""
    d = pd.to_datetime(cal_at(cut, src)["date"])
    return set(d[(d.dt.dayofweek >= 5) & (d >= pd.Timestamp("2018-01-01"))])


def check() -> list:
    bad = []
    before = snapshot([ROOT / "data/fwd2", ROOT / "data/dre_fwd", DRE])
    ref = pd.read_parquet(ROOT / "data/fwd/models/calendar.parquet")
    try:
        pd.testing.assert_frame_equal(ref, cal_at(R2_END, Src2()), check_exact=True)
    except AssertionError as e:
        bad.append("E2-ARX2: " + str(e)[:100])
    if PIT_R3.is_file():
        try:
            load_pit_r3()
        except SystemExit as e:
            bad.append(f"r3: {e}")
    else:
        print("note: W5_CALENDAR_PIT_r3.csv ещё нет — проверка префикса пропущена")
    return bad + ["снимок: " + x for x in diff_snapshots(before, snapshot([ROOT / "data/fwd2", ROOT / "data/dre_fwd", DRE]))]


def main(argv: list) -> int:
    if "--check" not in argv:
        print("usage: python3 -m models_v2.s19.dre2_cal --check")
        return 2
    bad = check()
    for s in bad:
        print("FAIL", s)
    if not bad:
        print("ok: cal_at(2026-11-10) = calendar.parquet побитно; снимок не изменился")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
