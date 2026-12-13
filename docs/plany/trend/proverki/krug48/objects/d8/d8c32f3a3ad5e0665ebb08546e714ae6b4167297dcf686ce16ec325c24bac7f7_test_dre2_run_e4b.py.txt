"""E5T / правки E4b 20.11 (VERIFY_E): `nodes_dir` в цепочке, заморозка сверяет каждый файл и артефакт, календарь r3 в `sha_inputs` только по известному к d 18:40, `started_at` ≠ `issued_at`, статус по календарю."""
import datetime as dt
import hashlib
import json

import pandas as pd
import pytest

import dre2_fakes
from dre2_fakes import CUT, DA, FakeSrc, NOW, RUN, T_EXP, VY, base, ext, fresh, make_deps, make_tree, paths_of, patch_top
from dre2_helpers import IO, guard, refuses  # noqa: F401
from test_dre2_run_issue import make_o, rows

MSK = VY.MSK
CALFILE = "docs/otchety/harj_struct/DRE/W5_CALENDAR_PIT_r3.csv[announced<=d18:40]"
cal = lambda rr: pd.DataFrame(rr, columns=["date", "kind", "announced_at"]).assign(date=lambda x: pd.to_datetime(x["date"]), announced_at=lambda x: pd.to_datetime(x["announced_at"]))  # noqa: E731
A = ("2026-11-10", "weekday_closed", "2026-11-10 18:40")        # известна к d = 2026-11-10 18:40 (граница включена)
B = ("2026-11-12", "weekday_closed", "2026-11-10 18:41")        # объявлена на минуту позже
C = ("2026-11-13", "weekday_closed", "2026-11-10 12:00")        # объявлена раньше


# ---- 1. nodes_dir -----------------------------------------------------------------------------------------------------------
def test_chain_passes_own_nodes_dir_to_nodes_at(tmp_path, monkeypatch):
    patch_top(monkeypatch)
    p = fresh(tmp_path)
    dre2_fakes.seen_nodes_dir.clear()
    RUN.issue("2026-11-10", paths=p, deps=make_deps()[0], now=NOW)
    assert dre2_fakes.seen_nodes_dir == [p.nodes], "бегун обязан читать узлы из своего каталога paths.nodes (E4b: nodes_dir=paths.nodes)"
    dre2_fakes.seen_nodes_dir.clear()
    RUN.check("2026-11-10", p, make_deps()[0], watch=[p.code_root])
    assert dre2_fakes.seen_nodes_dir == [p.nodes]


# ---- 2. заморозка: каждый файл и артефакт -------------------------------------------------------------------------------------
def with_artifact(tmp):
    p, fr = make_tree(tmp)
    art = p.code_root / "data/art.bin"
    art.parent.mkdir(parents=True)
    art.write_bytes(b"artifact-1")
    fr["artifacts"] = {"data/art.bin": hashlib.sha256(b"artifact-1").hexdigest()}
    p.freeze.write_text(json.dumps(fr, sort_keys=True), encoding="utf-8")
    return paths_of(tmp, RUN), art, fr


def test_load_freeze_artifacts_compared_and_not_in_sha_code(tmp_path):
    p0, fr0 = make_tree(tmp_path / "n")
    code0 = RUN.load_freeze(p0)[0]
    p, art, fr = with_artifact(tmp_path / "a")
    code, fsha = RUN.load_freeze(p)
    assert code == RUN.closure_sha(fr["files"]) and code == code0, "sha_code — по files; артефакты в него не входят"
    assert fsha != RUN.load_freeze(p0)[1]
    art.write_bytes(b"artifact-2")
    refuses(IO.Refusal, RUN.load_freeze, p)
    art.unlink()
    refuses(IO.Refusal, RUN.load_freeze, p)
    art.write_bytes(b"artifact-1")
    assert RUN.load_freeze(p)[0] == code


def test_load_freeze_every_file_compared_missing_or_changed(tmp_path):
    p, _ = make_tree(tmp_path / "a")
    (p.code_root / "scripts/fwd/otkrytie_raschet.py").write_text("# иной\n", encoding="utf-8")       # файл замыкания не тот
    refuses(IO.Refusal, RUN.load_freeze, p)
    q, _ = make_tree(tmp_path / "b")
    (q.code_root / "models_v2/s19/b.py").unlink()                                                    # файл замыкания исчез
    refuses(IO.Refusal, RUN.load_freeze, q)


def test_open_and_issue_refused_when_artifact_changed_before_any_read(tmp_path):
    p, art, _ = with_artifact(tmp_path)
    art.write_bytes(b"x")
    refuses(IO.Refusal, RUN.open_lock, DA, p, NOW)
    assert not p.lock.exists()
    art.write_bytes(b"artifact-1")
    RUN.open_lock(DA, p, now=NOW)
    VY.append_runlog({"v": VY.RUNLOG_VERSION, "mode": "check-arx", "d": "2026-11-10", "start": None, "end": NOW.isoformat(), "seconds": {}, "sha_code": RUN.load_freeze(p)[0], "status": "ok", "kinds": {}}, p.runlog)
    art.write_bytes(b"artifact-changed-after-lock")
    calls = []
    deps, _ = make_deps(calls=calls)
    deps.Src2 = lambda: calls.append("Src2")
    refuses(IO.Refusal, RUN.issue, "2026-11-10", paths=p, deps=deps, now=NOW)
    assert calls == [] and not p.vypusk.exists(), "после замка артефакт изменён: отказ до чтения цен и без записи"


# ---- 3. sha_inputs календаря r3 -------------------------------------------------------------------------------------------------
def inputs(pit, d, tmp):
    return RUN.inputs_of({"src": FakeSrc(), "pit": pit}, pd.Timestamp(d), paths_of(tmp, RUN))


def test_calendar_sha_covers_only_rows_known_by_d_1840(tmp_path):
    a = inputs(cal([A]), "2026-11-10", tmp_path)
    assert CALFILE in a
    assert inputs(cal([A, B]), "2026-11-10", tmp_path)[CALFILE] == a[CALFILE], "дозапись строки с announced_at > d 18:40 не меняет sha дня d"
    assert inputs(cal([A, B, ("2027-01-01", "weekday_closed", "2026-12-30 10:00")]), "2026-11-10", tmp_path)[CALFILE] == a[CALFILE]
    assert inputs(cal([A, C]), "2026-11-10", tmp_path)[CALFILE] != a[CALFILE], "строка, известная к d 18:40, обязана менять sha"
    assert inputs(cal([A, B]), "2026-11-11", tmp_path)[CALFILE] != a[CALFILE], "для d + 1 строка B уже известна"
    assert inputs(cal([("2026-11-10", "weekday_closed", "2026-11-10 18:41")]), "2026-11-10", tmp_path)[CALFILE] == inputs(cal([]), "2026-11-10", tmp_path)[CALFILE], "граница: 18:41 уже не известна"
    assert CALFILE not in RUN.inputs_of({"src": FakeSrc(), "pit": None}, pd.Timestamp("2026-11-10"), paths_of(tmp_path, RUN))


def test_calendar_appended_after_issue_keeps_repeat_and_check_but_known_change_is_incident(tmp_path, monkeypatch):
    patch_top(monkeypatch)
    p = fresh(tmp_path)
    deps, _ = make_deps()
    deps.load_pit_r3 = lambda: cal([A])
    RUN.issue("2026-11-10", paths=p, deps=deps, now=NOW)
    first = rows(p)[0]
    deps.load_pit_r3 = lambda: cal([A, B, ("2026-11-20", "weekday_closed", "2026-11-11 09:00")])      # дозапись после выпуска
    assert RUN.issue("2026-11-10", paths=p, deps=deps, now=NOW + dt.timedelta(minutes=9)) is not None and len(rows(p)) == 1, "повтор d после дозаписи календаря — no-op"
    assert RUN.check("2026-11-10", p, deps, watch=[p.code_root]) == [], "--check d после дозаписи календаря не ломается"
    assert first["sha_inputs"][CALFILE] == rows(p)[0]["sha_inputs"][CALFILE]
    deps.load_pit_r3 = lambda: cal([A, C])                                                          # «известное к d» изменилось — инцидент
    refuses(IO.Refusal, RUN.issue, "2026-11-10", paths=p, deps=deps, now=NOW)
    assert len(rows(p)) == 1


# ---- 4. started_at / issued_at ----------------------------------------------------------------------------------------------
def clock(monkeypatch):
    t = [dt.datetime(2026, 11, 10, 22, 0, tzinfo=MSK)]

    def now_msk():
        v = t[0]
        t[0] = v + dt.timedelta(minutes=1)
        return v
    monkeypatch.setattr(VY, "now_msk", now_msk)


def test_started_at_is_start_and_issued_at_just_before_record(tmp_path, monkeypatch):
    patch_top(monkeypatch)
    p = fresh(tmp_path)
    clock(monkeypatch)
    rec = RUN.issue("2026-11-10", paths=p, deps=make_deps()[0])
    assert rec["started_at"] == "2026-11-10T22:00:00+03:00" and rec["issued_at"] == "2026-11-10T22:01:00+03:00", "issued_at — по часам после шагов 1–15 перед сборкой, не в начале"
    assert rec["delay_min"] == 191.0 and rows(p)[0]["started_at"] == rec["started_at"] and rec["status"] == "prospective"
    log = [r for r in VY.read_rows(p.runlog) if r["mode"] == "issue"][0]
    assert log["start"] == rec["started_at"]


def test_refusal_row_has_own_started_and_issued(tmp_path, monkeypatch):
    patch_top(monkeypatch)
    p = fresh(tmp_path)
    clock(monkeypatch)
    refuses(RuntimeError, RUN.issue, "2026-11-10", paths=p, deps=make_deps("w5")[0])
    r = rows(p)[0]
    assert r["status"] == "нет выпуска" and r["started_at"] == "2026-11-10T22:00:00+03:00" and r["issued_at"] == "2026-11-10T22:01:00+03:00"


def test_fixed_now_gives_equal_started_and_issued(tmp_path, monkeypatch):
    patch_top(monkeypatch)
    p = fresh(tmp_path)
    rec = RUN.issue("2026-11-10", paths=p, deps=make_deps()[0], now=NOW)
    assert rec["started_at"] == rec["issued_at"] == NOW.isoformat()


# ---- 5. статус по календарю в записи выпуска -----------------------------------------------------------------------------
def rec_with(pit, now, tmp):
    o = make_o()
    o.update(src=FakeSrc(), w5=ext(base()["w5"], 1.0), pit=pit, t_exp=pd.Timestamp("2026-11-16"))      # d = вт 10.11, t⁺ = пн 16.11: между ними сб 14.11, вс 15.11
    return RUN.record_of(CUT, o, now, "a" * 64, "b" * 64, "ok", False, paths_of(tmp, RUN), started=now)


SAT_NOW = dt.datetime(2026, 11, 14, 10, 0, tzinfo=MSK)


def test_record_status_uses_calendar_known_at_d(tmp_path):
    assert rec_with(cal([("2026-11-14", "weekend_trading", "2026-11-01 10:00")]), SAT_NOW, tmp_path)["status"] == "retro", "сб 14.11 — сессия по календарю: 10:00 уже после её начала"
    assert rec_with(cal([]), SAT_NOW, tmp_path)["status"] == "prospective", "торгов в сб нет: граница пн 06:50"
    assert rec_with(cal([("2026-11-14", "weekend_trading", "2026-11-10 18:41")]), SAT_NOW, tmp_path)["status"] == "prospective", "объявлено после d 18:40 — не известно"
