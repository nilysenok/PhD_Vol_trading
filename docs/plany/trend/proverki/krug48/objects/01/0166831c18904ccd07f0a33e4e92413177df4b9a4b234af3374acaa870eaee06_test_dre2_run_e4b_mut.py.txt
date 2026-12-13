"""E5T / правки E4b 20.11: мутанты `dre2_run` на `nodes_dir`, заморозку (файлы, артефакты), sha календаря r3, `started_at` / `issued_at`, статус по календарю (копии модуля в DRE2_MUT_DIR)."""
import contextlib
import datetime as dt

import pytest

import dre2_fakes
import test_dre2_run_e4b as T
from dre2_fakes import DA, NOW, RUN, VY, fresh, make_deps, paths_of
from dre2_helpers import IO, assert_caught, guard, refuses  # noqa: F401
from test_dre2_run_mut import top_patched


@contextlib.contextmanager
def fake_clock():
    real, t = VY.now_msk, [dt.datetime(2026, 11, 10, 22, 0, tzinfo=T.MSK)]

    def now_msk():
        v = t[0]
        t[0] = v + dt.timedelta(minutes=1)
        return v
    VY.now_msk = now_msk
    try:
        yield
    finally:
        VY.now_msk = real


def c_nodes_dir(m, tmp):
    p = fresh(tmp, m)
    dre2_fakes.seen_nodes_dir.clear()
    with top_patched(m):
        m.issue("2026-11-10", paths=p, deps=make_deps()[0], now=NOW)
    assert dre2_fakes.seen_nodes_dir == [p.nodes], "узлы читаются не из paths.nodes"


def c_art_changed(m, tmp):
    _, art, _ = T.with_artifact(tmp)
    p = paths_of(tmp, m)
    art.write_bytes(b"x")
    refuses(IO.Refusal, m.load_freeze, p)


def c_art_missing(m, tmp):
    _, art, _ = T.with_artifact(tmp)
    art.unlink()
    refuses(IO.Refusal, m.load_freeze, paths_of(tmp, m))


def c_file_missing(m, tmp):
    p, _ = T.make_tree(tmp)
    (p.code_root / "models_v2/s19/b.py").unlink()
    refuses(IO.Refusal, m.load_freeze, paths_of(tmp, m))


def c_code_without_artifacts(m, tmp):
    _, _, fr = T.with_artifact(tmp)
    assert m.load_freeze(paths_of(tmp, m))[0] == m.closure_sha(fr["files"])


def c_art_after_lock_refuses_issue(m, tmp):
    p, art, _ = T.with_artifact(tmp)
    p = paths_of(tmp, m)
    m.open_lock(DA, p, now=NOW)
    T.VY.append_runlog({"v": VY.RUNLOG_VERSION, "mode": "check-arx", "d": "2026-11-10", "start": None, "end": NOW.isoformat(), "seconds": {}, "sha_code": m.load_freeze(p)[0], "status": "ok", "kinds": {}}, p.runlog)
    art.write_bytes(b"changed")
    deps, _ = make_deps()
    refuses(IO.Refusal, m.issue, "2026-11-10", paths=p, deps=deps, now=NOW)
    assert not p.vypusk.exists()


class _Mod:       # `inputs_of` мутанта на путях мутанта
    pass


def c_cal_sha(m, tmp):
    a = m.inputs_of({"src": T.FakeSrc(), "pit": T.cal([T.A])}, T.pd.Timestamp("2026-11-10"), paths_of(tmp, m))[T.CALFILE]
    f = lambda rr, d="2026-11-10": m.inputs_of({"src": T.FakeSrc(), "pit": T.cal(rr)}, T.pd.Timestamp(d), paths_of(tmp, m))[T.CALFILE]  # noqa: E731
    assert f([T.A, T.B]) == a, "строка, объявленная после d 18:40, изменила sha"
    assert f([T.A, T.C]) != a, "строка, известная к d 18:40, не меняет sha"
    assert f([T.A, T.B], "2026-11-11") != a


def c_cal_boundary(m, tmp):
    f = lambda rr: m.inputs_of({"src": T.FakeSrc(), "pit": T.cal(rr)}, T.pd.Timestamp("2026-11-10"), paths_of(tmp, m))[T.CALFILE]
    assert f([T.A]) != f([]), "объявлено ровно в d 18:40 — известно"
    assert f([("2026-11-10", "weekday_closed", "2026-11-10 18:41")]) == f([])


def c_cal_key(m, tmp):
    assert T.CALFILE in m.inputs_of({"src": T.FakeSrc(), "pit": T.cal([T.A])}, T.pd.Timestamp("2026-11-10"), paths_of(tmp, m))


def c_cal_issue_repeat(m, tmp):
    p = fresh(tmp, m)
    deps, _ = make_deps()
    with top_patched(m):
        deps.load_pit_r3 = lambda: T.cal([T.A])
        m.issue("2026-11-10", paths=p, deps=deps, now=NOW)
        deps.load_pit_r3 = lambda: T.cal([T.A, T.B])
        m.issue("2026-11-10", paths=p, deps=deps, now=NOW + dt.timedelta(minutes=9))
        assert m.check("2026-11-10", p, deps, watch=[p.code_root]) == []
    assert len(VY.read_rows(p.vypusk)) == 1


def c_clock(m, tmp):
    p = fresh(tmp, m)
    with top_patched(m), fake_clock():
        rec = m.issue("2026-11-10", paths=p, deps=make_deps()[0])
    assert rec["started_at"] == "2026-11-10T22:00:00+03:00" and rec["issued_at"] == "2026-11-10T22:01:00+03:00"
    assert [r for r in VY.read_rows(p.runlog) if r["mode"] == "issue"][0]["start"] == rec["started_at"]


def c_clock_refusal(m, tmp):
    p = fresh(tmp, m)
    with top_patched(m), fake_clock():
        refuses(RuntimeError, m.issue, "2026-11-10", paths=p, deps=make_deps("w5")[0])
    r = VY.read_rows(p.vypusk)[0]
    assert r["started_at"] == "2026-11-10T22:00:00+03:00" and r["issued_at"] == "2026-11-10T22:01:00+03:00"


def c_status_cal(m, tmp):
    o = T.make_o()
    o.update(src=T.FakeSrc(), w5=T.ext(T.base()["w5"], 1.0), pit=T.cal([]), t_exp=T.pd.Timestamp("2026-11-16"))
    r = m.record_of(T.CUT, o, T.SAT_NOW, "a" * 64, "b" * 64, "ok", False, paths_of(tmp, m), started=T.SAT_NOW)
    assert r["status"] == "prospective", "календарь без торговой субботы: запись в сб 10:00 — перспективная"
    o["pit"] = T.cal([("2026-11-14", "weekend_trading", "2026-11-01 10:00")])
    assert m.record_of(T.CUT, o, T.SAT_NOW, "a" * 64, "b" * 64, "ok", False, paths_of(tmp, m), started=T.SAT_NOW)["status"] == "retro"


LOOP = '    for grp, nm in ((files, "файлы замыкания"), (arts, "артефакты")):'
BAD = "[k for k, s in grp.items() if not (paths.code_root / k).is_file() or _sha(paths.code_root / k) != s]"
CALF = "known = pit[pd.to_datetime(pit[\"announced_at\"]) <= pd.Timestamp(d).normalize() + pd.Timedelta(hours=18, minutes=40)]"
BR = 'return VY.build_record(d0, o["t_exp"], False, now or VY.now_msk(), F,'
CASES = [
    ("nodes_dir_not_passed", c_nodes_dir, [("deps.nodes_at(cut, src, pit, nodes_dir=paths.nodes)", "deps.nodes_at(cut, src, pit)")]),
    ("nodes_dir_battle_path", c_nodes_dir, [("deps.nodes_at(cut, src, pit, nodes_dir=paths.nodes)", "deps.nodes_at(cut, src, pit, nodes_dir=RunPaths().nodes)")]),
    ("artifacts_not_compared", c_art_changed, [(LOOP, '    for grp, nm in ((files, "файлы замыкания"),):')]),
    ("artifact_missing_accepted", c_art_missing, [(BAD, "[k for k, s in grp.items() if (paths.code_root / k).is_file() and _sha(paths.code_root / k) != s]")]),
    ("file_missing_accepted", c_file_missing, [(BAD, "[k for k, s in grp.items() if (paths.code_root / k).is_file() and _sha(paths.code_root / k) != s]")]),
    ("file_sha_not_compared", c_art_changed, [(BAD, "[k for k, s in grp.items() if not (paths.code_root / k).is_file()]")]),
    ("sha_code_includes_artifacts", c_code_without_artifacts, [("    code = closure_sha(files)", "    code = closure_sha({**files, **arts})")]),
    ("artifact_after_lock_not_checked_by_issue", c_art_after_lock_refuses_issue, [("    code, fsha = load_freeze(paths)\n    if need_lock:", "    fr = json.loads(paths.freeze.read_text(encoding=\"utf-8\"))\n    code, fsha = closure_sha(fr[\"files\"]), _sha(paths.freeze)\n    if need_lock:")]),
    ("calendar_not_filtered_by_announced", c_cal_sha, [(CALF, "known = pit")]),
    ("calendar_filter_issue_repeat", c_cal_issue_repeat, [(CALF, "known = pit")]),
    ("calendar_boundary_exclusive", c_cal_boundary, [("<= pd.Timestamp(d).normalize() + pd.Timedelta(hours=18, minutes=40)]", "< pd.Timestamp(d).normalize() + pd.Timedelta(hours=18, minutes=40)]")]),
    ("calendar_cutoff_19_40", c_cal_boundary, [("pd.Timedelta(hours=18, minutes=40)]", "pd.Timedelta(hours=19, minutes=40)]")]),
    ("calendar_raw_file_hash", c_cal_sha, [("hashlib.sha256(known.to_csv(index=False).encode(\"utf-8\")).hexdigest()", "hashlib.sha256(cal.read_bytes()).hexdigest()")]),
    ("calendar_not_in_inputs", c_cal_key, [("    if cal.exists() and pit is not None:", "    if False:")]),
    ("issued_at_taken_at_start", c_clock, [(BR, 'return VY.build_record(d0, o["t_exp"], False, started, F,')]),
    ("started_at_not_passed", c_clock, [("cal=o.get(\"pit\"), started_at=started)", "cal=o.get(\"pit\"))")]),
    ("runlog_start_is_end_time", c_clock, [('"start": started.isoformat()', '"start": VY.now_msk().isoformat()')]),
    ("refusal_started_at_not_passed", c_clock_refusal, [("now or VY.now_msk(), code, fsha, started_at=started), paths.vypusk)", "now or VY.now_msk(), code, fsha), paths.vypusk)")]),
    ("refusal_issued_at_is_start", c_clock_refusal, [("now or VY.now_msk(), code, fsha, started_at=started), paths.vypusk)", "started, code, fsha, started_at=started), paths.vypusk)")]),
    ("record_status_ignores_calendar", c_status_cal, [("cal=o.get(\"pit\"), started_at=started)", "cal=None, started_at=started)")]),
]


@pytest.mark.parametrize("tag,check,edits", CASES, ids=[c[0] for c in CASES])
def test_run_e4b_mutant_is_caught(tag, check, edits, tmp_path):
    n = iter(range(9))

    def fresh_dir(m):
        d = tmp_path / ("r%d" % next(n))
        d.mkdir()
        check(m, d)
    assert_caught(fresh_dir, "dre2_run", edits, tag)
