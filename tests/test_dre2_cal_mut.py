"""E5T / лист E2, мутанты `dre2_cal` и E2-CHK (`--check` читает: снимок, а не отсутствие файлов; мутант «check пишет» пойман). Мутанты — копии в DRE2_MUT_DIR."""
import shutil
import sys

import pandas as pd
import pytest

from dre2_helpers import IO, S, assert_caught, fwd2, fwd2_template, guard, paths2, refuses  # noqa: F401
from test_dre2_cal import EMPTY, pit

T = pd.Timestamp
src2 = lambda root: S.Src2(paths2(root, lock=True))  # noqa: E731


def c_weekend(m, root):
    assert m.t_plus_exp("2026-11-13", EMPTY) == T("2026-11-16")


def c_known(m, root):
    p = pit([("2026-11-17", "2026-11-16 18:40", True), ("2026-11-18", "2026-11-16 18:41", True)])
    assert m.t_plus_exp("2026-11-16", p) == T("2026-11-18")


def c_confirmed(m, root):
    p = pit([("2026-11-17", "2026-11-10", False)])
    assert m.t_plus_exp("2026-11-16", p) == T("2026-11-17")


def c_prefix(m, root):
    d = root / "p"
    d.mkdir()
    (d / "a.csv").write_bytes(b"a,b\n1,2\n")
    (d / "b.csv").write_bytes(b"a,b\n1,3\n4,5\n")
    refuses(IO.Refusal, m.check_prefix, d / "a.csv", d / "b.csv")


def c_glue(m, root):
    d = root / "p"
    d.mkdir()
    (d / "a.csv").write_bytes(b"x,y")
    (d / "b.csv").write_bytes(b"x,y2026-12-31,z\n")
    refuses(IO.Refusal, m.check_prefix, d / "a.csv", d / "b.csv")


def c_issue_noncanon(m, root):
    refuses(IO.Refusal, m.issue_pair, "2026-11-14", src2(root), EMPTY)


def c_cal_cut(m, root):
    assert m.cal_at("2026-11-12", src2(root))["date"].max() == T("2026-11-12")


def c_horizon(m, root):
    p = pit([(str(T("2026-12-01") + pd.Timedelta(days=i))[:10], "2026-11-01", True) for i in range(1, 60) if (T("2026-12-01") + pd.Timedelta(days=i)).dayofweek < 5])
    refuses(IO.Refusal, m.t_plus_exp, "2026-12-01", p)


CASES = [
    ("t_plus_calendar_day", c_weekend, "dre2_cal", [("if n.dayofweek >= 5:", "if False:")]),
    ("announced_ignored", c_known, "dre2_cal", [('r["kind"] == "weekday_closed" and GC.known(r, d):', 'r["kind"] == "weekday_closed":')]),
    ("unconfirmed_closed_used", c_confirmed, "dre2_cal", [('r["kind"] == "weekday_closed" and GC.known(r, d):', 'r["kind"] == "weekday_closed" and r["announced_at"] <= d + pd.Timedelta(hours=18, minutes=40):')]),
    ("prefix_not_checked", c_prefix, "dre2_cal", [("if not b.startswith(a):", "if False:")]),
    ("glued_row_not_refused", c_glue, "dre2_cal", [('raise Refusal("календарь r3: первая новая строка склеена с последней старой")', "pass")]),
    ("issue_pair_any_cut", c_issue_noncanon, "dre2_cal", [('if cal.empty or cal["date"].iloc[-1] != c:', "if cal.empty:")]),
    ("cal_at_ignores_cut", c_cal_cut, "dre2_cal", [("return FC.build_cal(cut, src)", 'return FC.build_cal(pd.Timestamp("2100-01-01"), src)')]),
    ("horizon_unbounded", c_horizon, "dre2_cal", [('raise Refusal(f"t_plus_exp: {HORIZON} дней подряд закрыты по календарю после {d.date()}")', "return n")]),
]


@pytest.mark.parametrize("tag,check,mod,edits", CASES, ids=[c[0] for c in CASES])
def test_cal_mutant_is_caught(tag, check, mod, edits, fwd2_template, tmp_path):
    n = iter(range(9))

    def fresh(m):
        root = tmp_path / ("r%d" % next(n))
        root.mkdir()
        shutil.copytree(fwd2_template / "fwd2", root / "fwd2")
        check(m, root)
    assert_caught(fresh, mod, edits, tag)


# ---- E2-CHK: сверка снимком ----

def _tree(tmp):
    """Временный «проект»: calendar.parquet скопирован; data/fwd2, data/dre_fwd, DRE — внутри tmp (боевые не трогаются)."""
    (tmp / "data/fwd/models").mkdir(parents=True)
    shutil.copy(IO.ROOT / "data/fwd/models/calendar.parquet", tmp / "data/fwd/models/calendar.parquet")
    for d in ("data/fwd2", "data/dre_fwd", "DRE"):
        (tmp / d).mkdir(parents=True)
    (tmp / "data/dre_fwd/k.txt").write_text("1")
    return tmp


def c_cal_check_reads(m, tmp):
    t = _tree(tmp)
    old = (m.ROOT, m.DRE, m.PIT_R3)
    m.ROOT, m.DRE, m.PIT_R3 = t, t / "DRE", t / "DRE/r3.csv"
    try:
        bad = m.check()
    finally:
        m.ROOT, m.DRE, m.PIT_R3 = old
    assert bad == [], bad


def c_cal_check_detects_write(m, tmp):
    t = _tree(tmp)
    old, real_cal = (m.ROOT, m.DRE, m.PIT_R3), m.cal_at

    def writing(cut, src):
        (t / "data/dre_fwd/leak.txt").write_text("x")       # «check пишет» внутри проверяемого каталога
        return real_cal(cut, src)
    m.ROOT, m.DRE, m.PIT_R3, m.cal_at = t, t / "DRE", t / "DRE/r3.csv", writing
    try:
        bad = m.check()
    finally:
        m.ROOT, m.DRE, m.PIT_R3, m.cal_at = old + (real_cal,)
    assert any("снимок" in b and "leak.txt" in b for b in bad), "снимок не заметил запись check: %s" % bad


def test_cal_check_reads_nothing_changes(tmp_path):
    from models_v2.s19 import dre2_cal
    c_cal_check_reads(dre2_cal, tmp_path)


def test_cal_check_detects_write_by_snapshot(tmp_path):
    from models_v2.s19 import dre2_cal
    c_cal_check_detects_write(dre2_cal, tmp_path)


def test_cal_check_snapshot_mutant_caught(tmp_path):
    n = iter(range(9))

    def fresh(m):
        d = tmp_path / ("c%d" % next(n))
        d.mkdir()
        c_cal_check_detects_write(m, d)
    assert_caught(fresh, "dre2_cal", [("return bad + [\"снимок: \" + x for x in diff_snapshots(before, snapshot([ROOT / \"data/fwd2\", ROOT / \"data/dre_fwd\", DRE]))]", "return bad")], "check_no_snapshot")


def _leak(path):
    path.write_text("x")
    return []


def test_src_main_returns_1_when_check_arx_writes(tmp_path, monkeypatch, capsys):
    from models_v2.s19 import dre2_src
    (tmp_path / "data/fwd2").mkdir(parents=True)
    monkeypatch.setattr(dre2_src, "ROOT", tmp_path)
    monkeypatch.setattr(dre2_src, "check_arx", lambda: _leak(tmp_path / "data/fwd2/leak.txt"))
    assert dre2_src.main(["--check-arx"]) == 1 and "leak.txt" in capsys.readouterr().out
    monkeypatch.setattr(dre2_src, "check_arx", lambda: [])
    assert dre2_src.main(["--check-arx"]) == 0 and dre2_src.main([]) == 2


def test_src_main_snapshot_mutant_caught(tmp_path):
    n = iter(range(9))

    def c(m):
        d = tmp_path / ("s%d" % next(n))
        (d / "data/fwd2").mkdir(parents=True)
        old, oc = m.ROOT, m.check_arx
        m.ROOT, m.check_arx = d, lambda: _leak(d / "data/fwd2/leak.txt")
        try:
            assert m.main(["--check-arx"]) == 1
        finally:
            m.ROOT, m.check_arx = old, oc
    assert_caught(c, "dre2_src", [("d = diff_snapshots(before, snapshot(snap_paths))", "d = []")], "main_no_snapshot")
