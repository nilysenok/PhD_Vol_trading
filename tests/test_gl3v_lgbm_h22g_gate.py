"""Лист В6-H22G: отказы `--gate`, замок до чтения, предикат даты при чтении (parquet и календарь), sha файлов MON, известный ответ ворот, `--check` не пишет, CLI. Всё в tmp_path на синтетике."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import test_gl3v_lgbm_h22g_world as TW
from models_v2.gl3v.lgbm_h22f import frame as F, window as WF
from models_v2.gl3v.lgbm_h22g import __main__ as cli, check, closure, devequal, frame, gate, results, run, vorota
from models_v2.gl3v.lgbm_h22g import window as W

NAMES = tuple(W.CANDS)


@pytest.fixture(params=NAMES)
def env(request, tmp_path, monkeypatch):
    root, ref = TW.shared()
    paths = TW.paths_in(tmp_path, ref, request.param)
    monkeypatch.setattr(W, "MON_FULL_SHA", TW.sha_pins(root))
    e = frame.build(root, W.FULL, paths.cand)
    monkeypatch.setattr(W, "BASE_M17_FULL", run.m17_of(e.D, e.D["f3"].to_numpy()))  # на синтетике известное «0,928004» заменяется базой мира
    return root, paths, tmp_path


def ready(root, paths, sha=None):
    assert devequal.main(root, paths) == 0
    TW.allow(paths, sha or closure.code_sha())


def no_reads(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("данные читались при отказе")
    for fn in ("build", "read_mon_seed", "read_calendar", "check_mon_sha", "add_mon"):
        monkeypatch.setattr(frame, fn, boom)
    for fn in ("read_panel", "read_f3", "read_filtered", "build"):
        monkeypatch.setattr(F, fn, boom)


def test_refusal_without_row_reads_nothing_and_writes_nothing(env, monkeypatch, capsys):
    root, paths, tmp = env
    assert devequal.main(root, paths) == 0
    before = TW.tree(tmp)
    no_reads(monkeypatch)
    assert gate.main(root, paths) == 3
    print(capsys.readouterr().out)
    assert TW.tree(tmp) == before and not paths.lock.exists() and not paths.series.exists() and not paths.result_md.exists()


@pytest.mark.parametrize("case", ["wrong_sha", "not_allowed", "other_candidate_row", "result_exists", "series_exists", "lock_exists", "no_marker", "marker_other_sha"])
def test_gate_refusals_before_any_read(env, monkeypatch, case, capsys):
    root, paths, tmp = env
    ready(root, paths)
    if case == "wrong_sha":
        TW.allow(paths, "0" * 64)
    elif case == "not_allowed":
        TW.allow(paths, closure.code_sha(), status="запрещено")
    elif case == "other_candidate_row":  # разрешена строка ДРУГОГО кандидата — для этого ворота закрыты
        other = next(n for n in NAMES if n != paths.cand.name)
        paths.vorota_csv.write_text(f"candidate,status,code_sha256,date,note\n{other},разрешено,{closure.code_sha()},2026-12-04,тест\n", encoding="utf-8")
    elif case == "result_exists":
        paths.doc_dir.mkdir(parents=True), paths.result_md.write_text("x")
    elif case == "series_exists":
        paths.series.write_text("x")
    elif case == "lock_exists":
        paths.lock.write_text("x")
    elif case == "no_marker":
        paths.marker.unlink()
    else:
        paths.marker.write_text(paths.marker.read_text().replace(closure.code_sha(), "f" * 64))
    before = TW.tree(tmp)
    no_reads(monkeypatch)
    assert gate.main(root, paths) == 3
    assert "отказ --gate" in capsys.readouterr().out and TW.tree(tmp) == before


def test_lock_written_before_any_read_and_mutant_lock_after_read_is_caught(env, monkeypatch):
    root, paths, _ = env
    ready(root, paths)

    def spy(m, states):
        for fn in ("read_panel", "read_f3"):
            real = getattr(F, fn)
            m.setattr(F, fn, lambda *a, _r=real, **k: (states.append(paths.lock.exists()), _r(*a, **k))[1])
        real_cal = frame.read_calendar
        m.setattr(frame, "read_calendar", lambda *a, **k: (states.append(paths.lock.exists()), real_cal(*a, **k))[1])

    honest: list = []
    with monkeypatch.context() as m:
        spy(m, honest)
        assert gate.main(root, paths) == 0
    assert len(honest) == 3 and all(honest)
    for p in (paths.lock, paths.series, paths.result_csv, paths.result_md):
        p.unlink()
    mutant: list = []
    with monkeypatch.context() as m:  # мутант: замок ставится после чтения (шаг записи замка — пустой)
        m.setattr(gate, "start_lock", lambda *a, **k: None)
        spy(m, mutant)
        assert gate.main(root, paths) == 0
    assert not all(mutant), "MUTANT-CAUGHT: замок после чтения"
    print("MUTANT-CAUGHT: замок после чтения (класс № 30)")


def test_predicate_excludes_forbidden_rows_in_every_input_and_mutant_without_filter_is_caught(env, monkeypatch):
    root, paths, _ = env
    sentinels = [pd.read_parquet(root / r)["date"].max() for r in (W.FULL.series_rel, W.mon_rel(W.FULL, 42), "moex_volatility/data/features/features_all.parquet")]
    cal_last = pd.read_csv(root / W.CAL_DAYS, parse_dates=["date"])["date"].max()
    assert all(s >= W.FORBIDDEN_FROM for s in sentinels) and cal_last >= W.FORBIDDEN_FROM  # запретные строки в файлах мира есть
    e = frame.build(root, W.FULL, paths.cand)
    seen = [e.D["date"].max(), frame.read_mon_seed(root, W.FULL, 42).index.get_level_values("date").max(), F.read_panel(root, W.FULL)["date"].max(),
            e.days["date"].max(), e.exp["date"].max()]
    assert all(s < W.FORBIDDEN_FROM for s in seen) and e.days["date"].max() == pd.Timestamp("2026-02-27")
    with monkeypatch.context() as m:  # мутант «без фильтра»: граница отодвинута во всех читалках
        m.setattr(W, "FORBIDDEN_FROM", pd.Timestamp("2100-01-01"))
        m.setattr(WF, "FORBIDDEN_FROM", pd.Timestamp("2100-01-01"))
        assert frame.read_mon_seed(root, W.FULL, 42).index.get_level_values("date").max() >= pd.Timestamp("2026-03-02"), "MUTANT-CAUGHT"
        assert frame.read_calendar(root, W.FULL)[0]["date"].max() >= pd.Timestamp("2026-03-02"), "MUTANT-CAUGHT"
    print("MUTANT-CAUGHT: чтение без фильтра даты (MON, календарь)")


def test_dev_window_filters_by_dev_bound_and_refuses_full_inputs(env):
    root, paths, _ = env
    d, e = frame.read_calendar(root, W.DEV)
    assert d["date"].max() <= W.CUT_DEV and e["date"].max() <= W.CUT_DEV
    assert frame.read_mon_seed(root, W.DEV, 42).index.get_level_values("date").max() <= W.CUT_DEV
    with pytest.raises(SystemExit):
        F.src(root, W.mon_rel(W.FULL, 42), W.DEV)  # путь с «full» окну dev не отдаётся (охрана `lgbm_h22f.frame`)


def test_gate_refuses_when_mon_file_sha_differs_before_lock_and_reading(env, monkeypatch):
    root, paths, tmp = env
    if not paths.cand.needs_mon:
        pytest.skip("S4 не читает MON")
    ready(root, paths)
    pins = dict(W.MON_FULL_SHA)
    monkeypatch.setattr(W, "MON_FULL_SHA", {**pins, 43: "0" * 64})
    before = TW.tree(tmp)
    for fn in ("read_panel", "read_f3", "read_filtered", "build"):  # строки читать нельзя; настоящая `check_mon_sha` остаётся
        monkeypatch.setattr(F, fn, lambda *a, **k: (_ for _ in ()).throw(AssertionError("данные читались")))
    monkeypatch.setattr(frame, "read_mon_seed", lambda *a, **k: (_ for _ in ()).throw(AssertionError("данные читались")))
    with pytest.raises(SystemExit, match="sha256"):
        gate.main(root, paths)
    assert TW.tree(tmp) == before and not paths.lock.exists()


def test_mutant_sha_not_checked_lets_foreign_mon_file_through(env, monkeypatch):
    """Мутант «sha MON не проверяется»: подмена файла ряда MON проходит молча; настоящая проверка — отказ."""
    root, paths, _ = env
    if not paths.cand.needs_mon:
        pytest.skip("S4 не читает MON")
    monkeypatch.setattr(W, "MON_FULL_SHA", {**W.MON_FULL_SHA, 44: "1" * 64})
    with pytest.raises(SystemExit):
        frame.check_mon_sha(root, W.FULL)
    monkeypatch.setattr(frame, "check_mon_sha", lambda *a: None)
    frame.check_mon_sha(root, W.FULL)  # мутант не замечает подмену
    print("MUTANT-CAUGHT: sha файла MON не проверяется")


def test_gate_end_to_end_known_answer_files_and_check_reads_only(env, capsys):
    root, paths, tmp = env
    ready(root, paths)
    assert gate.main(root, paths) == 0
    assert all(p.exists() for p in (paths.lock, paths.series, paths.result_md, paths.result_csv))
    S = pd.read_parquet(paths.series)
    assert S["date"].max() <= W.LAST and S["date"].min() >= W.FIRST
    r = pd.read_csv(paths.result_csv, dtype=str).iloc[0]
    e = frame.build(root, W.FULL, paths.cand)
    f = run.series_of(paths.cand, e)[paths.cand.final]
    ql = (lambda y, g: y / g - np.log(y / g) - 1.0)(e.D["rv"].to_numpy(), f)  # QLIKE r − ln r − 1, независимо от `common`
    yr = e.D["date"].dt.year.to_numpy()
    own = pd.Series(ql[(yr >= 2017) & (yr <= 2025)]).groupby(e.D["ticker"].to_numpy()[(yr >= 2017) & (yr <= 2025)]).mean().mean()
    assert float(r["m17_full"]) == pytest.approx(own, rel=1e-12) and r["code_sha256"] == closure.code_sha() and r["status"] == "пройдены"
    assert r["candidate"] == paths.cand.name and r["mon_sha256"] == results.mon_sha(paths.cand)
    before = TW.tree(tmp)
    assert check.main(paths) == 0 and TW.tree(tmp) == before  # --check ничего не пишет (№ 123)
    assert gate.main(root, paths) == 3  # повтор — только --check
    assert "check: OK" in capsys.readouterr().out


def test_goal_boundary_exactly_goal_passes_and_less_than_mutant_is_caught(env, monkeypatch):
    def ok(f):
        return f(W.GOAL) and not f(float(np.nextafter(W.GOAL, 1.0))) and f(0.7)
    assert ok(run.passed)
    assert not ok(lambda q: q < W.GOAL), "MUTANT-CAUGHT: «<» вместо «≤»"
    root, paths, _ = env
    e = frame.build(root, W.FULL, paths.cand)
    f = run.series_of(paths.cand, e)[paths.cand.final]
    q = run.m17_of(e.D, f)
    for goal, status in ((q, "пройдены"), (float(np.nextafter(q, 0.0)), "не пройдены")):
        monkeypatch.setattr(W, "GOAL", goal)
        assert results.collect(paths.cand, e.D, f, np.ones(len(e.D), bool), "s", "t", 0.0, "0")["status"] == status
    print("MUTANT-CAUGHT: «<» вместо «≤» в границе цели")


def test_check_catches_substituted_number_series_and_code_change(env):
    root, paths, _ = env
    ready(root, paths)
    gate.main(root, paths)
    md, csv = paths.result_md.read_text(encoding="utf-8"), paths.result_csv.read_text(encoding="utf-8")
    paths.result_csv.write_text(csv.replace(csv.split("\n")[1].split(",")[2], "0.5"), encoding="utf-8")
    assert check.problems(paths)
    paths.result_csv.write_text(csv, encoding="utf-8")
    assert not check.problems(paths)
    paths.result_md.write_text(md.replace("пройдены", "не пройдены"), encoding="utf-8")
    assert check.problems(paths)
    paths.result_md.write_text(md, encoding="utf-8")
    S = pd.read_parquet(paths.series)
    S.loc[S.index[5], "f"] *= 1.0000001
    S.to_parquet(paths.series, index=False)
    assert check.problems(paths)


def test_check_mutant_that_writes_is_caught_by_tree_snapshot(env, monkeypatch):
    root, paths, tmp = env
    ready(root, paths)
    gate.main(root, paths)
    real = results.recompute
    monkeypatch.setattr(results, "recompute", lambda p, s: (p.doc_dir.joinpath("junk.txt").write_text("x"), real(p, s))[1])
    before = TW.tree(tmp)
    check.main(paths)
    assert TW.tree(tmp) != before, "MUTANT-CAUGHT: check, который пишет"


def test_base_mismatch_stops_before_candidate_and_leaves_lock(env, monkeypatch):
    root, paths, _ = env
    ready(root, paths)
    monkeypatch.setattr(W, "BASE_M17_FULL", W.BASE_M17_FULL + 1e-3)
    called = []
    monkeypatch.setattr(run, "series_of", lambda *a: called.append(1))
    with pytest.raises(SystemExit, match="база F3 full"):
        gate.main(root, paths)
    assert not called and paths.lock.exists() and not paths.series.exists() and not paths.result_csv.exists()


def test_cli_unknown_flag_or_candidate_refused_without_any_write(tmp_path, capsys):
    paths = W.Paths(W.CANDS["H22-11.ENS"], vorota_csv=tmp_path / "V.csv", doc_root=tmp_path / "doc", data_dir=tmp_path / "data", ref_root=tmp_path / "ref")
    for a in (["--cand", "H22-11.ENS", "--gate", "--bogus"], ["--full"], [], ["--gate"], ["--cand", "H22-11.ENS", "--gate"], ["--cand", "X", "--check"], ["--sha", "--check"],
              ["--cand", "H22-11.ENS", "--data-root"], ["--check"]):
        assert cli.main(a, paths) == 2, a
    assert cli.main(["--cand", "H22-10.S4", "--check"], paths) == 2  # пути другого кандидата
    assert not list(tmp_path.iterdir())
    assert "отказ" in capsys.readouterr().out


def test_vorota_row_is_per_candidate_and_last_wins(tmp_path, env):
    _, paths, _ = env
    p = tmp_path / "V.csv"
    p.write_text("candidate,status,code_sha256,date,note\nH22-11.ENS,разрешено,aa,d,\nH22-10.S4,разрешено,bb,d,\nH22-11.ENS,запрещено,cc,d,\n", encoding="utf-8")
    import dataclasses
    a = dataclasses.replace(paths, vorota_csv=p, cand=W.CANDS["H22-11.ENS"])
    b = dataclasses.replace(paths, vorota_csv=p, cand=W.CANDS["H22-10.S4"])
    assert any("не «разрешено»" in x for x in vorota.preconditions(a, "aa")) and not any("нет строки" in x or "не «разрешено»" in x or "sha256 замыкания" in x for x in vorota.preconditions(b, "bb"))
