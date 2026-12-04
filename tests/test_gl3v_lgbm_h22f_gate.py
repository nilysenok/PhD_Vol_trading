"""Лист В4-H22F: отказы `--gate`, замок до чтения, предикат даты при чтении, известный ответ ворот, `--check` не пишет. Всё в tmp_path на синтетике."""
from __future__ import annotations

import pandas as pd
import pytest

import test_gl3v_lgbm_h22f_world as TW
from models_v2.gl3v.lgbm_h22f import check, closure, devequal, frame, gate, results, run
from models_v2.gl3v.lgbm_h22f import window as W


@pytest.fixture()
def env(tmp_path, monkeypatch):
    root, ref = TW.shared()
    paths = TW.paths_in(tmp_path, ref)
    D = frame.build(root, W.FULL)
    monkeypatch.setattr(W, "BASE_M17_FULL", run.m17_of(D, D["f3"].to_numpy()))  # на синтетике известное «0,928004» заменяется базой мира
    return root, paths, tmp_path


def ready(root, paths, sha=None):
    """Разрешённая строка + отметка dev-equal на текущем коде."""
    assert devequal.main(root, paths) == 0
    TW.allow(paths, sha or closure.code_sha())


def no_reads(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("данные читались при отказе")
    for fn in ("read_panel", "read_f3", "read_filtered", "build"):
        monkeypatch.setattr(frame, fn, boom)


def test_refusal_without_row_reads_nothing_and_writes_nothing(env, monkeypatch, capsys):
    root, paths, tmp = env
    assert devequal.main(root, paths) == 0
    before = TW.tree(tmp)
    no_reads(monkeypatch)
    assert gate.main(root, paths) == 3
    print(capsys.readouterr().out)
    assert TW.tree(tmp) == before and not paths.lock.exists() and not paths.series.exists() and not paths.result_md.exists()


@pytest.mark.parametrize("case", ["wrong_sha", "not_allowed", "result_exists", "series_exists", "lock_exists", "no_marker", "marker_other_sha"])
def test_gate_refusals_before_any_read(env, monkeypatch, case, capsys):
    root, paths, tmp = env
    ready(root, paths)
    if case == "wrong_sha":
        TW.allow(paths, "0" * 64)
    elif case == "not_allowed":
        TW.allow(paths, closure.code_sha(), status="запрещено")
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
            real = getattr(frame, fn)
            m.setattr(frame, fn, lambda *a, _r=real, **k: (states.append(paths.lock.exists()), _r(*a, **k))[1])

    honest: list = []
    with monkeypatch.context() as m:
        spy(m, honest)
        assert gate.main(root, paths) == 0
    assert honest and all(honest)
    for p in (paths.lock, paths.series, paths.result_csv, paths.result_md):
        p.unlink()
    mutant: list = []
    with monkeypatch.context() as m:  # мутант: замок ставится после чтения (шаг записи замка — пустой)
        m.setattr(gate, "start_lock", lambda *a, **k: None)
        spy(m, mutant)
        assert gate.main(root, paths) == 0
    assert not all(mutant), "MUTANT-CAUGHT: замок после чтения"
    print("MUTANT-CAUGHT: замок после чтения (класс № 30)")


def _sentinels(root):
    """Строки запретной выборки есть в файлах мира: ряд full и панель содержат даты ≥ 2026-03-02."""
    F = pd.read_parquet(root / W.SERIES_FULL)
    P = pd.read_parquet(root / "moex_volatility/data/features/features_all.parquet")
    assert F["date"].max() >= W.FORBIDDEN_FROM and P["date"].max() >= W.FORBIDDEN_FROM


def test_predicate_excludes_forbidden_rows_and_mutant_without_filter_is_caught(env, monkeypatch):
    root, _, _ = env
    _sentinels(root)
    assert frame.read_f3(root, W.FULL, None)["date"].max() < W.FORBIDDEN_FROM
    assert frame.read_filtered(root, W.SERIES_FULL, W.FULL, ["date", "f"])["date"].max() < W.FORBIDDEN_FROM
    assert frame.read_panel(root, W.FULL)["date"].max() < W.FORBIDDEN_FROM
    with monkeypatch.context() as m:  # мутант «без фильтра»: граница отодвинута
        m.setattr(W, "FORBIDDEN_FROM", pd.Timestamp("2100-01-01"))
        assert frame.read_filtered(root, W.SERIES_FULL, W.FULL, ["date", "f"])["date"].max() >= pd.Timestamp("2026-03-02"), "MUTANT-CAUGHT"
    print("MUTANT-CAUGHT: чтение без фильтра даты")


def test_filter_boundary_row_of_2026_03_02_is_excluded_and_row_before_is_kept(env):
    root, _, _ = env
    d = frame.read_filtered(root, W.SERIES_FULL, W.FULL, ["date", "ticker"])
    assert (d["date"] >= W.FORBIDDEN_FROM).sum() == 0 and (d["date"] == pd.Timestamp("2026-02-27")).any()


def test_dev_window_is_not_given_full_input_and_full_path_not_allowed_for_dev(env):
    root, _, _ = env
    with pytest.raises(SystemExit):
        frame.src(root, W.SERIES_FULL, W.DEV)
    with pytest.raises(SystemExit):
        frame.src(root, "x/fwd/y.parquet", W.FULL)


def test_gate_end_to_end_known_answer_files_and_check_reads_only(env, capsys):
    root, paths, tmp = env
    ready(root, paths)
    assert gate.main(root, paths) == 0
    assert all(p.exists() for p in (paths.lock, paths.series, paths.result_md, paths.result_csv))
    S = pd.read_parquet(paths.series)
    assert S["date"].max() <= W.LAST and S["date"].min() >= W.FIRST
    r = pd.read_csv(paths.result_csv, dtype=str).iloc[0]
    D = frame.build(root, W.FULL)
    q = run.m17_of(D, run.stages_of(D)["S3"])
    assert float(r["m17_full"]) == pytest.approx(q, abs=1e-15) and r["code_sha256"] == closure.code_sha() and r["status"] == "пройдены"
    before = TW.tree(tmp)
    assert check.main(paths) == 0 and TW.tree(tmp) == before  # --check ничего не пишет (№ 123)
    assert gate.main(root, paths) == 3  # повтор — только --check
    assert "check: OK" in capsys.readouterr().out


def test_check_catches_substituted_number_series_and_code_change(env, monkeypatch):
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
    monkeypatch.setattr(run, "stages_of", lambda D: called.append(1))
    with pytest.raises(SystemExit, match="база F3 full"):
        gate.main(root, paths)
    assert not called and paths.lock.exists() and not paths.series.exists() and not paths.result_csv.exists()


