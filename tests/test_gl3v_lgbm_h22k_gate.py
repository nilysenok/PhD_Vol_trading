"""Лист В7-H22K: отказы `--gate`, замок до чтения, `--dev-equal` (в том числе мутант «слой видит будущее»), известный ответ ворот, `--check` не пишет, граница цели, CLI, sha замыкания. Всё в tmp_path на синтетике."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import test_gl3v_lgbm_h22k_world as KW
from models_v2.gl3v.lgbm_h22f import frame as F
from models_v2.gl3v.lgbm_h22g import frame as FG, run, window as WG
from models_v2.gl3v.lgbm_h22k import __main__ as cli, bars, check, closure, devequal, events as EVT, gate, layer, pipeline, results
from models_v2.gl3v.lgbm_h22k import window as W

NAMES = tuple(W.CANDS)


@pytest.fixture(params=NAMES)
def env(request, tmp_path, monkeypatch):
    root, ref = KW.shared()
    paths = KW.paths_in(tmp_path, ref, request.param)
    KW.copy_dev(tmp_path)
    monkeypatch.setattr(WG, "MON_FULL_SHA", KW.TW.sha_pins(root))
    e = FG.build(root, W.FULL, paths.cand.base)
    monkeypatch.setattr(W, "BASE_M17_FULL", run.m17_of(e.D, e.D["f3"].to_numpy()))  # на синтетике «0,928004» заменяется базой мира
    return root, paths, tmp_path


def ready(root, paths, sha=None):
    assert devequal.main(root, paths) == 0
    KW.allow(paths, sha or closure.code_sha())


def no_reads(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("данные читались при отказе")
    for mod, fns in ((pipeline, ("build", "k1_inputs")), (FG, ("build", "check_mon_sha")), (F, ("read_panel", "read_f3", "read_filtered")), (EVT, ("load", "stream_svod", "stream_sverka")), (bars, ("closes",))):
        for fn in fns:
            monkeypatch.setattr(mod, fn, boom)


def test_refusal_without_row_reads_nothing_and_writes_nothing(env, monkeypatch, capsys):
    root, paths, tmp = env
    assert devequal.main(root, paths) == 0
    before = KW.tree(tmp)
    no_reads(monkeypatch)
    assert gate.main(root, paths) == 3
    assert "отказ --gate" in capsys.readouterr().out
    assert KW.tree(tmp) == before and not paths.lock.exists() and not paths.series.exists() and not paths.result_md.exists()


@pytest.mark.parametrize("case", ["wrong_sha", "not_allowed", "other_candidate_row", "result_exists", "series_exists", "lock_exists", "no_marker", "marker_other_sha"])
def test_gate_refusals_before_any_read(env, monkeypatch, case, capsys):
    root, paths, tmp = env
    ready(root, paths)
    if case == "wrong_sha":
        KW.allow(paths, "0" * 64)
    elif case == "not_allowed":
        KW.allow(paths, closure.code_sha(), status="запрещено")
    elif case == "other_candidate_row":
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
    before = KW.tree(tmp)
    no_reads(monkeypatch)
    assert gate.main(root, paths) == 3
    assert "отказ --gate" in capsys.readouterr().out and KW.tree(tmp) == before


def test_gate_refuses_before_lock_when_saved_base_series_is_missing(env, monkeypatch, capsys):
    import dataclasses
    root, paths, tmp = env
    ready(root, paths)
    p2 = dataclasses.replace(paths, ref_root=tmp / "none")
    before = KW.tree(tmp)
    no_reads(monkeypatch)
    assert gate.main(root, p2) == 3 and "нет сохранённого ряда базы" in capsys.readouterr().out
    assert KW.tree(tmp) == before and not paths.lock.exists()


def test_lock_written_before_every_read_and_mutant_lock_after_read_is_caught(env, monkeypatch):
    root, paths, _ = env
    ready(root, paths)

    def spy(m, states):
        for mod, fn in ((F, "read_panel"), (F, "read_f3"), (EVT, "stream_svod"), (EVT, "stream_sverka"), (bars, "closes")):
            real = getattr(mod, fn)
            m.setattr(mod, fn, lambda *a, _r=real, **k: (states.append(paths.lock.exists()), _r(*a, **k))[1])

    honest: list = []
    with monkeypatch.context() as m:
        spy(m, honest)
        assert gate.main(root, paths) == 0
    assert len(honest) >= 5 and all(honest)
    for p in (paths.lock, paths.series, paths.result_csv, paths.result_md):
        p.unlink()
    mutant: list = []
    with monkeypatch.context() as m:
        m.setattr(gate, "start_lock", lambda *a, **k: None)
        spy(m, mutant)
        assert gate.main(root, paths) == 0
    assert not all(mutant), "MUTANT-CAUGHT: замок после чтения"


def test_dev_equal_zero_and_marker_then_mutants_break_equality(env, monkeypatch, capsys):
    root, paths, _ = env
    assert devequal.main(root, paths) == 0 and paths.marker.exists()
    assert "max |Δ ln F| = 0.0" in capsys.readouterr().out and json.loads(paths.marker.read_text())["max_abs_dlnF"] == 0.0
    paths.marker.unlink()
    with monkeypatch.context() as m:  # мутант «слой видит будущее»: события, объявленные после d, входят в строку
        m.setattr(layer, "known_mask", lambda mm: np.ones(len(mm), bool))
        assert devequal.main(root, paths) == 1, "MUTANT-CAUGHT: слой видит будущее"
    assert not paths.marker.exists()
    S = pd.read_parquet(paths.dev_series)
    S.loc[S.index[7], "f"] *= 1.0000001
    S.to_parquet(paths.dev_series, index=False)
    assert devequal.main(root, paths) == 1 and not paths.marker.exists()


def test_dev_equal_refuses_without_dev_series_and_base_mismatch(env, capsys):
    root, paths, _ = env
    paths.dev_series.unlink()
    assert devequal.main(root, paths) == 1 and not paths.marker.exists()
    assert "сначала --dev" in capsys.readouterr().out


def test_gate_end_to_end_known_answer_files_and_check_reads_only(env, capsys):
    root, paths, tmp = env
    ready(root, paths)
    assert gate.main(root, paths) == 0
    assert all(p.exists() for p in (paths.lock, paths.series, paths.result_md, paths.result_csv))
    S = pd.read_parquet(paths.series)
    assert S["date"].max() <= W.LAST and S["date"].min() >= W.FIRST and "g2" in S.columns
    r = pd.read_csv(paths.result_csv, dtype=str).iloc[0]
    yr = S["date"].dt.year.to_numpy()
    ql = (lambda y, g: y / g - np.log(y / g) - 1.0)(S["rv"].to_numpy(), S["f"].to_numpy())  # QLIKE независимо от `common`
    own = pd.Series(ql[(yr >= 2017) & (yr <= 2025)]).groupby(S["ticker"].to_numpy()[(yr >= 2017) & (yr <= 2025)]).mean().mean()
    assert float(r["m17_full"]) == pytest.approx(own, rel=1e-12) and r["code_sha256"] == closure.code_sha() and r["candidate"] == paths.cand.name
    exp_rows = {"E1": 1000 - 22, "E4": 1300 - 22}  # строки гэпа full: E1, E4 (dev) + E6 (2022-03-10, T+2) + E7 (2024-05-15, T+1)
    d6 = KW.DATES.get_loc(pd.Timestamp("2022-03-10")) - 1 - 22
    d7 = KW.DATES.get_loc(pd.Timestamp("2024-05-15")) - 22
    years = sorted(KW.DATES[i].year for i in (*exp_rows.values(), d6, d7))
    assert int(r["gap_rows"]) == 4 and json.loads(r["gap_rows_by_year"]) == {str(y): years.count(y) for y in range(2017, 2026)}
    assert (S["g2"] > 0).sum() == 4 and json.loads(r["events_dropped"]) == {"прочитано_до_границы": 9, "dps_не_больше_0": 0, "нет_даты_объявления": 1, "не_подтверждено_вторым_источником": 1,
                                                                            "второй_источник_не_подтверждён": 0, "только_агрегаторы": 1, "годных_по_правилу": 6}
    assert float(r["base_series_max_dlnF"]) == 0.0
    before = KW.tree(tmp)
    assert check.main(paths) == 0 and KW.tree(tmp) == before  # --check ничего не пишет (№ 123)
    assert gate.main(root, paths) == 3
    assert "check: OK" in capsys.readouterr().out


def test_gate_stops_when_base_series_differs_from_saved_h22g_and_leaves_lock(env):
    root, paths, _ = env
    ready(root, paths)
    orig = paths.base_full.read_bytes()  # файл общего мира: после теста восстанавливается
    B = pd.read_parquet(paths.base_full)
    B.loc[B.index[3], "f"] *= 1.0000001
    B.to_parquet(paths.base_full, index=False)
    try:
        with pytest.raises(SystemExit, match="сохранённому ряду H22G"):
            gate.main(root, paths)
    finally:
        paths.base_full.write_bytes(orig)
    assert paths.lock.exists() and not paths.series.exists() and not paths.result_csv.exists()


def test_gate_stops_when_dev_part_differs_from_dev_series(env):
    root, paths, _ = env
    ready(root, paths)
    S = pd.read_parquet(paths.dev_series)
    S.loc[S.index[5], "f"] *= 1.0000001
    S.to_parquet(paths.dev_series, index=False)
    with pytest.raises(SystemExit, match="dev-ряду листа"):
        gate.main(root, paths)
    assert paths.lock.exists() and not paths.series.exists()


def test_base_f3_mismatch_stops_before_candidate_and_leaves_lock(env, monkeypatch):
    root, paths, _ = env
    ready(root, paths)
    monkeypatch.setattr(W, "BASE_M17_FULL", W.BASE_M17_FULL + 1e-3)
    with pytest.raises(SystemExit, match="база F3 full"):
        gate.main(root, paths)
    assert paths.lock.exists() and not paths.series.exists() and not paths.result_csv.exists()


def test_goal_boundary_exactly_goal_passes_and_less_than_mutant_is_caught(env, monkeypatch):
    def ok(f):
        return f(W.GOAL) and not f(float(np.nextafter(W.GOAL, 1.0))) and f(0.7)
    assert ok(results.passed) and not ok(lambda q: q < W.GOAL), "MUTANT-CAUGHT: «<» вместо «≤»"
    root, paths, _ = env
    e = FG.build(root, W.FULL, paths.cand.base)
    f = run.series_of(paths.cand.base, e)[paths.cand.base.final]
    q = run.m17_of(e.D, f)
    for goal, status in ((q, "пройдены"), (float(np.nextafter(q, 0.0)), "не пройдены")):
        monkeypatch.setattr(W, "GOAL", goal)
        assert results.collect(paths.cand, e.D, f, np.zeros(len(f)), np.ones(len(e.D), bool), "s", "t", 0.0, "0", "0", {}, {})["status"] == status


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
    S.loc[S.index[5], "g2"] += 0.01  # подмена числа строк гэпа в ряду
    S.to_parquet(paths.series, index=False)
    assert check.problems(paths)


def test_check_mutant_that_writes_is_caught_by_tree_snapshot(env, monkeypatch):
    root, paths, tmp = env
    ready(root, paths)
    gate.main(root, paths)
    real = results.recompute
    monkeypatch.setattr(results, "recompute", lambda p, s: (p.doc_dir.joinpath("junk.txt").write_text("x"), real(p, s))[1])
    before = KW.tree(tmp)
    check.main(paths)
    assert KW.tree(tmp) != before, "MUTANT-CAUGHT: check, который пишет"


def test_check_dev_ok_reads_only_and_catches_tampering(env, capsys):
    _, paths, tmp = env
    before = KW.tree(tmp)
    assert check.main(paths) == 0 and KW.tree(tmp) == before and "check(dev): OK" in capsys.readouterr().out
    t = pd.read_csv(paths.rez_dir / "DEV_STUPENI.csv")
    t.loc[t["id"] == paths.cand.name, "M17_dev"] += 1e-3
    t.to_csv(paths.rez_dir / "DEV_STUPENI.csv", index=False)
    assert check.dev_problems(paths)


def test_dev_tables_have_all_steps_and_verdict_fields(env):
    _, paths, _ = env
    t = pd.read_csv(paths.rez_dir / "DEV_STUPENI.csv")
    assert {"H22-16.S4K1", "H22-18.ENSK1", "H22-17"} <= set(t["id"]) and {"итог", "причина", "условия", "зёрна_%", "p_DM"} <= set(t.columns)
    c = pd.read_csv(paths.rez_dir / "DEV_KONTROLI.csv")
    assert c["контроль"].str.contains("19 перестановок", regex=False).sum() == 2 and c["контроль"].str.contains("+10 сессий", regex=False).sum() == 2
    v = pd.read_csv(paths.rez_dir / "DEV_SVERKA.csv").set_index("показатель")["значение"]
    assert pd.Timestamp(v["max t⁺ кадра (панель)"]) <= W.CUT_DEV and int(float(v["строк свода с реестром ≥ 2022-01-01 прочитано"])) == 0


def test_cli_unknown_flag_or_candidate_refused_without_any_write(tmp_path, capsys):
    paths = W.Paths(W.CANDS["H22-18.ENSK1"], vorota_csv=tmp_path / "V.csv", doc_root=tmp_path / "doc", data_dir=tmp_path / "data", ref_root=tmp_path / "ref", rez_dir=tmp_path / "rez")
    for a in (["--cand", "H22-18.ENSK1", "--gate", "--bogus"], ["--full"], [], ["--gate"], ["--cand", "H22-18.ENSK1", "--gate"], ["--cand", "X", "--check"], ["--sha", "--check"],
              ["--cand", "H22-18.ENSK1", "--data-root"], ["--check"], ["--dev"], ["--cand", "H22-18.ENSK1", "--dev-equal"]):
        assert cli.main(a, paths) == 2, a
    assert cli.main(["--cand", "H22-16.S4K1", "--check"], paths) == 2  # пути другого кандидата
    assert not list(tmp_path.iterdir()) and "отказ" in capsys.readouterr().out


def test_sha_closure_stable_and_covers_imported_event_modules():
    a, b = closure.code_sha(), closure.code_sha()
    assert a == b and len(a) == 64
    fl = closure.files()
    for need in ("models_v2/gl3v/t4k1/events.py", "models_v2/gl3v/t4c5/events.py", "models_v2/gl3v/lgbm_h22g/frame.py","models_v2/gl3v/lgbm_h22c/env.py", "models_v2/gl3v/lgbm_h22k/layer.py", "scripts/div_svod.py"):
        assert need in fl, need
    assert not any("/tests/" in x for x in fl) and cli.main(["--sha"]) == 0
