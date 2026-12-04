"""Лист В10-KALK: вложение (прежний календарь + новый код = прежние dev-ряды побитно), счёт dev с исправленным календарём, разложение разности, `--dev-equal`. Синтетика в tmp_path."""
from __future__ import annotations

import hashlib
import json
import shutil

import numpy as np
import pandas as pd
import pytest

import test_gl3v_lgbm_h22m_world as TM
from models_v2.gl3v.lgbm_h22g import run
from models_v2.gl3v.lgbm_h22m import __main__ as cli, check, closure, dev, devequal, frame, pipeline
from models_v2.gl3v.lgbm_h22m import window as W

NAMES = tuple(W.CANDS)


@pytest.fixture(params=NAMES)
def env(request, tmp_path, monkeypatch):
    root, _, cal_file = TM.shared()
    monkeypatch.setattr(W, "CAL_PIT_SHA", hashlib.sha256(cal_file.read_bytes()).hexdigest())
    return root, TM.paths_in(tmp_path, request.param), tmp_path


def test_nest_old_calendar_gives_old_dev_series_bitwise(env):
    root, paths, _ = env
    mx, ok, q = devequal.nest(root, paths)
    assert mx == 0.0 and ok and q == pytest.approx(paths.cand.m17_old_dev, abs=1e-12)
    assert devequal.main_nest(root, paths) == 0


def test_nest_mutant_new_calendar_instead_of_old_is_caught(env, monkeypatch):
    root, paths, _ = env
    real = pipeline.build
    monkeypatch.setattr(pipeline, "build", lambda r, w, c, cal, *a, **k: real(r, w, c, "pit", *a, **{**k, "cal_file": paths.cal_file}))
    mx, ok, _ = devequal.nest(root, paths)
    assert not ok and mx > 0.0, "MUTANT-CAUGHT: вложение ловит подмену календаря"
    print("MUTANT-CAUGHT: исправленный календарь вместо прежнего в проверке вложения")


def count_expected(D: pd.DataFrame) -> int:
    """Независимо от кода календаря: строки кадра dev, у которых d с 01.10.2018 в 2018 году, а d + 22 сессии мира попадает в 2019 год."""
    dates = TM.TW.DATES
    ok = {d: TM.PUB <= d and d.year == 2018 and dates[int(dates.get_loc(d)) + 22].year == 2019 for d in D["date"].unique()}
    return int(sum(ok[d] for d in D["date"]))


def test_dev_run_decomposition_known_answer_and_files(env, capsys):
    root, paths, tmp = env
    src = TM.ready_data(paths.cand.name)  # результат `dev.main` (посчитан один раз за прогон)
    shutil.copytree(src / "data", paths.data_dir, dirs_exist_ok=True)
    shutil.copytree(src / "doc", paths.doc_root, dirs_exist_ok=True)
    t = pd.read_csv(paths.table)
    a = t[t["год_даты_d"].astype(str) == "всего"].iloc[0]
    got = t[t["год_даты_d"].astype(str) == "2018"].iloc[0]
    D = pipeline.build(root, W.DEV, paths.cand, "pit", cal_file=paths.cal_file)["e"].D
    n_rows = count_expected(D)
    assert a["получили_дату_цели"] == got["получили_дату_цели"] == n_rows and n_rows > 100  # получили дату цели: последние 22 сессии 2018 года (расписание 2019 известно с 01.10.2018)
    assert a["потеряли_дату_цели"] == 0 and a["сменили_дату_цели"] == 0 and a["сменили_категорию"] == 0  # остальные даты календари дают те же
    assert a["прогноз_изменён"] > 0 and paths.dev_series.exists()
    S = pd.read_parquet(paths.dev_series)
    assert S["date"].max() <= W.CUT_DEV and (S["tcal"].isna().sum() > 0) and set(["tcal", "tpan"]) <= set(S.columns)
    if paths.cand.k1:
        assert a["получили_K1"] == 1 and a["потеряли_K1"] == 0  # E5: гэп — первая сессия 2019, d — декабрь 2018: календарь 2019 теперь виден
        assert "g2" in S.columns
    assert abs(a["M17_исправленный"] - run.m17_of(S, S["f"].to_numpy(), run.YEARS_DEV)) < 1e-12
    assert check.main(paths) == 0 and "check(dev): OK" in capsys.readouterr().out


def test_dev_equal_writes_marker_with_code_sha_and_refuses_changed_dev_series(env, capsys):
    root, paths, tmp = env
    assert devequal.main(root, paths) == 1 and not paths.marker.exists()  # без dev-ряда версии отметки нет
    shutil.copytree(TM.ready_data(paths.cand.name) / "data", paths.data_dir, dirs_exist_ok=True)  # результат `dev.main` и `devequal.main` (посчитан один раз за прогон)
    m = json.loads(paths.marker.read_text(encoding="utf-8"))
    assert m["status"] == "OK" and m["max_abs_dlnF"] == 0.0 and m["code_sha256"] == closure.code_sha() and m["candidate"] == paths.cand.name
    paths.marker.unlink()
    S = pd.read_parquet(paths.dev_series)
    S.loc[S.index[100], "f"] *= 1.0000001  # подмена записанного dev-ряда
    S.to_parquet(paths.dev_series, index=False)
    assert devequal.main(root, paths) == 1 and not paths.marker.exists()
    assert "отметка не записана" in capsys.readouterr().out


def test_new_calendar_dev_part_is_pit_cut_calendar_gives_same_rows_as_uncut(env):
    """Календарь dev обрезан на 31.12.2021 при чтении; строки dev не зависят от дней после границы (PIT): обрезанный и необрезанный календарь дают те же даты цели."""
    root, paths, _ = env
    o = pipeline.build(root, W.DEV, paths.cand, "pit", cal_file=paths.cal_file)
    full_days = pd.read_csv(paths.cal_file, parse_dates=["date", "known_from", "known_to"])
    full_days = full_days[(full_days["trading"] == 1) & (full_days["date"] < W.FORBIDDEN_FROM)][["date", "known_from", "known_to"]].sort_values(["date", "known_from"]).reset_index(drop=True)
    from models_v2.gl3v.lgbm_h22c import cal
    e = o["e"]
    t_full = cal.target_dates(full_days, e.dates_u).to_numpy("datetime64[ns]")[e.codes]
    assert np.array_equal(t_full, o["tcal"], equal_nan=True)


def test_dev_calendar_reader_cuts_rows_while_reading_and_checks_sha(env, monkeypatch):
    root, paths, _ = env
    d = frame.read_pit(paths.cal_file, W.DEV)
    assert d["date"].max() <= W.CUT_DEV and len(d) > 0
    f = frame.read_pit(paths.cal_file, W.FULL)
    assert f["date"].max() < W.FORBIDDEN_FROM and pd.read_csv(paths.cal_file, parse_dates=["date"])["date"].max() >= W.FORBIDDEN_FROM
    monkeypatch.setattr(W, "CAL_PIT_SHA", "0" * 64)
    with pytest.raises(SystemExit, match="sha256"):
        frame.read_pit(paths.cal_file, W.DEV)


def test_cli_unknown_flag_candidate_or_mode_refused_without_write(tmp_path, capsys):
    paths = W.Paths(W.CANDS["H22-11.ENS.K"], vorota_csv=tmp_path / "V.csv", doc_root=tmp_path / "doc", data_dir=tmp_path / "data", ref_root=tmp_path / "ref", cal_file=tmp_path / "c.csv")
    for a in (["--cand", "H22-11.ENS.K", "--gate", "--bogus"], ["--full"], [], ["--gate"], ["--cand", "H22-11.ENS.K", "--gate"], ["--cand", "X", "--check"], ["--sha", "--check"],
              ["--cand", "H22-11.ENS.K", "--data-root"], ["--check"], ["--nest"], ["--cand", "H22-11.ENS.K", "--nest"], ["--build-calendar"]):
        assert cli.main(a, paths) == 2, a
    assert cli.main(["--cand", "H22-18.ENSK1.K", "--check"], paths) == 2  # пути другого кандидата
    assert not list(tmp_path.iterdir())
    assert "отказ" in capsys.readouterr().out
    assert cli.main(["--sha"], paths) == 0
