"""Лист В10-KALK: отказы `--gate`, замок до чтения, предикат даты календаря, известный ответ ворот на синтетике, `--check` не пишет, таблицы по годам. Всё в tmp_path."""
from __future__ import annotations

import atexit
import functools
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import test_gl3v_lgbm_h22m_world as TM
from models_v2.gl3v.lgbm_h22f import frame as F, window as WF
from models_v2.gl3v.lgbm_h22g import frame as Fr, gate as G, run
from models_v2.gl3v.lgbm_h22g import window as WG
from models_v2.gl3v.lgbm_h22m import check, closure, dev, devequal, frame, gate, pipeline, results
from models_v2.gl3v.lgbm_h22m import window as W

NAMES = tuple(W.CANDS)


@functools.lru_cache(maxsize=None)
def _base_m17(name: str) -> float:
    """М17 базы F3 full мира (один раз на версию; вызывается при действующих подменах `env`)."""
    root, _, cal_file = TM.shared()
    o = pipeline.build(root, W.FULL, W.CANDS[name], "pit", cal_file=cal_file)
    return run.m17_of(o["e"].D, o["e"].D["f3"].to_numpy())


@pytest.fixture(params=NAMES)
def env(request, tmp_path, monkeypatch):
    root, _, cal_file = TM.shared()
    monkeypatch.setattr(W, "CAL_PIT_SHA", hashlib.sha256(cal_file.read_bytes()).hexdigest())
    monkeypatch.setattr(WG, "MON_FULL_SHA", TM.TW.sha_pins(root))
    paths = TM.paths_in(tmp_path, request.param)
    monkeypatch.setattr(WG, "BASE_M17_FULL", _base_m17(request.param))  # на синтетике известное «0,928004» заменяется базой мира
    return root, paths, tmp_path


def ready(root, paths, sha=None):
    shutil.copytree(TM.ready_data(paths.cand.name) / "data", paths.data_dir, dirs_exist_ok=True)  # dev-ряд и отметка — результат `dev.main` и `devequal.main`
    TM.allow(paths, sha or closure.code_sha())


def no_reads(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("данные читались при отказе")
    for fn in ("read_panel", "read_f3", "read_filtered", "build"):
        monkeypatch.setattr(F, fn, boom)
    for fn in ("build", "read_pit"):
        monkeypatch.setattr(frame, fn, boom)
    monkeypatch.setattr(pipeline, "build", boom)
    monkeypatch.setattr(Fr, "check_mon_sha", boom)


@pytest.mark.parametrize("case", ["no_row", "wrong_sha", "not_allowed", "other_candidate_row", "result_exists", "series_exists", "lock_exists", "no_marker", "marker_other_sha", "no_dev_series",
                                  "calendar_sha"])
def test_gate_refusals_before_any_read_and_write(env, monkeypatch, case, capsys):
    root, paths, tmp = env
    ready(root, paths)
    if case == "no_row":
        paths.vorota_csv.unlink()
    elif case == "wrong_sha":
        TM.allow(paths, "0" * 64)
    elif case == "not_allowed":
        TM.allow(paths, closure.code_sha(), status="запрещено")
    elif case == "other_candidate_row":  # разрешена строка ПРЕЖНЕЙ версии (или другой): для `.K` ворота закрыты
        paths.vorota_csv.write_text(f"candidate,status,code_sha256,date,note\n{paths.cand.old},разрешено,{closure.code_sha()},2026-12-04,тест\n", encoding="utf-8")
    elif case == "result_exists":
        paths.doc_dir.mkdir(parents=True, exist_ok=True)
        paths.result_md.write_text("x")
    elif case == "series_exists":
        paths.series.write_text("x")
    elif case == "lock_exists":
        paths.lock.write_text("x")
    elif case == "no_marker":
        paths.marker.unlink()
    elif case == "marker_other_sha":
        paths.marker.write_text(paths.marker.read_text().replace(closure.code_sha(), "f" * 64))
    elif case == "no_dev_series":
        paths.dev_series.unlink()
    else:
        monkeypatch.setattr(W, "CAL_PIT_SHA", "1" * 64)
    before = TM.tree(tmp)
    no_reads(monkeypatch)
    assert gate.main(root, paths) == 3
    assert "отказ --gate" in capsys.readouterr().out and TM.tree(tmp) == before
    if case not in ("lock_exists", "series_exists", "result_exists"):
        assert not paths.lock.exists() and not paths.series.exists() and not paths.result_md.exists()


def test_lock_written_before_any_read_and_mutant_lock_after_read_is_caught(env, monkeypatch):
    root, paths, _ = env
    ready(root, paths)

    def spy(m, states):
        for mod, fn in ((F, "read_panel"), (F, "read_f3"), (frame, "read_pit")):
            real = getattr(mod, fn)
            m.setattr(mod, fn, lambda *a, _r=real, **k: (states.append(paths.lock.exists()), _r(*a, **k))[1])

    honest: list = []
    with monkeypatch.context() as m:
        spy(m, honest)
        assert gate.main(root, paths) == 0
    assert len(honest) == 3 and all(honest)
    for p in (paths.lock, paths.series, paths.result_csv, paths.result_md):
        p.unlink()
    mutant: list = []
    with monkeypatch.context() as m:  # мутант: замок ставится после чтения (шаг записи замка — пустой)
        m.setattr(G, "start_lock", lambda *a, **k: None)
        spy(m, mutant)
        assert gate.main(root, paths) == 0
    assert not all(mutant), "MUTANT-CAUGHT: замок после чтения"
    print("MUTANT-CAUGHT: замок после чтения (класс № 30)")


def test_calendar_predicate_excludes_forbidden_rows_and_mutant_without_filter_is_caught(env, monkeypatch):
    root, paths, _ = env
    assert pd.read_csv(paths.cal_file, parse_dates=["date"])["date"].max() >= WG.FORBIDDEN_FROM  # запретные строки в файле календаря мира есть
    seen = frame.read_pit(paths.cal_file, W.FULL)
    assert seen["date"].max() < WG.FORBIDDEN_FROM and seen["date"].max() == pd.Timestamp("2026-02-27")
    with monkeypatch.context() as m:  # мутант «без фильтра»: граница отодвинута
        m.setattr(WG, "FORBIDDEN_FROM", pd.Timestamp("2100-01-01"))
        m.setattr(WF, "FORBIDDEN_FROM", pd.Timestamp("2100-01-01"))
        assert frame.read_pit(paths.cal_file, W.FULL)["date"].max() >= pd.Timestamp("2026-03-02"), "MUTANT-CAUGHT"
    print("MUTANT-CAUGHT: чтение календаря без фильтра даты")


def test_gate_end_to_end_known_answer_tables_by_year_and_check_reads_only(env, capsys):
    root, paths, tmp = env
    ready(root, paths)
    assert gate.main(root, paths) == 0
    assert all(p.exists() for p in (paths.lock, paths.series, paths.result_md, paths.result_csv))
    S, r = pd.read_parquet(paths.series), pd.read_csv(paths.result_csv, dtype=str).iloc[0]
    assert S["date"].max() < W.FORBIDDEN_FROM and {"tcal", "tpan"} <= set(S.columns) and ("g2" in S.columns) == paths.cand.k1
    yr = S["date"].dt.year.to_numpy()
    ql = (lambda y, g: y / g - np.log(y / g) - 1.0)(S["rv"].to_numpy(), S["f"].to_numpy())  # QLIKE r − ln r − 1, независимо от `common`
    ok = (yr >= 2017) & (yr <= 2025)
    own = pd.Series(ql[ok]).groupby(S["ticker"].to_numpy()[ok]).mean().mean()
    assert float(r["m17_full"]) == pytest.approx(own, rel=1e-12) and r["code_sha256"] == closure.code_sha() and r["status"] == "пройдены" and r["candidate"] == paths.cand.name
    assert r["calendar_sha256"] == W.CAL_PIT_SHA
    dates, t = TM.TW.DATES, json.loads(r["target_by_year"])
    for y, v in t.items():  # строк без даты цели по годам — независимо: d + 22 сессии мира попадает в год, расписание которого ещё не опубликовано (2019 — с 01.10.2018, прочие — с 1 января)
        rows = S[S["date"].dt.year == int(y)]
        exp = sum(dates[int(dates.get_loc(d)) + 22].year == int(y) + 1 and int(y) != 2018 for d in rows["date"])
        assert v["rows"] == len(rows) and v["no_date"] == exp and v["differs_from_panel"] == 0, y
    assert t["2019"]["no_date"] > 0 and t["2018"]["no_date"] == 0
    assert (r["gap_rows_by_year"] == "-") == (not paths.cand.k1)
    if paths.cand.k1:
        assert sum(json.loads(r["gap_rows_by_year"]).values()) == int((S["g2"] > 0).sum()) > 0
    before = TM.tree(tmp)
    assert check.main(paths) == 0 and TM.tree(tmp) == before  # --check ничего не пишет (№ 123)
    assert gate.main(root, paths) == 3  # повтор — только --check
    assert "check: OK" in capsys.readouterr().out


def test_check_catches_substituted_number_table_series_and_code_change(env):
    root, paths, _ = env
    ready(root, paths)
    gate.main(root, paths)
    csv = paths.result_csv.read_text(encoding="utf-8")
    good = csv
    tb = pd.read_csv(paths.result_csv, dtype=str).iloc[0]["target_by_year"]
    paths.result_csv.write_text(csv.replace(csv.split("\n")[1].split(",")[2], "0.5"), encoding="utf-8")
    assert check.main(paths) == 1  # подменён М17
    paths.result_csv.write_text(good.replace(json.dumps(json.loads(tb), sort_keys=True).replace('"', '""'), "{}"), encoding="utf-8")
    assert check.main(paths) == 1  # подменена таблица по годам
    paths.result_csv.write_text(good, encoding="utf-8")
    assert check.main(paths) == 0
    S = pd.read_parquet(paths.series)
    S.loc[S.index[5], "tcal"] = pd.NaT
    S.to_parquet(paths.series, index=False)
    assert check.main(paths) == 1  # подменена дата цели в ряду


def test_base_mismatch_stops_before_candidate_and_leaves_lock(env, monkeypatch):
    root, paths, _ = env
    ready(root, paths)
    monkeypatch.setattr(WG, "BASE_M17_FULL", WG.BASE_M17_FULL + 1e-3)
    with pytest.raises(SystemExit, match="база F3"):
        gate.main(root, paths)
    assert paths.lock.exists() and not paths.series.exists() and not paths.result_csv.exists()


def test_dev_part_not_equal_to_dev_series_stops_and_leaves_lock(env):
    root, paths, _ = env
    ready(root, paths)
    S = pd.read_parquet(paths.dev_series)
    S.loc[S.index[300], "f"] *= 1.0000001
    S.to_parquet(paths.dev_series, index=False)
    with pytest.raises(SystemExit, match="dev-часть"):
        gate.main(root, paths)
    assert paths.lock.exists() and not paths.series.exists() and not paths.result_csv.exists()


def test_results_by_year_counts_known_answer_and_plan_vs_panel_mutant():
    date = np.array(["2018-12-03", "2018-12-04", "2019-01-07", "2019-01-08"], "datetime64[ns]")
    tcal = np.array(["2019-01-04", "NaT", "2019-02-06", "2019-02-07"], "datetime64[ns]")
    tpan = np.array(["2019-01-04", "2019-01-07", "2019-02-05", "2019-02-07"], "datetime64[ns]")
    t, g = results.by_year(date, tcal, tpan, None)
    assert json.loads(t) == {"2018": {"rows": 2, "no_date": 1, "differs_from_panel": 0}, "2019": {"rows": 2, "no_date": 0, "differs_from_panel": 1}} and g == "-"
    _, g2 = results.by_year(date, tcal, tpan, np.array([0.0, 0.1, 0.0, 0.2]))
    assert json.loads(g2) == {"2018": 1, "2019": 1}
    bad, _ = results.by_year(date, tcal, tcal, None)  # плановая == фактической: «отличается» = 0 (NaT не считается отличием)
    assert json.loads(bad)["2019"]["differs_from_panel"] == 0 and json.loads(bad)["2018"]["differs_from_panel"] == 0
