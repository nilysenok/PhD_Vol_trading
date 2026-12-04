"""В3-H1B: ключи рядов (Д5), отказ перезаписи, состав заданий (145 обучений), CLI отказывает до записи, границы dev. Без обучения, на tmp_path."""
import json

import pandas as pd
import pytest

from models_v2.gl3v.lgbm_h1a import feats, guard, shift
from models_v2.gl3v.lgbm_h1b import __main__ as cli
from models_v2.gl3v.lgbm_h1b import check, run


def _frame():
    d = pd.bdate_range("2019-01-01", periods=10)
    return pd.DataFrame({"date": d, "ticker": "A", "vol20": 1.0, "vol60": 2.0, "lx": 3.0, "lx5": 4.0})


def test_key_tracks_every_input(monkeypatch):
    monkeypatch.setattr(run.keys, "data_sha", lambda: "d")
    F, names = _frame(), feats.GROUPS["BOTH"]
    fp = feats.fingerprint(F, names)
    k0 = run.key_of("BOTHTR", 42, "tr", names, None, fp)
    assert k0 == run.key_of("BOTHTR", 42, "tr", names, None, fp)
    for other in (run.key_of("BOTHTR", 43, "tr", names, None, fp), run.key_of("BOTHTR", 42, "base", names, None, fp), run.key_of("BOTHTR", 42, "tr", feats.GROUPS["VOL"], None, fp),
                  run.key_of("BOTHTR", 42, "tr", names, 252, fp), run.key_of("VOLTR", 42, "tr", names, None, fp), run.key_of("BOTHTR", 42, "tr", names, None, feats.fingerprint(F.assign(lx=9.0), names))):
        assert other != k0
    monkeypatch.setattr(run.keys, "data_sha", lambda: "other")
    assert run.key_of("BOTHTR", 42, "tr", names, None, fp) != k0  # данные


def test_key_tracks_code_of_this_sheet_and_of_t3c10(monkeypatch, tmp_path):
    monkeypatch.setattr(run.keys, "data_sha", lambda: "d")
    k0 = run.key_of("REPRO", 42, "tr", [], None, "none")
    f = tmp_path / "x.py"
    f.write_text("a = 1")
    monkeypatch.setattr(run, "_MY", [*run._MY, f])
    k1 = run.key_of("REPRO", 42, "tr", [], None, "none")
    f.write_text("a = 2")
    assert k1 != k0 and run.key_of("REPRO", 42, "tr", [], None, "none") != k1
    monkeypatch.setattr(run, "t3fit", type("M", (), {"__file__": str(f)}))  # другой файл вместо t3c10.fit
    assert run.key_of("REPRO", 42, "tr", [], None, "none") != k1


def test_second_write_with_other_key_is_refused_same_key_is_cached(monkeypatch, tmp_path):
    monkeypatch.setattr(run, "OUT", tmp_path)
    monkeypatch.setattr(run.keys, "data_sha", lambda: "d")
    key = run.key_of("REPRO", 42, "tr", [], None, "none")
    run.path("REPRO", 42).parent.mkdir(exist_ok=True)
    pd.DataFrame({"x": [1]}).to_parquet(run.path("REPRO", 42))
    js = run.path("REPRO", 42).with_suffix(".json")
    js.write_text(json.dumps({"key": key}))
    assert run.run_series("REPRO", 42, [], "tr", ext=tmp_path) == "cached"
    js.write_text(json.dumps({"key": "чужой"}))
    with pytest.raises(FileExistsError):
        run.run_series("REPRO", 42, [], "tr", ext=tmp_path)
    with pytest.raises(ValueError):  # вид ряда и сдвиг: TR со сдвигом / неизвестный вид — отказ до чтения данных
        run.run_series("REPRO", 42, [], "tr", lag=252, ext=tmp_path)
    with pytest.raises(ValueError):
        run.run_series("REPRO", 42, [], "x", ext=tmp_path)


def test_jobs_give_145_trainings_with_declared_lags_and_seed():
    r, t, c = run.jobs("repro"), run.jobs("tr"), run.jobs("ctrl-rng")
    assert (len(r), len(t), len(c)) == (3, 6, 20) and 5 * (len(r) + len(t) + len(c)) == 145  # 5 шагов на ряд: 15 + 30 + 100
    assert [j[4] for j in c] == shift.lags() and {j[1] for j in c} == {42} and all(j[2] == ["lx", "lx5"] and j[3] == "base" for j in c)
    assert all(j[3] == "tr" and j[4] is None for j in r + t) and {j[0] for j in t} == {"BOTHTR", "VOLTR"}


@pytest.mark.parametrize("argv", [["--bogus"], ["nonsense"], ["train", "BASE", "42"], ["train", "REPRO", "45"], ["batch", "base"], ["--check", "extra"], ["--threads", "4", "--check"],
                                  ["--part", "3/2", "batch", "tr"], ["--repro"], ["table", "--check"], ["control", "20"]])
def test_cli_refuses_unknown_before_any_write(argv, monkeypatch, tmp_path):
    monkeypatch.setattr(run, "OUT", tmp_path / "out")
    assert cli.main(argv) == 2 and not (tmp_path / "out").exists()


def test_check_flags_split_and_threads_limit():
    r, fl, ext, thr, part = cli.split_flags(["--threads", "2", "--part", "1/3", "batch", "tr", "--check"])
    assert (r, fl, thr, part) == (["batch", "tr"], ["--check"], 2, (1, 3)) and ext == guard.EXT
    assert cli.split_flags(["--threads", "4"]) is None and cli.split_flags(["--threads"]) is None


def test_bounds_refuses_series_beyond_2021(monkeypatch, tmp_path):
    monkeypatch.setattr(run, "OUT", tmp_path)
    monkeypatch.setattr(check.run, "OUT", tmp_path)
    steps = [{"year": y, "max_tp_ref": "2020-12-30"} for y in guard.YEARS]
    js = tmp_path / "REPRO.s42.json"
    pd.DataFrame({"date": pd.to_datetime(["2021-12-30"])}).to_parquet(tmp_path / "REPRO.s42.parquet")
    js.write_text(json.dumps({"kind": "tr", "steps": steps, "t_plus_max": "2021-12-30"}))
    assert check.bounds() == 0
    js.write_text(json.dumps({"kind": "tr", "steps": steps, "t_plus_max": "2022-01-04"}))  # пара с t⁺ в 2022
    assert check.bounds() == 1
    js.write_text(json.dumps({"kind": "tr", "steps": steps + [{"year": 2022}], "t_plus_max": "2021-12-30"}))  # шаг 2022
    assert check.bounds() == 1
    js.write_text(json.dumps({"kind": "tr", "steps": [dict(s, max_tp_ref="2022-01-03") for s in steps], "t_plus_max": "2021-12-30"}))  # обучение TR с t⁺ > 2021
    assert check.bounds() == 1
    pd.DataFrame({"date": pd.to_datetime(["2022-01-03"])}).to_parquet(tmp_path / "REPRO.s42.parquet")
    js.write_text(json.dumps({"kind": "tr", "steps": steps, "t_plus_max": "2021-12-30"}))
    assert check.bounds() == 1  # дата строки ряда после 2021-12-30


def test_check_split_and_pit_known_answers_clean():
    assert check.split_problems() == [] and check.synthetic_problems() == []
