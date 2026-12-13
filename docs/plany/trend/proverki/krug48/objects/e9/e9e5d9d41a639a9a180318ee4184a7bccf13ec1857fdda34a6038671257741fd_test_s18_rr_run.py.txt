"""RR-RUN-T, UT.G1: отказы прогона S-RR (`models_v2/s18/rr_run.py`; S_RR_SPEC разд. 7, 9; № 174, 185).
Подмены и каталог выходов — `tests/s18_rr_run_helpers.py` (всё в `tmp_path`, боевые выходы, реестр, CHECKPOINT не трогаются). `--check` — `test_s18_rr_run_chk.py`."""
import numpy as np
import pandas as pd
import pytest

from models_v2.s18 import rr_reg as RG
from tests.s18_rr_run_helpers import RUN, env, files, sha  # noqa: F401


def test_happy_path_writes_four_equal_files_no_tmp(env):
    dfs = RUN.run_all(out=env.out)
    assert files(env.out) == sorted(RUN.OUTS.values()) and set(dfs) == set(RUN.KINDS)
    for k in RUN.KINDS:
        pd.testing.assert_frame_equal(pd.read_parquet(env.out / RUN.OUTS[k]), env.frames[k], check_exact=True)


def test_rerun_with_identical_content_is_allowed(env):
    RUN.run_all(out=env.out)
    before = sha(env.out)
    RUN.run_all(out=env.out)
    assert sha(env.out) == before


@pytest.mark.parametrize("missing", RG.IDS)
def test_refused_without_registration_of_any_id(env, missing):
    pd.DataFrame({"id": [i for i in RG.IDS if i != missing]}).to_csv(env.trials, index=False)
    with pytest.raises(SystemExit, match="нет в реестре"):
        RUN.run_all(out=env.out)
    assert env.calls == [] and files(env.out) == []


def test_refused_without_registry_file_and_run_single_kind(env):
    env.trials.unlink()
    with pytest.raises(SystemExit):
        RUN.run("rrk", out=env.out)
    assert env.calls == [] and files(env.out) == []


def test_refused_when_registry_check_fails_even_if_ids_present(env):
    env.bad = ["подмена"]
    with pytest.raises(SystemExit, match="реестр S-RR не готов"):
        RUN.run_all(out=env.out)
    assert env.calls == [] and files(env.out) == []


def test_all_four_computed_before_first_write(env):
    """Отказ на последнем ряду (rrd) — ни один из трёх первых не записан (№ 174)."""
    env.frames["rrd"] = env.frames["rrd"].assign(rv=env.rck["rv"] * 1.5)
    with pytest.raises(SystemExit, match="rrd"):
        RUN.run_all(out=env.out)
    assert env.calls == list(RUN.KINDS) and files(env.out) == []


@pytest.mark.parametrize("kind", RUN.KINDS)
@pytest.mark.parametrize("col", ["d", "t_plus", "rv"])
def test_series_must_equal_rck_bitwise_by_column(env, kind, col):
    f = env.frames[kind]
    f[col] = (f[col] + pd.Timedelta(days=1)) if col != "rv" else np.nextafter(f[col].to_numpy(), 9.0)     # rv: один ulp
    with pytest.raises(SystemExit, match=col):
        RUN.run_all(out=env.out)
    assert files(env.out) == []


def test_series_with_missing_row_refused(env):
    env.frames["rrkl"] = env.frames["rrkl"].iloc[:-1]
    with pytest.raises(SystemExit, match="rck"):
        RUN.run_all(out=env.out)
    assert files(env.out) == []


def test_same_as_rck_returns_names_of_bad_columns(env):
    f = env.frames["rrk"].copy()
    assert RUN.same_as_rck(f) == []
    f["rv"] = f["rv"] * 2
    f["d"] = f["d"] + pd.Timedelta(days=1)
    assert RUN.same_as_rck(f) == ["d", "rv"]


def test_modules_sha_changed_during_run_refuses_all_writes(env):
    env.bump = 1
    with pytest.raises(SystemExit, match="sha256"):
        RUN.run_all(out=env.out)
    assert files(env.out) == []


def test_modules_sha_covers_closure_files():
    names = set(RUN.modules_sha())
    assert {"r_walk.py", "cm_model.py", "rd_walk.py", "rr_run.py", "rr_walk.py"} <= names
    assert all(n.startswith(("r_", "cm_", "rd_", "rr_")) for n in names)


def test_time_limit_refused_before_write(env, monkeypatch):
    monkeypatch.setitem(RUN.LIMIT, "rrkp", -1.0)
    with pytest.raises(SystemExit, match="4×"):
        RUN.run_all(out=env.out)
    assert files(env.out) == []


@pytest.mark.parametrize("which", RUN.KINDS)
def test_existing_different_output_refused_nothing_else_written(env, which):
    env.frames[which].assign(C=env.frames[which]["C"] + 1).to_parquet(env.out / RUN.OUTS[which], index=False)
    before = sha(env.out)
    with pytest.raises(SystemExit, match="перезапись отказана"):
        RUN.run_all(out=env.out)
    assert sha(env.out) == before and files(env.out) == [RUN.OUTS[which]]


def test_store_itself_refuses_overwrite_with_other_content(env):
    env.frames["rrk"].to_parquet(env.out / RUN.OUTS["rrk"], index=False)
    before = sha(env.out)
    with pytest.raises(SystemExit):
        RUN.store("rrk", env.frames["rrk"].assign(C=0.0), env.out)
    assert sha(env.out) == before
    RUN.store("rrk", env.frames["rrk"], env.out)
    assert sha(env.out) == before and files(env.out) == [RUN.OUTS["rrk"]]


def test_write_false_writes_nothing_but_still_checks(env):
    dfs = RUN.run_all(write=False, out=env.out)
    assert set(dfs) == set(RUN.KINDS) and files(env.out) == []
    env.frames["rrk"] = env.frames["rrk"].assign(rv=env.rck["rv"] * 3)
    with pytest.raises(SystemExit):
        RUN.run_all(write=False, out=env.out)


def test_run_single_kind_writes_only_it(env):
    RUN.run("rrkl", out=env.out)
    assert files(env.out) == ["rrkl.parquet"]


def test_real_same_as_rck_on_archive_file_if_present():
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "data/regen/harj_struct/R/rck.parquet"
    if not p.exists():
        pytest.skip("нет архива rck.parquet")
    assert RUN.same_as_rck(pd.read_parquet(p, columns=["d", "t_plus", "rv"])) == []
