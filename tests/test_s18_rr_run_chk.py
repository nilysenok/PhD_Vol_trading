"""RR-RUN-T, UT.G1: `rr_run --check` только читает (№ 123, 185), пересчёт 3 первых активных месяцев побитно, `main` (S_RR_SPEC разд. 9).
Подмены — `tests/s18_rr_run_helpers.py`; снимок «не пишет» — по файлам своего `tmp_path` (выходы, копии реестра и CHECKPOINT)."""
import pandas as pd
import pytest

from models_v2.s18 import cm_model as CM
from models_v2.s18 import rr_walk as RW
from tests.s18_rr_run_helpers import RUN, env, files, sha  # noqa: F401


def snap(e):
    return sha(e.out) | sha(e.trials.parent)


@pytest.fixture
def done(env):
    RUN.run_all(out=env.out)
    env.calls.clear()
    return env


def test_check_ok_on_honest_files_and_changes_nothing(done):
    before = snap(done)
    assert RUN.check(done.out) == [] and snap(done) == before
    assert set(done.calls) == set(RUN.KINDS)


def test_check_reports_missing_file(done):
    (done.out / "rrkp.parquet").unlink()
    assert RUN.check(done.out) == ["нет rrkp.parquet"]


def test_check_includes_registry_problems(done):
    done.bad = ["реестр: подмена"]
    assert "реестр: подмена" in RUN.check(done.out)


@pytest.mark.parametrize("kind", RUN.KINDS)
@pytest.mark.parametrize("col", ["d", "t_plus", "rv"])
def test_check_catches_changed_rck_columns_in_file(done, kind, col):
    p = done.out / RUN.OUTS[kind]
    f = pd.read_parquet(p)
    f.loc[3, col] = f.loc[3, col] + (pd.Timedelta(days=1) if col != "rv" else 1e-9)
    f.to_parquet(p, index=False)
    assert any(b.startswith("%s: %s" % (kind, col)) for b in RUN.check(done.out))


def _tamper(done, kind, col, row):
    p = done.out / RUN.OUTS[kind]
    f = pd.read_parquet(p)
    f.loc[row, col] = f.loc[row, col] + 1e-12
    f.to_parquet(p, index=False)


@pytest.mark.parametrize("a", [0, 2, 4])
@pytest.mark.parametrize("kind", RUN.KINDS)
@pytest.mark.parametrize("col", ["C", "theta"])
def test_check_catches_changed_C_and_theta_in_every_checked_month(done, kind, a, col):
    _tamper(done, kind, "C" if col == "C" else CM.NAMES[RW.KINDS[kind][0]][1], a + 1)
    assert RUN.check(done.out) == ["%s: пересчёт месяцев ≠ parquet" % kind]


@pytest.mark.parametrize("q", ["lam", "c", "m"])
@pytest.mark.parametrize("a", [0, 2, 4])
def test_check_catches_changed_lam_c_m_at_month_start(done, q, a):
    _tamper(done, "rrkl", q, a)
    assert RUN.check(done.out) == ["rrkl: пересчёт месяцев ≠ parquet"]


def test_check_writes_into_out_is_detected_as_changed_files(done):
    done.hook = lambda kind, pos: (done.out / "stray.parquet").write_bytes(b"x") if pos else None
    assert "--check изменил файлы" in RUN.check(done.out)


def test_check_modifying_registry_copy_or_checkpoint_copy_is_detected(done):
    done.hook = lambda kind, pos: done.ckpt.write_text("{\"x\": 1}") if pos else None
    assert "--check изменил файлы" in RUN.check(done.out)
    done.hook = lambda kind, pos: done.trials.write_text("id\n") if pos else None
    assert "--check изменил файлы" in RUN.check(done.out)


def test_check_changed_module_sha_during_check_is_detected(done):
    done.bump = 1
    assert "--check изменил файлы" in RUN.check(done.out)


def test_main_check_return_codes(done, monkeypatch, capsys):
    orig = RUN.check
    monkeypatch.setattr(RUN, "check", lambda: orig(done.out))
    assert RUN.main(["--check"]) == 0 and "--check: ok" in capsys.readouterr().out
    done.bad = ["реестр: подмена"]
    assert RUN.main(["--check"]) == 1 and "FAIL" in capsys.readouterr().out
    assert RUN.main([]) == 2


def test_main_run_dispatch_and_check_archive(done, monkeypatch):
    got = []
    monkeypatch.setattr(RUN, "run_all", lambda kinds: got.append(tuple(kinds)))
    assert RUN.main(["--run", "all"]) == 0 and RUN.main(["--run", "rrd"]) == 0
    assert got == [tuple(RUN.KINDS), ("rrd",)]
    assert RUN.check_archive() == [] and (setattr(done, "bad", ["x"]) or RUN.check_archive() == ["x"])
    assert RUN.main(["--check-archive"]) == 1
    assert files(done.out) == sorted(RUN.OUTS.values())
