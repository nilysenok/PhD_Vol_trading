"""IV-DATA, PIT и `--check` (S_IV_SPEC разд. 9, 11; IV-M3, IV-M9; № 123, 145): порча данных дней > d не меняет φ дня d;
положительный контроль — порча строки d меняет φ (подмена источников действует); `--check` только читает."""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import test_s18_iv_data_h as H

DATES = (300, 1100, 2000)
KINDS = ("rck", "w5g", "feat", "w3")


@pytest.fixture(scope="module")
def src():
    return H.sources()


def pit_diff(fn, src, mp, i, kinds, seed):
    """Максимум |φ_после − φ_до| по строкам ≤ i при порче строк > i."""
    mp.undo()
    base = fn()
    H.Patched(mp, H.corrupt(src, i, kinds, np.random.default_rng(seed)))
    after = fn()
    mp.undo()
    return np.abs(after[: i + 1] - base[: i + 1]).max(), base


@pytest.mark.parametrize("i", DATES)
@pytest.mark.parametrize("kinds", [KINDS] + [(k,) for k in KINDS])
def test_future_rows_do_not_change_phi_of_day_d_bitwise(src, i, kinds):
    mp = pytest.MonkeyPatch()
    try:
        diff, _ = pit_diff(lambda: H.phi()[1], src, mp, i, kinds, 11 + i)
    finally:
        mp.undo()
    assert diff == 0.0, (i, kinds, diff)


@pytest.mark.parametrize("kind,col", [("rck", 0), ("rck", 1), ("w5g", 2), ("feat", 3), ("w3", 0)])
def test_positive_control_corrupting_row_d_changes_that_phi(src, kind, col):
    """Подмена источников действует: порча самой строки d меняет соответствующий признак (иначе PIT-тест пуст)."""
    mp = pytest.MonkeyPatch()
    try:
        base = H.phi()[1]
        H.Patched(mp, H.corrupt(src, 1100, (kind,), np.random.default_rng(5), upto_i=True))
        after = H.phi()[1]
    finally:
        mp.undo()
    assert after[1100, col] != base[1100, col]
    assert np.array_equal(np.delete(after, 1100, 0), np.delete(base, 1100, 0))


def test_detector_catches_shift_plus_one_iv_m3(src):
    """IV-M3: обёртка «φ строки d := φ строки t⁺ (= d+1)» — тот же порчей строк > d детектор срабатывает."""
    mp = pytest.MonkeyPatch()
    shifted = lambda: np.vstack([H.phi()[1][1:], H.phi()[1][-1:]])
    try:
        diff, _ = pit_diff(shifted, src, mp, 1100, KINDS, 3)
    finally:
        mp.undo()
    assert diff > 0.0


def test_snapshot_detects_written_file(tmp_path):
    a = H.snapshot([tmp_path])
    (tmp_path / "x.csv").write_text("1")
    assert H.snapshot([tmp_path]) != a


def run_cli(flag):
    cmd = [sys.executable, "-W", "ignore"] + ([H.MUT] if H.MUT else ["-m", "models_v2.s18.iv_data"]) + [flag]
    env = {**os.environ, "PYTHONPATH": str(H.ROOT)}
    return subprocess.run(cmd, cwd=H.ROOT, env=env, capture_output=True, text=True, timeout=600)


@pytest.mark.parametrize("flag", ["--check", "--check-pit"])
def test_cli_check_reads_only_and_exit_zero_iv_m9(flag):
    before = H.snapshot()
    r = run_cli(flag)
    assert r.returncode == 0, r.stdout[-500:] + r.stderr[-500:]
    assert H.snapshot() == before
    if flag == "--check":
        assert "2198" in r.stdout
