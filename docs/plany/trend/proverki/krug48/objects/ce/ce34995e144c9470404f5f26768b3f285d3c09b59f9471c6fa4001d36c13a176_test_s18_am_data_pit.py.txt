"""AM-DATA: PIT и CLI (S_AM_SPEC разд. 8; гейты D.G2, D.G3; AM-M1, AM-M2, AM-M4, AM-M8, AM-M11 часть q).
Порча баров после d 18:40 не меняет v, N, a, a_clock, a_shift, q22 строк r <= d побитно; положительный контроль — порча самой сессии d
меняет строку d; `--check*` только читают (sha256 выходов до и после, № 123)."""
import os
import subprocess
import sys

import numpy as np
import pytest

import test_s18_am_data_h as H

DATES = (300, 700, 1100, 2000, 3000)
SEEDS = {300: 1, 700: 2, 1100: 3, 2000: 4, 3000: 5}


@pytest.fixture(scope="module")
def base():
    return H.mod().activity()


@pytest.fixture(scope="module")
def bars():
    return H.raw_bars()


@pytest.mark.parametrize("i", DATES)
def test_bars_after_d_do_not_change_rows_up_to_d_bitwise_am_m1_m2_m11(base, bars, i):
    d = base.index[i]
    after = H.activity(H.corrupt_after(bars, d, rng=np.random.default_rng(SEEDS[i])))
    assert after.iloc[: i + 1].equals(base.iloc[: i + 1]), i  # v, N, a_raw, a, a_clock, a_shift, q22, seg — все колонки


@pytest.mark.parametrize("i", (700, 2000))
def test_only_next_session_corrupted_does_not_change_day_d_am_m1(base, bars, i):
    """AM-M1 точечно: меняется один лишь оборот d+1 (t⁺); a_d, N_d, q_d обязаны остаться прежними."""
    d, d1 = base.index[i], base.index[i + 1]
    day = bars["begin"].dt.normalize()
    b = H.scale_rows(bars, day == d1, 5.0)
    after = H.activity(b)
    assert after.iloc[: i + 1].equals(base.iloc[: i + 1])
    assert after["v"].iloc[i + 1] != base["v"].iloc[i + 1]


@pytest.mark.parametrize("i", (700, 2000))
def test_positive_control_corrupting_session_d_changes_row_d_only_from_d(base, bars, i):
    """Подмена баров действует: порча самой сессии d меняет v_d, a_d, строки раньше d не меняются."""
    d = base.index[i]
    day = bars["begin"].dt.normalize()
    b = H.scale_rows(bars, day == d, 2.0)
    after = H.activity(b)
    assert after["v"].iloc[i] != base["v"].iloc[i]
    assert after["a_raw"].iloc[i] != base["a_raw"].iloc[i]
    assert after.iloc[:i].equals(base.iloc[:i])
    assert after["N"].iloc[i] == base["N"].iloc[i]  # норма дня d не видит сессию d


def test_norm_of_day_after_d_sees_session_d_and_whole_sample_norm_would_not_be_pit(base, bars):
    """Норма d+1 включает сессию d (прошлое): подмена оборота d меняет N_{d+1}, но не N_d."""
    i = 1500
    d = base.index[i]
    day = bars["begin"].dt.normalize()
    b = H.scale_rows(bars, day == d, 3.0)
    after = H.activity(b)
    assert after["N"].iloc[i] == base["N"].iloc[i]
    assert after["N"].iloc[i + 1] != base["N"].iloc[i + 1]


@pytest.mark.parametrize("i", (500, 1600, 3100))
def test_cut_d_gives_the_same_rows_as_full_run_up_to_d(base, i):
    d = base.index[i]
    part = H.mod().activity(cut=d)
    assert part.index[-1] == d and len(part) == i + 1
    assert part.equals(base.iloc[: i + 1])


def test_shift_series_pit_future_corruption_does_not_reach_a_shift(base, bars):
    """AM-M4: a_shift_r берёт a_{r-252}; порча баров после d не меняет a_shift при r <= d. Сдвиг −252 (вперёд) это нарушил бы."""
    i = 1800
    after = H.activity(H.corrupt_after(bars, base.index[i], rng=np.random.default_rng(9)))
    assert np.array_equal(after["a_shift"].to_numpy()[: i + 1], base["a_shift"].to_numpy()[: i + 1])
    j = i + 1 + 252  # порча баров i+1… доходит до a_shift только через 252 сессии (положительный контроль)
    assert not np.array_equal(after["a_shift"].to_numpy()[j:], base["a_shift"].to_numpy()[j:])
    assert np.array_equal(after["a_shift"].to_numpy()[i + 1:j], base["a_shift"].to_numpy()[i + 1:j])


def run_cli(flag):
    cmd = [sys.executable, "-W", "ignore"] + ([H.MUT] if H.MUT else ["-m", "models_v2.s18.am_data"]) + [flag]
    env = {**os.environ, "PYTHONPATH": str(H.ROOT)}
    return subprocess.run(cmd, cwd=H.ROOT, env=env, capture_output=True, text=True, timeout=900)


@pytest.mark.parametrize("flag", ["--check", "--check-pit", "--check-shift"])
def test_cli_check_reads_only_and_exit_zero_am_m8(flag):
    before = H.snapshot()
    r = run_cli(flag)
    assert r.returncode == 0, r.stdout[-600:] + r.stderr[-600:]
    assert H.snapshot() == before
    assert "FAIL" not in r.stdout


def test_snapshot_detects_written_file(tmp_path):
    a = H.snapshot([tmp_path])
    (tmp_path / "x.csv").write_text("1")
    assert H.snapshot([tmp_path]) != a
