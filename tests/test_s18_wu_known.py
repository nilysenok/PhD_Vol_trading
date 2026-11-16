"""W8-U, честный код: известные ответы (вложения, гребень, U1c, U1t, PIT, сдвиг, отказы) и реальный ряд W8-U1 (skipif — файла нет до регистрации).
Реальной RV до регистрации не используется (мир — RV_syn). Seeds — в шапке `test_s18_wu_ver.py`."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import test_s18_wu_pit as P
import test_s18_wu_ver as V
from test_s18_wu_ver import UW

REAL = UW.OUT / "W8-U1.parquet"


def test_u1_equals_wq2_over_fa_bitwise():
    V.a_nest_wq(UW)


def test_empty_pool_gives_fa_bitwise():
    V.a_empty_pool(UW)


def test_assemble_fa_times_exp_lna_and_copy_elsewhere():
    V.a_assemble(UW)


def test_ridge_identity_and_independent_solution():
    V.a_ridge(UW)


def test_u1c_is_ln_mean_t_u():
    V.a_u1c(UW)


def test_u1t_is_fa_exp_lna_q2():
    V.a_u1t(UW)


def test_load_base_columns_not_shifted():
    V.a_load_base(UW)


def test_closed_plus_one_refused():
    P.a_guard(UW)


def test_pit_future_corruption():
    P.a_pit_future(UW)


def test_pit_pool_pair_depends_on_rv_and_fa_not_on_srck():
    P.a_pit_pair(UW)


def test_u1e_shift_252_sessions_no_wraparound():
    V.a_shift(UW)


def test_no_run_without_registration(monkeypatch, tmp_path):
    V.a_register(UW, monkeypatch, tmp_path)


def test_repeat_write_refused(monkeypatch, tmp_path):
    V.a_repeat(UW, monkeypatch, tmp_path)


def test_check_variants_not_written(monkeypatch):
    V.a_run_chk(UW, monkeypatch)


def test_no_seed_of_admit_range_in_walk_module():
    import ast
    t = ast.parse((V.ROOT / "models_v2/s18/wu_walk.py").read_text(encoding="utf-8"))
    bad = [n.value for n in ast.walk(t) if isinstance(n, ast.Constant) and isinstance(n.value, int) and 53000 <= n.value <= 56999]
    assert not bad, bad


@pytest.mark.skipif(not REAL.exists(), reason="ряд W8-U1 ещё не записан (до регистрации)")
def test_real_series_known_answers():
    D = V.D()
    df = pd.read_parquet(REAL)
    parts = V.Q.walk(D, "wq2")                       # W6-Q2 над F⁰ := F_A, реальный кадр: после регистрации
    n = len(D["d"])
    assert df["lnA"].to_numpy().tobytes() == V.WQ.lnA_of(parts, n).tobytes(), "W8-U1 ≠ wq_walk wq2 над F_A побитно"
    early = D["d"] < np.datetime64("2020-08-03")
    assert df["F"].to_numpy()[early].tobytes() == D["F0"][early].tobytes() == D["FR"][early].tobytes(), "до включения F ≠ F_A (= S-RCK)"
    assert len(df) == 2198 and np.isfinite(df["F"]).all() and (df["F"] > 0).all()
