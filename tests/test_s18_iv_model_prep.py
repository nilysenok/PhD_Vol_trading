"""IV-MODEL (Ж-266, S_IV_SPEC разд. 4, 11): PIT-стандартизация `prep` (IV-M10), CLI-проверки M.G1–M.G3 только читают (IV-M9).
API автора: prep(Phi, T) -> f(S), T — индексы строк Phi, S — матрица признаков (строки V_b / дней выпуска)."""
import hashlib

import numpy as np
import pytest

import test_s18_iv_model_h as H

M = H.load()


def ref_prep(Phi, T, S):
    mu, sd = Phi[T].mean(axis=0), Phi[T].std(axis=0, ddof=1)
    Z = (Phi[T] - mu) / sd
    lo, hi = np.quantile(Z, 0.005, axis=0), np.quantile(Z, 0.995, axis=0)
    return np.clip((S - mu) / sd, lo, hi)


def phi(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, 4)) * np.array([1.0, 3.0, 0.5, 2.0]) + np.array([0.0, 5.0, -2.0, 1.0])


def test_prep_known_answer_ddof1_and_winsor_from_T_only():
    P = phi()
    P[700] = 1e6
    P[701] = -1e6
    T = np.arange(600)
    S = np.arange(600, 800)
    out = H.apply_prep(M.prep(P, T), P, S)
    assert np.abs(out - ref_prep(P, T, P[S])).max() < 1e-12
    assert np.all(np.isfinite(out)) and np.abs(out[100]).max() < 5  # 1e6 обрезан границей T


def test_prep_is_pit_future_rows_do_not_change_transform_iv_m10():
    P = phi()
    T = np.arange(600)
    S = np.arange(50)
    P2 = P.copy()
    P2[600:] = 1e3 * P2[600:] + 77.0
    assert np.array_equal(H.apply_prep(M.prep(P, T), P, S), H.apply_prep(M.prep(P2, T), P2, S))


def test_prep_training_rows_are_standardized_before_winsor():
    P = phi()
    T = np.arange(1000)
    Z = H.apply_prep(M.prep(P, T), P, T)
    assert np.abs(Z.mean(axis=0)).max() < 0.02 and np.abs(Z.std(axis=0, ddof=1) - 1).max() < 0.05


def test_prep_nonfinite_is_refusal_not_fill():
    P = phi()
    P[10, 2] = np.nan
    with pytest.raises(SystemExit):
        M.prep(P, np.arange(100))
    P = phi()
    P[800, 1] = np.inf
    with pytest.raises(SystemExit):
        H.apply_prep(M.prep(P, np.arange(600)), P, np.arange(790, 810))


def read_files():
    h = hashlib.sha256()
    for p in sorted((H.ROOT / "data" / "regen" / "harj_struct").rglob("*")):
        if p.is_file():
            st = p.stat()
            h.update(f"{p}:{st.st_size}:{st.st_mtime_ns}".encode())
    h.update(H.REAL.read_bytes())
    return h.hexdigest()


@pytest.mark.parametrize("flag,ok", [("--check-nest", "nest ok"), ("--check-feas", ""), ("--check-grad", "")])
def test_cli_check_exit_zero_and_changes_no_file_iv_m9(flag, ok):
    before = read_files()
    r = H.cli(flag)
    assert r.returncode == 0, r.stdout + r.stderr
    assert ok in r.stdout
    assert read_files() == before
