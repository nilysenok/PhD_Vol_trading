"""П4-K1U: плацебо-перестановка R = 10 000, зерно 20261202 (отступление от предрегистрации 1, Ж-331) — известный ответ на синтетике и мутанты:
«R ≠ 10 000 или зерно ≠ 20261202», «Холм с m ≠ 36», «перестановка выходит за пределы бумага × год». Реальные файлы не пишутся."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import stats
from models_v2.gl3v.t4k1u import calc as C, plc as PL, spec as S

TICK = [f"T{i:02d}" for i in range(17)]
YEARS = (2018, 2019)


def _synth(seed=7, n_days=90):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-11-01", periods=n_days)
    rows = [(d, t) for t in TICK for d in dates]
    key = pd.DataFrame(rows, columns=["date", "ticker"])
    key["tp"] = key["date"] + pd.offsets.BDay(1)
    key["y"] = np.exp(rng.normal(-8, 0.4, len(key)))
    f = key["y"].to_numpy() * np.exp(rng.normal(0, 0.3, len(key)))
    key["lb0"] = np.log(f)
    g2 = np.zeros(len(key))
    ev = rng.choice(len(key), 25, replace=False)
    g2[ev] = np.exp(rng.normal(-8, 0.5, len(ev)))
    return dict(key=key, g2=g2, lb0=key["lb0"].to_numpy(), ix=C.Index(key))


def _naive(d, rows, ev, years):
    key = d["key"]
    code = pd.factorize(key["ticker"])[0]
    yr = pd.to_datetime(key["date"]).dt.year.to_numpy()
    y, base = key["y"].to_numpy(float), np.exp(d["lb0"])
    q0 = C.loss(y, [base], 0.0)
    out = []
    for r in range(len(rows)):
        g = np.zeros(len(y))
        for j, i in enumerate(ev):
            g[rows[r, j]] = max(g[rows[r, j]], d["g2"][i])
        out.append(C.fast_delta(C.loss(y, [base], g), q0, code, yr, years, 17))
    return np.array(out)


def test_vectorized_equals_loop_with_collisions():
    d = _synth()
    ev = np.flatnonzero(d["g2"] > 0)
    rows = PL.draw_rows(d["ix"], ev, 40, 11)
    rows[3, :] = rows[3, 0]                                   # все события в одну строку: максимум, а не сумма
    key = d["key"]
    code, yr = pd.factorize(key["ticker"])[0], pd.to_datetime(key["date"]).dt.year.to_numpy()
    got = PL.deltas_of_rows(rows, d["g2"][ev], key["y"].to_numpy(float), np.exp(d["lb0"]), code, yr, YEARS, chunk=7)
    assert np.allclose(got, _naive(d, rows, ev, YEARS), rtol=0, atol=1e-10)


def test_rows_stay_inside_ticker_and_year():
    d = _synth()
    ev = np.flatnonzero(d["g2"] > 0)
    ix = d["ix"]
    rows = PL.draw_rows(ix, ev, 200, 3)
    assert (ix.tick[rows] == ix.tick[ev][None, :]).all() and (ix.year[rows] == ix.year[ev][None, :]).all()
    assert len(set(map(int, rows[:, 0]))) > 5                  # перестановка действительно случайна


def test_mutation_permutation_outside_ticker_year_is_caught(monkeypatch):
    d = _synth()
    ev = np.flatnonzero(d["g2"] > 0)

    def bad_draw(ix, ev, R, seed):
        return np.random.default_rng(seed).integers(0, len(ix.tick), (R, len(ev)))

    monkeypatch.setattr(PL, "draw_rows", bad_draw)
    rows = PL.draw_rows(d["ix"], ev, 50, 1)
    assert not ((d["ix"].tick[rows] == d["ix"].tick[ev][None, :]).all() and (d["ix"].year[rows] == d["ix"].year[ev][None, :]).all())


def test_seed_is_deterministic_and_changes_result():
    d = _synth()
    a = PL.perm_deltas_free(d, YEARS, 60, 20261202)
    assert np.array_equal(a, PL.perm_deltas_free(d, YEARS, 60, 20261202))
    assert not np.array_equal(a, PL.perm_deltas_free(d, YEARS, 60, 20261201))


def test_p_formula_known_answer_with_10000():
    assert C.p_perm(np.full(10_000, -1.0), 5.0) == pytest.approx(1 / 10_001)
    assert C.p_perm(np.r_[np.full(9_999, -1.0), 6.0], 5.0) == pytest.approx(2 / 10_001)


def test_declared_parameters_are_10000_and_20261202_and_card_untouched():
    assert (PL.R_PERM2, PL.SEED2, PL.M_HOLM) == (10_000, 20261202, 36)
    assert (S.R_PERM, S.SEED) == (200, 20261201)             # регистрация прежняя


@pytest.mark.parametrize("R,seed", [(200, 20261202), (10_000, 20261201), (9_999, 20261202), (10_000, 0)])
def test_mutation_wrong_R_or_seed_is_refused(R, seed):
    with pytest.raises(PL.Refusal):
        PL.params_ok(R, seed)
    PL.params_ok(10_000, 20261202)


def test_mutation_constants_changed_refuse_battle_path(monkeypatch):
    d = _synth()
    monkeypatch.setattr(PL, "R_PERM2", 200)
    with pytest.raises(PL.Refusal):
        PL.perm_deltas(d, YEARS)
    monkeypatch.setattr(PL, "R_PERM2", 10_000)
    monkeypatch.setattr(PL, "SEED2", S.SEED)
    with pytest.raises(PL.Refusal):
        PL.perm_deltas(d, YEARS)


def test_holm36_known_answer_and_mutation_m_not_36(monkeypatch):
    ps = [1e-5, 2e-3, 4e-3, 1e-4, 0.0001, 0.3, 0.04, 0.5, 1e-3]
    got = PL.holm36(ps)
    assert got == pytest.approx(stats.holm(ps, 36))
    assert not np.allclose(got, stats.holm(ps, len(ps)))      # m = число строк мягче объявленного
    assert PL.holm36([1 / 10_001])[0] == pytest.approx(36 / 10_001)
    monkeypatch.setattr(S, "n_pairs", lambda: len(ps))
    with pytest.raises(PL.Refusal):
        PL.holm36(ps)
