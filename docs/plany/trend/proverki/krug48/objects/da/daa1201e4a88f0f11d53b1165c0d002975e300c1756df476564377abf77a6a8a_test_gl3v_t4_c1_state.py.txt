"""T4-T: тождество X1 ≡ X1n при одном состоянии (MT4-07), ортогонализация U1o (MT4-15), терцили G1 по истории ≤ d (MT4-16)."""
import numpy as np
import pandas as pd

from tests.gl3v_t4_helpers import caught, mutant, real, synth_frame

S, F = real("c1_stage"), real("c1_fit")
FR = synth_frame(1)
STEPS = S.steps_of(FR)


def _x(M):
    a, b = FR["lh"].to_numpy(float), 0.5 * (FR["lx"].to_numpy(float) + FR["ll"].to_numpy(float))
    one = np.zeros(len(FR), int)
    x1 = M.xmix(FR, STEPS, a, b, one, True)[0]
    x1n = M.xmix(FR, STEPS, a, b, FR["e"].to_numpy(int), False)[0]
    x1n_one = M.xmix(FR, STEPS, a, b, one, False)[0]
    assert np.array_equal(x1, x1n_one), "X1 с одним состоянием ≡ X1n (общий π) побитно"
    # два состояния с разным π: X1 с состояниями не равен X1n
    s2 = (FR["xW"].to_numpy(float) > 0).astype(int)
    assert not np.array_equal(M.xmix(FR, STEPS, a, b, s2, True)[0], x1n_one)
    assert np.isfinite(x1n).all()


def test_x1_one_state_equals_x1n_and_mutant():
    _x(S)
    # мутант: π по состоянию берётся и при state=False (X1n перестаёт быть контролем «без состояния»)
    m = mutant("c1_stage", ("        if state:\n", "        if True:\n"), tag="x1n_uses_state")
    a, b = FR["lh"].to_numpy(float), 0.5 * (FR["lx"].to_numpy(float) + FR["ll"].to_numpy(float))
    s = (FR["xW"].to_numpy(float) > 0).astype(int)
    assert not np.array_equal(m.xmix(FR, STEPS, a, b, s, False)[0], S.xmix(FR, STEPS, a, b, s, False)[0])


def _ortho(M, mp):
    cap = []
    real_fit = M.F.fit_point
    mp.setattr(M.F, "fit_point", lambda X, U, lam=F.LAM: (cap.append(X.copy()), real_fit(X, U, lam))[1])
    n = len(FR)
    X = np.c_[FR["xW"], FR["z1"], FR["z2"], FR["z3"]].astype(float)
    H = np.c_[FR["ln_d0"], FR["ln_w0"], FR["ln_m0"]].astype(float)
    idx = np.arange(n)
    st = [type("St", (), dict(start=pd.Timestamp("2021-12-01"), train=idx, test=idx))()]
    M.ridge(FR, st, FR["lh"].to_numpy(float), X, squares=(1, 2, 3), ortho=(1, H))
    Xt = cap[-1]
    z1 = Xt[:, 2]                                   # [1, xW, z1, z2, z3, …]
    for k in range(3):
        assert abs(np.corrcoef(z1, H[:, k])[0, 1]) < 1e-8, f"z1 после ортогонализации коррелирует с H[{k}]"
    assert abs(z1.mean()) < 1e-8


def test_u1o_orthogonalization_and_mutant(monkeypatch):
    _ortho(S, monkeypatch)
    m = mutant("c1_stage", ("        if ortho is not None:\n", "        if False:\n"), tag="u1o_no_ortho")
    assert caught(_ortho, m, monkeypatch)


def _tercile(M):
    rng = np.random.default_rng(0)
    d = pd.bdate_range("2018-01-02", periods=150)
    # B: 60 значений 0…59 и затем 39,5 — точка, где «с днём d» и «по истории < d» дают разные флаги (39,5 = 2/3-квантиль выборки с самой точкой)
    sb = pd.Series(np.r_[rng.permutation(60).astype(float), 39.5], index=d[:61])
    hist = {"A": pd.Series(rng.lognormal(size=150), index=d), "B": sb}
    fr = pd.concat([pd.DataFrame({"date": d, "ticker": "A"}), pd.DataFrame({"date": d[:61], "ticker": "B"})], ignore_index=True)
    got = M.top_tercile(fr, hist)
    for t, g in fr.groupby("ticker"):
        s = hist[t]
        want = np.array([i >= 60 and s.iloc[i] > np.quantile(s.iloc[:i], 2 / 3) for i in range(len(s))])
        assert np.array_equal(got[g.index], want), f"{t}: терциль — история строго до дня d, ≥ 60 дат"
    assert got[fr.index[(fr["ticker"] == "B")][60]], "точка 39,5 выше квантиля истории (39,33) — флаг True"


def test_top_tercile_history_only_and_mutants():
    _tercile(S)
    assert caught(_tercile, mutant("c1_stage", (".quantile(2.0 / 3.0).shift(1)", ".quantile(2.0 / 3.0)"), tag="tercile_with_day_d"))
    assert caught(_tercile, mutant("c1_stage", ("min_periods=60", "min_periods=30"), tag="tercile_min30"))
    assert caught(_tercile, mutant("c1_stage", ("quantile(2.0 / 3.0)", "quantile(0.5)"), tag="tercile_median"))
