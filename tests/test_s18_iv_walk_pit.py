"""IV-SYN, тестировщик: PIT прохода боевым путём `iv_walk.walk` (S_IV_SPEC разд. 5, 9; Y.G2).
Мутации: IV-M2 («закрыто + 1», класс № 164), IV-M4 (T_b ∋ V_b), IV-M10 (стандартизация по всей выборке); известный ответ — независимый пересчёт месяца через iv_model."""
import numpy as np
import pytest

import test_s18_iv_walk_h as H
from models_v2.s16 import x1_ya_walk as YA
from models_v2.s18 import iv_model as IM
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW

S = H.make()
MONTHS = H.active_months(S)
# месяцы, у которых следующий торговый день ровно +1 календарный (иначе «закрыто + 1» не добавляет пару в пул)
ONE_DAY = [(a, b) for a, b in MONTHS if (S["d"][a + 1] - S["d"][a]).days == 1]
PICK = [MONTHS[0], MONTHS[len(MONTHS) // 2], MONTHS[-1]]


def pit_ok(kind, months=PICK):
    """True, если порча будущего (y пар t_plus > D, φ дней >= конца месяца) не меняет ни одной строки до конца месяца D включительно."""
    for a, b in months:
        y2, P2 = H.corrupt(S, a, b)
        base, bad = H.run(S, kind), H.run(S, kind, y=y2, Phi=P2)
        if not H.rows_equal(base.iloc[:b], bad.iloc[:b]):
            return False
    return True


def coef_pit_ok(kind, months=PICK):
    """φ дней > D (внутри и после месяца): параметры a, θ, λ*, w, G месяца D не меняются."""
    for a, b in months:
        P2 = S["Phi"].copy()
        P2[a + 1:] = P2[a + 1:] * -3.0 + 11.0
        base, bad = H.run(S, kind), H.run(S, kind, Phi=P2)
        cols = H.coef_cols(base)
        if not H.rows_equal(base.iloc[a:a + 1], bad.iloc[a:a + 1], cols):
            return False
    return True


@pytest.mark.parametrize("kind", H.KINDS)
def test_future_y_and_phi_do_not_change_issue_of_month_d(kind):
    assert len(ONE_DAY) >= 3 and pit_ok(kind)


@pytest.mark.parametrize("kind", ["IV", "IVL", "IVF", "IVP"])
def test_phi_of_days_after_d_do_not_change_coefficients(kind):
    assert coef_pit_ok(kind)


def test_detector_is_not_blind_corrupting_the_past_changes_output():
    """Контроль детектора: порча y ЗАКРЫТЫХ пар обязана менять выпуск (иначе pit_ok проходит вхолостую)."""
    a, b = MONTHS[len(MONTHS) // 2]
    y2 = S["y"].copy()
    y2[:a] = y2[:a] * 37.0 + 5.0
    assert not H.rows_equal(H.run(S, "IV").iloc[a:b], H.run(S, "IV", y=y2).iloc[a:b])


def test_activation_pool_is_pairs_closed_by_d():
    df = H.run(S, "IV")
    for a, b in H.month_pos(S):
        assert bool(df["active"].iloc[a]) == (a >= 630)
        if a >= 630:
            assert int(df["n_train"].iloc[a]) == a and int(df["n_train"].iloc[b - 1]) == a


# ---- мутации ----

def test_mutation_closed_plus_one_is_caught(monkeypatch):
    """IV-M2: в пул попадает пара с t_plus = D + 1 (первый торговый день месяца + 1 день)."""
    one = np.timedelta64(1, "D")
    mut_date = lambda tp, d: np.asarray(tp, "datetime64[ns]") - one
    H.patch_everywhere(monkeypatch, YA.closed_date, mut_date)
    mut_pool = lambda tp, d, D: np.flatnonzero(np.asarray(tp, "datetime64[ns]") <= np.datetime64(D) + one)
    H.patch_everywhere(monkeypatch, YA.closed_pool, mut_pool)
    if hasattr(RL, "closed_rows"):
        H.patch_everywhere(monkeypatch, RL.closed_rows, lambda tp, d0: np.flatnonzero(np.asarray(tp, "datetime64[ns]") <= np.datetime64(d0) + one))
    assert not pit_ok("IV", ONE_DAY[:3])


def test_mutation_t_contains_v_is_caught(monkeypatch):
    """IV-M4: T_b содержит V_b (λ выбирается по своим же парам). Нулевой эффект: честно правило почти всегда даёт θ = 0, в выборке — нет."""
    S0 = H.make(seed=5, effect=0.0)
    honest = H.run(S0, "IV")["lam"].to_numpy(float)
    assert (honest[MONTHS[0][0]:] == 0.0).mean() > 0.5          # контроль силы: честный проход на нуле в основном θ = 0
    val = RW.VAL
    mut = lambda P, nb=3: [(np.asarray(P)[: len(P) - val * (nb - b - 1)], np.asarray(P)[len(P) - val * (nb - b): len(P) - val * (nb - b - 1)]) for b in range(nb)]
    H.patch_everywhere(monkeypatch, RW.blocks, mut)
    mutant = H.run(S0, "IV")["lam"].to_numpy(float)
    assert not np.array_equal(honest, mutant, equal_nan=True)
    assert (mutant[MONTHS[0][0]:] > 0.0).mean() > (honest[MONTHS[0][0]:] > 0.0).mean()


def test_mutation_standardization_on_whole_sample_is_caught(monkeypatch):
    """IV-M10: prep берёт статистики по всей выборке — порча φ будущего меняет выпуск месяца D."""
    orig = IM.prep
    H.patch_everywhere(monkeypatch, orig, lambda Phi, T: orig(Phi, np.arange(len(Phi))))
    assert not pit_ok("IV", [MONTHS[len(MONTHS) // 2]])


# ---- независимый пересчёт по спецификации (известный ответ) ----

def decide_ref(G):
    w = {lam: sum(g < 0 for g in G[lam]) for lam in H.LAMS_REF}
    ok = [lam for lam in H.LAMS_REF if w[lam] >= 2]
    return max(l for l in ok if w[l] == max(w[k] for k in ok)) if ok else 0.0


def month_ref(a, b, link="inv", forced=None, Sx=None):
    """Разд. 5 «руками»: пул 0..a-1, блоки RW.blocks, G на V_b против IV-C на T_b (обычная QLIKE), финал на P."""
    Sx = S if Sx is None else Sx
    y, Phi, P = Sx["y"], Sx["Phi"], np.arange(a)
    G = {lam: [] for lam in H.LAMS_REF}
    if forced is None:
        for T, V in RW.blocks(P, 3):
            f = IM.prep(Phi, T)
            wc = IM.fit_c(y[T], H.K, link)
            base = IM.loss(wc, y[V], np.zeros((len(V), H.K)), 0.0, link)
            for lam in H.LAMS_REF:
                G[lam].append(IM.loss(IM.fit(y[T], f(T), lam, link), y[V], f(V), 0.0, link) - base)
    lam = forced if forced is not None else decide_ref(G)
    days = np.arange(a, b)
    if lam == 0.0:
        w = IM.fit_c(y[P], H.K, link)
        return lam, IM.predict_lnf(w, np.zeros((len(days), H.K)), link)[0]
    f = IM.prep(Phi, P)
    return lam, IM.predict_lnf(IM.fit(y[P], f(P), lam, link), f(days), link)[0]


def reference_walk(kind, Sx=None):
    Sx = S if Sx is None else Sx
    link, forced = ("log" if kind == "IVL" else "inv"), (0.3 if kind == "IVF" else None)
    lam, lnr = np.full(Sx["n"], np.nan), np.zeros(Sx["n"])
    for a, b in H.active_months(Sx):
        l, v = month_ref(a, b, link, forced, Sx)
        lam[a:b], lnr[a:b] = l, v
    return dict(lam=lam, lnr=lnr)


S_NULL = H.make(seed=5, effect=0.0)


@pytest.mark.parametrize("kind", ["IV", "IVL", "IVF"])
@pytest.mark.parametrize("Sx", [S, S_NULL], ids=["effect", "null"])
def test_walk_equals_independent_recount_of_spec(kind, Sx):
    ref, df = reference_walk(kind, Sx), H.run(Sx, kind)
    act = df["active"].to_numpy(bool)
    assert act.sum() == Sx["n"] - MONTHS[0][0]
    assert np.allclose(df["lnr"].to_numpy(float), ref["lnr"], atol=1e-8, rtol=0)
    assert np.array_equal(df["lam"].to_numpy(float)[act], ref["lam"][act])


def test_walk_ivc_is_log_mean_y_of_pool():
    df = H.run(S, "IVC")
    for a, b in H.active_months(S):
        assert np.allclose(df["lnr"].to_numpy(float)[a:b], np.log(S["y"][:a].mean()), atol=1e-12, rtol=0)


def test_reference_has_at_least_one_nonzero_lambda_month():
    """Контроль силы теста: на синтетике с эффектом правило допускает λ > 0 хотя бы в части месяцев (иначе мутации T ∋ V не видны)."""
    assert (reference_walk("IV")["lam"][MONTHS[0][0]:] > 0).any()
