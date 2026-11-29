"""Тестировщик C8 (kodir-T): мутанты ARH8 разд. 8 О1, О3, О4, О5, О6, О7 и решения K8A/K8C для якоря `t4c8.anc2` и HHi `t4c8.anc2_i`.

Форма каждого теста: `check_*` — свойство; на честном коде оно проходит; на мутанте (подмена через `monkeypatch.context`, восстановление при выходе —
классы № 43/52/110; файлы кода не правятся) оно обязано упасть: `caught(check, patches)`. Данные — синтетика, диск не трогается."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c7 import s_op as S, walk as W
from models_v2.gl3v.t4c7.lin import Rows
from models_v2.gl3v.t4c8 import anc2 as A, anc2_i as H

BAD = (AssertionError, ValueError, RuntimeError, FloatingPointError, KeyError, IndexError)


def caught(check, *patches):
    """Подмена -> `check` обязан упасть; подмена снимается при выходе. Не упал — мутант не пойман (тест красный)."""
    with pytest.MonkeyPatch.context() as m:
        for obj, name, val in patches:
            m.setattr(obj, name, val)
        try:
            check()
        except BAD:
            return
    raise AssertionError("мутант не пойман: проверка прошла на подложенной ошибке")


def synth(n=620, nt=3, seed=0, w_true=(0.6,), noise=0.05, scale=(1.0,), lag=1, ell_noise_only=False, y_on_next=False):
    """ln y = core + w_k·ℓ + шум; ℓ = ln other − core, other = core + ℓ. t⁺ = d + lag сессий. Порядок — (date, ticker).
    `y_on_next`: сигнал сидит в ℓ следующей строки (мир «утечки»: честный вход его не видит, вход со сдвигом d + 1 — видит)."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2017-01-02", periods=n + lag)
    fr = []
    for k in range(nt):
        core = -8 + rng.normal(0, 0.3, n)
        ell = rng.normal(0, 0.4, n) * scale[k % len(scale)]
        w = 0.0 if ell_noise_only else w_true[k % len(w_true)]
        sig = np.r_[ell[1:], 0.0] if y_on_next else ell
        fr.append(pd.DataFrame(dict(date=days[:n], tp=days[lag:], tk=k, core=core, other=core + ell, ell=ell, y=np.exp(core + w * sig + noise * rng.normal(size=n)))))
    return pd.concat(fr).sort_values(["date", "tk"]).reset_index(drop=True)


def rows_of(d, ell=None) -> Rows:
    return A.anchor_rows(d["tk"], d["date"], d["tp"], d["y"], d["core"], d["ell"] if ell is None else ell)


# ---------- О1: ℓ из ряда строки d + 1 ----------
def check_ell_is_row_local():
    core, other = np.array([-8.0, -8.5, -7.9, -8.1]), np.array([-8.2, -8.4, -8.0, -7.5])
    assert np.array_equal(A.ell_of(core, other), other - core)                     # известный ответ: строка i — только строка i
    assert np.array_equal(A.ell_of(core[:3], other[:3]), A.ell_of(core, other)[:3])  # усечение хвоста не меняет прошлое


def check_pipeline_truncation_invariant():
    d = synth(nt=1, w_true=(0.9,), noise=0.02, y_on_next=True)
    full = A.anchor_walk(rows_of(d, A.ell_of(d["core"], d["other"])))[0]
    T = np.datetime64("2019-04-01")                                                # первый день месяца: на нём выпуск активного месяца
    k = int((d["date"].to_numpy() <= T).sum())
    dt = d.iloc[:k]
    cut = A.anchor_walk(rows_of(dt, A.ell_of(dt["core"], dt["other"])))[0]
    assert np.array_equal(full[:k], cut), "ln F строки d зависит от рядов d + 1 (сдвиг входа)"


def _ell_plus_one(core, other):
    e = np.asarray(other, float) - np.asarray(core, float)
    return np.r_[e[1:], 0.0]


def test_O1_honest_ell_row_local_and_pipeline_pit():
    check_ell_is_row_local()
    check_pipeline_truncation_invariant()


def test_O1_mutant_ell_from_row_d_plus_1_is_caught():
    caught(check_ell_is_row_local, (A, "ell_of", _ell_plus_one))
    caught(check_pipeline_truncation_invariant, (A, "ell_of", _ell_plus_one))


# ---------- О3: пул по t⁺ ≤ D и эмбарго h ----------
def check_pool_strictly_before_D():
    d = synth(nt=2)
    rows = rows_of(d)
    D = np.unique(rows.d)[450]
    base, _ = A.anchor_walk(rows, refit=np.array([D]))
    y2 = rows.y.copy()
    y2[rows.tp == D] *= 50.0                                                       # пара, закрывающаяся именно в D, ещё не известна в начале дня D
    other, snaps = A.anchor_walk(Rows(rows.tk, rows.ell, rows.X, rows.base_ln, y2, rows.d, rows.tp), refit=np.array([D]))
    assert snaps[0].active and snaps[0].point is not None
    assert np.array_equal(base, other), "выпуск дня D зависит от пары с t⁺ = D (пул t⁺ ≤ D)"


def check_embargo_h(h=5):
    d = synth(nt=2, n=700, lag=h, w_true=(0.5,))
    rows = rows_of(d)
    seen = []
    orig = W.blocks_of

    def spy(*a, **k):
        out = orig(*a, **k)
        seen.append((rows.d, rows.tp, out))
        return out
    with pytest.MonkeyPatch.context() as m:
        m.setattr(W, "blocks_of", spy)
        A.anchor_walk(rows, refit=np.array([np.unique(rows.d)[500]]))
    assert seen
    for dd, tp, bl in seen:
        for T, Vb in bl:
            assert np.intersect1d(T, Vb).size == 0
            assert tp[T].max() < dd[Vb].min(), "обучающая пара перекрывает валидацию: эмбарго h снято"


def _closed_le(tp, D):
    return np.flatnonzero(np.asarray(tp, "datetime64[ns]") <= np.datetime64(D, "ns"))


def _no_embargo(orig):
    return lambda d, tp, P, spec: orig(d, tp, P, replace(spec, embargo=0))


def test_O3_honest_pool_and_embargo():
    check_pool_strictly_before_D()
    check_embargo_h(5)
    check_embargo_h(22)


def test_O3_mutant_pool_includes_tplus_equal_D_is_caught():
    caught(check_pool_strictly_before_D, (W, "closed", _closed_le))


def test_O3_mutant_embargo_removed_is_caught():
    caught(check_embargo_h, (W, "blocks_of", _no_embargo(W.blocks_of)))


# ---------- О4: право отказа (θ = 0) и правило «2 из 3» ----------
def check_right_to_refuse_anchor():
    d = synth(n=1000, nt=3, seed=3, ell_noise_only=True, noise=0.3)
    rows = rows_of(d)
    lnf, snaps = A.anchor_walk(rows)
    act = [s for s in snaps if s.active]
    assert act and all(s.won >= 2 for s in act if s.point is not None), "точка принята при выигрыше менее чем в 2 блоках из 3"
    zero = [s for s in act if s.point is None]
    assert zero, "на шуме ни одного отказа: θ = 0 недоступна"
    for s in zero:
        m = (rows.d >= s.D) & (rows.d < s.D + np.timedelta64(28, "D")) & (rows.d < min([t.D for t in snaps if t.D > s.D], default=np.datetime64("2100-01-01")))
        assert np.array_equal(lnf[m], rows.base_ln[m])                             # θ = 0 ⇒ F = core побитно


def check_right_to_refuse_hhi():
    d = synth(n=1000, nt=3, seed=5, ell_noise_only=True, noise=0.3)
    rows = rows_of(d)
    lnf, snaps = H.walk(rows, ref="s1")
    act = [s for s in snaps if s.active]
    assert act and all(s.won >= 2 for s in act if s.point is not None)
    assert any(s.point is None for s in act), "HHi: на шуме ни одного отказа"


def _decide_never_refuses(G, rule, min_w=2, lams=(1.0,)):
    return max(lams), {lam: 3 for lam in lams}


def _rule_one_of_three(orig):
    return lambda G, rule, min_w=2, lams=(1.0,): orig(G, rule, 1, lams)


def test_O4_honest_refusal_and_rule_two_of_three():
    check_right_to_refuse_anchor()
    check_right_to_refuse_hhi()
    assert W.RSpec().rule_k == 2 and W.RSpec().min_pool == 252


def test_O4_mutant_theta_zero_absent_is_caught():
    caught(check_right_to_refuse_anchor, (W.PR, "decide", _decide_never_refuses))
    caught(check_right_to_refuse_hhi, (W.PR, "decide", _decide_never_refuses))


def test_O4_mutant_rule_one_of_three_is_caught():
    caught(check_right_to_refuse_anchor, (W.PR, "decide", _rule_one_of_three(W.PR.decide)))
    caught(check_right_to_refuse_hhi, (W.PR, "decide", _rule_one_of_three(W.PR.decide)))


# ---------- О5: S по бумаге на применённом множителе ----------
def check_S_per_ticker_applied():
    d = synth(nt=3, scale=(0.2, 1.0, 3.0), w_true=(0.5, 0.8, 0.3), noise=0.05)
    rows = rows_of(d)
    D = np.unique(rows.d)[450]
    P = W.closed(rows.tp, D)
    lna, snap = W.fit_month(rows, D, P, A.VARIANT)
    assert snap.point is not None
    for u in np.unique(rows.tk):
        a = np.exp(lna[rows.tk[P] == u])
        assert abs(a.mean() - 1.0) < 1e-10, f"mean_T A бумаги {u} ≠ 1: S не по бумаге или не на применённом множителе"


def _s_pooled(orig):
    def fit_s(hT, tkT):
        sb = orig(hT, np.zeros(len(hT), int))
        u = np.unique(tkT)
        return S.SBounds({k: sb.lo[0] for k in u}, {k: sb.hi[0] for k in u}, {k: sb.lme[0] for k in u})
    return fit_s


def _s_blind_uncentered():
    return (S, "apply_s", lambda sb, h, tk: np.clip(np.asarray(h, float), -1e9, 1e9)), (S, "level_dev", lambda sb, hT, tkT: 0.0)


def test_O5_honest_S_per_ticker_on_applied_multiplier():
    check_S_per_ticker_applied()


def test_O5_mutant_S_over_pool_of_tickers_is_caught():
    caught(check_S_per_ticker_applied, (S, "fit_s", _s_pooled(S.fit_s)))


def test_O5_mutant_level_checked_outside_applied_multiplier_is_caught():
    caught(check_S_per_ticker_applied, *_s_blind_uncentered())


# ---------- О6: пулы без параметров ----------
def check_pool_param_free():
    a, b = np.log([4.0, 9.0, 1.0, 2.0]), np.log([1.0, 4.0, 1.0, 8.0])
    assert np.array_equal(A.pool(a, b), 0.5 * a + 0.5 * b) and np.array_equal(A.pool(a, b), A.pool(b, a))
    assert np.array_equal(A.pool(a, a), a) and np.allclose(np.exp(A.pool(a, b)), [2.0, 6.0, 1.0, 4.0], rtol=0, atol=1e-13)
    import inspect
    assert list(inspect.signature(A.pool).parameters) == ["a", "b"], "у пула без параметров появился параметр (вес, y, S, R)"


def test_O6_honest_pool_without_parameters():
    check_pool_param_free()


def test_O6_mutant_pool_weight_not_half_is_caught():
    caught(check_pool_param_free, (A, "pool", lambda a, b: 0.6 * np.asarray(a, float) + 0.4 * np.asarray(b, float)))


def test_O6_mutant_pool_with_fitted_weight_param_is_caught():
    caught(check_pool_param_free, (A, "pool", lambda a, b, w=0.5: w * np.asarray(a, float) + (1 - w) * np.asarray(b, float)))


# ---------- О7: плацебо — сдвиг на 252 сессии бумаги без переноса ----------
def check_shifted_oracle():
    d = synth(n=420, nt=2, seed=2)
    x = d["core"].to_numpy() * 3 + np.arange(len(d))
    perm = np.random.default_rng(4).permutation(len(d))                            # порядок строк не важен — важна дата бумаги
    tk, dt, xs = d["tk"].to_numpy()[perm], d["date"].to_numpy()[perm], x[perm]
    out = np.asarray(A.shifted(xs, tk, dt, fill=-7.0))
    for t in (0, 1):
        i = np.flatnonzero(tk == t)
        i = i[np.argsort(dt[i])]
        assert (out[i[:252]] == -7.0).all(), "первые 252 сессии бумаги — не fill"
        assert np.array_equal(out[i[252:]], xs[i[:-252]]), "сдвиг не ровно на 252 сессии бумаги"
        assert not np.isin(out[i[252:]], xs[i[-252:]]).any(), "значения с конца ряда перенесены в начало (np.roll)"


def _roll(x, tk, d, k=252, fill=0.0):
    x, tk, d = np.asarray(x, float), np.asarray(tk), np.asarray(d)
    out = np.empty_like(x)
    for t in np.unique(tk):
        i = np.flatnonzero(tk == t)
        i = i[np.argsort(d[i])]
        out[i] = np.roll(x[i], k)
    return out


def _shift_251(orig):
    return lambda x, tk, d, k=251, fill=0.0: orig(x, tk, d, 251, fill)


def test_O7_honest_shift_252_without_wrap():
    check_shifted_oracle()


def test_O7_mutant_np_roll_is_caught():
    caught(check_shifted_oracle, (A, "shifted", _roll))


def test_O7_mutant_shift_251_is_caught():
    caught(check_shifted_oracle, (A, "shifted", _shift_251(A.shifted)))


# ---------- K8C: плацебо канала — первые 252 сессии заполняются запасным рядом; поправка A — A = 1 ----------
def check_placebo_fill_neutral():
    d = synth(n=400, nt=2, seed=1)
    tk, dt, f0, ch = d["tk"], d["date"], d["core"].to_numpy(), d["other"].to_numpy()
    lsh = A.shifted(ch, tk, dt, fill=f0)                                            # P5½p: L := F⁰ в первые 252 сессии
    ps = A.pool(f0, lsh)
    assert np.isfinite(ps).all()
    for t in (0, 1):
        i = np.flatnonzero(tk.to_numpy() == t)
        assert np.array_equal(ps[i[:252]], f0[i[:252]]), "плацебо в первые 252 сессии не равно F⁰ (запасной ряд не применён)"
    la = A.shifted(d["ell"].to_numpy(), tk, dt, fill=0.0)                           # поправка A: ln A = 0
    assert np.isfinite(la).all() and (la[np.flatnonzero(tk.to_numpy() == 0)[:252]] == 0.0).all()


def _fill_array_ignored(orig):
    return lambda x, tk, d, k=252, fill=0.0: orig(x, tk, d, k, np.nan if np.ndim(fill) else fill)


def test_K8C_honest_placebo_fill_is_neutral():
    check_placebo_fill_neutral()


def test_K8C_mutant_placebo_fill_nan_is_caught():
    caught(check_placebo_fill_neutral, (A, "shifted", _fill_array_ignored(A.shifted)))


# ---------- K8A: HHi — эталон блока валидации = S1 на том же T_b ----------
def check_hhi_reference_same_Tb():
    d = synth(nt=3, w_true=(0.3, 0.6, 0.9), noise=0.05)
    rows = rows_of(d)
    D = np.unique(rows.d)[450]
    P = W.closed(rows.tp, D)
    bl = W.blocks_of(rows.d, rows.tp, P, W.RSpec())
    G = H._gain(rows, bl, "s1", (1e3,), A.AnchorDesign(delta=True), A.AnchorDesign())      # λ = 1e3: δ ≈ 0, L-BFGS ещё сходится (при 1e9 — нет)
    assert max(abs(g) for g in G[1e3]) < 1e-5, "при большом λ HHi обязан совпасть с S1 на том же T_b (эталон из другого пула)"


def _gain_ref_on_full_pool(rows, bl, mode, lams, des_i, des_1):
    G = {lam: [] for lam in lams}
    allp = np.unique(np.concatenate([np.concatenate([T, V]) for T, V in bl]))
    for T, Vb in bl:
        rT, rV, rA = rows.take(T), rows.take(Vb), rows.take(allp)
        q0 = H._qv(rV, H._ln_a(des_1, des_1.fit(rA, 0.0), rA, rV)[0])
        for lam in lams:
            G[lam].append(H._qv(rV, H._ln_a(des_i, des_i.fit(rT, lam), rT, rV)[0]) - q0)
    return G


def test_K8A_honest_hhi_reference_is_s1_on_same_Tb():
    check_hhi_reference_same_Tb()


def test_K8A_mutant_hhi_reference_on_other_pool_is_caught():
    caught(check_hhi_reference_same_Tb, (H, "_gain", _gain_ref_on_full_pool))
