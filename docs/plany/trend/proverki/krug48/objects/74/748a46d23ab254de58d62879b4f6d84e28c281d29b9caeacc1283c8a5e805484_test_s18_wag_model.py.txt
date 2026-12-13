"""W12-AG, модель: ΔH по формуле CARD (свой numpy), вложение a = 0, градиент конечной QLIKE против своего численного, знак потери (восстановление известного g*).
`a_*(mod)` берут модуль `wag_model` (честный или мутантная копия), `a_nest/a_formula(Wmod)` — модуль прохода `wag_walk` (честный или мутантная копия). Seeds 80500…80502."""
from __future__ import annotations

import numpy as np
import torch

import test_s18_wag_ver as V
from models_v2.s18 import wag_model as WM
from models_v2.s18 import wag_syn as SY
from models_v2.s18 import wag_walk as W
from test_s18_wag_ver import S_AGG, S_SIM, fr, prep


def own_scores_all(X: np.ndarray, a) -> np.ndarray:
    """Векторная своя свёртка: X (S, 6, 53) -> s (S, 53)."""
    s = a[9] * X[:, 3] + a[10] * X[:, 4] + a[11] * X[:, 5]
    for l in range(3):
        for ch in range(3):
            sh = np.zeros_like(X[:, ch])
            sh[:, l:] = X[:, ch, :53 - l]
            s = s + a[3 * l + ch] * sh
    return s


def own_lnv(a, days) -> np.ndarray:
    p = prep()
    s, Q, M = own_scores_all(p["X"][days], a), p["Q"][days], p["M"][days]
    s = np.where(M, s, -np.inf)
    mx = s.max(1, keepdims=True)
    e = np.exp(s - mx)
    return np.log(p["n"][days].astype(float)) + np.log((e * Q).sum(1)) - np.log(e.sum(1))


def own_dh(a, sub) -> np.ndarray:
    """ΔH_d = b_d(ln Ṽ_d − ln RV_d) + b_w(ln mean₅Ṽ − ln RV_w) + b_m(ln mean₂₂Ṽ − ln RV_m) — K1 дня d, окна — последние 1/5/22 дня сегмента (проверка индексов — из T)."""
    days = sub.days.numpy()
    lv = own_lnv(a, days)
    v = np.exp(lv)
    i, I5, I22 = sub.i.numpy(), sub.I5.numpy(), sub.I22.numpy()
    d_abs = days[i]
    assert (days[I5] == d_abs[:, None] - np.arange(5)[None, ::-1]).all(), "окно 5 — не последние 5 подряд дней"
    assert (days[I22] == d_abs[:, None] - np.arange(22)[None, ::-1]).all(), "окно 22 — не последние 22 подряд дня"
    n = lambda t: t.numpy()  # noqa: E731
    return (n(sub.bd) * (lv[i] - n(sub.lrd)) + n(sub.bw) * (np.log(v[I5].mean(1)) - n(sub.lrw)) + n(sub.bm) * (np.log(v[I22].mean(1)) - n(sub.lrm)))


def own_obj(a, sub, Y, lam) -> float:
    u = np.log(Y[sub.pairs.numpy()]) - sub.lnF0.numpy() - sub.pi0.numpy() * own_dh(a, sub)
    return float(np.mean(np.exp(u) - u - 1.0) + lam * np.sum(a ** 2))


def a_formula(Wm=W):
    F = Wm.frame()
    rows = np.sort(np.random.default_rng(S_AGG).choice(len(F["d"]), 60, replace=False))
    sub = Wm.WM.Sub(F["T"], rows, F["T"]["Z"]["main"])
    a = np.random.default_rng(S_AGG + 5).normal(0, 0.4, Wm.WM.NA)
    got = Wm.WM.predict(a, sub)
    assert np.allclose(got, own_dh(a, sub), rtol=1e-9, atol=1e-12), "ΔH ≠ формуле CARD (K1 дня d, Ṽ в окнах 1/5/22)"
    assert np.abs(got).max() > 1e-4, "стенд: ΔH тождественно мала"


def a_nest(Wm=W):
    """a = 0 ⇒ s ≡ 0 ⇒ Ṽ = RV ⇒ ΔH = 0 на всех 2198 датах (≤ 1e-12)."""
    F = Wm.frame()
    sub = Wm.WM.Sub(F["T"], np.arange(len(F["d"])), F["T"]["Z"]["main"])
    dh = Wm.WM.predict(np.zeros(Wm.WM.NA), sub)
    assert np.abs(dh).max() <= 1e-12, "a = 0: |ΔH| = %.2e ≠ 0" % np.abs(dh).max()


def _small_sub(Y, last=150):
    F = W.frame(Y)
    P = W.pool(F, len(F["d"]) - 1)[-last:]
    return F, P


def a_grad(wm=WM):
    """Автоград конечной QLIKE (через softmax, окна, HAR-J-часть) против численного градиента СВОЕЙ numpy-цели; отцеплённая нормировка отличается."""
    F, P = _small_sub(SY.positive(fr(), S_AGG))
    sub = wm.Sub(F["T"], P, F["T"]["Z"]["main"])
    a0 = np.random.default_rng(S_AGG + 6).normal(0, 0.3, wm.NA)
    lam = 1e-2
    a = torch.as_tensor(a0).requires_grad_(True)
    wm.objective(a, sub, F["Yt"], lam).backward()
    g = a.grad.numpy()
    h, fd = 1e-6, np.zeros(wm.NA)
    for j in range(wm.NA):
        e = np.zeros(wm.NA)
        e[j] = h
        fd[j] = (own_obj(a0 + e, sub, F["Y"], lam) - own_obj(a0 - e, sub, F["Y"], lam)) / (2 * h)
    rel = float(np.max(np.abs(g - fd)) / np.max(np.abs(fd)))
    assert rel <= 1e-6, "градиент ≠ численному (своя цель): %.2e" % rel
    with torch.no_grad():
        assert abs(float(wm.objective(torch.as_tensor(a0), sub, F["Yt"], lam)) - own_obj(a0, sub, F["Y"], lam)) < 1e-12, "значение цели ≠ своей"


def a_sign(wm=WM):
    """Известный ответ: Y = F⁰·e^{g*} без шума ⇒ минимизация возвращает g* (знак потери); цель в истине ≤ цели в нуле."""
    F0 = fr()
    Yo = SY.oracle(F0, SY.A_POS)
    F, P = _small_sub(Yo, 1500)
    sub = wm.Sub(F["T"], P, F["T"]["Z"]["main"])
    a, _ = wm.fit(sub, F["Yt"], 1e-7)
    gh, gs = F["pi0"][P] * wm.predict(a, sub), SY.truth(F0, SY.A_POS)[P]
    assert np.corrcoef(gh, gs)[0, 1] > 0.98 and np.linalg.norm(gh - gs) < 0.2 * np.linalg.norm(gs), "минимум не восстанавливает g* (знак потери / вложение)"
    f = lambda x: float(wm.objective(torch.as_tensor(x), sub, F["Yt"], 0.0))  # noqa: E731
    assert f(a) < f(np.zeros(wm.NA)) and f(np.zeros(wm.NA)) > 1e-4, "цель в минимуме не ниже цели в нуле"


def test_dh_formula_own_numpy():
    a_formula()


def test_nesting_a_zero_gives_dh_zero():
    a_nest()


def test_gradient_numeric_against_own_objective():
    a_grad()


def test_sign_known_answer_recovery():
    a_sign()


def test_loss_at_zero_is_plain_qlike_of_f0():
    """a = 0, λ любая: цель = mean QLIKE(Y, F⁰) в форме e^u − u − 1 (обычная, не хьюберизованная)."""
    F = W.frame(SY.null(fr(), S_AGG))
    P = W.pool(F, len(F["d"]) - 1)[-400:]
    sub = WM.Sub(F["T"], P, F["T"]["Z"]["main"])
    val = float(WM.objective(torch.zeros(WM.NA, dtype=WM.DT), sub, F["Yt"], 0.0))
    u = np.log(F["Y"][P] / F["F0"][P])
    assert abs(val - np.mean(np.exp(u) - u - 1)) < 1e-12
    assert abs(val - SY.qlike(F["Y"][P], F["F0"][P])) < 1e-12, "цель ≠ QLIKE(Y, F⁰) в форме Y/F − ln(Y/F) − 1"


def test_fit_from_zero_not_worse_and_deterministic():
    """Детерминизм: два запуска fit — побитно; цель в найденной точке ≤ цели в нуле."""
    F = W.frame(SY.simple(fr(), S_SIM))
    P = W.pool(F, len(F["d"]) - 1)[-800:]
    sub = WM.Sub(F["T"], P, F["T"]["Z"]["main"])
    a1, r1 = WM.fit(sub, F["Yt"], 1e-3)
    a2, _ = WM.fit(sub, F["Yt"], 1e-3)
    assert np.array_equal(a1, a2) and r1.fun <= float(WM.objective(torch.zeros(WM.NA, dtype=WM.DT), sub, F["Yt"], 1e-3)) + 1e-15
    assert a1[10] > 0.1, "мир «простая модель»: U-профиль не найден"
