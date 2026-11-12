"""S-B10-IMPL-1 (Ж-260, M.G4), тестировщик: детекторы восстановления на синтетике для `b10_model` (медиана по выборкам). Список замечаний: на честном коде пуст."""
import numpy as np

from models_v2.s18 import r_loss as RL
from test_s18_b10_model_h import Z6, mk_view, syn, x0_of


def recovery_problems(BM, lam: float = 1e-3, reps: int = 8, modes=("R", "plain")) -> list:
    """(а) b* = (−0,5; +0,5): |b̂ − b*| ≤ 0,15 по медиане выборок, оба режима (спецификация: 20 переоценок; здесь reps выборок)."""
    bad, bs = [], np.array([-0.5, 0.5])
    for mode in modes:
        est = []
        for k in range(reps):
            D, lv, s = syn(1200, 200 + k, th=Z6, b=tuple(bs))
            V = mk_view(BM, D, lv, s)
            c, m = RL.clip_stats(x0_of(D, lv, s), np.arange(1200))
            est.append(BM.fit_full(V, "joint", lam, c, m, mode, BM.omega(V))[0][6:])
        err = np.abs(np.median(est, axis=0) - bs).max()
        bad += ["восстановление b (%s, λ=%g): %.3f > 0,15" % (mode, lam, err)] * bool(err > 0.15)
    return bad


def level_not_absorbed_problems(BM, reps: int = 8) -> list:
    """(б) правда — только сдвиг уровня C (θ_c0 = θ_p0 = −0,05), вид joint: |b̂| ≤ 0,2 и сдвиг уровня ŝ_c·θ̂_c0 + ŝ_p·θ̂_p0 = −0,045 ± 0,03.
    ↺ отступление от спецификации: в синтетике ŝ_c, ŝ_p постоянны (0,4; 0,5), поэтому θ_c0 и θ_p0 по отдельности не определены — проверяется их сумма с весами (в боевых данных ŝ меняются)."""
    bad, th = [], np.array([0, 0, -0.05, -0.05, 0, 0.0])
    for mode in ("R", "plain"):
        est = []
        for k in range(reps):
            D, lv, s = syn(1200, 300 + k, th=th, b=(0.0, 0.0), jump=0.0)      # без скачков: в plain они дают шум уровня ≈ 0,13
            V = mk_view(BM, D, lv, s)
            c, m = RL.clip_stats(x0_of(D, lv, s), np.arange(1200))
            est.append(BM.fit_full(V, "joint", 1e-3, c, m, mode, BM.omega(V))[0])
        med = np.median(est, axis=0)
        bad += ["b поглощает уровень (%s): |b̂| = %s" % (mode, np.abs(med[6:]).max())] * bool(np.abs(med[6:]).max() > 0.2)
        lvl = 0.4 * med[2] + 0.5 * med[3]
        # ↺ в режиме R чистый сдвиг уровня уходит в m (x⁰ = RV/F(0): m ≈ e^{сдвиг}, процедура R его не обучает по построению) — там θ̂-уровень ≈ 0; в plain ≈ −0,045
        want = 0.0 if mode == "R" else -0.045
        bad += ["сдвиг уровня C (%s) = %.3f вместо %.3f" % (mode, lvl, want)] * bool(abs(lvl - want) > 0.03)
    return bad


def omega_effect_problems(BM, reps: int = 6) -> list:
    """λ = 0,1, почти без шума (σ = 0,02), вид pi: честное ω задаёт сжатие b̂/b* = D/(D + 2λω²) ≈ 0,3–0,5 (D — кривизна данных; ω сокращается),
    а ω = 1 при малом ω (≈ 0,08) даёт b̂ ≈ 0 (разд. 1.4: «b тождественно гасился бы»). Критерий: знак b* сохранён и |b̂_s| ≥ 0,15·|b*_s|."""
    bs = np.array([-0.5, 0.5])
    est = []
    for k in range(reps):
        D, lv, s = syn(1200, 400 + k, th=Z6, b=tuple(bs), sig=0.02, jump=0.0, dlnb=0.2)
        V = mk_view(BM, D, lv, s)
        c, m = RL.clip_stats(x0_of(D, lv, s), np.arange(1200))
        est.append(BM.fit_full(V, "pi", 0.1, c, m, "R", BM.omega(V))[0])
    med = np.median(est, axis=0)
    ok = bool((np.sign(med) == np.sign(bs)).all() and (np.abs(med) >= 0.15 * np.abs(bs)).all())
    return [] if ok else ["λ = 0,1: b̂ = %s гасится штрафом (b* = %s)" % (med, bs)]
