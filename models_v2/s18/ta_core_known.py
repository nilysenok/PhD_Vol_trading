"""TA-CORE, гейт C.G3 (`--check-known`): известный ответ рекурсии (4 пары, ручной расчёт ≤ 1e-15) и сверка `series` / `recurse` с эталоном `ta_spec_chk.ta_pass_ref` / `ta_run_ref`
на синтетике (200 дней): TA, TAC, TAP — выбор α и фиксированный α, побитно; a ≡ 1 = `de_e1_state.run`; ā — по определению (независимый поиск окна). Реальная RV не читается; только чтение."""
from __future__ import annotations

import numpy as np
from scipy.special import expit, logit

from models_v2.s15 import de_e1_state as E1
from models_v2.s18 import ta_core as T
from models_v2.s18 import ta_spec_chk as S


def eq(a, b) -> bool:
    return bool(np.array_equal(np.asarray(a), np.asarray(b)))


def hand() -> list:
    qc, qm, s, a, al = [.3, .1, .2, .4, .5], [.1, .2, .2, .1, .5], [0, 1, 0, 0, 1], [2.0, .5, 1.0, 3.0, 1.0], 0.05
    d = np.arange(5).astype("datetime64[D]")
    got, _ = T.recurse(np.array(qc), np.array(qm), np.array(s), np.arange(5), lambda i: (al, al), lambda i, j, k: a[j])
    ref = S.ta_pass_ref(qc, qm, s, d, d + 1, lambda i: (al, al), lambda i, j: a[j])
    lg, pool, want = [0.0, 0.0], [], []
    for i in range(5):
        if i:
            j = i - 1
            pool += [qc[j], qm[j]]
            sp = sorted(pool)
            eta = 1.0 / (0.5 * (sp[len(sp) // 2] + sp[(len(sp) - 1) // 2]))
            ae = al if a[j] == 1.0 else 1.0 - (1.0 - al) ** a[j]
            lg[s[j]] -= eta * (qc[j] - qm[j])
            lg[s[j]] = float(logit((1.0 - ae) * expit(lg[s[j]]) + ae / 2.0))
        want.append(expit(lg))
    bad = [] if np.max(np.abs(got - np.array(want))) <= 1e-15 else ["известный ответ: π по шагам расходится"]
    bad += [] if eq(got, ref) else ["recurse ≠ ta_pass_ref на 4 парах"]
    # ручной якорь: день 1 — пул {0,3; 0,1}, η = 5, lg_N = −5·0,2 = −1, α_eff = 1 − 0,95² = 0,0975, π = (1 − 0,0975)σ(−1) + 0,04875 = 0,2914696327864206
    bad += [] if abs(got[1, 0] - 0.2914696327864206) <= 1e-12 and got[1, 1] == 0.5 and got[0, 0] == 0.5 else ["ручной якорь дня 1: π = %r" % got[1]]
    return bad


def synth(n=200, seed=3):
    rv, M, C, s, d, tp, a = S._synth(n)
    ash = np.clip(np.exp(np.random.default_rng(seed).normal(0.0, 0.5, n)), 0.25, 4.0)
    return rv, M, C, s, d, tp, a, T.make_inp(d, tp, M, C, s, np.zeros(n), np.zeros(n, bool), a, ash, np.log(a))


def abar_def(X) -> np.ndarray:
    """ā по определению: среднее a_{t⁺} последних 126 пар состояния k с t⁺ ≤ d_i на первый день месяца i (независимый поиск, без окон ta_core)."""
    out, cur = np.ones((X["n"], 2)), [1.0, 1.0]
    for i in range(X["n"]):
        if X["mstart"][i]:
            cur = [float(np.mean(X["a"][js])) if (js := [j for j in range(X["n"]) if X["t_plus"][j] <= X["d"][i] and X["s"][j] == k][-126:]) else 1.0 for k in (0, 1)]
        out[i] = cur
    return out


def check_known() -> list:
    bad = hand()
    rv, M, C, s, d, tp, a, X = synth()
    ab = T.abar_of(X)
    bad += [] if eq(ab, abar_def(X)) else ["ā ≠ определению (окно 126 закрытых пар состояния на начало месяца)"]
    mults = {"TA": (lambda i, j, k: a[j], lambda i, j: a[j]), "TAP": (lambda i, j, k: X["ash"][j], lambda i, j: X["ash"][j]),
             "TAC": (lambda i, j, k: ab[i, k], lambda i, j: ab[i, s[j]])}
    qc, qm = S._ql(rv, C), S._ql(rv, M)
    for kind, (m1, m2) in mults.items():
        r, ref = T.series(kind, rv, inp=X), S.ta_run_ref(rv, M, C, s, d, tp, mult=m2)
        bad += [] if eq(r["pi"], ref["pi"]) and eq(r["alpha"][:, 0], ref["a0"]) and eq(r["alpha"][:, 1], ref["a1"]) else ["%s: series ≠ ta_run_ref" % kind]
        for al in T.GRID:
            got = T.recurse(qc, qm, s, X["ncl"], lambda i, al=al: (al, al), m1)[0]
            bad += [] if eq(got, S.ta_pass_ref(qc, qm, s, d, tp, lambda i, al=al: (al, al), m2)) else ["%s: α = %s recurse ≠ ta_pass_ref" % (kind, al)]
    e1, one = E1.run(rv, M, C, s, d, tp), T.series("TA", rv, inp=dict(X, a=np.ones(len(rv))))
    bad += [] if eq(one["pi"], e1["pi"]) and eq(one["alpha"][:, 0], e1["a0"]) and eq(one["alpha"][:, 1], e1["a1"]) else ["a ≡ 1 ≠ de_e1_state.run"]
    print("известный ответ: 4 пары (ручной расчёт ≤ 1e-15, якорь дня 1 = 0,2914696327864206); series = ta_run_ref (TA, TAC, TAP, n = 200) и recurse = ta_pass_ref при α ∈ сетке побитно; ā = определению; a ≡ 1 = de_e1_state.run")
    return bad
