"""TA-CORE, гейт C.G2 (`--check-pit`, запуск — `python3 -W ignore -m models_v2.s18.ta_core --check-pit`): PIT боевым путём (`ta_core.series`), ТОЛЬКО ЧТЕНИЕ, реальная RV не читается.
Синтетика Y = F_S-RCK·Z, Z = `iv_syn.noise` (SeedSequence([20261114, 269, 777])). Для каждого первого торгового дня месяца D (106): Y пар с t⁺ > D ×7, активность (a, a_shift) сессий t⁺ > D и ln a дней > D ×3 —
π, X1, F, α, α_eff, ā, b всех пяти видов на днях ≤ D побитно те же. Мутанты TA-M1, M2, M3, M5, M11, M12 (вход или функция подменены, как в спецификации) обязаны давать отличие."""
from __future__ import annotations

import torch  # noqa: F401  (iv_syn тянет torch; первым, класс № 152)

import numpy as np
import pandas as pd

from models_v2.s15 import de_e1_state as E1
from models_v2.s18 import ta_core as T

KINDS, KEYS, SEED = ("TA1", "TA", "TAC", "TAX", "TAP"), ("pi", "X1", "F", "alpha", "alpha_eff", "abar", "b"), [20261114, 269, 777]


def same(a, b) -> bool:
    return bool(np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True))


def y_synth() -> np.ndarray:
    from models_v2.s18 import iv_syn
    F = pd.read_parquet(T.RCK, columns=["F"])["F"].to_numpy(float)
    return F * iv_syn.noise(np.random.default_rng(np.random.SeedSequence(SEED)), len(F), "cal")


def corrupt(X, Y, i):
    """D = d_i: Y пар с t⁺ > D ×7; a, a_shift пар с t⁺ > D ×3; q (ln a) дней > D ×3."""
    pm, dm = X["t_plus"] > X["d"][i], X["d"] > X["d"][i]
    Xc, Yc = dict(X, a=X["a"].copy(), ash=X["ash"].copy(), q=X["q"].copy()), Y.copy()
    Yc[pm] *= 7.0
    Xc["a"][pm] *= 3.0
    Xc["ash"][pm] *= 3.0
    Xc["q"][dm] *= 3.0
    return Xc, Yc


def leaks(kind, X, Y, i, base, prep=None) -> list:
    """Какие ряды на днях ≤ D изменились от порчи будущего (prep — мутация входа, применяется к чистым и испорченным входам)."""
    Xc, Yc = corrupt(X, Y, i)
    out = T.series(kind, Yc, inp=Xc if prep is None else prep(Xc))
    return [k for k in KEYS if not same(out[k][: i + 1], base[k][: i + 1])]


def reclose(X, ncl):
    ncl = np.minimum(ncl, X["n"])
    return dict(X, ncl=ncl, win=T.windows(X["s"], ncl, X["mstart"]))


def all_pairs_b(X):
    return dict(X, win={**X["win"], **{(i, 2): np.arange(X["n"]) for i in np.flatnonzero(X["mstart"])}})


def abar_all(X):
    return np.array([[float(np.mean(X["a"][X["s"] == k])) for k in (0, 1)]] * X["n"])


def honest(X, Y, days) -> tuple:
    bad, base = [], {k: T.series(k, Y, inp=X) for k in KINDS}
    for k in KINDS:
        for i in days:
            bad += ["%s: порча будущего меняет %s на днях ≤ %s" % (k, ",".join(L), pd.Timestamp(X["d"][i]).date()) for L in [leaks(k, X, Y, i, base[k])] if L]
    for k in KINDS:                                    # порча действует: после D ряд меняется (иначе проверка слепа)
        i = int(days[len(days) // 2])
        Xc, Yc = corrupt(X, Y, i)
        bad += [] if not same(T.series(k, Yc, inp=Xc)["pi"][i + 5:], base[k]["pi"][i + 5:]) else ["%s: порча не действует на будущее (проверка слепа)" % k]
    return bad, base


def mutants(X, Y, days) -> list:
    spec = [("TA-M1 пара входит в день j", "TA1", lambda Z: reclose(Z, Z["ncl"] + 1), None),
            ("TA-M2 a сессии после t⁺", "TA", lambda Z: dict(Z, a=np.r_[Z["a"][1:], Z["a"][-1]]), None),
            ("TA-M2 ln a дня d + 1", "TAX", lambda Z: dict(Z, q=np.r_[Z["q"][1:], Z["q"][-1]]), None),
            ("TA-M3 a / среднее по D_M", "TA", lambda Z: dict(Z, a=Z["a"] / np.mean(Z["a"])), None),
            ("TA-M5 np.roll в a^P", "TAP", lambda Z: dict(Z, ash=np.roll(Z["a"], 252)), None),
            ("TA-M5 a^P = a_{r+252} (будущее)", "TAP", lambda Z: dict(Z, ash=np.r_[Z["a"][252:], Z["a"][-252:]]), None),
            ("TA-M11 ā по всем парам", "TAC", None, abar_all),
            ("TA-M12 b по всем парам", "TAX", all_pairs_b, None)]
    bad, keep = [], T.abar_of
    for name, kind, prep, patch in spec:
        try:
            T.abar_of = patch or keep
            base = T.series(kind, Y, inp=X if prep is None else prep(X))
            hit = any(leaks(kind, X, Y, i, base, prep) for i in days)
        finally:
            T.abar_of = keep
        bad += [] if hit else ["мутант %s не пойман" % name]
    return bad


def check_pit() -> list:
    X, Y = T.inputs(), y_synth()
    days = np.flatnonzero(X["mstart"])
    bad, base = honest(X, Y, days)
    ref = E1.run(Y, X["M"], X["C"], X["s"], X["d"], X["t_plus"])           # независимый эталон: S-TA1 = X1 над C S-RCK на синтетике
    bad += [] if same(base["TA1"]["pi"], ref["pi"]) and same(base["TA1"]["alpha"][:, 0], ref["a0"]) else ["S-TA1 на синтетике ≠ de_e1_state.run"]
    bad += mutants(X, Y, days)
    print("PIT: %d месяцев × 5 видов (TA1, TA, TAC, TAX, TAP) боевым путём series; Y пар t⁺ > D ×7, a и a_shift t⁺ > D ×3, ln a дней > D ×3 — π, X1, F, α, α_eff, ā, b на днях ≤ D побитно те же; "
          "мутанты TA-M1, M2 (a и ln a), M3, M5 (roll и +252), M11, M12 пойманы; S-TA1 = de_e1_state.run" % len(days))
    return bad
