"""W8-U, проверки PIT боевого `wu_walk.walk` (модуль `uw` — честный или мутантная копия). Seeds — 68103 (см. шапку `test_s18_wu_ver.py`)."""
from __future__ import annotations

import numpy as np

from models_v2.s16 import x1_ya_walk as YA
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW
from test_s18_wu_ver import SEED_PIT, UW, D, _expect_refuse, rck_view, run_df, world


def a_guard(uw):
    """«Закрыто + 1» (в пул добавлена пара дня D, t⁺ > D) — отказ прохода."""
    mut = lambda a: np.append(RL.pool_of("CK", None, D()["x"], a), a)  # noqa: E731
    _expect_refuse(lambda: uw.walk(world("null", SEED_PIT), "wu1", pool=mut), "пул с t⁺ > D")


def _acts():
    pos = YA.month_starts(D()["x"]["d"])
    return pos, [a for a in pos if len(RL.pool_of("CK", None, D()["x"], a)) >= RW.MIN_POOL]


def a_pit_future(uw):
    """Порча будущих RV (t⁺ > d*), F_A, S-RCK и z (d > d*) не меняет прогнозы ≤ d* ни у одного из 4 рядов."""
    Ds, rng = world("quad", SEED_PIT), np.random.default_rng(SEED_PIT)
    _, act = _acts()
    base = {v: run_df(uw, Ds, v)["F"].to_numpy() for v in uw.VARS}
    for i in (act[10], act[40], act[70]):      # d* = первый торговый день месяца D: только тогда пара дня D (t⁺ > D) ещё «будущая»; при d* = D + 5 порча её RV не затрагивает
        C = dict(Ds, rv=Ds["rv"].copy(), F0=Ds["F0"].copy(), FR=Ds["FR"].copy(), Z={k: z.copy() for k, z in Ds["Z"].items()})
        ft, fd = Ds["tp"] > Ds["d"][i], Ds["d"] > Ds["d"][i]
        C["rv"][ft] *= np.exp(rng.normal(0, 1.5, ft.sum()))
        C["F0"][fd] *= np.exp(rng.normal(0, 1.0, fd.sum()))
        C["FR"][fd] *= np.exp(rng.normal(0, 1.0, fd.sum()))
        for z in C["Z"].values():
            z[fd] += rng.normal(0, 2.0, z[fd].shape)
        C["lnT"] = UW.trans_ln(rck_view(C))
        for v in uw.VARS:
            assert run_df(uw, C, v)["F"].to_numpy()[: i + 1].tobytes() == base[v][: i + 1].tobytes(), "%s: порча после d* меняет прогноз ≤ d*" % v


def a_pit_pair(uw):
    """Последняя пара пула: порча её RV и её F_A меняет U1; порча её S-RCK — нет (ошибки относительно F_A, не S-RCK)."""
    Ds = world("quad", SEED_PIT)
    pos, act = _acts()
    i = act[40] + 3
    a = max(p for p in pos if p <= i)
    P = RL.pool_of("CK", None, D()["x"], a)
    j = int(P[np.argmax(D()["tp"][P])])
    base = run_df(uw, Ds, "wu1")["F"].to_numpy()[a: i + 1].tobytes()
    ch = {}
    for key in ("rv", "F0", "FR"):
        C = dict(Ds, **{key: Ds[key].copy()})
        C[key][j] *= 50.0
        ch[key] = run_df(uw, C, "wu1")["F"].to_numpy()[a: i + 1].tobytes() != base
    assert ch["rv"] and ch["F0"], "порча RV / F_A пары пула не меняет U1 — проверка слепа"
    assert not ch["FR"], "U1 зависит от S-RCK пары пула — ошибки не относительно F_A"
