"""S-B10-FIX (тестировщик, Ж-260/261; проверка S_B10_VERIFY.md, дефект 1; класс № 99): выбор λ у S-B10F (`b10_walk_m.sc_choose`, протокол "SC") не видит блок валидации.
Порча RV последних 126 пар пула P не меняет обучающую подгонку при каждом λ сетки (3 вызова fit_set на P[:-126]); мутант `vw(P[:-CW.VAL])` → `vw(P)` этим тестом ловится.
Мутант — копия функции, подменённая monkeypatch на время теста; models_v2/ не правится; на диск ничего не пишется."""
import numpy as np
import pandas as pd

import test_s18_b10_walk_h as K
import test_s18_b10_walk_h2 as K2
from models_v2.s18 import b10_walk_m as BWM
from models_v2.s18 import cm_walk as CW
from models_v2.s18 import r_loss as RL

NAN = float("nan")


def sc_choose_mutant(vw, kind, P):
    """Копия `sc_choose` с подложенной ошибкой: обучение выбора λ на всём пуле, включая блок валидации."""
    if len(P) < CW.MIN_VALID:
        return CW.LAM_DEF, (NAN,) * 3
    Vt, Vv, best, val = vw(P), vw(P[-CW.VAL:]), None, []
    for lam in BWM.CM.LAMS:
        q = float(RL.ell(Vv.rv.numpy(), BWM.lnf_of(Vv, kind, BWM.fit_set(Vt, kind, lam, "plain")[0])).mean())
        val.append(q)
        if best is None or q <= best[0]:
            best = (q, lam)
    return best[1], tuple(val)


def month():
    """Первый активный месяц b10f с |P| ≥ 252 (иначе выбор λ без валидации) и префикс-заполнитель."""
    a, b = next(m for m in K.active_ms("b10f") if len(K.pool_np(m[0])) >= 252)
    C, Bd = K.prefix("b10f", (), a)
    return a, b, C, Bd


def lam_fits(world=None):
    """Первые три подгонки месяца — подгонки выбора λ (по одной на λ сетки): список (множество пар, v)."""
    a, b, C, Bd = month()
    fits = K.spy_month("b10f", a, b, C, Bd, world)[4][:3]
    return [(np.asarray(f[0].rv), np.asarray(f[4][0])) for f in fits]


def problems() -> list:
    """Детектор: порча RV пар блока валидации P[-126:] меняет обучающую подгонку при каком-либо λ — список замечаний (на честном коде пуст)."""
    a, _, _, _ = month()
    xd, P = pd.DatetimeIndex(K.cx().x["d"]), K.pool_np(a)
    base, bad = lam_fits(), []
    spoiled = lam_fits(K2.world(P[-126:], xd[a], 4))
    bad += ["подгонок выбора λ %d, нужно 3" % len(base)] * (len(base) != 3)
    for i, ((r0, v0), (r1, v1)) in enumerate(zip(base, spoiled)):
        bad += ["λ #%d: обучение выбора λ видит блок валидации (RV изменился)" % i] * (len(r0) > len(P) - 126 or not K.eq(r0, r1))
        bad += ["λ #%d: подгонка зависит от RV блока валидации" % i] * (not K.eq(v0, v1))
    return bad


def test_lambda_choice_does_not_see_validation_block():
    assert problems() == []


def test_mutation_training_on_full_pool_is_caught():
    with K.patched(BWM, sc_choose=sc_choose_mutant):
        assert problems() != []


def test_training_set_of_lambda_choice_is_pool_without_last_126():
    a = month()[0]
    for r0, _ in lam_fits():
        assert len(r0) == len(K.pool_np(a)) - 126
