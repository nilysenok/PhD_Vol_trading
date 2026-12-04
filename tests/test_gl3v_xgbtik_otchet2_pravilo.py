"""xgbtik, одностороннее правило близости X-012 на синтетике с известным ответом; мутанты (копия пакета во временном каталоге).

Мутанты: модуль вместо max(0, ·); граница ровно 5 % и 5,01 %; планка по округлению; картина Б по общей B вместо меры горизонта;
при равной мере выбор не по dev (А — по среднему рангу, Б — по dev горизонта); равенство только точное (0,1 п. п. не учитывается).
"""
from __future__ import annotations

import pytest
import test_gl3v_xgbtik_helpers as H

from models_v2.gl3v.xgbtik import otchet_odnost as O0, otchet_vybor as V0

HS = (1, 5, 22)
TG = {(w, h): 1.0 for w in ("full", "test2019") for h in HS}


def cand(key, dev=(0.3, 0.3, 0.3), full=(1.0, 1.0, 1.0), t19=(1.0, 1.0, 1.0), n=234, pooled=False):
    fact = {("full", h): full[i] for i, h in enumerate(HS)} | {("test2019", h): t19[i] for i, h in enumerate(HS)}
    return V0.Cand(key, n, dict(zip(HS, dev)), fact, pooled)


def one_sided(O):
    """Точнее цели (−50 %, −20 %, −10 %) — вклад 0, мера 0, в воротах, планка «2 %»; хуже цели на 20 % — мера 0,2 и число в списке «хуже +5 %»."""
    low = O.vklady(cand(("A", "exp"), full=(0.5, 0.8, 1.0), t19=(0.6, 1.0, 0.9)).fact, TG)
    up = O.vklady(cand(("A", "exp"), full=(1.2, 0.5, 1.0)).fact, TG)
    return O.mera(low), O.planka(O.mera(low)), O.huzhe(low), round(O.mera(up), 9), O.huzhe(up)


ONE_SIDED = (0.0, "2 %", [], 0.2, [(1, "full", pytest.approx(0.2))])


def boundary(O):
    """Ровно 5 % (1,05 / 1,0 − 1 = 0,05000000000000004 в float) — в воротах; 5,01 % — нет."""
    at, over = (O.vklady(cand(("A", "exp"), full=(f, 1.0, 1.0)).fact, TG) for f in (1.05, 1.0501))
    return O.v_vorotah(O.mera(at)), O.v_vorotah(O.mera(over)), O.huzhe(at), len(O.huzhe(over)), O.planka(O.mera(at)), O.planka(O.mera(over))


BOUNDARY = (True, False, [], 1, "5 %", "нет")


def plank(O):
    return [O.planka(x) for x in (0.0, 0.02, 0.0200001, 0.032, 0.03, 0.05, 0.0501)] + [O.planka(O.vklad(1.03, 1.0)), O.planka(O.vklad(1.02, 1.0))]


PLANK = ["2 %", "2 %", "3 %", "5 %", "3 %", "5 %", "нет", "3 %", "2 %"]


def per_horizon(O):
    """X точна на h1 и плоха на h5, Y — наоборот, Z средняя везде: Б берёт X для h1 и Y для h5 (мера горизонта 0), А — Z (B = 10 %)."""
    x = cand(("X", "exp"), full=(1.0, 1.3, 1.0), t19=(1.0, 1.3, 1.0))
    y = cand(("Y", "exp"), full=(1.2, 1.0, 1.0), t19=(1.2, 1.0, 1.0))
    z = cand(("Z", "exp"), full=(1.1, 1.1, 1.0), t19=(1.1, 1.1, 1.0))
    b = O.pick_b([z, x, y], TG)
    return {h: c.key[0] for h, c in b.items()}, O.pick_a([x, y, z], TG).key[0], round(O.mera_b(b, TG), 9)


PER_HORIZON = ({1: "X", 5: "Y", 22: "X"}, "Z", 0.0)


def ties(O):
    """Равная мера (в пределах 0,1 п. п.) — лучшая по dev: Б — по dev горизонта, А — по среднему рангу; дальше (0,2 п. п.) — по мере."""
    p = cand(("A", "exp"), dev=(0.1, 0.9, 0.9), full=(1.02, 1.0, 1.0))  # мера 2 %; лучший dev на h1; средний ранг среди p, q — 1,67
    q = cand(("Z", "exp"), dev=(0.2, 0.5, 0.5), full=(1.02, 1.0, 1.0))  # мера 2 %; средний ранг 1,33; на h5 dev лучше, чем у p
    near = cand(("N", "exp"), dev=(0.05, 0.05, 0.05), full=(1.0205, 1.0, 1.0))  # мера 2,05 %: на 0,05 п. п. хуже p и q — в группе равных
    far = cand(("F", "exp"), dev=(0.01, 0.01, 0.01), full=(1.022, 1.0, 1.0))  # мера 2,2 %: на 0,2 п. п. хуже — в группу не входит
    return (O.pick_a([p, q], TG).key[0], O.pick_b([p, q], TG)[5].key[0],
            O.pick_a([p, q, near], TG).key[0], O.pick_a([p, q, far], TG).key[0])


TIES = ("Z", "Z", "N", "Z")


def pooled_excluded(O):
    t0 = cand(("T0", "exp"), dev=(0.01, 0.01, 0.01), pooled=True)
    one = cand(("A", "exp"), full=(1.3, 1.0, 1.0))
    return O.pick_a([t0, one], TG).key[0], O.pick_b([t0, one], TG)[1].key[0], O.pick_a([t0], TG), O.pick_b([t0], TG)


POOLED = ("A", "A", None, {})


@pytest.mark.parametrize("fn,want", [(one_sided, ONE_SIDED), (boundary, BOUNDARY), (plank, PLANK), (per_horizon, PER_HORIZON),
                                     (ties, TIES), (pooled_excluded, POOLED)])
def test_rule_known_answer(fn, want):
    assert fn(O0) == want


@pytest.mark.parametrize("fn,want,fname,old,new", [
    (one_sided, ONE_SIDED, "otchet_odnost.py", "max(0.0, fact / target - 1.0)", "abs(fact / target - 1.0)"),  # отклонение вниз вошло в меру
    (boundary, BOUNDARY, "otchet_odnost.py", "return r12(b) <= BAND", "return r12(b) < BAND"),  # граница 5 % исключена
    (boundary, BOUNDARY, "otchet_odnost.py", "return round(x, 12)", "return x"),  # шум float на ровно 5 %
    (boundary, BOUNDARY, "otchet_odnost.py", "if r12(v[(w, h)]) > BAND", "if r12(v[(w, h)]) >= BAND"),  # ровно 5 % — «хуже»
    (plank, PLANK, "otchet_odnost.py", "if r12(b) <= lim:", "if round(b, 2) <= lim:"),  # планка по округлению: 3,2 % → «3 %»
    (per_horizon, PER_HORIZON, "otchet_odnost.py", "mera(vklady(c.fact, T), (h,)) for c in pool", "mera(vklady(c.fact, T)) for c in pool"),  # Б по общей B
    (ties, TIES, "otchet_odnost.py", "key=lambda c: (c.dev[h], c.n_inputs, c.key)", "key=lambda c: (c.n_inputs, c.key)"),  # Б при равенстве — не по dev
    (ties, TIES, "otchet_odnost.py", "key=lambda c: (mean_rank(c, g), c.n_inputs, c.key)", "key=lambda c: (c.n_inputs, c.key)"),  # А при равенстве — не по dev
    (ties, TIES, "otchet_odnost.py", "STEP = 0.001", "STEP = 1e-9"),  # равенство только точное
    (ties, TIES, "otchet_odnost.py", "STEP = 0.001", "STEP = 0.01"),  # группа шире 0,1 п. п.
    (pooled_excluded, POOLED, "otchet_odnost.py", "pool = [c for c in cands if not c.pooled]\n    if not pool:\n        return None",
     "pool = list(cands)\n    if not pool:\n        return None"),  # справка Т0 стала кандидатом
])
def test_rule_mutants_caught(tmp_path, fn, want, fname, old, new):
    assert fn(O0) == want  # на правке проходит
    pkg = H.mutant(tmp_path, fname, old, new)
    assert fn(H.mod(pkg, "otchet_odnost")) != want
