"""xgbtik, отчёт круга: правило выбора карточки п. 0.11 на синтетических кандидатах — отбор по dev, не по full; мутанты."""
from __future__ import annotations

import pytest
import test_gl3v_xgbtik_helpers as H

from models_v2.gl3v.xgbtik import otchet_vybor as V0

HS = (1, 5, 22)
TG = {(w, h): 1.0 for w in ("full", "test2019") for h in HS}


def cand(V, key, dev, full=(1.0, 1.0, 1.0), t19=(1.0, 1.0, 1.0), n=234, pooled=False):
    fact = {("full", h): full[i] for i, h in enumerate(HS)} | {("test2019", h): t19[i] for i, h in enumerate(HS)}
    return V.Cand(key, n, dict(zip(HS, dev)), fact, pooled)


def several_by_dev(V):
    a = cand(V, ("A", "exp"), (0.30, 0.30, 0.30), full=(1.04, 1.04, 1.04))  # лучше по dev, хуже по full (в коридоре)
    b = cand(V, ("B", "exp"), (0.35, 0.35, 0.35), full=(1.00, 1.00, 1.00))  # хуже по dev, точнее по full
    assert V.select([b, a], TG)["obshchaya"].key == ("A", "exp")


def mean_rank_not_single_horizon(V):
    d = cand(V, ("D", "exp"), (0.1, 0.9, 0.9))  # лучший на h1, средний ранг 2,33
    e = cand(V, ("E", "exp"), (0.2, 0.5, 0.5))  # средний ранг 2
    f = cand(V, ("F", "exp"), (0.3, 0.4, 0.4))  # ранги 3, 1, 1 → 1,67
    assert V.select([d, e, f], TG)["obshchaya"].key == ("F", "exp")


def tie_fewer_inputs(V):
    a = cand(V, ("A", "exp"), (0.3, 0.3, 0.3), n=234)
    b = cand(V, ("Z", "exp"), (0.3, 0.3, 0.3), n=23)
    assert V.select([a, b], TG)["obshchaya"].key == ("Z", "exp")


def edge_and_pooled(V):
    ok = cand(V, ("A", "exp"), (0.5, 0.5, 0.5), full=(1.05, 0.95, 1.0))  # ровно ±5 % — в коридоре
    out = cand(V, ("B", "exp"), (0.1, 0.1, 0.1), t19=(1.0, 1.0, 1.0501))  # 5,01 % на 2019 h22 — вне
    t0 = cand(V, ("T0", "exp"), (0.01, 0.01, 0.01), pooled=True)  # справка не кандидат
    s = V.select([out, t0, ok], TG)
    assert s["obshchaya"].key == ("A", "exp") and s["n_obshchih"] == 1
    assert s["po_h"][1].key == ("B", "exp") and s["po_h"][22].key == ("A", "exp")  # B вне коридора только на h22


def per_horizon_when_no_general(V):
    a = cand(V, ("A", "exp"), (0.2, 0.9, 0.9), full=(1.04, 1.3, 1.3), t19=(1.0, 1.0, 1.0))  # попадает по h1 (хуже по full, лучше по dev)
    b = cand(V, ("B", "exp"), (0.9, 0.2, 0.9), full=(1.3, 1.0, 1.3))  # попадает по h5
    c = cand(V, ("C", "exp"), (0.3, 0.3, 0.9), full=(1.0, 1.0, 1.2))  # h1 тоже попадает, но хуже по dev
    s = V.select([a, b, c], TG)
    assert s["obshchaya"] is None and s["blizhajshaya"] is not None and s["n_obshchih"] == 0
    assert s["po_h"][1].key == ("A", "exp") and s["po_h"][5].key == ("B", "exp")  # по dev, а не по full
    assert s["po_h"][22] is None and s["blizhajshaya_h"][22].key == ("C", "exp")  # макс. |откл.| h22: A 0,3, B 0,3, C 0,2
    d = cand(V, ("D", "exp"), (0.1, 0.1, 0.1), full=(1.0, 1.0, 1.0), t19=(1.06, 1.0, 1.0))  # h1: 2019 вне — по h1 не попадает
    assert V.select([d], TG)["po_h"][1] is None


def known(V):
    several_by_dev(V)
    mean_rank_not_single_horizon(V)
    tie_fewer_inputs(V)
    edge_and_pooled(V)
    per_horizon_when_no_general(V)


def test_selection_rules():
    known(V0)


MUTANTS = [
    ("(mean_rank(c, allin), c.n_inputs, c.key)", "(abs(otkl(c.fact[(\"full\", 1)], targets[(\"full\", 1)])), c.n_inputs, c.key)"),  # по full
    ("(mean_rank(c, allin), c.n_inputs, c.key)", "(c.dev[1], c.n_inputs, c.key)"),  # по одному горизонту
    ("(mean_rank(c, allin), c.n_inputs, c.key)", "(mean_rank(c, allin), -c.n_inputs, c.key)"),  # больше входов при равенстве
    ("(c.dev[h], c.n_inputs, c.key)", "(c.fact[(\"full\", h)], c.n_inputs, c.key)"),  # по горизонту — по full
    ("pool = [c for c in cands if not c.pooled]", "pool = list(cands)"),  # справка Т0 в кандидатах
    ("return all(in_band(", "return any(in_band("),  # хоть одно число в коридоре
    ("1 + sum(1 for o in group if o.dev[h] < c.dev[h])", "1 + sum(1 for o in group if o.dev[h] > c.dev[h])"),  # перевёрнутый ранг
]


@pytest.mark.parametrize("old,new", MUTANTS)
def test_selection_mutants_caught(tmp_path, old, new):
    V = H.mod(H.mutant(tmp_path, "otchet_vybor.py", old, new), "otchet_vybor")
    with pytest.raises(AssertionError):
        known(V)
