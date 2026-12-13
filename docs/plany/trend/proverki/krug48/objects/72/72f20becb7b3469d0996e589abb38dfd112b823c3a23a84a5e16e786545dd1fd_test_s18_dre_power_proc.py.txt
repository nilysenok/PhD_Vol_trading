"""KT, G4: совместная процедура (H1 → Холм из двух: H2, «цель достигнута» [пересечение–объединение по обеим D^b]; «цель не достигнута» — средняя D̄ при 0,05).
Часть 1 — известный ответ на подменённых p (sim/pvals заменены, ветви правила проверяются точно). Часть 2 — известный ответ на синтетике (сценарии: нуль, цель 5 п.п.)."""
import numpy as np
import pytest

import s18_dre_power_helpers as H

P = H.P
IDX = {c: i for i, c in enumerate(P.COLS)}


def cx_syn():
    L, tp, act = H.syn_series()
    c, base = H.columns_oracle(L)
    return P.Ctx(c, base, P.masks(tp, act)["act"])


def run_fake(monkeypatch, p1, p2, pk2, pk3, pm):
    """Подмена `sim`/`pvals`: p-значения каждой колонки заданы; возвращает {claim: доля} для сценария «null»."""
    monkeypatch.setattr(P, "sim", lambda cc, n, names=P.COLS: {c: (np.full(4, float(IDX[c])), np.ones(4)) for c in P.COLS})
    table = {IDX["H1"]: p1, IDX["H2"]: p2, IDX["GK2"]: pk2, IDX["GK3"]: pk3}
    monkeypatch.setattr(P, "pvals", lambda m0, se, mu, s=1: np.full(4, pm if int(m0[0]) == IDX["Gavg"] else table[int(m0[0])]))
    rows = []
    P._procedure(cx_syn(), 500, rows)
    return {r["claim"]: r["value"] for r in rows if r["scen"] == "null"}


CASES = [   # (pH1, pH2, pK2, pK3, pGavg) -> (H1, H2, goal_yes, goal_no)
    ((0.01, 0.01, 0.01, 0.01, 0.5), (1, 1, 1, 0)),          # обе D^b и H2 значимы: Холм из двух пройден, оба подтверждены
    ((0.01, 0.01, 0.01, 0.04, 0.5), (1, 1, 1, 0)),          # max(p_K2, p_K3) = 0,04 < 0,05
    ((0.01, 0.03, 0.01, 0.01, 0.5), (1, 1, 1, 0)),          # меньшее p = 0,01 < 0,025, большее 0,03 < 0,05
    ((0.01, 0.01, 0.01, 0.06, 0.5), (1, 1, 0, 0)),          # K3 не прошёл: цель не подтверждена, H2 — да
    ((0.01, 0.2, 0.01, 0.02, 0.5), (1, 0, 1, 0)),           # H2 не прошёл, цель (max = 0,02) — да
    ((0.01, 0.5, 0.001, 0.3, 0.5), (1, 0, 0, 0)),           # пересечение–объединение берёт МАКС p: 0,001 не спасает
    ((0.06, 0.001, 0.001, 0.001, 0.5), (0, 0, 0, 0)),       # H1 не отвергнута — вниз по иерархии не идём
    ((0.01, 0.03, 0.03, 0.03, 0.5), (1, 0, 0, 0)),          # первый шаг Холма: min = 0,03 ≥ 0,025
    ((0.01, 0.01, 0.2, 0.2, 0.01), (1, 1, 0, 1)),           # «цель не достигнута» по D̄ при 0,05 — независимо от иерархии
    ((0.01, 0.01, 0.01, 0.01, 0.01), (1, 1, 1, 1)),         # противоречие фиксируется отдельной долей
    ((0.04, 0.01, 0.01, 0.01, 0.5), (1, 1, 1, 0)),          # H1 при 0,05 (не 0,025): p = 0,04 отвергает
    ((0.01, 0.01, 0.2, 0.2, 0.04), (1, 1, 0, 1)),           # D̄ при 0,05: p = 0,04 — «цель не достигнута»
    ((0.01, 0.01, 0.2, 0.2, 0.06), (1, 1, 0, 0)),           # p = 0,06 — не определено
]


@pytest.mark.parametrize("ps,want", CASES)
def test_hierarchy_known_answer_on_given_p(monkeypatch, ps, want):
    r = run_fake(monkeypatch, *ps)
    assert (r["P_H1"], r["P_H2"], r["P_goal_yes"], r["P_goal_no"]) == tuple(float(x) for x in want)
    assert r["P_contra"] == float(want[2] and want[3]) and r["P_goal_undet"] == float(not want[2] and not want[3])


def test_goal_no_uses_mean_difference_Gavg_with_negative_direction(monkeypatch):
    seen = []
    monkeypatch.setattr(P, "sim", lambda cc, n, names=P.COLS: {c: (np.full(4, float(IDX[c])), np.ones(4)) for c in P.COLS})
    monkeypatch.setattr(P, "pvals", lambda m0, se, mu, s=1: (seen.append((int(m0[0]), s)), np.full(4, 0.5))[1])
    P._procedure(cx_syn(), 500, [])
    assert (IDX["Gavg"], -1) in seen and all(s == 1 for i, s in seen if i != IDX["Gavg"])


def rows_syn(n):
    rows = []
    P._procedure(cx_syn(), n, rows)
    return {(r["scen"], r["claim"]): r["value"] for r in rows}


def test_synthetic_goal_scenarios_known_answer():
    v = rows_syn(1549)
    assert v[("goalA5", "P_goal_yes")] > 0.9 and v[("goalA5", "P_goal_no")] < 0.01                            # добавка 5 п.п. против порога 3: цель подтверждается
    assert v[("null", "P_goal_no")] > 0.9 and v[("null", "P_goal_yes")] < 0.01                                 # без эффекта добавка 0 < 3: «цель не достигнута»
    assert v[("goalA3", "P_goal_yes")] <= 0.06 and v[("goalA3", "P_goal_no")] <= 0.10                          # на пороге оба решения — на уровне размера
    assert v[("null", "P_H1")] < 0.10 and v[("goalA5", "P_H1")] > 0.9
    for sc in ("null", "decl", "half", "hist_act", "goalA3", "goalA4", "goalA5"):
        s = sum(v[(sc, k)] for k in ("P_goal_yes", "P_goal_no", "P_goal_undet")) - v[(sc, "P_contra")]
        assert abs(s - 1.0) < 1e-9                                                                              # три исхода без наложений дают 1 (противоречие учтено)
