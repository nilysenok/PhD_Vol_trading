"""T1 цикл 11: правило принятия P3/Q1/D1/L1 — каждое условие отдельно (известный ответ на готовых строках), p по перестановкам, лаги CU, абляция; мутанты (снято условие) ловятся."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t1c11 import c11_ctrl as C, c11_spec as S
from tests.gl3v_t1c11_helpers import mutant

GOOD = {"rel_pct": 1.0, "years_better": 4, "dm_p1": 0.01}
M = {"P3": 0.93, "Q1": 0.95, "D1": 0.90, "L1": 0.94, "D0": 0.96, "JL": 0.97, "J1b": 0.96, "REF.KL6b": 0.99, "CL": 0.99} | {f"CM-{v}": 0.99 for v in S.SELECT}
D = {v: [1.0 + 0.001 * j for j in range(20)] for v in S.SELECT}  # контроль хуже кандидата: k = 0, p = 1/21


def rows(m: dict, **over):
    return [{"variant": v, "M17": x} | (GOOD if v in S.SELECT else {}) | over.get(v, {}) for v, x in m.items()]


def draws(vals: dict) -> pd.DataFrame:
    return pd.DataFrame([{"variant": v, "draw": j, "lag": 300 + j, "M17": x} for v, xs in vals.items() for j, x in enumerate(xs)])


def run(m=M, d=D, fn=C.decide_rows, **over):
    return {r["variant"]: r for r in fn(rows(m, **over), draws(d))}


def test_p_perm_known_answer():
    assert C.p_perm(np.array([1.0, 2.0, 3.0, 4.0]), 0.5) == (0, 1 / 5)
    assert C.p_perm(np.array([1.0, 2.0, 3.0, 4.0]), 2.5) == (2, 3 / 5)
    assert C.p_perm(np.array([1.0, 2.0, 3.0, 4.0]), 3.0) == (3, 4 / 5)  # равенство входит


def test_all_conditions_met_accepts_and_best_within_tie_is_selected():
    r = run()
    assert all(r[v]["accepted"] for v in S.SELECT)
    assert r["D1"]["selected"] and not r["P3"]["selected"]  # P3 проще, но хуже D1 больше, чем на TIE %
    r = run(m=M | {"D1": 0.929})
    assert r["P3"]["selected"] and not r["D1"]["selected"]  # в пределах TIE побеждает простейший (порядок S.SELECT)


def test_each_condition_alone_rejects():
    assert not run(Q1={"dm_p1": 0.5})["Q1"]["accepted"]  # (24): DM
    assert not run(Q1={"years_better": 2})["Q1"]["accepted"]  # (24): годы
    assert not run(Q1={"rel_pct": 0.3})["Q1"]["accepted"]  # (24): снижение
    assert not run(m=M | {"CL": 0.94})["Q1"]["accepted"]  # не лучше CL
    assert not run(m=M | {"CM-Q1": 0.94})["Q1"]["accepted"]  # не лучше CM
    assert not run(d=D | {"Q1": [0.85] * 20})["Q1"]["accepted"]  # перестановки: p = 21/21
    assert not run(m=M | {"J1b": 0.94})["Q1"]["accepted"]  # абляция Q1: не лучше J1b
    assert not run(m=M | {"REF.KL6b": 0.93})["L1"]["accepted"]  # абляция L1: не лучше КЛ6b


def test_ablation_d1_needs_both_diagnostics():
    assert run()["D1"]["accepted"]
    assert not run(m=M | {"JL": 0.89})["D1"]["accepted"]  # только уровень лучше D1
    assert not run(m=M | {"D0": 0.89})["D1"]["accepted"]  # только момент обучения лучше D1
    assert run()["D1"]["abl_vs"] == "D0+JL"


def test_perm_threshold_boundary():
    assert run(d=D | {"Q1": [0.85] * 1 + [1.0] * 19})["Q1"]["perm_ok"]  # k = 1 → p = 2/21 < 0,10
    assert not run(d=D | {"Q1": [0.85] * 2 + [1.0] * 18})["Q1"]["perm_ok"]  # k = 2 → p = 3/21


def test_no_accepted_means_no_selection():
    assert not any(x["selected"] for x in run(m=M | {"CL": 0.80}).values())


def test_mutant_conditions_removed_are_caught():
    cases = ((M | {"CL": 0.80}, D, 'r["beats_CL"] and '), (M | {f"CM-{v}": 0.8 for v in S.SELECT}, D, 'r["beats_CM"] and '), (M, D | {"Q1": [0.85] * 20}, 'r["perm_ok"] and '),
             (M | {"J1b": 0.94}, D, ' and r["abl_ok"]'))
    for m, d, old in cases:
        mut = mutant(C.decide_rows, old, "")
        assert any(not run(m=m, d=d)[v]["accepted"] and run(m=m, d=d, fn=mut)[v]["accepted"] for v in S.SELECT), old


def test_mutant_ablation_of_d1_over_one_diagnostic_is_caught(monkeypatch):
    m = M | {"JL": 0.89}
    monkeypatch.setitem(S.ABL, "D1", ("D0",))
    assert run(m=m)["D1"]["accepted"]  # урезанная абляция принимает ряд, который честная отвергает
    monkeypatch.undo()
    assert not run(m=m)["D1"]["accepted"]


def test_lags_are_declared_seeded_and_in_range():
    from models_v2.gl3v.t1c9 import c9_vars as V
    a, b = V.lags(2000, S.N_DRAWS, S.SEED), V.lags(2000, S.N_DRAWS, S.SEED)
    assert (a == b).all() and len(set(a)) == S.N_DRAWS and a.min() >= S.LAG_MARGIN and a.max() <= 2000 - S.LAG_MARGIN
    assert S.SEED == 20261230 and S.N_DRAWS == 20
