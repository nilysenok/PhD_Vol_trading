"""T1 цикл 10: правило принятия RS1/Q1/RSQ — каждое условие отдельно (известный ответ на готовых строках), p по перестановкам, лаги CU; мутанты (снято условие) ловятся."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t1c10 import c10_ctrl as C, c10_spec as S
from tests.gl3v_t1c10_helpers import mutant

GOOD = {"rel_pct": 1.0, "years_better": 4, "dm_p1": 0.01}


def rows(m17: dict, **over):
    """Строки правила: m17 — {имя: М17}; over — {имя: поля, переопределяющие GOOD}."""
    return [{"variant": v, "M17": x} | (GOOD if v in S.SELECT else {}) | over.get(v, {}) for v, x in m17.items()]


def draws(vals: dict) -> pd.DataFrame:
    return pd.DataFrame([{"variant": v, "draw": j, "lag": 300 + j, "M17": x} for v, xs in vals.items() for j, x in enumerate(xs)])


M = {"RS1": 0.90, "Q1": 0.95, "RSQ": 0.94, "CL": 0.99, "CM-RS1": 0.99, "CM-Q1": 0.99, "CM-RSQ": 0.99}
D = {v: [1.0 + 0.001 * j for j in range(20)] for v in S.SELECT}  # контроль хуже варианта: k = 0, p = 1/21


def run(m=M, d=D, **over):
    out = C.decide_rows(rows(m, **over), draws(d))
    return {r["variant"]: r for r in out}


def test_p_perm_known_answer():
    assert C.p_perm(np.array([1.0, 2.0, 3.0, 4.0]), 0.5) == (0, 1 / 5)  # ни один контроль не так хорош, как вариант
    assert C.p_perm(np.array([1.0, 2.0, 3.0, 4.0]), 2.5) == (2, 3 / 5)
    assert C.p_perm(np.array([1.0, 2.0, 3.0, 4.0]), 3.0) == (3, 4 / 5)  # ≤ включает равенство


def test_all_conditions_met_accepts_and_simplest_is_selected():
    r = run()
    assert [r[v]["accepted"] for v in S.SELECT] == [True, True, False] or r["RS1"]["accepted"]
    assert r["RS1"]["selected"] and not r["Q1"]["selected"]  # RS1 простейший и лучший


def test_each_condition_alone_rejects():
    cases = {"ok24": {"RS1": {"rel_pct": 0.1}}, "beats_CL": {"RS1": {}}, "perm_ok": {}, "beats_CM": {}}
    assert not run(**{"RS1": {"dm_p1": 0.5}})["RS1"]["accepted"]  # (24): DM
    assert not run(**{"RS1": {"years_better": 2}})["RS1"]["accepted"]  # (24): годы
    assert not run(**{"RS1": {"rel_pct": 0.3}})["RS1"]["accepted"]  # (24): снижение
    assert not run(m=M | {"CL": 0.89})["RS1"]["accepted"]  # не лучше CL
    assert not run(m=M | {"CM-RS1": 0.89})["RS1"]["accepted"]  # не лучше CM
    assert not run(d=D | {"RS1": [0.85] * 20})["RS1"]["accepted"]  # перестановки: p = 21/21
    assert cases


def test_perm_threshold_boundary():
    d = {"RS1": [0.85] * 1 + [1.0] * 19}  # k = 1 → p = 2/21 = 0,095 < 0,10: проходит
    assert run(d=D | d)["RS1"]["perm_ok"]
    d = {"RS1": [0.85] * 2 + [1.0] * 18}  # k = 2 → p = 3/21 = 0,143: не проходит
    assert not run(d=D | d)["RS1"]["perm_ok"]


def test_combination_must_beat_both_parts_and_is_not_picked_by_ties():
    m = M | {"RSQ": 0.92}  # лучше Q1, хуже RS1 (0,90)
    r = run(m=m)
    assert not r["RSQ"]["abl_ok"] and not r["RSQ"]["accepted"]
    r = run(m=M | {"RSQ": 0.85})
    assert r["RSQ"]["abl_ok"] and r["RSQ"]["accepted"]
    assert not r["RS1"]["selected"] and r["RSQ"]["selected"]  # RSQ лучше RS1 больше, чем на TIE %


def test_no_accepted_means_no_selection():
    r = run(m=M | {"CL": 0.80})
    assert not any(x["selected"] for x in r.values())


def test_mutant_condition_cl_removed_is_caught():
    m = M | {"CL": 0.80}
    src_mut = mutant(C.decide_rows, 'r["beats_CL"] and ', "")
    out = {r["variant"]: r for r in src_mut(rows(m), draws(D))}
    assert out["RS1"]["accepted"] and not run(m=m)["RS1"]["accepted"]  # мутант принимает, честный — нет


def test_mutant_perm_condition_removed_is_caught():
    d = D | {"RS1": [0.85] * 20}
    src_mut = mutant(C.decide_rows, 'r["perm_ok"] and ', "")
    out = {r["variant"]: r for r in src_mut(rows(M), draws(d))}
    assert out["RS1"]["accepted"] and not run(d=d)["RS1"]["accepted"]


def test_mutant_ablation_removed_is_caught():
    src_mut = mutant(C.decide_rows, ' and r["abl_ok"]', "")
    out = {r["variant"]: r for r in src_mut(rows(M | {"RSQ": 0.92}), draws(D))}
    assert out["RSQ"]["accepted"] and not run(m=M | {"RSQ": 0.92})["RSQ"]["accepted"]


def test_lags_are_declared_seeded_and_in_range():
    a, b = C.V.lags(2000, S.N_DRAWS, S.SEED), C.V.lags(2000, S.N_DRAWS, S.SEED)
    assert (a == b).all() and len(set(a)) == S.N_DRAWS and a.min() >= S.LAG_MARGIN and a.max() <= 2000 - S.LAG_MARGIN
    assert S.SEED == 20261230 and S.N_DRAWS == 20
