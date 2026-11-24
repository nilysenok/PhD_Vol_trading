"""AB, Т-Б (не автор): результат `dab_syn` не зависит от числа процессов (`evaluate_many`, CARD разд. 8 / GATES_KB G4). Всегда: порядок результатов = порядок задач при 1 и 2 процессах (задачи с отказом сторожа —
без расчёта, но через настоящий `ProcessPoolExecutor`), перестановка задач переставляет результаты, число процессов ограничено 6. `DAB_SLOW=1`: две реальные реализации (w0 и wab, seeds 49940, 49941) на 1 и 2 процессах — побитно равны
по q, q_μ, оценкам, оракулам. Мутант (серийная ветка идёт в обратном порядке) ловится. Seeds только 49900…49999."""
from __future__ import annotations

import os

import numpy as np
import pytest

import s18_dab_syn_helpers as S
from models_v2.s18 import dab_syn as SY

guard = S.guard
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")
SLOW = pytest.mark.skipif(os.environ.get("DAB_SLOW") != "1", reason="реальные реализации на 1 и 2 процессах (≈ 2–3 мин); DAB_SLOW=1")
TASKS = [("w0", 50100, False, False), ("wab", 50150, False, False), ("wa", 50199, False, False)]      # сторож: отказ без расчёта; seeds допуска здесь не генерируются


def scen_order(M) -> None:
    r1 = M.evaluate_many(TASKS, 1)
    assert [r["seed"] for r in r1] == [t[1] for t in TASKS] and all("error" in r for r in r1)
    rev = M.evaluate_many(TASKS[::-1], 1)
    assert [r["seed"] for r in rev] == [t[1] for t in TASKS[::-1]] and rev == r1[::-1], "перестановка задач переставляет результаты"


def test_order_serial_and_pool_equal_and_permutation_equivariant():
    scen_order(SY)
    assert SY.evaluate_many(TASKS, 2) == SY.evaluate_many(TASKS, 1), "результаты на 2 процессах ≠ на 1"
    assert SY.evaluate_many(TASKS[::-1], 3) == SY.evaluate_many(TASKS, 1)[::-1]
    assert SY.evaluate_many([], 4) == [] and SY.evaluate_many(TASKS[:1], 4) == SY.evaluate_many(TASKS[:1], 1)


def test_serial_branch_reversal_mutant_caught():
    S.caught(scen_order, [("        return [work(t) for t in tasks]", "        return [work(t) for t in tasks][::-1]")], "procs_reverse")


def test_pool_size_capped_at_six(monkeypatch):
    seen = []

    class Fake:
        def __init__(self, max_workers):
            seen.append(max_workers)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def map(self, f, tasks, chunksize=1):
            return map(f, tasks)
    monkeypatch.setattr(SY, "ProcessPoolExecutor", Fake)
    SY.evaluate_many(TASKS * 5, 64)
    SY.evaluate_many(TASKS, 64)
    assert seen == [6, 3]


def _strip(r: dict) -> dict:
    return {k: v for k, v in r.items() if k != "sec"}


def _same(a, b) -> bool:
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray):
        return a.tobytes() == b.tobytes()
    return a == b


@SLOW
def test_real_realizations_same_on_one_and_two_processes():
    tasks = [("w0", 49940, False, False), ("wab", 49941, False, False)]
    r1, r2 = SY.evaluate_many(tasks, 1), SY.evaluate_many(tasks, 2)
    assert all("error" not in r for r in r1 + r2)
    for a, b in zip(r1, r2):
        assert _same(_strip(a), _strip(b)), "реализация %s %d зависит от числа процессов" % (a["kind"], a["seed"])
    assert r1[1]["x_Oa"] == r2[1]["x_Oa"] and r1[1]["q_Ob"] == r2[1]["q_Ob"]
