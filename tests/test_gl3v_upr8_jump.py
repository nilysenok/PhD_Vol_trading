"""UPR8 G8 (Ж-323): HAR-J сохраняет компоненту скачков; версия без неё допустима только как контроль и не может быть кандидатом. Мутант: снятый запрет."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from models_v2.gl3v.upr8 import harj, lad, spec as S


def gate_refuses() -> bool:
    """Запрет работает: HAR-RV (jump = False) как кандидат отклоняется до расчёта."""
    try:
        harj.series_of(replace(S.BASE["HJ5"], jump=False), "dev")
    except (harj.JumpRefused, AssertionError):  # первая линия — `need_jump`, вторая — утверждение о столбце скачка в `forecast`
        return True
    return False


def test_gate_refuses_harrv_candidate():
    assert gate_refuses()


def test_mutation_first_line_removed_second_line_still_refuses(monkeypatch):
    monkeypatch.setattr(harj, "need_jump", lambda sp, control=False: None)
    assert gate_refuses()


def test_mutation_candidate_with_jump_off_in_cand_table_is_caught(monkeypatch):
    """Мутант: ступень таблицы CAND выключает скачок (`jump: False`) — построитель кандидата это обязан видеть."""
    monkeypatch.setitem(S.CAND["HJ5"], "N2", ("RV", "мутант", {"rv": "wm", "jump": False}))
    assert lad.merged("HJ5", ["N2"]).jump is False  # мутация действует
    assert gate_refuses_spec(lad.merged("HJ5", ["N2"]))


def gate_refuses_spec(sp) -> bool:
    try:
        harj.series_of(sp, "dev")
    except (harj.JumpRefused, AssertionError):
        return True
    return False


def test_control_without_jump_runs_and_differs_from_candidate():
    ctl = harj.series_of(replace(S.BASE["HJ5"], jump=False), "dev", control=True)
    base = harj.series_of(S.BASE["HJ5"], "dev")
    assert np.isfinite(ctl["f"]).all() and len(ctl) == len(base) and not np.array_equal(ctl["f"].to_numpy(), base["f"].to_numpy())


@pytest.mark.parametrize("cell", ["HJ5", "HJ22"])
def test_every_candidate_spec_keeps_jump(cell):
    for k in S.CAND[cell]:
        assert lad.merged(cell, [k]).jump is True
    for k in S.CAND[cell]:
        assert harj.x_of(harj.panel("dev"), lad.merged(cell, [k]))[2][-1] == "J"


def test_base_specs_keep_jump():
    assert all(S.BASE[c].jump for c in ("HJ1", "HJ5", "HJ22"))
