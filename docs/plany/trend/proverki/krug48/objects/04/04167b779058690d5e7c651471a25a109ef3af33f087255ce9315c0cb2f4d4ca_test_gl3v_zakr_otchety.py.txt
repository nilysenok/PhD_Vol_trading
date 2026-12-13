"""Р1-D (а): `--check` закрытых отчётов T1 цикла 1, T1 цикла 2 и T3 цикла 2 не краснеет от будущих строк реестра (№ 178 / 215).

Реестр — копия боевого в tmp (боевой не пишется). Будущая строка: full того же цикла (следующая волна), новый цикл,
reg без res другого пакета. Контроль мутации: новая пара закрытого цикла на dev обязана менять отчёт."""
from __future__ import annotations

import shutil
import types

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t1 import report as t1r
from models_v2.gl3v.t1c2 import c2_report as t1c2
from models_v2.gl3v.t3 import c2report as t3c2

SHA = "c" * 64


@pytest.fixture
def reg(tmp_path):
    p = tmp_path / "REESTR.csv"
    shutil.copy(reestr.REESTR, p)
    return p


def _patch(monkeypatch, mod, p):
    monkeypatch.setattr(mod, "reestr", types.SimpleNamespace(read=lambda: reestr.read(p), n_program=lambda: reestr.n_program(p)))


def _add(p, id, team, cycle, scope, h=1):
    reestr.register(id, team, cycle, scope, SHA, SHA, h=h, path=p)


FUTURE_T1 = [("T1-FULL-K3c-r2", "T1", "1", "full"), ("T1-C2-FULL-X", "T1", "2", "full"),
             ("T1-C3-X", "T1", "3", "dev"), ("T2-X", "T2", "1", "dev")]


@pytest.mark.parametrize("row", FUTURE_T1, ids=lambda r: f"{r[1]}-c{r[2]}-{r[3]}")
def test_t1_report_independent_of_future_registry_rows(reg, monkeypatch, row):
    _patch(monkeypatch, t1r, reg)
    before = t1r.build()
    _add(reg, *row)
    assert t1r.build() == before, f"`t1.report --check` покраснел от строки {row}"


@pytest.mark.parametrize("row", [("T1-C2-FULL-X", "T1", "2", "full"), ("T1-C3-X", "T1", "3", "dev"),
                                 ("T1-FULL-K3c-r2", "T1", "1", "full")], ids=lambda r: f"{r[1]}-c{r[2]}-{r[3]}")
def test_t1c2_report_independent_of_future_registry_rows(reg, monkeypatch, row):
    _patch(monkeypatch, t1c2, reg)
    before = t1c2.build()
    _add(reg, *row)
    assert t1c2.build() == before, f"`t1c2.c2_report --check` покраснел от строки {row}"


@pytest.mark.parametrize("row", [("T3c2.FULL.F2", "T3", "2", "full"), ("T3c2.NEW", "T3", "3", "dev")], ids=lambda r: r[0])
def test_t3_report_independent_of_future_registry_rows(reg, monkeypatch, row):
    _patch(monkeypatch, t3c2, reg)
    before = t3c2.registry()
    _add(reg, *row)
    assert t3c2.registry() == before, f"`t3.c2report --check` покраснел от строки {row}"


# контроль мутации «фильтр отброшен в другую сторону»: новая пара закрытого цикла на dev обязана менять счётчик
def test_t1_report_counts_own_cycle_dev_pair(reg, monkeypatch):
    _patch(monkeypatch, t1r, reg)
    before = t1r.build()
    _add(reg, "T1-C1-Z9", "T1", "1", "dev")
    assert t1r.build() != before


def test_t1c2_report_counts_own_cycle_dev_pair(reg, monkeypatch):
    _patch(monkeypatch, t1c2, reg)
    before = t1c2.build()
    _add(reg, "T1-C2-Z9", "T1", "2", "dev")
    assert t1c2.build() != before


def test_t3_report_counts_own_cycle_dev_pair(reg, monkeypatch):
    _patch(monkeypatch, t3c2, reg)
    before = t3c2.registry()
    _add(reg, "T3c2.Z9", "T3", "2", "dev")
    assert t3c2.registry() != before
