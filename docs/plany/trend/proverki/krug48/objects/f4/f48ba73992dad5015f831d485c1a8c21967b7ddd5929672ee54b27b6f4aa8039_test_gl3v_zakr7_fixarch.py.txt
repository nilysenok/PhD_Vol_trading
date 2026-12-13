"""Ж-312/класс № 178/223 (в): закрытые циклы C4/C5 гибрида сверяются с реестром по FIX своего выпуска, не по живому (R7 переиздал FIX)."""
from __future__ import annotations

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c2 import chan as C2
from models_v2.gl3v.t4c4 import chan as CH0, fixarch as FA, reg as R4, run as RUN4
from models_v2.gl3v.t4c5 import reg as R5, run as RUN5, ladder as LD5

ARH = C2.ROOT / "docs/otchety/gl3v/FIX/arhiv"


def _reg(cycle, scope="dev"):
    return [r for r in reestr.read(reestr.REESTR) if r["kind"] == "reg" and r["cycle"] == cycle and r["scope"] == scope]


@pytest.mark.parametrize("h", [1, 5, 22])
def test_snapshot_equals_archive_of_registration_release(h):
    assert FA.fix_path(h).read_bytes() == (ARH / f"FIX_h{h}_{FA.FIX_COMMIT}.json").read_bytes()
    assert FA.fix_path(h).name == f"FIX_h{h}.json"


def test_c4_params_and_code_sha_equal_registered_rows():
    rows = _reg("C4")
    assert {r["params_sha"] for r in rows} == {R4.params_sha()} and {r["code_sha"] for r in rows} == {R4.code_sha()}
    k = _reg("C4", "full")
    assert {r["params_sha"] for r in k} == {R4.params_sha((1,))}


def test_c5_params_and_code_sha_equal_registered_rows():
    rows = _reg("C5")
    assert {r["params_sha"] for r in rows} == {R5.params_sha()} and {r["code_sha"] for r in rows} == {R5.code_sha()}


@pytest.mark.parametrize("h", [1, 5, 22])
def test_real_gates_pass_on_real_registry(h):
    RUN4.gate(h)
    RUN5.gate(h)


def test_check_versions_on_release_fix_declared_channels():
    for h in (1, 5, 22):
        FA.check_versions(h)


def test_mutation_live_fix_in_params_sha_is_caught(monkeypatch):
    """Мутант: FIX читается живым — params_sha расходится с реестром (R7 изменил живой FIX)."""
    monkeypatch.setattr(FA, "fix_path", lambda h: CH0.fix_path(h))
    live = R4.params_sha()
    assert live != _reg("C4")[0]["params_sha"], "живой FIX совпал с выпуском регистрации — мутант неразличим"
