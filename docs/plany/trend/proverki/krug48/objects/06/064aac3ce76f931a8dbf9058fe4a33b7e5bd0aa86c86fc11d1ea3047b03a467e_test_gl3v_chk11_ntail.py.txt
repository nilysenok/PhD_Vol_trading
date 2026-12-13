"""Р7-CHK11 (классы № 178/215): «N программы на момент регистрации» C11 не зависит от будущих строк реестра, в том числе строк с префиксом Б или В2.

Прежняя граница — последняя строка с любым из трёх префиксов цикла (`RG.PREFIXES`): новая строка `T4C11B.*` или `T4C11V2H22.*` после регистрации сдвигала N на число чужих строк между ними.
Граница — последняя из ОБЪЯВЛЕННЫХ пар цикла (`ladder11.all_pairs`). Реестр — в tmp_path; боевой не пишется."""
from __future__ import annotations

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c11v import ladder11 as LD, reg11 as RG, rep11 as RP, repg11 as RPG
from tests.gl3v_t4c9_helpers import no_real_registry_writes  # noqa: F401

pytestmark = pytest.mark.usefixtures("no_real_registry_writes")


def _old_n_program(path):
    """Прежнее определение (мутант): граница — последняя строка регистрации с любым префиксом цикла."""
    rows = reestr.read(path)
    last = max(i for i, r in enumerate(rows) if r["kind"] == "reg" and r["id"].startswith(RG.PREFIXES))
    upto = {(r["id"], r.get("h")) for r in rows[: last + 1] if r["kind"] == "reg" and r["scope"] in reestr.COUNTED_SCOPES}
    return len(upto) + reestr.n_prior()


def _registered(tmp_path):
    path = tmp_path / "REESTR.csv"
    RG.register(path, dry=False)
    return path


def _foreign_tail(path, n=3):
    """Чужие строки после регистрации: у двух — префикс Б и В2 (не объявленные пары), одна — другой цикл."""
    reestr.register("T4C11B.Z1", "T4", "C11", "dev", "c", "p", "", path, h=5)
    reestr.register("T4C11V2H22.Z2", "T4", "C11", "dev", "c", "p", "", path, h=22)
    reestr.register("T9X.P", "T9", "C2", "dev", "c", "p", "", path, h=5)
    reestr.register("T4C11V1H22.Z3", "T4", "C11", "full", "c", "p", "", path, h=22)


def test_n_program_has_declared_value_and_future_rows_do_not_change_it(tmp_path):
    path = _registered(tmp_path)
    base = RP.n_program(path)
    assert base == len(LD.all_pairs()) + reestr.n_prior() == RPG.n_program(path)
    _foreign_tail(path)
    assert RP.n_program(path) == base == RPG.n_program(path)                          # будущие строки (Б, В2, чужой цикл, full) N не меняют


def test_n_cycle_v1_is_independent_of_future_rows_of_other_groups(tmp_path):
    path = _registered(tmp_path)
    a = RP.n_cycle(path)
    _foreign_tail(path)
    assert RP.n_cycle(path) == a and a["всего"] == 12 and a["N"] == 10 and a["программа"] == RP.n_program(path)


def test_mutation_old_prefix_boundary_is_shifted_by_future_rows(tmp_path):
    """Мутант: прежнее определение границы по префиксу — после чужих строк Б/В2 даёт другое N; новое — то же (тест мутанта ловит расхождение)."""
    path = _registered(tmp_path)
    before = _old_n_program(path)
    assert before == RP.n_program(path)
    _foreign_tail(path)
    assert _old_n_program(path) != before and RP.n_program(path) == before


@pytest.mark.parametrize("mod_name, prefix", [("rep9", "T4C9"), ("rep10", "T4C10"), ("rep11a", "T4C11A")])
def test_other_cycles_n_cycle_ignores_later_rows_of_other_cycles_and_full_pairs(tmp_path, mod_name, prefix):
    import importlib
    mod = importlib.import_module({"rep9": "models_v2.gl3v.t4c9.rep9", "rep10": "models_v2.gl3v.t4c10.rep10", "rep11a": "models_v2.gl3v.t4c11a.rep11a"}[mod_name])
    path = tmp_path / "REESTR.csv"
    for i in ("B0", "X1", "G"):
        reestr.register(f"{prefix}H1.{i}", "T4", "C", "dev", "c", "p", "", path, h=1)
    a = mod.n_cycle(path)
    reestr.register("T4C11B.Z1", "T4", "C11", "dev", "c", "p", "", path, h=5)
    reestr.register("T9X.P", "T9", "C2", "dev", "c", "p", "", path, h=5)
    reestr.register(f"{prefix}H1.F.full", "T4", "C", "full", "c", "p", "", path, h=1)
    assert mod.n_cycle(path) == a and a["всего"] == 3


def test_not_registered_cycle_refuses(tmp_path):
    path = tmp_path / "REESTR.csv"
    reestr.register("T9X.P", "T9", "C2", "dev", "c", "p", "", path, h=5)
    with pytest.raises(ValueError):
        RP.n_program(path)
