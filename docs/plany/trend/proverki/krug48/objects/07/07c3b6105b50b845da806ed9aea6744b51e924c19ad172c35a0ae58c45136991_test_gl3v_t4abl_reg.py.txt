"""Р8-ABL: сторож регистрации и регистрация до счёта (временный реестр; боевой не трогается, класс № 222 г)."""
from __future__ import annotations

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4abl import ladder as LD, reg as RG, run as RN


def _register(path, h=22, code="c", params="p"):
    for i in LD.registered(h):
        reestr.register(i, "T4", "ABL", "dev", code, params, "t", path, h=h)


def test_guard_refuses_unregistered_and_passes_registered(tmp_path):
    p = tmp_path / "reestr.csv"
    with pytest.raises(RN.NotRegistered, match="не зарегистрировано"):
        RN.guard(22, p, ("c", "p"), tmp_path, pin=False)
    _register(p)
    RN.guard(22, p, ("c", "p"), tmp_path, pin=False)


def test_guard_refuses_changed_sha_and_existing_results(tmp_path):
    p = tmp_path / "reestr.csv"
    _register(p)
    with pytest.raises(RN.NotRegistered, match="sha"):
        RN.guard(22, p, ("c2", "p"), tmp_path, pin=False)                              # мутант: код изменён после регистрации
    reestr.record(LD.pid(22, "X_P5"), 0.5, p, h=22)
    with pytest.raises(RN.NotRegistered, match="уже записаны"):
        RN.guard(22, p, ("c", "p"), tmp_path, pin=False)


def test_register_refuses_after_results_and_duplicates(tmp_path):
    p = tmp_path / "reestr.csv"
    RG._check(LD.all_registered("dev"), "dev", p) if p.exists() else None
    _register(p)
    with pytest.raises(reestr.RegistryError):
        RG._check([(LD.pid(22, "X_P5"), 22)], "dev", p)
    reestr.record(LD.pid(22, "X_P5"), 0.5, p, h=22)
    with pytest.raises(RG.Refusal, match="после счёта"):
        RG._check([(LD.pid(5, "X_HH"), 5)], "dev", p)


def test_n_own_excludes_base(tmp_path):
    p = tmp_path / "reestr.csv"
    _register(p)
    assert RG.n_own(p) == len(LD.registered(22)) - 1


def test_cli_unknown_flags_refuse_without_write():
    for a in (["--help"], ["--writ"], ["--h", "7"], []):
        with pytest.raises(SystemExit):
            RN.parse(a)
    with pytest.raises(SystemExit):
        RG.main(["--help"])
