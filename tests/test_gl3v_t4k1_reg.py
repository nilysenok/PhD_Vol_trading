"""Р8-K1: регистрация до счёта — только во временном реестре; боевой реестр не трогается."""
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4k1 import ladder as LD, reg as RG, run as RUN


@pytest.fixture(autouse=True)
def no_real_registry_writes(monkeypatch):
    real = reestr.REESTR
    orig_reg, orig_rec = reestr.register, reestr.record

    def guard_reg(*a, **k):
        assert (k.get("path") or (a[7] if len(a) > 7 else real)) != real, "тест пишет в боевой реестр"
        return orig_reg(*a, **k)

    def guard_rec(*a, **k):
        assert (k.get("path") or (a[2] if len(a) > 2 else real)) != real, "тест пишет в боевой реестр"
        return orig_rec(*a, **k)
    monkeypatch.setattr(reestr, "register", guard_reg)
    monkeypatch.setattr(reestr, "record", guard_rec)


def test_dry_run_writes_nothing(tmp_path):
    p = tmp_path / "R.csv"
    assert len(RG.register(p, dry=True)) == 33 and not p.exists()


def test_write_registers_33_and_n_own_by_own_rows(tmp_path):
    p = tmp_path / "R.csv"
    RG.register(p, dry=False)
    assert RG.n_own(p) == 33 and {h: sum(1 for i, x in RG.own_pairs(p) if x == str(h)) for h in LD.HS} == {1: 10, 5: 12, 22: 11}
    RUN.guard(p)


def test_second_registration_refused(tmp_path):
    p = tmp_path / "R.csv"
    RG.register(p, dry=False)
    with pytest.raises(reestr.RegistryError):
        RG.register(p, dry=False)


def test_registration_after_result_refused(tmp_path):
    p = tmp_path / "R.csv"
    RG.register(p, dry=False, pairs=[("T4K1H1.K1", 1)])
    reestr.record("T4K1H1.K1", 0.25, p, h=1)
    with pytest.raises(RG.Refusal):
        RG.register(p, dry=False, pairs=[("T4K1H5.K1", 5)])
    assert RG.n_own(p) == 1


def test_undeclared_and_duplicate_pairs_refused_before_write(tmp_path):
    p = tmp_path / "R.csv"
    with pytest.raises(RG.Refusal):
        RG.register(p, dry=False, pairs=[("T4K1H1.K1", 1), ("T4K1H1.ZZ", 1)])
    with pytest.raises(RG.Refusal):
        RG.register(p, dry=False, pairs=[("T4K1H1.K1", 1), ("T4K1H1.K1", 1)])
    assert not p.exists()


def test_unknown_flag_and_argument_refuse_without_write():
    for a in (["--help"], ["--chek"], [], ["--write", "--dry-run"], ["--write", "x"]):
        with pytest.raises(SystemExit):
            RG.main(a)


def test_run_guard_refuses_incomplete_registration(tmp_path):
    p = tmp_path / "R.csv"
    RG.register(p, dry=False, pairs=[("T4K1H1.K1", 1)])
    with pytest.raises(RUN.Refusal):
        RUN.guard(p)


def test_run_unknown_flag_refused():
    for a in (["--help"], [], ["--dev", "--full"]):
        with pytest.raises(SystemExit):
            RUN.main(a)


def test_n_own_ignores_other_cycles_rows(tmp_path):
    p = tmp_path / "R.csv"
    reestr.register("T4C12H1.X", "T4", "C12", "dev", "a", "b", "", p, h=1)
    RG.register(p, dry=False, pairs=[("T4K1H1.K1", 1)])
    assert RG.n_own(p) == 1
