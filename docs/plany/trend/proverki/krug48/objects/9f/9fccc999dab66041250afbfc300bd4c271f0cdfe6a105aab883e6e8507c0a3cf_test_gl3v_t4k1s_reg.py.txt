"""Р8d-K1S: регистрация пар K1s до счёта — только во временном реестре; боевой реестр не трогается; строки закрытого K1 и K1s не смешиваются."""
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4k1 import ladder as LD0, reg as RG0
from models_v2.gl3v.t4k1s import ladder as LD, reg as RG, run as RUN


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


def test_ladder_30_pairs_9_11_10_and_unique():
    ps = LD.all_registered()
    assert len(ps) == len(set(ps)) == 30 == LD.n_pairs()
    assert {h: sum(1 for _, x in ps if x == h) for h in LD.HS} == {1: 9, 5: 11, 22: 10}
    assert all(i.startswith("T4K1SH") and not i.startswith("T4K1H") for i, _ in ps)


def test_dry_run_writes_nothing(tmp_path):
    p = tmp_path / "R.csv"
    assert len(RG.register(p, dry=True)) == 30 and not p.exists()


def test_write_registers_30_and_n_own_by_own_rows_and_disclosure_in_note(tmp_path):
    p = tmp_path / "R.csv"
    RG.register(p, dry=False)
    assert RG.n_own(p) == 30 and RG.check(p) == []
    rows = reestr.read(p)
    assert all("видел проверяющий VERIFY_K1" in r["note"] and r["scope"] == "dev" and r["kind"] == "reg" for r in rows)
    RUN.guard(p)


def test_second_registration_refused_and_nothing_written(tmp_path):
    p = tmp_path / "R.csv"
    RG.register(p, dry=False)
    before = p.read_bytes()
    with pytest.raises(reestr.RegistryError):
        RG.register(p, dry=False)
    assert p.read_bytes() == before


def test_registration_after_result_refused(tmp_path):
    p = tmp_path / "R.csv"
    RG.register(p, dry=False, pairs=[("T4K1SH1.K1", 1)])
    reestr.record("T4K1SH1.K1", 0.25, p, h=1)
    with pytest.raises(RG.Refusal):
        RG.register(p, dry=False, pairs=[("T4K1SH5.K1", 5)])
    assert RG.n_own(p) == 1


def test_undeclared_and_duplicate_pairs_refused_before_write(tmp_path):
    p = tmp_path / "R.csv"
    with pytest.raises(RG.Refusal):
        RG.register(p, dry=False, pairs=[("T4K1SH1.K1", 1), ("T4K1SH1.ZZ", 1)])
    with pytest.raises(RG.Refusal):
        RG.register(p, dry=False, pairs=[("T4K1SH1.K1", 1), ("T4K1SH1.K1", 1)])
    assert not p.exists()


def test_n_independent_of_closed_k1_rows_and_k1_rows_independent_of_k1s(tmp_path):
    p = tmp_path / "R.csv"
    RG0.register(p, dry=False)
    assert RG0.n_own(p) == 33 and RG.n_own(p) == 0                                  # строки закрытого K1 не считаются в N K1s
    RG.register(p, dry=False)
    assert RG.n_own(p) == 30 and RG0.n_own(p) == 33                                 # и наоборот: старый N и сторож K1 не краснеют от K1s
    from models_v2.gl3v.t4k1 import run as RUN0
    RUN0.guard(p)


def test_mutation_old_prefix_would_mix_rows(tmp_path):
    p = tmp_path / "R.csv"
    RG.register(p, dry=False)
    assert sum(1 for r in reestr.read(p) if r["id"].startswith("T4K1")) == 30       # префикс «T4K1» поймал бы K1s: потому у закрытого K1 «T4K1H»
    assert RG0.PREFIX == "T4K1H" and RG0.n_own(p) == 0


def test_check_catches_missing_and_foreign_pair(tmp_path):
    p = tmp_path / "R.csv"
    RG.register(p, dry=False, pairs=LD.all_registered()[:-1])
    assert any("нет" in b for b in RG.check(p))
    reestr.register("T4K1SH1.ZZ", "T4", "K1S", "dev", "a", "b", h=1, path=p)
    assert any("лишнее" in b for b in RG.check(p))


def test_check_independent_of_other_cycles_rows(tmp_path):
    p = tmp_path / "R.csv"
    RG.register(p, dry=False)
    reestr.register("T4CALH1.G.X", "T4", "CAL", "dev", "a", "b", h=1, path=p)
    assert RG.check(p) == []


@pytest.mark.parametrize("arg", [["--help"], ["--write", "--dry-run"], ["--chek"], ["x"], []])
def test_unknown_or_conflicting_flag_refuses(arg):
    with pytest.raises(SystemExit):
        RG.main(arg)
