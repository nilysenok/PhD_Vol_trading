"""Р5-C7E: регистрация пар цикла 7 (`t4c7/reg.py`) — до счёта, отказ до записи, N по своим строкам. Боевой реестр тесты не пишут."""
from __future__ import annotations

from pathlib import Path

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c7 import ladder as LD
from models_v2.gl3v.t4c7 import reg as RG


@pytest.fixture(autouse=True)
def no_real_registry_writes(monkeypatch):
    """Боевой реестр тестами не пишется: запись на путь `REESTR.csv` (в том числе путь по умолчанию) — отказ."""
    real, rec = reestr.register, reestr.record

    def guard(fn, pos):
        def wrapped(*a, **k):
            path = k.get("path", a[pos] if len(a) > pos else reestr.REESTR)
            if Path(path).resolve() == Path(reestr.REESTR).resolve():
                raise AssertionError("тест пишет в боевой реестр")
            return fn(*a, **k)
        return wrapped

    monkeypatch.setattr(reestr, "register", guard(real, 7))
    monkeypatch.setattr(reestr, "record", guard(rec, 2))


@pytest.fixture
def fake_sha(monkeypatch):
    monkeypatch.setattr(RG, "params_sha", lambda: "p" * 64)


def rows(p):
    return reestr.read(p)


def test_guard_refuses_the_real_registry_and_allows_tmp(tmp_path):
    with pytest.raises(AssertionError, match="боевой реестр"):
        reestr.register("X", "T4", "C7", "dev", "a", "b", "", reestr.REESTR, h=1)
    with pytest.raises(AssertionError, match="боевой реестр"):
        reestr.register("X", "T4", "C7", "dev", "a", "b", h=1)
    reestr.register("X", "T4", "C7", "dev", "a", "b", "", tmp_path / "r.csv", h=1)
    assert len(rows(tmp_path / "r.csv")) == 1


def test_dry_run_writes_nothing(tmp_path, fake_sha):
    p = tmp_path / "r.csv"
    assert len(RG.register(p, dry=True)) == 47 and not p.exists()


def test_write_registers_all_pairs_before_any_result(tmp_path, fake_sha):
    p = tmp_path / "r.csv"
    RG.register(p, dry=False)
    r = rows(p)
    assert len(r) == 47 and all(x["kind"] == "reg" and x["scope"] == "dev" and x["team"] == "T4" and x["cycle"] == "C7" for x in r)
    assert {h: sum(x["h"] == str(h) for x in r) for h in LD.HS} == {1: 18, 5: 17, 22: 12} and RG.n_own(p) == 47
    assert all(x["params_sha"] == "p" * 64 and x["code_sha"] == RG.code_sha() for x in r) and not any(x["kind"] == "res" for x in r)
    note = {x["id"]: x["note"] for x in r}
    assert "(108)" in note["T4C7H22.ANC"] and "заведомо недостаточна" in note["T4C7H22.F"] and note["T4C7H1.ANC"].startswith("гибрид цикл 7")
    assert "T4C7H1.K1" not in note and "T4C7H1.K1p" not in note


def test_repeat_is_refused_and_changes_nothing(tmp_path, fake_sha):
    p = tmp_path / "r.csv"
    RG.register(p, dry=False)
    before = p.read_bytes()
    with pytest.raises(reestr.RegistryError, match="уже зарегистрирована"):
        RG.register(p, dry=False)
    with pytest.raises(reestr.RegistryError):
        RG.register(p, dry=False, pairs=[("T4C7H1.ANC", 1)])
    assert p.read_bytes() == before


@pytest.mark.parametrize("pairs,text", [([("T4C7H1.XYZ", 1)], "не заявлено"), ([("T4C7H22.GBM", 22)], "не заявлено"), ([("T4C7H5.ANC", 1)], "не заявлено"),
                                        ([("T4C7H1.K1", 1)], "отложено"), ([("T4C7H5.K1p", 5), ("T4C7H1.ANC", 1)], "отложено")])
def test_undeclared_or_deferred_refused_before_any_write(tmp_path, fake_sha, pairs, text):
    p = tmp_path / "r.csv"
    with pytest.raises(RG.Refusal, match=text):
        RG.register(p, dry=False, pairs=pairs)
    assert not p.exists()


def test_valid_plus_invalid_pair_writes_nothing(tmp_path, fake_sha):
    p = tmp_path / "r.csv"
    with pytest.raises(RG.Refusal):
        RG.register(p, dry=False, pairs=[("T4C7H1.ANC", 1), ("T4C7H1.LIN", 1), ("T4C7H1.NOPE", 1)])
    assert not p.exists()


def test_registration_after_a_result_is_refused(tmp_path, fake_sha):
    p = tmp_path / "r.csv"
    RG.register(p, dry=False, pairs=[("T4C7H1.B0", 1)])
    reestr.record("T4C7H1.B0", 0.28, p, h=1)
    with pytest.raises(RG.Refusal, match="после счёта"):
        RG.register(p, dry=False, pairs=[("T4C7H1.ANC", 1)])
    assert len(rows(p)) == 2


def test_missing_inputs_refuse_before_any_write(tmp_path, monkeypatch):
    p = tmp_path / "r.csv"
    monkeypatch.setattr(RG, "inputs_of", lambda: [tmp_path / "нет_такого_файла.parquet"])
    with pytest.raises(RG.Refusal, match="регистрация невозможна"):
        RG.register(p, dry=False)
    assert not p.exists()


def test_n_counts_own_rows_only_not_the_tail_of_the_registry(tmp_path, fake_sha):
    p = tmp_path / "r.csv"
    RG.register(p, dry=False)
    reestr.register("T4C6H1.B0", "T4", "C6", "dev", "a", "b", "", p, h=1)         # чужая строка в конце реестра
    reestr.register("T4C8H1.B0", "T4", "C8", "dev", "a", "b", "", p, h=1)
    assert RG.n_own(p) == 47 and len(rows(p)) == 49
    assert RG.n_own(tmp_path / "нет.csv") == 0


def test_main_flags(monkeypatch):
    calls = []
    monkeypatch.setattr(RG, "register", lambda dry=True, **k: calls.append(dry) or [])
    for bad in (["--chek"], ["--help"], ["--write", "--force"], ["full"], ["1"]):
        with pytest.raises(SystemExit):
            RG.main(bad)
    assert not calls
    RG.main([])
    RG.main(["--write"])
    assert calls == [True, False]


def test_code_sha_covers_package_proc_r_and_rule(tmp_path, monkeypatch):
    names = {p.name for p in RG.code_files()}
    assert {"walk.py", "ladder.py", "lin.py", "gbm.py", "s_op.py"} <= names and not {"reg.py", "run.py"} & names and not any(n.startswith("rep") for n in names)
    assert {p.name for p in RG.EXTRA} >= {"proc_r.py", "proc_r_loss.py", "rule.py"}
    pkg, ex = tmp_path / "pkg", tmp_path / "rule.py"
    pkg.mkdir()
    for n in ("walk.py", "reg.py", "rep_x.py"):
        (pkg / n).write_text("a = 1\n")
    ex.write_text("r = 1\n")
    monkeypatch.setattr(RG, "PKG", pkg)
    monkeypatch.setattr(RG, "EXTRA", (ex,))
    base = RG.code_sha()
    (pkg / "reg.py").write_text("a = 2\n")
    (pkg / "rep_x.py").write_text("a = 2\n")
    assert RG.code_sha() == base                                                  # reg, run, rep* в хэш не входят
    (pkg / "walk.py").write_text("a = 2\n")
    changed = RG.code_sha()
    ex.write_text("r = 2\n")
    assert changed != base and RG.code_sha() != changed                           # правка модуля пакета и правка rule.py меняют хэш
