"""Р6-K8C: регистрация пар цикла 8 (`t4c8/reg.py`) — dry-run без записи, отказ до записи, повтор, PIN, N по своим строкам. Боевой реестр тесты не пишут."""
from __future__ import annotations

from pathlib import Path

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c8 import ladder as LD
from models_v2.gl3v.t4c8 import reg as RG


@pytest.fixture(autouse=True)
def no_real_registry_writes(monkeypatch):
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
def fake_inputs(monkeypatch):
    monkeypatch.setattr(RG, "params_sha", lambda: "p" * 64)
    monkeypatch.setattr(RG, "pin_check", lambda: None)


def rows(p):
    return reestr.read(p)


def test_dry_run_writes_nothing(tmp_path, fake_inputs):
    p = tmp_path / "r.csv"
    assert len(RG.register(p, dry=True)) == 36 and not p.exists()


def test_main_dry_run_flag_does_not_write(tmp_path, fake_inputs, monkeypatch):
    p = tmp_path / "r.csv"
    monkeypatch.setattr(reestr, "REESTR", p)
    monkeypatch.setattr(RG.reestr, "REESTR", p)
    seen = []
    monkeypatch.setattr(RG, "register", lambda dry=True, **k: seen.append(dry) or [])
    RG.main(["--dry-run"])
    RG.main(["--write"])
    assert seen == [True, False] and not p.exists()


def test_write_registers_all_pairs_before_any_result(tmp_path, fake_inputs):
    p = tmp_path / "r.csv"
    RG.register(p, dry=False)
    r = rows(p)
    assert len(r) == 36 and all(x["kind"] == "reg" and x["scope"] == "dev" and x["team"] == "T4" and x["cycle"] == "C8" for x in r)
    assert {h: sum(x["h"] == str(h) for x in r) for h in LD.HS} == {1: 14, 5: 11, 22: 11} and RG.n_own(p) == 36
    assert all(x["params_sha"] == "p" * 64 and x["code_sha"] == RG.code_sha() for x in r) and not any(x["kind"] == "res" for x in r)
    note = {x["id"]: x["note"] for x in r}
    for h in LD.HS:
        g = note[f"T4C8H{h}.G.r2"]
        assert "перерегистрация: code_sha изменён до счёта (гонка K8-2/K8-3, (118))" in g
        assert "диагностика, посчитано до регистрации (Р6-ARH8)" in g and "docs/otchety/gl3v/T4/C8/diag/d" in g and ".py" in g
    assert "мощность: M22, P22 — на грани; HK22 — заведомо недостаточна" in note["T4C8H22.M22.r2"]
    assert "роль main" in note["T4C8H1.HH.r2"] and "гибрид цикл 8" in note["T4C8H1.HH.r2"]
    assert all(x["id"].endswith(".r2") for x in r)


def test_repeat_is_refused_and_changes_nothing(tmp_path, fake_inputs):
    p = tmp_path / "r.csv"
    RG.register(p, dry=False)
    before = p.read_bytes()
    with pytest.raises(reestr.RegistryError, match="уже зарегистрирована"):
        RG.register(p, dry=False)
    with pytest.raises(reestr.RegistryError):
        RG.register(p, dry=False, pairs=[("T4C8H1.HH.r2", 1)])
    assert p.read_bytes() == before


def test_partial_overlap_refused_before_any_write(tmp_path, fake_inputs):
    p = tmp_path / "r.csv"
    RG.register(p, dry=False, pairs=[("T4C8H1.B0.r2", 1)])
    before = p.read_bytes()
    with pytest.raises(reestr.RegistryError):
        RG.register(p, dry=False)
    assert p.read_bytes() == before


def test_wrong_pin_refused_before_any_write(tmp_path, monkeypatch):
    p = tmp_path / "r.csv"
    monkeypatch.setattr(RG, "params_sha", lambda: "p" * 64)
    monkeypatch.setitem(RG.I8.PIN_UNITS, "T4C7H1.unit_h1_O.pkl", "0" * 64)
    with pytest.raises(RG.Refusal, match="PIN"):
        RG.register(p, dry=False)
    with pytest.raises(RG.Refusal, match="PIN"):
        RG.register(p, dry=True)
    assert not p.exists()


@pytest.mark.parametrize("pairs", [[("T4C8H1.XYZ.r2", 1)], [("T4C8H22.HH.r2", 22)], [("T4C8H5.ANC-L.r2", 1)], [("T4C8H1.K1.r2", 1)],
                                   [("T4C8H1.HH", 1)]])               # первая серия без суффикса не заявлена
def test_undeclared_refused_before_any_write(tmp_path, fake_inputs, pairs):
    p = tmp_path / "r.csv"
    with pytest.raises(RG.Refusal, match="не заявлено"):
        RG.register(p, dry=False, pairs=pairs)
    assert not p.exists()


def test_valid_plus_invalid_pair_writes_nothing(tmp_path, fake_inputs):
    p = tmp_path / "r.csv"
    with pytest.raises(RG.Refusal):
        RG.register(p, dry=False, pairs=[("T4C8H1.B0.r2", 1), ("T4C8H1.HH.r2", 1), ("T4C8H1.NOPE.r2", 1)])
    assert not p.exists()


def test_registration_after_a_result_is_refused(tmp_path, fake_inputs):
    p = tmp_path / "r.csv"
    RG.register(p, dry=False, pairs=[("T4C8H1.B0.r2", 1)])
    reestr.record("T4C8H1.B0.r2", 0.28, p, h=1)
    with pytest.raises(RG.Refusal, match="после счёта"):
        RG.register(p, dry=False, pairs=[("T4C8H1.HH.r2", 1)])
    assert len(rows(p)) == 2


def test_missing_inputs_refuse_before_any_write(tmp_path, monkeypatch):
    p = tmp_path / "r.csv"
    monkeypatch.setattr(RG, "pin_check", lambda: None)
    monkeypatch.setattr(RG, "inputs_of", lambda: [tmp_path / "нет_такого_файла.parquet"])
    with pytest.raises(RG.Refusal, match="регистрация невозможна"):
        RG.register(p, dry=False)
    assert not p.exists()


def test_n_counts_own_rows_only_not_the_tail_of_the_registry(tmp_path, fake_inputs):
    p = tmp_path / "r.csv"
    RG.register(p, dry=False)
    reestr.register("T4C7H1.B0", "T4", "C7", "dev", "a", "b", "", p, h=1)         # чужая строка в конце реестра
    assert RG.n_own(p) == 36 and len(rows(p)) == 37
    assert RG.n_own(tmp_path / "нет.csv") == 0


def test_n_counts_both_series_72(tmp_path, fake_inputs):
    p = tmp_path / "r.csv"
    for h in LD.HS:                                                            # первая серия (без суффикса), как в боевом реестре
        for i in LD.IDS[h]:
            reestr.register(LD.PREFIX[h] + i, "T4", "C8", "dev", "old", "old", "", p, h=h)
    assert RG.n_own(p) == 36
    RG.register(p, dry=False)                                                  # серия .r2 дописывается рядом, прежние строки целы
    assert RG.n_own(p) == 72 and len(rows(p)) == 72


def test_main_flags_refused_without_write(monkeypatch):
    calls = []
    monkeypatch.setattr(RG, "register", lambda dry=True, **k: calls.append(dry) or [])
    for bad in (["--chek"], ["--help"], ["--write", "--force"], ["--write", "--dry-run"], ["full"], ["1"], []):
        with pytest.raises(SystemExit):
            RG.main(bad)
    assert not calls
    RG.main(["--dry-run"])
    RG.main(["--write"])
    assert calls == [True, False]


def test_code_sha_covers_t4c8_t4c7_proc_r_and_rule(tmp_path, monkeypatch):
    names = {(p.parent.name, p.name) for p in RG.code_files()}
    assert {("t4c8", "ladder.py"), ("t4c8", "inputs.py"), ("t4c8", "anc2.py"), ("t4c7", "walk.py"), ("t4c7", "s_op.py")} <= names
    assert not any(n.startswith(("reg", "run", "rep")) for _, n in names)
    assert {p.name for p in RG.EXTRA} >= {"proc_r.py", "proc_r_loss.py", "rule.py"}
    d8, d7, ex = tmp_path / "t4c8", tmp_path / "t4c7", tmp_path / "rule.py"
    d8.mkdir(), d7.mkdir()
    for d in (d8, d7):
        (d / "walk.py").write_text("a = 1\n")
        (d / "reg.py").write_text("a = 1\n")
    ex.write_text("r = 1\n")
    monkeypatch.setattr(RG, "PKGS", (d8, d7))
    monkeypatch.setattr(RG, "EXTRA", (ex,))
    s0 = RG.code_sha()
    (d8 / "reg.py").write_text("a = 2\n")                       # reg не входит в хэш
    assert RG.code_sha() == s0
    for f in (d8 / "walk.py", d7 / "walk.py", ex):             # любой файл замыкания входит
        old = f.read_text()
        f.write_text(old + "# x\n")
        assert RG.code_sha() != s0
        f.write_text(old)
        assert RG.code_sha() == s0
