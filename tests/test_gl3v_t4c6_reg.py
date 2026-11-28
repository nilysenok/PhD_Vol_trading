"""Р5-T4C6R: лестница и регистрация цикла 6 до счёта — сухой прогон, одна запись, отказы до записи (K1, незаявленное, повтор, неизвестный флаг), покрытие sha. Боевой реестр не трогается."""
import shutil
from pathlib import Path

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c6 import ladder as LD
from models_v2.gl3v.t4c6 import reg as REG

REAL = reestr.REESTR


@pytest.fixture(autouse=True)
def no_real_registry_writes(monkeypatch):
    """Запись в боевой реестр из любого пути теста — отказ (образец `test_gl3v_t1s2_rule.py`); запись во временный файл разрешена."""
    reg0, rec0 = reestr.register, reestr.record

    def guard(fn, pos):
        def inner(*a, **k):
            p = k.get("path", a[pos] if len(a) > pos else REAL)
            if Path(p) == REAL:
                raise AssertionError("тест пишет в боевой реестр")
            return fn(*a, **k)
        return inner

    monkeypatch.setattr(reestr, "register", guard(reg0, 7))
    monkeypatch.setattr(reestr, "record", guard(rec0, 2))


def _rows(p):
    return [r for r in reestr.read(p) if r["kind"] == "reg"]


def test_ladder_counts_and_order():
    assert [len(LD.ids(h)) for h in LD.HS] == [11, 14, 11]
    assert LD.ids(5)[:8] == ["B0", "RB", "RBlin", "RBp", "AG", "AG0", "AGp", "F"]
    assert LD.ids(22)[:6] == ["B0", "ZY", "ZYpool", "CL", "SB", "SBp"]
    assert len(set(LD.all_registered())) == 36 and all(i.startswith(f"T4C6H{h}.") for i, h in LD.all_registered())


def test_ladder_controls_inputs_and_power():
    assert LD.ctls_of(5, "RB") == ["RBlin", "RBp"] and LD.ctls_of(5, "RBlin") == ["RBp"]
    assert LD.ctls_of(22, "ZY") == ["ZYpool", "CL"] and LD.ctls_of(22, "ZYpool") == ["CL"] and LD.ctls_of(22, "SB") == ["SBp"]
    assert LD.ctls_of(1, "N1") == ["N1p"] and LD.ctls_of(1, "G2") == ["G2p"]
    assert LD.simple_of(5, "AG") == "AG0" and LD.simple_of(5, "AG0") is None
    assert "K1" not in sum((LD.ids(h) for h in LD.HS), []) and "K1p" not in sum((LD.ids(h) for h in LD.HS), [])
    assert LD.power_flag("N1").startswith("на грани") and LD.power_flag("RB").startswith("на грани")
    assert all(LD.power_flag(s) == LD.POWER_NOTE for s in ("G2", "AG", "ZY", "SB", "RBlin"))


def test_ladder_full_ids_only_for_accepted():
    assert LD.full_ids(22, []) == []
    assert set(LD.full_ids(22, ["ZY"])) == {f"T4C6H22.{i}.full" for i in ("F", "C1k", "C2k", "F.abl1")}
    assert "T4C6H5.F.abl2.full" in LD.full_ids(5, ["RBlin", "AG0"]) and "T4C6H5.F.abl2.full" not in LD.full_ids(5, ["RB"])


def test_dry_run_writes_nothing_and_write_registers_once(tmp_path):
    p = tmp_path / "R.csv"
    assert len(REG.register(path=p, dry=True)) == 36 and not p.exists()
    REG.register(path=p, dry=False)
    rows = _rows(p)
    assert len(rows) == 36 and {r["scope"] for r in rows} == {"dev"} and {r["cycle"] for r in rows} == {"C6"}
    assert {(r["id"], r["h"]) for r in rows} == {(i, str(h)) for i, h in LD.all_registered()}
    assert len({(r["params_sha"], r["code_sha"]) for r in rows}) == 1
    with pytest.raises(reestr.RegistryError):
        REG.register(path=p, dry=False)
    assert len(_rows(p)) == 36, "повторная регистрация дописала строки"


@pytest.mark.parametrize("bad", ["T4C6H1.K1", "T4C6H1.K1p", "T4C6H22.K1", "T4C6H5.K1p", "T4C6H1.Z9", "T4C5H1.F", "T4C6H5.RBlin2"])
def test_undeclared_and_k1_refused_before_any_write(tmp_path, bad):
    p = tmp_path / "R.csv"
    with pytest.raises(REG.Refusal):
        REG.register(path=p, dry=False, pairs=LD.all_registered()[:3] + [(bad, 1)])
    assert not p.exists() or not _rows(p), "до отказа записана часть пар"


def test_unknown_flag_and_argument_refused_without_write(tmp_path, monkeypatch):
    monkeypatch.setattr(REG.reestr, "REESTR", tmp_path / "R.csv")
    for a in (["--chek"], ["--help"], ["--write", "--x"], ["bogus"], ["full"], ["full", "7", "-"], ["full", "5", "RB", "--oops"]):
        with pytest.raises(SystemExit):
            REG.main(a)
    assert not (tmp_path / "R.csv").exists()


def test_full_pairs_only_for_accepted_and_repeat_refused(tmp_path):
    p = tmp_path / "R.csv"
    assert REG.register_full(22, [], path=p, dry=False) == [] and not p.exists()
    out = REG.register_full(22, ["ZY"], path=p, dry=False)
    assert {i for i, _ in out} == {"T4C6H22.F.full", "T4C6H22.C1k.full", "T4C6H22.C2k.full", "T4C6H22.F.abl1.full"}
    assert {r["scope"] for r in _rows(p)} == {"full"}
    with pytest.raises(reestr.RegistryError):
        REG.register_full(22, ["ZY"], path=p, dry=False)


def test_code_sha_covers_package_rule_and_imported_c5_modules_not_reg_run(tmp_path, monkeypatch):
    base = REG.code_sha()
    names = {p.name for p in REG.code_files()}
    assert {"ladder.py", "h22_sb.py", "h5_rb.py", "h1_walk.py"} <= names and not names & {"reg.py", "run.py"}
    assert not any(n.startswith("rep") for n in names)
    for k in (0, 2):
        f = tmp_path / f"x{k}.py"
        shutil.copy(REG.EXTRA[k], f)
        f.write_text(f.read_text() + "\n# мутация\n")
        monkeypatch.setattr(REG, "EXTRA", tuple(f if j == k else e for j, e in enumerate(REG.EXTRA)))
        assert REG.code_sha() != base, f"правка EXTRA[{k}] не меняет code_sha"
        monkeypatch.undo()


def test_code_sha_mutant_ladder_change_is_caught(tmp_path, monkeypatch):
    base = REG.code_sha()
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    for p in REG.code_files():
        shutil.copy(p, pkg / p.name)
    (pkg / "ladder.py").write_text((pkg / "ladder.py").read_text() + "\n# мутация\n")
    monkeypatch.setattr(REG, "PKG", pkg)
    assert REG.code_sha() != base


def test_params_sha_excludes_fix_and_covers_b0_series():
    names = {p.name for p in REG.inputs_of()}
    assert not any(n.startswith("FIX_") for n in names), "FIX переиздаётся параллельно: в params_sha ему не место"
    assert {"T4C5H1.unit_h1_O.pkl", "T4C5H5.full_in_h5.pkl", "T4C4K.full_h1.parquet", "C6_CARD_h22.md"} <= names


def test_guard_fixture_itself_refuses_real_registry():
    with pytest.raises(AssertionError):
        reestr.register("X", "T4", "C6", "dev", "a", "b", "", REAL, h=1)
