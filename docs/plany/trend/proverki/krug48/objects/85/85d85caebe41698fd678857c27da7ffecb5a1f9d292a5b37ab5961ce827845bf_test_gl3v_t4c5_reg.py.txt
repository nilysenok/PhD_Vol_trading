"""Р5-T4C5R: регистрация цикла 5 до счёта — сухой прогон, одна запись, отказы до записи, покрытие sha. Боевой реестр не трогается (всё в tmp_path)."""
import shutil

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c5 import ladder as LD
from models_v2.gl3v.t4c5 import reg as REG


def _rows(p):
    return [r for r in reestr.read(p) if r["kind"] == "reg"]


def test_dry_run_writes_nothing_and_write_registers_once(tmp_path):
    p = tmp_path / "R.csv"
    n = sum(len(LD.ids(h)) for h in LD.HS)
    assert len(REG.register(path=p, dry=True)) == n and not p.exists()
    REG.register(path=p, dry=False)
    rows = _rows(p)
    assert len(rows) == n and {r["scope"] for r in rows} == {"dev"} and {r["cycle"] for r in rows} == {"C5"}
    assert {(r["id"], r["h"]) for r in rows} == {(i, str(h)) for i, h in LD.all_registered()}
    with pytest.raises(reestr.RegistryError):
        REG.register(path=p, dry=False)
    assert len(_rows(p)) == n, "повторная регистрация дописала строки"


@pytest.mark.parametrize("bad", ["T4C5H1.K1", "T4C5H1.K1p", "T4C5H1.K2", "T4C5H22.K1", "T4C5H5.K1p", "T4C5H1.Z9", "T4C4H1.F"])
def test_undeclared_and_deferred_refused_before_any_write(tmp_path, bad):
    p = tmp_path / "R.csv"
    good = LD.all_registered()[:3]
    with pytest.raises(REG.Refusal):
        REG.register(path=p, dry=False, pairs=good + [(bad, 1)])
    assert not p.exists() or not _rows(p), "до отказа записана часть пар"


def test_ids_have_no_old_cycle_prefix_and_are_unique():
    allp = LD.all_registered()
    assert len(allp) == len(set(allp)) and all(i.startswith("T4C5H") for i, _ in allp)


def test_unknown_flag_refused_without_write(tmp_path, monkeypatch):
    monkeypatch.setattr(REG.reestr, "REESTR", tmp_path / "R.csv")
    for a in (["--chek"], ["--help"], ["--write", "--x"], ["bogus"]):
        with pytest.raises(SystemExit):
            REG.main(a)
    assert not (tmp_path / "R.csv").exists()


def test_full_pairs_only_for_accepted(tmp_path):
    p = tmp_path / "R.csv"
    assert REG.register_full(22, [], None, None, path=p, dry=False) == [] and not p.exists()
    out = REG.register_full(22, ["Z1"], "L1", "L2c", path=p, dry=False)
    ids = {i for i, _ in out}
    assert ids == {"T4C5H22.F.full", "T4C5H22.C1k.full", "T4C5H22.C2k.full", "T4C5H22.F.abl1.full", "T4C5H22.L1.B0.full", "T4C5H22.L2c.F.full"}
    assert {r["scope"] for r in _rows(p)} == {"full"}


def test_code_sha_covers_package_and_rule_not_reg_run(tmp_path, monkeypatch):
    base = REG.code_sha()
    names = {p.name for p in REG.code_files()}
    assert {"ladder.py", "lam.py", "h22_core.py", "h1_core.py"} <= names and not names & {"reg.py", "run.py"}
    rule = tmp_path / "rule.py"
    shutil.copy(REG.EXTRA[0], rule)
    rule.write_text(rule.read_text() + "\n# мутация\n")
    monkeypatch.setattr(REG, "EXTRA", (rule, *REG.EXTRA[1:]))
    assert REG.code_sha() != base, "правка t4c2/rule.py не меняет code_sha"


def test_code_sha_mutant_ladder_change_is_caught(tmp_path, monkeypatch):
    base = REG.code_sha()
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    for p in REG.code_files():
        shutil.copy(p, pkg / p.name)
    (pkg / "ladder.py").write_text((pkg / "ladder.py").read_text() + "\n# мутация\n")
    monkeypatch.setattr(REG, "PKG", pkg)
    assert REG.code_sha() != base


def test_params_sha_covers_card_svod_calendar(tmp_path, monkeypatch):
    base = REG.params_sha()
    for name in ("card", "SVOD", "CAL"):
        src = REG.card(1) if name == "card" else getattr(REG, name)
        (tmp_path / name).mkdir()
        f = tmp_path / name / src.name  # то же имя: sha меняет только содержимое
        shutil.copy(src, f)
        f.write_text(f.read_text() + "\n# мутация\n")
        if name == "card":
            monkeypatch.setattr(REG, "card", lambda h, f=f, orig=REG.card: f if h == 1 else orig(h))
        else:
            monkeypatch.setattr(REG, name, f)
        assert REG.params_sha() != base, f"правка {name} не меняет params_sha"
        monkeypatch.undo()


def test_params_sha_refuses_without_card(monkeypatch, tmp_path):
    monkeypatch.setattr(REG, "card", lambda h: tmp_path / "нет.md")
    with pytest.raises(REG.C2.NotFrozen):
        REG.params_sha()
