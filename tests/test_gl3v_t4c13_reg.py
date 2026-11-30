"""Р8b-GIG: регистрация Г-пар цикла 13 (`t4c13/reg.py`, (114)). Только временный реестр; боевой `REESTR.csv` не пишется (охранная проверка в начале)."""
import shutil

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c13 import reg as R


@pytest.fixture(autouse=True)
def real_registry_untouched():
    before = reestr.REESTR.stat().st_mtime_ns if reestr.REESTR.exists() else None
    yield
    after = reestr.REESTR.stat().st_mtime_ns if reestr.REESTR.exists() else None
    assert before == after


@pytest.fixture
def doc(tmp_path):
    d = tmp_path / "C13"
    shutil.copytree(R.DOC, d, ignore=shutil.ignore_patterns("__pycache__"))
    return d


def test_declared_61_pairs_split_25_36_unique():
    d = R.declared()
    assert len(d) == 61 == len({(i, h) for i, h, _ in d})
    assert sum(h == 5 for _, h, _ in d) == 25 and sum(h == 22 for _, h, _ in d) == 36


def test_dry_run_writes_nothing(tmp_path, doc):
    p = tmp_path / "r.csv"
    assert len(R.register(p, dry=True, doc=doc)) == 61
    assert not p.exists()


def test_write_then_check_green_and_rows_known(tmp_path, doc):
    p = tmp_path / "r.csv"
    R.register(p, dry=False, doc=doc)
    rows = reestr.read(p)
    assert len(rows) == 61 and {r["kind"] for r in rows} == {"reg"} and {r["scope"] for r in rows} == {"dev"}
    assert R.check(p, doc) == []


def test_mutation_pair_skipped_is_caught(tmp_path, doc):
    p = tmp_path / "r.csv"
    R.register(p, dry=False, pairs=R.declared()[:-1], doc=doc)
    bad = R.check(p, doc)
    assert bad and any("нет в реестре" in b or "пар в реестре 60" in b for b in bad)


def test_mutation_second_write_is_refused_and_changes_nothing(tmp_path, doc):
    p = tmp_path / "r.csv"
    R.register(p, dry=False, doc=doc)
    before = p.read_bytes()
    with pytest.raises(reestr.RegistryError):
        R.register(p, dry=False, doc=doc)
    assert p.read_bytes() == before and len(reestr.read(p)) == 61


def test_partial_overlap_refused_before_any_write(tmp_path, doc):
    p = tmp_path / "r.csv"
    R.register(p, dry=False, pairs=R.declared()[:1], doc=doc)
    before = p.read_bytes()
    with pytest.raises(reestr.RegistryError):
        R.register(p, dry=False, doc=doc)
    assert p.read_bytes() == before


def test_changed_diag_script_refused_before_write(tmp_path, doc):
    (doc / "diag" / "a2_pool.py").write_bytes((doc / "diag" / "a2_pool.py").read_bytes() + b"\n# x\n")
    p = tmp_path / "r.csv"
    with pytest.raises(R.Refusal):
        R.register(p, dry=False, doc=doc)
    assert not p.exists()


def test_undeclared_pair_and_results_refused(tmp_path, doc):
    p = tmp_path / "r.csv"
    with pytest.raises(R.Refusal):
        R.register(p, dry=False, pairs=[("T4C13H5.G.NOPE", 5, "a2_pool.py")], doc=doc)
    reestr.register("T4C13H5.G.X", "T4", "C13", "dev", "a", "b", h=5, path=p)
    reestr.record("T4C13H5.G.X", 0.5, p, h=5)
    with pytest.raises(R.Refusal):
        R.register(p, dry=False, doc=doc)


def test_check_catches_changed_card_and_foreign_row(tmp_path, doc):
    p = tmp_path / "r.csv"
    R.register(p, dry=False, doc=doc)
    reestr.register("T4C13H5.RM", "T4", "C13", "dev", "a", "b", h=5, path=p)
    assert any("чужие" in b for b in R.check(p, doc))
    (doc / "ARH13.md").write_text((doc / "ARH13.md").read_text(encoding="utf-8") + "x", encoding="utf-8")
    assert any("не совпали" in b for b in R.check(p, doc))


@pytest.mark.parametrize("arg", [["--help"], ["--write", "--dry-run"], ["--chek"], ["x"]])
def test_unknown_or_conflicting_flag_refuses(arg):
    with pytest.raises(SystemExit):
        R.main(arg)
