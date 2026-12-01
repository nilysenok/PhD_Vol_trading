"""Р8d-K1S: регистрация Г-пар CAL (`t4cal/reg.py`, (114)). Только временный реестр; боевой `REESTR.csv` не пишется (охранная проверка в начале)."""
import shutil

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4cal import reg as R


@pytest.fixture(autouse=True)
def real_registry_untouched():
    before = reestr.REESTR.stat().st_mtime_ns if reestr.REESTR.exists() else None
    yield
    after = reestr.REESTR.stat().st_mtime_ns if reestr.REESTR.exists() else None
    assert before == after


@pytest.fixture
def doc(tmp_path):
    d = tmp_path / "CAL"
    shutil.copytree(R.DOC, d, ignore=shutil.ignore_patterns("__pycache__"))
    return d


def test_declared_306_pairs_split_73_118_115_unique():
    d = R.declared()
    assert len(d) == 306 == len({(i, h) for i, h, _, _ in d})
    assert {h: sum(x == h for _, x, _, _ in d) for h in (1, 5, 22)} == {1: 73, 5: 118, 22: 115}


def test_dry_run_writes_nothing(tmp_path, doc):
    p = tmp_path / "r.csv"
    assert len(R.register(p, dry=True, doc=doc)) == 306
    assert not p.exists()


def test_write_then_check_green_and_rows_known(tmp_path, doc):
    p = tmp_path / "r.csv"
    R.register(p, dry=False, doc=doc)
    rows = reestr.read(p)
    assert len(rows) == 306 and {r["kind"] for r in rows} == {"reg"} and {r["scope"] for r in rows} == {"dev"} and {r["qlike_dev"] for r in rows} == {""}
    assert R.check(p, doc) == []


def test_mutation_pair_skipped_is_caught(tmp_path, doc):
    p = tmp_path / "r.csv"
    R.register(p, dry=False, pairs=R.declared(doc)[:-1], doc=doc)
    assert any("нет в реестре" in b or "пар в реестре 305" in b for b in R.check(p, doc))


def test_mutation_second_write_is_refused_and_changes_nothing(tmp_path, doc):
    p = tmp_path / "r.csv"
    R.register(p, dry=False, doc=doc)
    before = p.read_bytes()
    with pytest.raises(reestr.RegistryError):
        R.register(p, dry=False, doc=doc)
    assert p.read_bytes() == before and len(reestr.read(p)) == 306


def test_changed_script_sha_refused_before_write(tmp_path, doc):
    s = doc / "diag" / "mech.py"
    s.write_bytes(s.read_bytes() + b"\n# x\n")
    p = tmp_path / "r.csv"
    with pytest.raises(R.Refusal):
        R.register(p, dry=False, doc=doc)
    assert not p.exists()


def test_card_without_306_refused(tmp_path, doc):
    c = doc / "CAL_CARD.md"
    c.write_text(c.read_text(encoding="utf-8").replace("306 пар", "305 пар"), encoding="utf-8")
    with pytest.raises(R.Refusal):
        R.register(tmp_path / "r.csv", dry=False, doc=doc)


def test_duplicate_id_in_declared_refused(tmp_path, doc):
    f = doc / "G_PAIRS_CAL.csv"
    lines = f.read_text(encoding="utf-8").splitlines()
    lines[2] = lines[1]
    f.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(R.Refusal):
        R.register(tmp_path / "r.csv", dry=False, doc=doc)


def test_results_in_registry_refused(tmp_path, doc):
    p = tmp_path / "r.csv"
    reestr.register("T4CALH1.G.X", "T4", "CAL", "dev", "a", "b", h=1, path=p)
    reestr.record("T4CALH1.G.X", 0.5, p, h=1)
    with pytest.raises(R.Refusal):
        R.register(p, dry=False, doc=doc)


def test_check_independent_of_foreign_rows_but_catches_foreign_t4cal(tmp_path, doc):
    p = tmp_path / "r.csv"
    R.register(p, dry=False, doc=doc)
    reestr.register("T4K1SH1.K1s", "T4", "K1S", "dev", "a", "b", h=1, path=p)
    assert R.check(p, doc) == []
    reestr.register("T4CALH1.RM", "T4", "CAL", "dev", "a", "b", h=1, path=p)
    assert any("чужие" in b for b in R.check(p, doc))


def test_check_catches_changed_card(tmp_path, doc):
    p = tmp_path / "r.csv"
    R.register(p, dry=False, doc=doc)
    (doc / "ARH_CAL.md").write_text((doc / "ARH_CAL.md").read_text(encoding="utf-8") + "x", encoding="utf-8")
    assert any("не совпали" in b for b in R.check(p, doc))


@pytest.mark.parametrize("arg", [["--help"], ["--write", "--dry-run"], ["--chek"], ["x"]])
def test_unknown_or_conflicting_flag_refuses(arg):
    with pytest.raises(SystemExit):
        R.main(arg)
