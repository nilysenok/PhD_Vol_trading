"""Р8d-K1S: отчёты K1s — `--check` читает и не пишет, ловит подмену числа и отсутствие файла, не перезаписывает иное содержимое, не зависит от строк чужих циклов; прежние отчёты K1 не правятся."""
import hashlib
import shutil

import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4k1s import rep, repdev, reg as RG

NAMES = ["K1S_DEV.md", "K1S_R1.csv", "K1S_YEARS.csv", "K1S_FULL.md", "K1S_FULL.csv", "K1_ZAMENA.md"]
OLD = ["K1_DEV.md", "K1_FULL.md", "K1_R1.csv", "K1_FULL.csv", "K1_YEARS.csv", "K1_TICK.csv", "K1_CARD.md"]


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def tgt():
    return rep.targets()


@pytest.fixture
def doc(tmp_path, monkeypatch):
    d = tmp_path / "K1"
    d.mkdir()
    for n in NAMES + ["K1_R1.csv", "K1_FULL.csv"]:                              # K1_ZAMENA читает числа закрытого K1
        shutil.copy(RG.DOC / n, d / n)
    monkeypatch.setattr(RG, "DOC", d)
    return d


def test_written_reports_equal_rebuild(tgt):
    assert sorted(tgt) == sorted(NAMES)
    for n, t in tgt.items():
        assert (RG.DOC / n).read_text(encoding="utf-8") == t


def test_check_green_and_writes_nothing():
    before = {n: _sha(RG.DOC / n) for n in NAMES + OLD}
    assert rep.check() == []
    assert before == {n: _sha(RG.DOC / n) for n in NAMES + OLD}


def test_headers_say_k1_by_recommendation_is_pit_defect_and_disclosure(tgt):
    for n in ("K1S_DEV.md", "K1S_FULL.md", "K1_ZAMENA.md"):
        assert "дефект PIT" in tgt[n] and "заменён K1s" in tgt[n]
    assert "видел проверяющий VERIFY_K1" in tgt["K1S_DEV.md"] and "5,34" in tgt["K1S_DEV.md"]
    assert "не цитировать как превосходство" in tgt["K1S_FULL.md"]


def test_mutation_substituted_number_caught(doc):
    p = doc / "K1S_DEV.md"
    t = p.read_text(encoding="utf-8")
    assert "5,34" in t
    p.write_text(t.replace("5,34", "5,43", 1), encoding="utf-8")
    assert any("K1S_DEV.md" in b for b in rep.check())


def test_missing_file_caught(doc):
    (doc / "K1_ZAMENA.md").unlink()
    assert any("файла нет" in b for b in rep.check())


def test_write_refuses_to_overwrite_other_content(doc):
    (doc / "K1S_R1.csv").write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit):
        rep.write()
    assert (doc / "K1S_R1.csv").read_text(encoding="utf-8") == "x"


def test_reg_rows_own_prefix_only_independent_of_foreign_rows(tmp_path):
    p = tmp_path / "R.csv"
    RG.register(p, dry=False)
    reestr.register("T4K1H1.K1", "T4", "K1", "dev", "a", "b", h=1, path=p)
    reestr.register("T4CALH1.G.X", "T4", "CAL", "dev", "a", "b", h=1, path=p)
    assert len(repdev.reg_rows(p)) == 30


@pytest.mark.parametrize("arg", [["--help"], ["--write", "--check"], [], ["x"]])
def test_unknown_flag_refuses_without_write(arg):
    with pytest.raises(SystemExit):
        rep.main(arg)


def test_zamena_has_numbers_of_closed_k1_and_k1s(tgt):
    t = tgt["K1_ZAMENA.md"]
    assert "| 5 | 118 → 99 | 6,51 | 5,34 |" in t and "| 22 | 117 → 0 | 4,08 | 0,00 |" in t and "| 1 | 118 → 118 | 10,67 | 10,67 |" in t
