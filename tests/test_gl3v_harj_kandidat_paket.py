"""HARJ, К6: пакет кандидата по версии — `--check` с параметром версии (пересборка и побайтная сверка), README рядов с sha256, начало `ITOG.md` строит пакет по версии, таблица чтения Б, соседи `.md` и `.csv`.
Данные — ряды кандидата `data/regen/gl3v/HARJ/CENTR/KANDIDAT/` (нет каталога — пропуск). Мутанты: правка одного байта выхода (таблица, ряд, README, ITOG) — `check` обязан дать код 1; пересборка без файла начала — первая строка «не базовая» всё равно есть, у базовой её нет."""
from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path

import pandas as pd
import pytest

from models_v2.gl3v.harj_gl3 import g3_komanda as GK, g3_versiya as GV
from models_v2.gl3v.harj_itog2 import i2_komanda as IK, i2_md as MD, i2_spec as S, i2_vers_nachalo as VN, i2_versiya as VR, i2_versiya_tekst as VT

ROOT = Path(__file__).resolve().parents[1]
VID = "K14.L6250.J5-6-8-10-12.W62.U125"
ROWS = ROOT / "data/regen/gl3v/HARJ/CENTR/KANDIDAT"
FIRST = "Кандидат, не базовая: базовая HAR-J — K11.Jl15 до решения владельца"
needs = pytest.mark.skipif(not (ROWS / f"{VID}.h1.full.parquet").exists(), reason="нет рядов кандидата")


def test_parse_check_flags():
    assert IK.parse_check(["--versiya", "K99.X", "--ryady", "/a", "--check", "/b"]) == ("K99.X", Path("/a"), Path("/b"))
    assert GK.parse_check(["--check", "/b", "--versiya", "K99.X", "--ryady", "/a"])[2] == Path("/b")
    assert IK.parse_check(["--versiya", "x", "--ryady", "/a", "--out", "/b"]) is None and IK.parse_versiya(["--versiya", "x", "--ryady", "/a", "--check", "/b"]) is None
    assert GK.parse_check(["--check"]) is None


def test_decode_name():
    assert "степень формы 0.625" in VT.decode(VID) and "лаги 5, 6, 8, 10, 12" in VT.decode(VID) and "окно оценки 62 мес." in VT.decode(VID) and "порог фильтра 1.25" in VT.decode(VID)
    assert VT.decode("K99.X") == "версия `K99.X`" and "лагов нет" in VT.decode("K12.L6250.J0.W66.U100")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    if not (ROWS / f"{VID}.h1.full.parquet").exists():
        pytest.skip("нет рядов кандидата")
    d = tmp_path_factory.mktemp("kand")
    assert VR.out(VID, ROWS, d) == 0 and GV.out(VID, ROWS, d) == 0
    return d


@needs
def test_check_ok_and_catches_each_kind_of_tamper(built, tmp_path):
    assert VR.check(VID, ROWS, built) == 0 and GV.check(VID, ROWS, built) == 0
    for rel, pack in (("PERIOD_CHISLA.csv", VR), ("ITOG.md", VR), ("ryady/README.md", VR), (f"ryady/HARJ_{VID}_h1.csv", VR), (f"ryady/HARJ_{VID}_POTERI_full_h5.parquet", VR), ("VERSIYA.json", VR), ("T3_2.csv", GV), ("GLAVA3.md", GV)):
        d = tmp_path / rel.replace("/", "_")
        shutil.copytree(built, d)
        p = d / rel
        p.write_bytes(p.read_bytes() + b" ")  # мутант: один лишний байт
        assert pack.check(VID, ROWS, d) == 1, rel
    d = tmp_path / "missing"
    shutil.copytree(built, d)
    (d / "ryady" / "README.md").unlink()
    assert VR.check(VID, ROWS, d) == 1  # нет файла выхода


@needs
def test_readme_sha_equals_files_and_names_each_file_once(built):
    rd = (built / "ryady" / "README.md").read_text(encoding="utf-8")
    listed = re.findall(r"^(HARJ_\S+) — ([0-9a-f]{64})$", rd, re.M)
    files = sorted((built / "ryady").glob("HARJ_*"))
    assert len(files) == 24 and sorted(n for n, _ in listed) == [f.name for f in files]
    assert all(hashlib.sha256((built / "ryady" / n).read_bytes()).hexdigest() == s for n, s in listed)
    assert not MD.too_wide(rd) and "кандидат, не базовая" in rd


@needs
def test_itog_first_line_and_reading_b_table(built):
    text = (built / "ITOG.md").read_text(encoding="utf-8")
    assert text.splitlines()[0].startswith(FIRST) and "потолок" in text.splitlines()[0]
    assert "Чтение Б (чат XGBoost" in text and not MD.too_wide(text)
    b = text.split("Чтение Б (чат XGBoost", 1)[1].split("## D и планки", 1)[0]
    assert b.count("| h") == 6 and "| h22 т2019 | 0.456 | 0.462513 | +1.43 |" in b  # шесть чисел, тест 2019 в обоих чтениях равен


NOT_BASE = re.compile(r"не базовая.*базовая HAR-J — K11\.Jl15 до решения владельца")


@needs
def test_non_base_pack_starts_with_not_base_line_even_without_start_file_and_base_has_none(tmp_path):
    rows = tmp_path / "rows"
    rows.mkdir()
    for f in ROWS.glob("*.parquet"):  # файла начала (ID.ITOG_NACHALO.md) в каталоге рядов нет: начало строит пакет по версии
        shutil.copy(f, rows / f.name)
    d = tmp_path / "out"
    assert VR.out(VID, rows, d) == 0
    first = (d / "ITOG.md").read_text(encoding="utf-8").splitlines()[0]
    assert first.startswith(FIRST) and NOT_BASE.search(first)  # (а) не-базовая версия: строка «не базовая … K11.Jl15 до решения владельца»
    assert NOT_BASE.search(VN.first_line("K99.X", {"PERIOD_D.csv": pd.DataFrame({"чтение_период": ["x"], "D_%": [0.0]})}))  # версия без названной роли — тоже «не базовая»
    assert VN.nachalo(S.SEL_ID, {}, None) == ""  # (б) базовая: начала версии нет вовсе
    base = (ROOT / "docs/plany/harj/ITOG2/ITOG.md").read_text(encoding="utf-8").splitlines()[0]
    assert "не базовая" not in base  # (б) пакет базовой строки «не базовая» не содержит
