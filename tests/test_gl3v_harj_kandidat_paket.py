"""HARJ, К6: пакет версии — `--check` с параметром версии (пересборка и побайтная сверка), README рядов с sha256, начало `ITOG.md` строит пакет по версии, таблица чтения Б, соседи `.md` и `.csv`.
Блок 11 (06.12.2026): `K14.L6250.J5-6-8-10-12.W62.U125` — базовая (раньше — «кандидат, не базовая»), `K11.Jl15` — строка сравнения (раньше — базовая): каждая проверка идёт для обеих версий (параметр `pack`).
Данные — ряды `data/regen/gl3v/HARJ/CENTR/KANDIDAT/` и `SRAVN_K11/` (нет каталога — пропуск). Мутанты: правка одного байта выхода (таблица, ряд, README, ITOG) — `check` обязан дать код 1; пересборка без файла начала — у строки сравнения первая строка называет роль,
у базовой «не базовая» нет."""
from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path

import pandas as pd
import pytest

from models_v2.gl3v.harj_gl3 import g3_komanda as GK, g3_versiya as GV
from models_v2.gl3v.harj_itog2 import i2_komanda as IK, i2_md as MD, i2_vers_info as VI, i2_vers_nachalo as VN, i2_versiya as VR, i2_versiya_tekst as VT

ROOT = Path(__file__).resolve().parents[1]
NEW, OLD = VI.BASE, VI.OLD_BASE  # базовая K14.W62; K11.Jl15 — строка сравнения
VID = NEW
ROWS = {NEW: ROOT / "data/regen/gl3v/HARJ/CENTR/KANDIDAT", OLD: ROOT / "data/regen/gl3v/HARJ/SRAVN_K11"}
needs = pytest.mark.skipif(not all((p / f"{v}.h1.full.parquet").exists() for v, p in ROWS.items()), reason="нет рядов базовой или K11.Jl15")
BASE_TXT = f"базовая HAR-J — `{NEW}` (решение владельца 06.12.2026, блок 11)"
COMPARISON = re.compile(r"(Строка|Версия `[^`]+` — строка) сравнения.*базовая HAR-J — `" + re.escape(NEW) + r"` \(решение владельца 06\.12\.2026, блок 11\)")


def test_parse_check_flags():
    assert IK.parse_check(["--versiya", "K99.X", "--ryady", "/a", "--check", "/b"]) == ("K99.X", Path("/a"), Path("/b"))
    assert GK.parse_check(["--check", "/b", "--versiya", "K99.X", "--ryady", "/a"])[2] == Path("/b")
    assert IK.parse_check(["--versiya", "x", "--ryady", "/a", "--out", "/b"]) is None and IK.parse_versiya(["--versiya", "x", "--ryady", "/a", "--check", "/b"]) is None
    assert GK.parse_check(["--check"]) is None


def test_decode_name():
    assert "степень формы 0.625" in VT.decode(VID) and "лаги 5, 6, 8, 10, 12" in VT.decode(VID) and "окно оценки 62 мес." in VT.decode(VID) and "порог фильтра 1.25" in VT.decode(VID)
    assert VT.decode("K99.X") == "версия `K99.X`" and "лагов нет" in VT.decode("K12.L6250.J0.W66.U100")


@pytest.fixture(scope="module", params=[NEW, OLD])
def pack(request, tmp_path_factory):
    vid = request.param
    if not (ROWS[vid] / f"{vid}.h1.full.parquet").exists():
        pytest.skip("нет рядов версии")
    d = tmp_path_factory.mktemp("pk")
    assert VR.out(vid, ROWS[vid], d) == 0 and GV.out(vid, ROWS[vid], d) == 0
    return vid, d


@needs
def test_check_ok_and_catches_each_kind_of_tamper(pack, tmp_path):
    vid, built = pack
    assert VR.check(vid, ROWS[vid], built) == 0 and GV.check(vid, ROWS[vid], built) == 0
    if vid == OLD:
        return  # перебор мутантов — тот же код `check` для всех версий; прежний тест гонял его на одной версии (теперь базовой), время набора ограничено
    for rel, mod in (("PERIOD_CHISLA.csv", VR), ("ITOG.md", VR), ("ryady/README.md", VR), (f"ryady/HARJ_{vid}_h1.csv", VR), (f"ryady/HARJ_{vid}_POTERI_full_h5.parquet", VR), ("VERSIYA.json", VR), ("T3_2.csv", GV), ("GLAVA3.md", GV)):
        d = tmp_path / rel.replace("/", "_")
        shutil.copytree(built, d)
        p = d / rel
        p.write_bytes(p.read_bytes() + b" ")  # мутант: один лишний байт
        assert mod.check(vid, ROWS[vid], d) == 1, rel
    d = tmp_path / "missing"
    shutil.copytree(built, d)
    (d / "ryady" / "README.md").unlink()
    assert VR.check(vid, ROWS[vid], d) == 1  # нет файла выхода


@needs
def test_readme_sha_equals_files_and_names_each_file_once(pack):
    vid, built = pack
    rd = (built / "ryady" / "README.md").read_text(encoding="utf-8")
    listed = re.findall(r"^(HARJ_\S+) — ([0-9a-f]{64})$", rd, re.M)
    files = sorted((built / "ryady").glob("HARJ_*"))
    assert len(files) == 24 and sorted(n for n, _ in listed) == [f.name for f in files]
    assert all(hashlib.sha256((built / "ryady" / n).read_bytes()).hexdigest() == s for n, s in listed)
    assert not MD.too_wide(rd)
    if vid == NEW:  # базовая: «кандидата» больше нет, роль названа решением владельца
        assert VI.BASE_STATUS in rd and "кандидат" not in rd.lower() and "не базовая" not in rd
    else:  # строка сравнения (прежняя базовая): роль названа, базовая названа, прежней шапки базовой нет
        assert "строка сравнения, прежняя базовая (до 06.12.2026; базовая HAR-J — " in rd and NEW in rd and "решение владельца 04.12.2026" not in rd


@needs
def test_itog_first_line_and_reading_b_table(pack):
    vid, built = pack
    text = (built / "ITOG.md").read_text(encoding="utf-8")
    first = text.splitlines()[0]
    if vid == OLD:  # строка сравнения: первая строка называет роль, базовую и потолок
        assert COMPARISON.match(first) and "потолок" in first and "не базовая" not in first
    else:  # базовая: у пакета по версии заголовок итога; первая строка пакета `ITOG2/` — роль «базовая» и потолок
        assert first.startswith(f"# Версия {NEW}") and "не базовая" not in first and "Кандидат" not in first
        disk = (ROOT / "docs/plany/harj/ITOG2/ITOG.md").read_text(encoding="utf-8").splitlines()[0]
        assert BASE_TXT.replace("базовая HAR-J — ", "Базовая HAR-J ") not in disk and VI.BASE_STATUS in disk and NEW in disk and "потолок" in disk and "не базовая" not in disk
    assert "Чтение Б (чат XGBoost" in text and not MD.too_wide(text)
    b = text.split("Чтение Б (чат XGBoost", 1)[1].split("## D и планки", 1)[0]
    row = "| h22 т2019 | 0.456 | 0.462513 | +1.43 |" if vid == NEW else "| h22 т2019 | 0.456 | 0.464379 | +1.84 |"
    assert b.count("| h") == 6 and row in b  # шесть чисел, тест 2019 в обоих чтениях равен


@needs
def test_non_comparison_pack_starts_with_role_line_even_without_start_file_and_base_has_none(tmp_path):
    rows = tmp_path / "rows"
    rows.mkdir()
    for f in ROWS[OLD].glob("*.parquet"):  # файла начала (ID.ITOG_NACHALO.md) в каталоге рядов нет: начало строит пакет по версии
        shutil.copy(f, rows / f.name)
    d = tmp_path / "out"
    assert VR.out(OLD, rows, d) == 0
    first = (d / "ITOG.md").read_text(encoding="utf-8").splitlines()[0]
    assert COMPARISON.match(first) and first.startswith(f"Строка сравнения, прежняя базовая (до 06.12.2026): `{OLD}`")  # (а) строка сравнения: роль и базовая названы без файла начала
    unnamed = VN.first_line("K99.X", {"PERIOD_D.csv": pd.DataFrame({"чтение_период": ["x"], "D_%": [0.0]})})
    assert COMPARISON.match(unnamed) and "не базовая" in unnamed  # версия без названной роли — тоже «не базовая», базовая названа
    assert VN.nachalo(NEW, {}, None) == ""  # (б) базовая: начала версии нет вовсе
    base = (ROOT / "docs/plany/harj/ITOG2/ITOG.md").read_text(encoding="utf-8").splitlines()[0]
    assert "не базовая" not in base and "Строка сравнения" not in base  # (б) пакет базовой строки «не базовая» не содержит
