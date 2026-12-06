"""Блок 8, круг 2: ширина таблиц текстов пакетов (`ITOG.md`, `GLAVA3.md`, `ryady/README.md`, `OKNO.md` — не шире 60 ЗНАКОВ, не байтов), sha256 в README списком «файл — sha256» (совпадают с файлами), пример ряда d_t из README исполняется,
версия как параметр сборки на копии рядов базовой даёт те же числа и те же файлы рядов. Мутанты: широкая таблица; sha в таблице; пример без определения `a`; изменённый прогноз в копии ряда."""
from __future__ import annotations

import hashlib
import re
import shutil

import pandas as pd
import pytest

from models_v2.gl3v.harj_gl3 import g3_komanda as GK, g3_versiya as GV
from models_v2.gl3v.harj_itog2 import i2_komanda as IK, i2_md as MD, i2_poteri as PT, i2_ryady as X, i2_spec as S, i2_versiya as VR

DOCS = S.ROOT / "docs/plany/harj"
README = S.RYADY / "README.md"
TEXTS = {"ITOG.md": S.DOCS / "ITOG.md", "GLAVA3.md": DOCS / "GLAVA3/GLAVA3.md", "README.md": README, "OKNO.md": DOCS / "OKNO/OKNO.md"}
pytestmark = pytest.mark.skipif(not all(p.exists() for p in TEXTS.values()), reason="выходы пакетов не собраны")


def test_all_tables_of_four_texts_not_wider_than_60_characters():
    for name, p in TEXTS.items():
        text = p.read_text(encoding="utf-8")
        assert name == "README.md" or text.count("|") > 50, name  # таблицы в тексте есть (в README — списки, таблиц нет)
        assert not MD.too_wide(text), (name, MD.too_wide(text)[:3])


def test_width_counts_characters_not_bytes_and_catches_wide_table():
    ru = "| " + "ж" * 25 + " | " + "я" * 25 + " |"  # 57 знаков, 107 байт
    assert len(ru) == 57 and len(ru.encode()) > 60 and not MD.too_wide(ru)
    assert MD.too_wide("| " + "x" * 59 + " |") == [(1, 63)]  # мутант: таблица шире 60
    with pytest.raises(ValueError):
        MD.md(pd.DataFrame({"очень длинный ключевой столбец таблицы": ["a"], "очень длинный второй столбец": ["b"]}), 4, 1)


def test_readme_sha_is_list_in_code_block_and_equals_files():
    text = README.read_text(encoding="utf-8")
    assert not [ln for ln in text.splitlines() if ln.startswith("|") and re.search(r"[0-9a-f]{64}", ln)]  # sha не в таблице (мутант)
    pairs = re.findall(r"^(HARJ_\S+\.(?:parquet|csv)) — ([0-9a-f]{64})$", text, flags=re.M)
    assert len(pairs) == 24 and len({n for n, _ in pairs}) == 24  # ряды full (6), ряды теста 2019 (6), потери (12): parquet и csv по горизонтам
    for name, sha in pairs:
        assert hashlib.sha256((S.RYADY / name).read_bytes()).hexdigest() == sha, name


def run_example(src: str) -> dict:
    ns: dict = {}
    exec(compile(src, "README", "exec"), ns)  # noqa: S102 — пример из README, запускается из корня репозитория
    return ns


def test_readme_example_d_series_runs_and_sum_equals_m17_difference(monkeypatch):
    monkeypatch.chdir(S.ROOT)
    text = README.read_text(encoding="utf-8")
    blocks = [b for b in re.findall(r"```python\n(.*?)```", text, flags=re.S) if "d_t" in b and "merge" in b]
    assert len(blocks) == 1
    ns = run_example(blocks[0])
    a = ns["a"]
    m17_a = a[a["v_m17"]].groupby("ticker")["loss"].mean().mean()
    assert ns["d_t"].sum() == pytest.approx(0.1 * m17_a, rel=1e-9)  # b = a·1,1: сумма ряда = М17(b) − М17(a)
    said = re.search(r"print\(len\(d_t\), d_t.sum\(\)\)\s+# (\d+) ([0-9.]+)", blocks[0]).groups()
    assert int(said[0]) == len(ns["d_t"]) and float(said[1]) == pytest.approx(ns["d_t"].sum(), abs=5e-7)  # числа в комментарии равны запуску
    broken = blocks[0].replace('a = pd.read_parquet("docs/plany/harj/ITOG2/ryady/HARJ_K11.Jl15_POTERI_full_h22.parquet")\n', "")
    with pytest.raises(NameError):
        run_example(broken)  # мутант: пример без определения `a` — NameError, как в исходной ошибке


@pytest.fixture(scope="module")
def copy_of_base(tmp_path_factory):
    """Копия рядов базовой K11.Jl15 в каталоге версии (имена `ID.h{h}.full`, `ID.T2019_h{h}`, `ID.Y2026_h{h}`)."""
    src, d = S.ROOT / "data/regen/gl3v/HARJ", tmp_path_factory.mktemp("proba")
    for h in S.HORIZONS:
        shutil.copy(src / f"POD/K11/{S.SEL_ID}.h{h}.full.parquet", d / f"{S.SEL_ID}.h{h}.full.parquet")
        shutil.copy(src / f"ITOG2/{S.SEL_ID}.T2019_h{h}.parquet", d / f"{S.SEL_ID}.T2019_h{h}.parquet")
        shutil.copy(src / f"GLAVA3/{S.SEL_ID}.Y2026_h{h}.parquet", d / f"{S.SEL_ID}.Y2026_h{h}.parquet")
    return d


def test_version_parameter_on_copy_of_base_gives_same_numbers_and_series(copy_of_base, tmp_path):
    dest = tmp_path / "out"
    assert VR.out(S.SEL_ID, copy_of_base, dest) == 0
    for n in ("PERIOD_CHISLA.csv", "PERIOD_D.csv", "PERIOD_GODA.csv"):
        assert (dest / n).read_bytes() == (S.DOCS / n).read_bytes(), n  # те же числа, что у базовой
    for f in S.RYADY.glob("HARJ_*"):
        assert (dest / "ryady" / f.name).read_bytes() == f.read_bytes(), f.name  # ряды, ряды теста 2019 и потери — побайтно
    assert "K11.Jl15" in (dest / "ITOG.md").read_text(encoding="utf-8") and not MD.too_wide((dest / "ITOG.md").read_text(encoding="utf-8"))


def test_version_parameter_catches_changed_forecast_and_names_by_version(copy_of_base, tmp_path):
    p = copy_of_base / f"{S.SEL_ID}.h1.full.parquet"
    d = pd.read_parquet(p)
    d["f"] = d["f"] * 1.05  # мутант: изменённый прогноз — числа обязаны измениться
    new = tmp_path / "kand"
    new.mkdir()
    for f in copy_of_base.glob("*.parquet"):
        shutil.copy(f, new / f.name.replace(S.SEL_ID, "K99.X"))
    d.to_parquet(new / "K99.X.h1.full.parquet", index=False)
    dest = tmp_path / "out2"
    assert VR.out("K99.X", new, dest) == 0
    assert (dest / "ryady" / X.name(1, "parquet", "K99.X")).exists() and (dest / "ryady" / PT.name("full", 1, "csv", "K99.X")).exists()
    assert (dest / "PERIOD_CHISLA.csv").read_bytes() != (S.DOCS / "PERIOD_CHISLA.csv").read_bytes()
    with pytest.raises(FileNotFoundError):
        VR.load("K98.Нет", copy_of_base)


def test_gl3_version_parameter_gives_same_table_32_and_cli_parse(copy_of_base, tmp_path):
    dest = tmp_path / "g3"
    assert GV.out(S.SEL_ID, copy_of_base, dest) == 0
    body = lambda p: "\n".join(ln for ln in p.read_text(encoding="utf-8").splitlines() if not ln.startswith("#"))  # noqa: E731
    assert body(dest / "T3_2.csv") == body(DOCS / "GLAVA3/T3_2.csv")  # таблица 3.2 по рядам копии равна таблице базовой
    assert not MD.too_wide((dest / "GLAVA3.md").read_text(encoding="utf-8"))
    assert GK.parse_versiya(["--versiya", "K99.X", "--ryady", "/a", "--out", "/b"])[0] == "K99.X" and IK.parse_versiya(["--out", "/b", "--versiya", "K99.X", "--ryady", "/a"])[2].name == "b"
    assert GK.parse_versiya(["--out"]) is None and IK.parse_versiya(["--versiya", "x", "--out", "/b"]) is None
