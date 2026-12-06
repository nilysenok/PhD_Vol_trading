"""Блок 8, круг 2: ширина таблиц текстов пакетов (`ITOG.md`, `GLAVA3.md`, `ryady/README.md`, `OKNO.md` — не шире 60 ЗНАКОВ, не байтов), sha256 в README списком «файл — sha256» (совпадают с файлами), пример ряда в README исполняется,
версия как параметр сборки на копии рядов даёт те же числа и те же файлы рядов. Мутанты: широкая таблица; sha в таблице; пример без определения `d`; изменённый прогноз в копии ряда.
Блок 11 (06.12.2026): базовая — `K14.L6250.J5-6-8-10-12.W62.U125` (`ITOG2/`, `GLAVA3/`); `K11.Jl15` — строка сравнения (`SRAVN_K11/`, её 24 файла лежат и в `ITOG2/ryady/`). Каждая проверка — для обеих версий; тексты `SRAVN_K11/` добавлены к проверке ширины."""
from __future__ import annotations

import hashlib
import re
import shutil

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_gl3 import g3_komanda as GK, g3_versiya as GV
from models_v2.gl3v.harj_itog2 import i2_b11 as B, i2_komanda as IK, i2_md as MD, i2_poteri as PT, i2_ryady as X, i2_spec as S, i2_versiya as VR

NEW, OLD = B.BASE, B.OLD
DOCS = S.ROOT / "docs/plany/harj"
SRAVN = DOCS / "SRAVN_K11"
README = S.RYADY / "README.md"
TEXTS = {"ITOG.md": S.DOCS / "ITOG.md", "GLAVA3.md": DOCS / "GLAVA3/GLAVA3.md", "README.md": README, "OKNO.md": DOCS / "OKNO/OKNO.md",
         "SRAVN_K11/ITOG.md": SRAVN / "ITOG.md", "SRAVN_K11/GLAVA3.md": SRAVN / "GLAVA3.md", "SRAVN_K11/README.md": SRAVN / "ryady/README.md"}
pytestmark = pytest.mark.skipif(not all(p.exists() for p in TEXTS.values()), reason="выходы пакетов не собраны")
PKG = {NEW: {"itog": S.DOCS, "glava": DOCS / "GLAVA3", "rows": B.DATA[NEW]}, OLD: {"itog": SRAVN, "glava": SRAVN, "rows": B.DATA[OLD]}}
VIDS = pytest.mark.parametrize("vid", [NEW, OLD])


def test_all_tables_of_seven_texts_not_wider_than_60_characters():
    for name, p in TEXTS.items():
        text = p.read_text(encoding="utf-8")
        assert name.endswith("README.md") or text.count("|") > 50, name  # таблицы в тексте есть (в README — списки, таблиц нет)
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
    assert len(pairs) == 48 and len({n for n, _ in pairs}) == 48  # 24 файла базовой K14.W62 и 24 файла K11.Jl15: ряды full (6), ряды теста 2019 (6), потери (12) у каждой
    assert {n for n, _ in pairs} == {p.name for p in S.RYADY.glob("HARJ_*")} and sum(NEW in n for n, _ in pairs) == sum(OLD in n for n, _ in pairs) == 24
    for name, sha in pairs:
        assert hashlib.sha256((S.RYADY / name).read_bytes()).hexdigest() == sha, name


def test_comparison_package_readme_sha_is_list_and_equals_files():
    """Тот же список «файл — sha256» в README рядов пакета строки сравнения `SRAVN_K11/ryady/` (24 файла K11.Jl15, sha прежние = файлам в `ITOG2/ryady/`)."""
    text = TEXTS["SRAVN_K11/README.md"].read_text(encoding="utf-8")
    assert not [ln for ln in text.splitlines() if ln.startswith("|") and re.search(r"[0-9a-f]{64}", ln)]
    pairs = re.findall(r"^(HARJ_\S+\.(?:parquet|csv)) — ([0-9a-f]{64})$", text, flags=re.M)
    assert len(pairs) == 24 and len({n for n, _ in pairs}) == 24 and all(OLD in n for n, _ in pairs)
    for name, sha in pairs:
        assert hashlib.sha256((SRAVN / "ryady" / name).read_bytes()).hexdigest() == sha == hashlib.sha256((S.RYADY / name).read_bytes()).hexdigest(), name


def run_example(src: str) -> dict:
    ns: dict = {}
    exec(compile(src, "README", "exec"), ns)  # noqa: S102 — пример из README, запускается из корня репозитория
    return ns


def example_blocks(path) -> list:
    return [b for b in re.findall(r"```python\n(.*?)```", path.read_text(encoding="utf-8"), flags=re.S) if "v_m17" in b and "merge" not in b]


@pytest.mark.parametrize("path,n", [(README, 2), (TEXTS["SRAVN_K11/README.md"], 1)], ids=["ITOG2", "SRAVN_K11"])
def test_readme_example_runs_and_numbers_in_comments_equal_run(monkeypatch, path, n):
    """Примеры чтения файлов потерь из README исполняются: числа в комментариях равны запуску, мутант без определения `d` — NameError (пример d_t — в тесте ниже)."""
    monkeypatch.chdir(S.ROOT)
    blocks = example_blocks(path)
    assert len(blocks) == n
    for b in blocks:
        ns = run_example(b)
        said = re.findall(r"^(\w+) = .*# [^:]+: ([0-9.]+)$", b, flags=re.M)
        assert said and all(float(v) == pytest.approx(float(ns[k]), abs=5e-7) for k, v in said), said
        broken = re.sub(r'^d = pd\.read_parquet\(.*\)\n', "", b, count=1, flags=re.M)
        assert broken != b
        with pytest.raises(NameError):
            run_example(broken)  # мутант: пример без определения `d` — NameError, как в исходной ошибке


def test_readme_example_d_series_runs_and_sum_equals_m17_difference(monkeypatch):
    """Прежний тест (027964b2c) исполнял пример d_t из README и сверял сумму с М17; теперь пример (К8): K14.W62 (`a`) против K11.Jl15 (`b`): сумма = М17(b) − М17(a) = «разность_М17» в `DM_S_K11.csv`;
    числа в комментарии равны запуску; мутанты: без определения `a` или `b` — NameError, перепутанный знак — сумма не равна записи."""
    monkeypatch.chdir(S.ROOT)
    blocks = [b for b in re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), flags=re.S) if "d_t" in b and "merge" in b]
    assert len(blocks) == 1
    ns = run_example(blocks[0])
    a, b = ns["a"], ns["b"]
    m17 = lambda x: x[x["v_m17"]].groupby("ticker")["loss"].mean().mean()  # noqa: E731
    dm = pd.read_csv(S.DOCS / "DM_S_K11.csv", comment="#")
    rec = dm[(dm["окно"] == "full 2017–2025") & (dm["вариант"] == "проект") & (dm["h"] == 22)]["разность_М17"].iloc[0]
    assert ns["d_t"].sum() == pytest.approx(m17(b) - m17(a), rel=1e-9) == pytest.approx(rec, rel=1e-9)
    said = re.search(r"print\(len\(d_t\), d_t.sum\(\)\)\s+# (\d+) (-?[0-9.]+)", blocks[0]).groups()
    assert int(said[0]) == len(ns["d_t"]) and float(said[1]) == pytest.approx(ns["d_t"].sum(), abs=5e-7)  # числа в комментарии равны запуску
    for name in ("a", "b"):
        broken = re.sub(rf"^{name} = pd\.read_parquet\(.*\)\n", "", blocks[0], count=1, flags=re.M)
        assert broken != blocks[0]
        with pytest.raises(NameError):
            run_example(broken)  # мутант: пример без определения `a` / `b` — NameError, как в исходной ошибке
    flipped = run_example(blocks[0].replace('(m["loss_b"] - m["loss_a"])', '(m["loss_a"] - m["loss_b"])'))["d_t"].sum()
    assert flipped == pytest.approx(-ns["d_t"].sum()) and not np.isclose(flipped, rec)  # мутант: перепутан знак


def d_series(a: pd.DataFrame, b: pd.DataFrame) -> pd.Series:
    """Ряд d_t по описанию README: две модели в одной схеме (`b` — база), общие строки окна М17, вес строки 1 / (17 · n бумаги)."""
    m = a[a["v_m17"]].merge(b[b["v_m17"]], on=["ticker", "date"], suffixes=("_a", "_b"))
    n = m.groupby("ticker")["loss_a"].transform("size")
    return ((m["loss_b"] - m["loss_a"]) / (17 * n)).groupby(m["date"]).sum().sort_index()


def test_readme_d_series_by_description_sum_equals_m17_difference_and_dm_table():
    """README описывает сборку d_t по двум файлам потерь (кода-примера в README нет): ряд по описанию, база — K11.Jl15, версия — K14.W62: сумма = М17(K11.Jl15) − М17(K14.W62) = «разность_М17» в `DM_S_K11.csv`; перепутанный знак ловится."""
    dm = pd.read_csv(S.DOCS / "DM_S_K11.csv", comment="#")
    dm = dm[(dm["окно"] == "full 2017–2025") & (dm["вариант"] == "проект")].set_index("h")
    for h in S.HORIZONS:
        a, b = (PT.read("full", h, "parquet", S.RYADY, v) for v in (NEW, OLD))
        d = d_series(a, b)
        m17 = lambda x: x[x["v_m17"]].groupby("ticker")["loss"].mean().mean()  # noqa: E731
        assert d.sum() == pytest.approx(m17(b) - m17(a), rel=1e-9) == pytest.approx(dm.loc[h, "разность_М17"], rel=1e-9)
        assert len(d) == dm.loc[h, "дат"] and not np.isclose(-d.sum(), dm.loc[h, "разность_М17"])  # мутант «перепутан знак»


@pytest.fixture(scope="module")
def copies(tmp_path_factory):
    """Копии рядов версий (`ID.h{h}.full`, `ID.T2019_h{h}`, `ID.Y2026_h{h}`) в отдельных каталогах: K14.W62 из `CENTR/KANDIDAT`, K11.Jl15 из `SRAVN_K11` (`data/regen`)."""
    out = {}
    for vid in (NEW, OLD):
        d = tmp_path_factory.mktemp("proba")
        for h in S.HORIZONS:
            for n in (f"{vid}.h{h}.full.parquet", f"{vid}.T2019_h{h}.parquet", f"{vid}.Y2026_h{h}.parquet"):
                shutil.copy(B.DATA[vid] / n, d / n)
        out[vid] = d
    return out


@VIDS
def test_version_parameter_on_copy_gives_same_numbers_and_series(vid, copies, tmp_path):
    dest = tmp_path / "out"
    assert VR.out(vid, copies[vid], dest) == 0
    for n in ("PERIOD_CHISLA.csv", "PERIOD_D.csv", "PERIOD_GODA.csv"):
        assert (dest / n).read_bytes() == (PKG[vid]["itog"] / n).read_bytes(), n  # те же числа, что у пакета версии
    for f in (dest / "ryady").glob("HARJ_*"):
        assert f.read_bytes() == (S.RYADY / f.name).read_bytes(), f.name  # ряды, ряды теста 2019 и потери — побайтно
    assert len(list((dest / "ryady").glob("HARJ_*"))) == 24 and all(vid in f.name for f in (dest / "ryady").glob("HARJ_*"))
    itog = (dest / "ITOG.md").read_text(encoding="utf-8")
    assert vid in itog and not MD.too_wide(itog)


def test_version_parameter_catches_changed_forecast_and_names_by_version(copies, tmp_path):
    p = copies[NEW] / f"{NEW}.h1.full.parquet"
    d = pd.read_parquet(p)
    d["f"] = d["f"] * 1.05  # мутант: изменённый прогноз — числа обязаны измениться
    new = tmp_path / "kand"
    new.mkdir()
    for f in copies[NEW].glob("*.parquet"):
        shutil.copy(f, new / f.name.replace(NEW, "K99.X"))
    d.to_parquet(new / "K99.X.h1.full.parquet", index=False)
    dest = tmp_path / "out2"
    assert VR.out("K99.X", new, dest) == 0
    assert (dest / "ryady" / X.name(1, "parquet", "K99.X")).exists() and (dest / "ryady" / PT.name("full", 1, "csv", "K99.X")).exists()
    assert (dest / "PERIOD_CHISLA.csv").read_bytes() != (S.DOCS / "PERIOD_CHISLA.csv").read_bytes()
    with pytest.raises(FileNotFoundError):
        VR.load("K98.Нет", copies[NEW])


@VIDS
def test_gl3_version_parameter_gives_same_table_32_and_cli_parse(vid, copies, tmp_path):
    dest = tmp_path / "g3"
    assert GV.out(vid, copies[vid], dest) == 0
    body = lambda p: "\n".join(ln for ln in p.read_text(encoding="utf-8").splitlines() if not ln.startswith("#"))  # noqa: E731
    assert body(dest / "T3_2.csv") == body(PKG[vid]["glava"] / "T3_2.csv")  # таблица 3.2 по рядам копии равна таблице пакета версии
    assert not MD.too_wide((dest / "GLAVA3.md").read_text(encoding="utf-8"))
    assert GK.parse_versiya(["--versiya", "K99.X", "--ryady", "/a", "--out", "/b"])[0] == "K99.X" and IK.parse_versiya(["--out", "/b", "--versiya", "K99.X", "--ryady", "/a"])[2].name == "b"
    assert GK.parse_versiya(["--out"]) is None and IK.parse_versiya(["--versiya", "x", "--out", "/b"]) is None
