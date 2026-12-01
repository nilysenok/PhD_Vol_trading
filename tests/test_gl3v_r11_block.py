"""Р8-R11 (Р9-T12b): закрытый выпуск FIX R11 — канал гибрида h1 = HGT (цикл 12), простые версии гибрида h5 = F5s и h22 = HS22ss (`hybrid.simple`), (131).

Тест читает манифест СВОЕГО выпуска R11: живой, пока он текущий, иначе архив `FIX/arhiv/FIX_h<h>_<rev8>.json` (`gl3v_r12_helpers`), а не «текущий код = 11» (классы № 178/215, № 224 г).
Мутанты на копии манифеста R11: подмена ряда или числа простой версии; манифест R11 без блока `simple`; проверка видит выпуск R10 без `simple` зелёным.
Числа блока сверяются с независимым путём — таблицей `C12_FULL_V2.csv` (М17 full, `tabs.tables`). Заморозка R12 моделируется временным деревом (живой — R12, R11 — в архиве)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import gl3v_r12_helpers as H
from models_v2.gl3v.common import fix_h, fix_h_hyb as HB

ROOT = Path(__file__).resolve().parents[1]
C12 = ROOT / "docs/otchety/gl3v/T4/C12"
EXPECT = {1: ("T4C12H1.F", "HGT", None), 5: ("T4C9H5.F", "F5c", ("T4C12H5.F5s", "F5s")), 22: ("T4C9H22.F", "HS22", ("T4C12H22.HS22ss", "HS22ss"))}
CSV_NAME = {1: ("F", "B0"), 5: ("F5s", "B0"), 22: ("HS22ss", "B0")}  # строка М17 ряда и базы в C12_FULL_V2.csv


def _main_rows(h: int) -> pd.DataFrame:
    d = pd.read_csv(C12 / "C12_FULL_V2.csv")
    return d[d["h"] == h].set_index("series")


@pytest.fixture(scope="module")
def docs():
    return {h: H.load_release(h, 11)["hybrid"] for h in H.HS}


@pytest.fixture(scope="module")
def r11(tmp_path_factory):
    """Копия манифестов R11 как `FIX_h<h>.json` — вход `fix_h.check`."""
    return H.copy_release(11, tmp_path_factory.mktemp("fix_r11"))


def _load(out: Path, h: int) -> dict:
    return json.loads((out / f"FIX_h{h}.json").read_text(encoding="utf-8"))


def _write(doc: dict, h: int, tmp_path: Path) -> Path:
    d = tmp_path / "fx"
    d.mkdir()
    (d / f"FIX_h{h}.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return d


def test_release_is_11():
    for h in H.HS:
        assert H.load_release(h, 11)["release"] == 11


@pytest.mark.parametrize("h", (1, 5, 22))
def test_channel_and_simple_ids(docs, h):
    b, (cid, stage, sp) = docs[h], EXPECT[h]
    assert b["problems"] == [] and b["id"] == cid and b["stage"] == stage and b["role"] == "hybrid"
    if sp is None:
        assert "simple" not in b  # h1: HGT — и точная, и простая (HGMb не принята правилом 3)
    else:
        s = b["simple"]
        assert s["problems"] == [] and (s["id"], s["stage"], s["role"]) == (sp[0], sp[1], "hybrid_simple")
        assert s["frame"]["file"] != b["frame"]["file"] and s["verify"]["status"] in HB.OK


@pytest.mark.parametrize("h", (1, 5, 22))
def test_numbers_equal_independent_report_table(docs, h):
    """М17 full ряда и базы блока = таблица V2 отчёта (другой путь: `tabs.tables`); у h5 и h22 — числа простой версии, у h1 — канала."""
    b = docs[h].get("simple") or docs[h]
    rows, (nm, base) = _main_rows(h), CSV_NAME[h]
    assert abs(b["numbers"]["m17_full"] - rows.loc[nm, "m17"]) < 5e-5 and abs(b["numbers"]["m17_full_b0"] - rows.loc[base, "m17"]) < 5e-5


def test_simple_is_not_the_channel(docs):
    for h in (5, 22):
        assert abs(docs[h]["simple"]["numbers"]["m17_full"] - docs[h]["numbers"]["m17_full"]) > 1e-6  # мутант «простая = канал» дал бы одно число


@pytest.mark.parametrize("h", (5, 22))
def test_simple_series_files_exist_and_verdict_in_manifest(docs, h):
    """Ряды простой версии лежат на диске, вердикт проверки записан (в R11 «нет вердикта» = отказ заморозки)."""
    s = docs[h]["simple"]
    assert s["series"] and all((ROOT / f).exists() for f in s["series"]) and s["verify"]["status"] in HB.OK


def test_r11_manifests_check_green_with_current_code(r11, capsys):
    """Закрытый выпуск проверяется своим составом: ряды и числа R11 совпали, код — предупреждение (кодом R12 не краснеет)."""
    assert all(fix_h.check(h, r11) == 0 for h in H.HS)
    assert _load(r11, 5)["hybrid"]["simple"]["id"] == "T4C12H5.F5s" and "simple" not in _load(r11, 1)["hybrid"]


def test_mutation_simple_series_substituted_is_red(r11, tmp_path, capsys):
    fz = _load(r11, 5)
    k = next(iter(fz["hybrid"]["simple"]["series"]))
    fz["hybrid"]["simple"]["series"][k] = "0" * 64
    assert fix_h.check(5, _write(fz, 5, tmp_path)) == 1
    assert "простая" in capsys.readouterr().out


def test_mutation_simple_number_changed_is_red(r11, tmp_path, capsys):
    fz = _load(r11, 5)
    fz["hybrid"]["simple"]["numbers"]["m17_full"] += 0.01
    assert fix_h.check(5, _write(fz, 5, tmp_path)) == 1
    assert "m17_full" in capsys.readouterr().out


def test_mutation_r11_manifest_without_simple_block_is_red(r11, tmp_path, capsys):
    fz = _load(r11, 5)
    del fz["hybrid"]["simple"]
    assert fix_h.check(5, _write(fz, 5, tmp_path)) == 1
    assert "hybrid.simple" in capsys.readouterr().out


def test_r10_manifest_without_simple_stays_green(r11, tmp_path):
    """Манифест выпуска до R11 (release 10) блока `simple` не требует: закрытый выпуск проверяется своим составом."""
    fz = _load(r11, 5)
    del fz["hybrid"]["simple"]
    fz["release"] = 10
    assert fix_h.check(5, _write(fz, 5, tmp_path)) == 0


def test_after_r12_freeze_r11_is_found_in_archive(tmp_path):
    """Состояние после заморозки R12: живой манифест — R12, R11 — в архиве под именем коммита R12; поиск выпуска находит архив, а не живой."""
    live, arch = tmp_path / "live", tmp_path / "live/arhiv"
    arch.mkdir(parents=True)
    for h in H.HS:
        d11 = H.load_release(h, 11)
        (arch / f"FIX_h{h}_12345678.json").write_text(json.dumps(d11), encoding="utf-8")
        (arch / f"FIX_h{h}_aaaaaaaa.json").write_text(json.dumps(d11 | {"release": 10}), encoding="utf-8")
        (live / f"FIX_h{h}.json").write_text(json.dumps(d11 | {"release": 12}), encoding="utf-8")
        assert H.find_release(h, 11, live) == arch / f"FIX_h{h}_12345678.json" and H.find_release(h, 12, live) == live / f"FIX_h{h}.json"
    out = H.copy_release(11, tmp_path / "out", live)
    assert all(fix_h.check(h, out) == 0 for h in H.HS)
    with pytest.raises(FileNotFoundError):
        H.find_release(5, 13, live)
