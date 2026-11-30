"""Р8-R11: код выпуска FIX R11 — канал гибрида h1 = HGT (цикл 12), простые версии гибрида h5 = F5s и h22 = HS22ss (`hybrid.simple`), (131). Заморозка пишется только во временный каталог.

Мутанты: простая версия без файла / без вердикта в реестре; подмена ряда или числа простой версии в манифесте; манифест R11 без блока `simple`; простая версия, подставленная каналом (числа совпали бы).
Числа блока сверяются с независимым путём — таблицей `C12_FULL_V2.csv` (М17 full, `tabs.tables`), а не с тем же `_numbers`."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from models_v2.gl3v.common import fix_h, fix_h_hyb as HB, fix_h_r4 as R4

ROOT = Path(__file__).resolve().parents[1]
C12 = ROOT / "docs/otchety/gl3v/T4/C12"
EXPECT = {1: ("T4C12H1.F", "HGT", None), 5: ("T4C9H5.F", "F5c", ("T4C12H5.F5s", "F5s")), 22: ("T4C9H22.F", "HS22", ("T4C12H22.HS22ss", "HS22ss"))}
CSV_NAME = {1: ("F", "B0"), 5: ("F5s", "B0"), 22: ("HS22ss", "B0")}  # строка М17 ряда и базы в C12_FULL_V2.csv


def _main_rows(h: int) -> pd.DataFrame:
    d = pd.read_csv(C12 / "C12_FULL_V2.csv")
    return d[d["h"] == h].set_index("series")


@pytest.fixture(scope="module")
def blocks():
    return {h: HB.block(h) for h in (1, 5, 22)}


def test_release_is_11():
    assert R4.RELEASE == 11


@pytest.mark.parametrize("h", (1, 5, 22))
def test_channel_and_simple_ids(blocks, h):
    b, (cid, stage, sp) = blocks[h], EXPECT[h]
    assert b["problems"] == [] and b["id"] == cid and b["stage"] == stage and b["role"] == "hybrid"
    if sp is None:
        assert "simple" not in b  # h1: HGT — и точная, и простая (HGMb не принята правилом 3)
    else:
        s = b["simple"]
        assert s["problems"] == [] and (s["id"], s["stage"], s["role"]) == (sp[0], sp[1], "hybrid_simple")
        assert s["frame"]["file"] != b["frame"]["file"] and s["verify"]["status"] in HB.OK


@pytest.mark.parametrize("h", (1, 5, 22))
def test_numbers_equal_independent_report_table(blocks, h):
    """М17 full ряда и базы блока = таблица V2 отчёта (другой путь: `tabs.tables`); у h5 и h22 — числа простой версии, у h1 — канала."""
    b = blocks[h].get("simple") or blocks[h]
    rows, (nm, base) = _main_rows(h), CSV_NAME[h]
    assert abs(b["numbers"]["m17_full"] - rows.loc[nm, "m17"]) < 5e-5 and abs(b["numbers"]["m17_full_b0"] - rows.loc[base, "m17"]) < 5e-5


def test_simple_is_not_the_channel(blocks):
    for h in (5, 22):
        assert abs(blocks[h]["simple"]["numbers"]["m17_full"] - blocks[h]["numbers"]["m17_full"]) > 1e-6  # мутант «простая = канал» дал бы одно число


@pytest.mark.parametrize("h", (5, 22))
def test_mutation_simple_without_verdict_refuses(monkeypatch, h):
    monkeypatch.setattr(HB.V, "read_registry", lambda *a, **k: [])
    b = HB.block(h)
    assert any(x.startswith("простая версия:") and "нет вердикта" in x for x in b["problems"])
    assert fix_h.blockers({"teams": {}, "hybrid": b})


def test_mutation_simple_file_missing_refuses(monkeypatch):
    monkeypatch.setattr(HB, "T4", ROOT / "data/regen/gl3v/T4_net_r11")  # каталога рядов нет (не создаётся): отказ называет файлы, а не молча пропускает простую версию
    b = HB.block(5)
    assert b["problems"] and all("нет файла" in x for x in b["problems"])


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    out = tmp_path_factory.mktemp("fix_r11")
    for h in (1, 5):
        assert fix_h.freeze(h, "HEAD", out) == 0
    return out


def _load(out: Path, h: int) -> dict:
    return json.loads((out / f"FIX_h{h}.json").read_text(encoding="utf-8"))


def _write(out: Path, h: int, doc: dict, tmp_path: Path) -> Path:
    d = tmp_path / "fx"
    d.mkdir()
    (d / f"FIX_h{h}.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return d


def test_freeze_writes_release_11_with_simple_and_check_green(frozen, capsys):
    fz = _load(frozen, 5)
    assert fz["release"] == 11 and fz["hybrid"]["simple"]["id"] == "T4C12H5.F5s" and "simple" not in _load(frozen, 1)["hybrid"]
    assert fix_h.check(5, frozen) == 0 and fix_h.check(1, frozen) == 0


def test_mutation_simple_series_substituted_is_red(frozen, tmp_path, capsys):
    fz = _load(frozen, 5)
    k = next(iter(fz["hybrid"]["simple"]["series"]))
    fz["hybrid"]["simple"]["series"][k] = "0" * 64
    assert fix_h.check(5, _write(frozen, 5, fz, tmp_path)) == 1
    assert "простая" in capsys.readouterr().out


def test_mutation_simple_number_changed_is_red(frozen, tmp_path, capsys):
    fz = _load(frozen, 5)
    fz["hybrid"]["simple"]["numbers"]["m17_full"] += 0.01
    assert fix_h.check(5, _write(frozen, 5, fz, tmp_path)) == 1
    assert "m17_full" in capsys.readouterr().out


def test_mutation_r11_manifest_without_simple_block_is_red(frozen, tmp_path, capsys):
    fz = _load(frozen, 5)
    del fz["hybrid"]["simple"]
    assert fix_h.check(5, _write(frozen, 5, fz, tmp_path)) == 1
    assert "hybrid.simple" in capsys.readouterr().out


def test_r10_manifest_without_simple_stays_green(frozen, tmp_path):
    """Манифест выпуска до R11 (release 10) блока `simple` не требует: закрытый выпуск проверяется своим составом."""
    fz = _load(frozen, 5)
    del fz["hybrid"]["simple"]
    fz["release"] = 10
    assert fix_h.check(5, _write(frozen, 5, fz, tmp_path)) == 0

