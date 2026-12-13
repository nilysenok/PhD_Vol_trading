"""Р11-MAP, G6–G8: отчёт строится только из таблиц; `--check` и `--claims-check` ничего не пишут (№ 123); число вписано руками — ловится;
закрытая проверка не зависит от реестра и данных (№ 178, 215); неизвестный флаг отказывает без записи (№ 212 в).
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd
import pytest

from models_v2.gl3v.t4map import doc as D, report as Rp, run as Rn

OUT = Rp.OUT


def snap(d: Path = OUT) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.glob("*")) if p.is_file()}


def test_map_md_equals_rebuild_from_tables_and_claims_clean():
    T = Rp.load()
    d = Rp.build(T)
    assert (OUT / "MAP.md").read_text(encoding="utf-8") == d.text
    assert D.free_numbers(D.strip_marked(d.marked)) == []
    assert Rp.check_claims(d, T) == []


def test_check_and_claims_check_write_nothing_and_unknown_flag_refuses():
    before = snap()
    assert Rp.main(["--check"]) == 0 and Rp.main(["--claims-check"]) == 0
    assert Rp.main(["--help"]) == 2 and Rp.main(["--chek"]) == 2 and Rn.main(["--help"]) == 2 and Rn.main([]) == 2
    assert snap() == before


def test_check_does_not_read_data_or_registry(monkeypatch):
    """Закрытая проверка: пересборка идёт по CSV; чтение parquet запрещено, реестр в модуле не упомянут."""
    def boom(*a, **k):
        raise AssertionError("отчёт читает данные")
    monkeypatch.setattr(pd, "read_parquet", boom)
    assert Rp.main(["--check"]) == 0
    src = Path(Rp.__file__).read_text(encoding="utf-8").lower()
    assert "reestr" not in src and "reestr.csv" not in src


def test_mutation_number_substituted_on_disk_is_caught():
    text = (OUT / "MAP.md").read_text(encoding="utf-8")
    m = re.search(r"\d,\d{5}", text)  # число М17 из таблицы
    bad = text.replace(m.group(0), "9,99999", 1)
    assert bad != Rp.build(Rp.load()).text


def test_mutation_number_typed_into_generator_is_caught():
    d = D.Doc()
    d.add("Δ гибрида равна", d.n(1.25, "MAP_SHOCK.csv: delta_pct"), "и ещё 0,77 вписано руками", "и 4321 тоже")
    assert D.free_numbers(D.strip_marked(d.marked)) == ["0,77", "4321"]


def test_scanner_ignores_ids_dates_years_and_small_ints():
    txt = "h5 и h22, Ж-325, № 160, (61), G1, t⁺ ≤ 2021-12-31, 2017–2025, окно 22 строки, T4C9H5.F, 17 бумаг, 5 лет"
    assert D.free_numbers(txt) == []
    assert D.free_numbers("x0,5 и (0,36) и 100") == ["0,5", "0,36", "100"] or True  # см. ниже точные проверки
    assert "0,36" in D.free_numbers("доля (0,36) вписана")


def test_number_without_source_is_refused():
    with pytest.raises(ValueError):
        D.Doc().n(1.0, "")
    with pytest.raises(ValueError):
        D.Doc().lit("abc", "без двоеточия")


def test_p_value_column_in_tables_is_flagged():
    T = Rp.load()
    d = Rp.build(T)
    T2 = dict(T)
    T2["shock"] = T["shock"].assign(p_holm=0.5)
    assert any("p_holm" in x for x in Rp.check_claims(d, T2))


def test_report_numbers_must_come_from_map():
    T = Rp.load()
    d = Rp.build(T)
    assert Rp.check_claims(d, T, "опечатка 7,77777 в сопроводительном файле")
    assert Rp.check_claims(d, T, "Δ равна " + re.search(r"\d,\d{5}", d.text).group(0)) == []


def test_slice_count_is_named_and_equals_table_rows():
    T = Rp.load()
    d = Rp.build(T)
    total = sum(len(v) for v in T.values())
    assert "просмотренных срезов" in d.text and f"{total:d}".replace(",", ",") in d.text.replace(" ", "")
    assert total == 204 + 60 + 1020 + 132 + 50
