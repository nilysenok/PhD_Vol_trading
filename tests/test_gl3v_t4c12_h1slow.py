"""Р7-C12, K12-2: полный счёт h1 на синтетике (правила 1–5, вложение 1, к2, запись и `--check`) — ≈ 2 минуты, под `C12_SLOW=1` (как `AL_SLOW`); в общем быстром прогоне пропускается.
Боевых данных и боевого реестра не касается (реестр и каталог рядов — в tmp_path)."""
from __future__ import annotations

import os

import numpy as np
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c12 import calc12 as CA, io12 as IO, ladder12 as LD
from tests.gl3v_t4c12_helpers import frame1
from tests.gl3v_t4c9_helpers import SHA, no_real_registry_writes  # noqa: F401

pytestmark = [pytest.mark.skipif(os.environ.get("C12_SLOW") != "1", reason="C12_SLOW=1: полный счёт h1 ≈ 2 мин"), pytest.mark.usefixtures("no_real_registry_writes")]


@pytest.fixture(scope="module")
def unit():
    old = LD.N_PERM
    LD.N_PERM = 2
    try:
        return CA.compute_h1(frame1(), True, True, lambda *_: None)
    finally:
        LD.N_PERM = old


def bits(x):
    return np.ascontiguousarray(np.asarray(x, float)).view(np.int64)


def test_h1_rules_and_embedding(unit):
    u = unit
    assert u["emb"] == 0.0 and u["accepted"] == u["rows"]["HGT"]["pass"]
    assert u["exact"] == ("HGT" if u["accepted"] else "B0") and u["simple"] in (u["exact"], "HGTMb" if u["accepted"] else "HGMb")
    assert np.array_equal(bits(u["series"]["F"]), bits(u["series"][u["exact"]]))
    assert u["c2"]["seeds"] == [1, 2] and u["c2"]["n"] == 2 and u["c2"]["block"] == 22
    assert u["rows"]["HGT"]["m17_alt"] < u["rows"]["HGT"]["m17_base"]     # сигнал в ℓ5 найден
    assert set(u["mech"]) == {f"{a}|{b}" for a, b in LD.MECH[1]}
    assert set(CA.record_values(u)) == {"B0", "HGT", "HGTp", "HGTL", "HGTMb", "HGMb", "C1k", "C2k"}      # Г-пара G числа не пишет; HH½, F2f, F, HGr — справочные ряды


def test_report_build_check_and_mutants(unit, tmp_path, monkeypatch):
    """`rep12.outputs` по записанным единицам h1, h5, h22: сборка, `sync --check` (только чтение), мутанты: подменённое число, N Холма = строки, закрытая проверка от строк после цикла."""
    from models_v2.gl3v.t4c12 import rep12 as REP
    from models_v2.gl3v.t4c9 import rep9 as R9
    from tests.gl3v_t4c12_helpers import frame5, frame22
    monkeypatch.setattr(LD, "N_PERM", 2)
    reg, out, doc = tmp_path / "REESTR.csv", tmp_path / "out", tmp_path / "doc"
    out.mkdir()
    doc.mkdir()
    for h in LD.HS:
        for i in LD.registered(h):
            reestr.register(i, "T4", "C12", "dev", *SHA, "тест", reg, h=h)
    u5 = CA.compute_h5(frame5(), True, False, lambda *_: None)
    u22 = CA.compute_h22(frame22(), u5["flags"]["f5s_pass"], True, False, lambda *_: None)
    for h, u in ((1, unit), (5, u5), (22, u22)):
        IO.write_unit(IO.unit_path(h, out), u)
    o = REP.outputs(out, reg)
    assert set(o) == {"C12_DEV.md", "C12_R1.csv", "C12_SIMP.csv", "C12_MECH.csv", "C12_YEARS.csv", "C12_TICK.csv", "C12_SNAPS.csv"} and "N Холма = 13" in o["C12_DEV.md"]
    assert R9.sync(o, False, doc) == [] and R9.sync(o, True, doc) == []                    # запись новых файлов, затем сверка: расхождений нет
    before = {p.name: p.read_bytes() for p in doc.iterdir()}
    assert R9.sync(o, True, doc) == [] and {p.name: p.read_bytes() for p in doc.iterdir()} == before      # --check не пишет
    bad = dict(o, **{"C12_DEV.md": o["C12_DEV.md"].replace("N Холма = 13", "N Холма = 9")})   # подменённое число (N = строки) в отчёте
    assert R9.sync(bad, True, doc) == ["C12_DEV.md"]
    for j in range(5):                                                                    # строки реестра после цикла отчёт не меняют
        reestr.register(f"T4C13H1.X{j}", "T4", "C13", "dev", *SHA, "позднее", reg, h=1)
    assert R9.sync(REP.outputs(out, reg), True, doc) == []


def test_write_check_roundtrip(unit, tmp_path, monkeypatch):
    monkeypatch.setattr(LD, "N_PERM", 2)
    reg, out = tmp_path / "REESTR.csv", tmp_path / "out"
    out.mkdir()
    for i in LD.registered(1):
        reestr.register(i, "T4", "C12", "dev", *SHA, "тест", reg, h=1)
    assert IO.write_unit(IO.unit_path(1, out), unit) == "записан"
    assert IO.write_unit(IO.unit_path(1, out), unit) == "уже записан, содержимое то же"
    assert IO.record_all(unit, 1, reg) == 8
    assert IO.check_file(1, out, reg) == []
    with pytest.raises(FileExistsError):
        IO.write_unit(IO.unit_path(1, out), dict(unit, simple="HGT" if unit["simple"] != "HGT" else "B0"))
