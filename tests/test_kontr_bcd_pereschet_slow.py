"""K2 / G6: команда пересчёта на исходном файле прогнозов (17 бумаг, ≈ 3–4 мин на запуск; `KONTR_SLOW=1`).

Позиции A, B (как напечатано), B из V4, C, D = эталоны по всем клеткам; два запуска подряд — побитно равные файлы позиций;
шесть Шарпов B, C, D совпадают с файлом результатов (1e-9) и с напечатанным после округления.
"""
import hashlib
import json
import os

import pandas as pd
import pytest

from moex_volatility.kontr import dannye, pereschet

pytestmark = pytest.mark.skipif(os.environ.get("KONTR_SLOW") != "1", reason="медленный тест: KONTR_SLOW=1")
ISHODNYJ = dannye.DATA / "data" / "vpred_aligned.parquet"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def dva_zapuska(tmp_path_factory):
    kor = tmp_path_factory.mktemp("bcd")
    for i in (1, 2):
        assert pereschet.main(["--prognozy", str(ISHODNYJ), "--out", str(kor / f"r{i}"), "--processy", "6"]) == 0
    return kor / "r1", kor / "r2"


def test_sverka_s_etalonami_vse_kletki(dva_zapuska):
    itog = pd.read_csv(dva_zapuska[0] / "sverka_itog.csv")
    assert set(itog["approach"]) == {"A", "B_pechat", "B_v4", "C", "D"}
    assert (itog["kletok"] == 136).all() and (itog["polnostyu_sovpalo"] == 136).all()
    assert (itog["strok_kod"] == 36042).all() and (itog["strok_tolko_v_odnom"] == 0).all()
    assert (itog["max_abs_raznost_pozicii"] == 0).all() and (itog["max_abs_raznost_dohoda"] == 0).all()


def test_dva_zapuska_pobitno(dva_zapuska):
    a, b = dva_zapuska
    for p in sorted(a.glob("positions_*.parquet")):
        assert sha(p) == sha(b / p.name), p.name
    for imya in ("BCD_SVODKA.csv", "dnevnye_ryady_portfelej.csv", "sverka_itog.csv", "vybory_gorizontov.csv"):
        assert sha(a / imya) == sha(b / imya), imya


def test_shest_sharpov_bcd(dva_zapuska):
    sv = pd.read_csv(dva_zapuska[0] / "BCD_SVODKA.csv")
    sv = sv[sv["approach"].isin(["B_pechat", "C", "D"])]
    assert len(sv) == 6
    assert (sv["kod_minus_fajl"].abs() < 1e-9).all() and (sv["kod_minus_dnevnye"].abs() < 1e-9).all()
    assert sv["sovpadaet_s_napechatannym"].astype(bool).all()


def test_manifest_polnyj(dva_zapuska):
    m = json.loads((dva_zapuska[0] / "manifest.json").read_text())
    assert m["prognozy"]["sha256"] == "8906a88bd9c1f9e38f0c40af0310fa7bcee54903679a91df62544b222def0e1d"
    assert m["prognozy"]["ishodnyj_fajl_dissertacii"] is True
    assert m["prognozy"]["strok_otbrosheno_po_granice_dat"] == 0 and m["ceny"]["strok_otbrosheno_po_granice_dat"] == 0
    assert {"python", "numpy", "pandas", "numba", "pyarrow"} <= set(m["biblioteki"])
    assert any(k.endswith("strategies_walkforward_v4_1.py") for k in m["kod_vynesennyj_sha256"])
    assert any(k.endswith("kontr/pereschet.py") for k in m["moduli_kontr_sha256"])
    assert set(m["fajly_pozicij_sha256"]) == {f"positions_{k}.parquet" for k in
                                              ("A", "B_pechat", "B_bez_zagl", "B_v4", "C", "D")}
