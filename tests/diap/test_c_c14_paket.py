"""Ц19п: пакет «для лучшего варианта» для всех описаний C13 (16) и C14 (12): текст правил и таблица соседей собираются без отказа,
строки ≤ 60 знаков; отличие вложенного поля участника описывается словами. Синтетика и карточки, данных и сети нет.
Каталог кода — `C_DIAP_SKRIPTY` (мутации подкладываются в копию): отличие вложенного поля пропущено молча; подпись 61 знак."""
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import c_variant as V  # noqa: E402
import luchshij_c_portfel as PF  # noqa: E402
import luchshij_c_tekst as TX  # noqa: E402
import luchshij_c_ustoj as US  # noqa: E402

KART = Path(__file__).resolve().parents[2] / "docs/plany/diap/kartochki"


def opisaniya(karta):
    d = json.loads((KART / f"{karta}_varianty.json").read_text(encoding="utf-8"))
    return [(v["nomer"], V.normalizovat(v["opisanie"])) for v in d["varianty"]]


VSE = opisaniya("C13") + opisaniya("C14")


def test_chislo_opisanij():
    assert len(opisaniya("C13")) == 16 and len(opisaniya("C14")) == 12


@pytest.mark.parametrize("nomer,op", VSE, ids=[str(n) for n, _ in VSE])
def test_tekst_i_sosedi_sobirayutsya_do_60_znakov(nomer, op):
    TX.proverit_polya(op)
    assert TX.pravila_slovami(op)
    ss = US.sosedi(op)
    for s in ss:
        t = TX.opisat_soseda(s["parametr"], s["kuda"])
        assert len(TX.stroka(t)) <= 60, (nomer, t)


def test_1401_otbor_bumag_i_vhod_slovami():
    op = dict(VSE)[1401]
    t = "\n".join(TX.pravila_slovami(op))
    assert "отбор бумаг: по прошлому результату" in t and "отложенный вход, не раньше: 18:30" in t
    assert "min_mes" not in t and "porog" not in t  # умолчания внутри словаря в текст не выносятся


def test_nevedomoe_vlozhennoe_pole_otkaz():
    with pytest.raises(TX.OtkazTeksta, match="нет русского названия"):
        PF._otlichiya({"otbor_bumag": {"shag": "kvartal", "okno_mes": None, "min_mes": 6, "porog": 0.0, "top_k": None, "zzz": 1}}, {})


def test_podpis_portfelya_vtorogo_pravila_pomeshchaetsya():
    for p, k in (("portfel.vtoroe.otkl_atr", "0,4→0,3"), ("portfel.vtoroe.okno_vhoda[0]", "11:00→11:30")):
        assert len(TX.stroka(TX.opisat_soseda(p, k))) <= 60


def test_mutaciya_61_znak_otkaz():
    with pytest.raises(ValueError, match="длиннее 60"):
        TX.stroka("x" * 61)
    TX.stroka("x" * 60)


def test_mutaciya_otlichie_ne_propuskaetsya_molcha():
    """Подложенная ошибка «отличие пропущено»: участник с отбором бумаг обязан дать слова об отборе, иначе тест падает."""
    op = dict(VSE)[1401]
    zameny = op["portfel"]
    baza = {k: v for k, v in op.items() if k not in ("portfel", "razmer")}
    s = [PF._otlichiya(z, baza) for z in zameny]
    assert all(("отбор бумаг" in x) == ("otbor_bumag" in z) for x, z in zip(s, zameny))
    assert any("otbor_bumag" in z for z in zameny)
