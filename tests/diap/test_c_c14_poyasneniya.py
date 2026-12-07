"""Ц21а: раздел «Пояснения» в `cel/otchet.md` (после легенды, до таблицы владельца; строки ≤ 60; нет файла — раздела нет) и подпись соседа
портфеля, верная для всех участников. Синтетика. Каталог кода — `C_DIAP_SKRIPTY` (мутации подкладываются в копию)."""
import os
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c as C  # noqa: E402
import c_otchet as OT  # noqa: E402
import c_variant as V  # noqa: E402
import luchshij_c_portfel as PF  # noqa: E402
import luchshij_c_tekst as TX  # noqa: E402
import luchshij_c_ustoj as US  # noqa: E402
import test_c_c13_polya as P13  # noqa: E402
import test_c_otchet as TO  # noqa: E402
import test_c_otchet_dop as TOD  # noqa: E402

DLINNAYA = ("Круг 14, открытия 36–38. S5: портфель из десяти разных правил с отбором бумаг и без, вход сразу и в 18:30 — "
            "Шарп 0,62; портфель из восьми правил — 0,39.")
TEKST = f"# заголовок файла пропускается\n\n{DLINNAYA}\nКороткая.\n"


def _t(poyasneniya, umolchaniya=None):
    reestr, vorota = TOD.pary()
    return TOD.lines(TO.tablica(TOD.tekushchij(reestr), vorota, poyasneniya=poyasneniya, umolchaniya=umolchaniya))


def test_razdel_pechataetsya_posle_legendy_do_tablicy_vladelca():
    t = _t(TEKST, "У1. Умолчание.")
    i = t.index("Пояснения")
    assert t[i + 1] == "Круг 14, открытия 36–38. S5: портфель из десяти разных" and "Короткая." in t
    assert "# заголовок файла пропускается" not in t and t[i - 1] == ""
    j = t.index("Таблица владельца: проверка 2022 – 03.02.2026")
    assert i < j and t[j - 1] == "" and t.index("Короткая.") < j and t.index("Умолчания, принятые без владельца") > j
    assert all(len(s) <= 60 for s in t)  # перенос до 60 знаков, продолжение с отступом
    prod = [s for s in t[i + 1:j] if s.startswith("  ")]
    assert prod and all(len(s) <= 60 for s in t[i:j])


def test_stroka_61_znak_otkaz_a_slovo_58_prohodit():
    assert OT.stroki_poyasnenij("а" * 58)[-1] == "а" * 58
    with pytest.raises(OT.OtkazOtcheta):
        OT.stroki_poyasnenij("у " + "а" * 59)


def test_net_fajla_razdela_net_i_vyvod_prezhnij():
    prezhnij = _t(None, "У1.")
    assert "Пояснения" not in prezhnij and _t("# только комментарий\n\n", "У1.") == prezhnij
    assert OT.stroki_poyasnenij(None) == [] and OT.stroki_poyasnenij("") == []
    s_razdelom = _t(TEKST, "У1.")
    assert [s for s in s_razdelom if s not in _t(None, "У1.")] and "Пояснения" in s_razdelom


def test_komanda_otchet_chitaet_poyasneniya_iz_kataloga_reestra(tmp_path):
    TOD.TV.gotov(tmp_path)
    (tmp_path / "poyasneniya.md").write_text(TEKST, encoding="utf-8")
    assert C.main(["--otchet"], papka=tmp_path, dannye=TOD.P.Dannye(), pokaz=TOD.P.Pokaz()) == 0
    z = (tmp_path / "otchet.md").read_text(encoding="utf-8").split("\n")
    assert z.index("Пояснения") < z.index("Таблица владельца: проверка 2022 – 03.02.2026") and max(len(s) for s in z) <= 60
    (tmp_path / "poyasneniya.md").unlink()
    assert C.main(["--otchet"], papka=tmp_path, dannye=TOD.P.Dannye(), pokaz=TOD.P.Pokaz()) == 0
    assert "Пояснения" not in (tmp_path / "otchet.md").read_text(encoding="utf-8")


# ---------- подпись соседа портфеля ----------

def _kuda(zameny, parametr):
    op = V.normalizovat({**P13.B6, "portfel": zameny})
    return [s["kuda"] for s in US.sosedi(op) if s["parametr"] == "portfel." + parametr]


def test_podpis_raznye_ishodnye_chislo_slovami_dlya_vseh():
    kuda = _kuda([{"otkl_atr": 0.4}, {"otkl_atr": 0.6}], "otkl_atr")
    assert kuda == ["все→−0,1", "все→+0,1"]  # не «0,4→0,3» (значение первого участника)
    t = TX.opisat_soseda("portfel.otkl_atr", kuda[0])
    assert len(TX.stroka(t)) <= 60 and "(портфель): все → −0,1" in t and "0,4" not in t


def test_podpis_raznoe_vremya_slovami():
    kuda = _kuda(P13.ZAMENY_1305, "okno_vhoda[1]")
    assert kuda and all(re.fullmatch(r"все→\d+ мин (раньше|позже)", k) for k in kuda)
    assert {k.split()[-1] for k in kuda} == {"раньше", "позже"}
    for k in kuda:
        assert len(TX.stroka(TX.opisat_soseda("portfel.okno_vhoda[1]", k))) <= 60


def test_podpis_odinakovye_ishodnye_kak_prezhde():
    assert _kuda([{"otkl_atr": 0.4}, {"otkl_atr": 0.4, "top_n": 3}], "otkl_atr") == ["0,4→0,3", "0,4→0,5"]
    assert PF._podpis_soseda(["15:00→14:50", "15:00→14:50"]) == "15:00→14:50"


def test_podpis_funkciya_vse_vidy():
    assert PF._podpis_soseda(["15:00→14:50", "17:50→17:40"]) == "все→10 мин раньше"
    assert PF._podpis_soseda(["15:00–16:00→15:10–16:10", "11:00–12:00→11:10–12:10"]) == "все→10 мин позже"
    assert PF._podpis_soseda(["2→1,5", "3→2,5"]) == "все→−0,5"
    assert PF._podpis_soseda(["1→2", "3→4"]) == "все→+1"
    assert PF._podpis_soseda(["месяц→квартал", "полгода→квартал"]) == "все→квартал"
    assert PF._podpis_soseda(["1→2", "3→5"]) == "1→2; 3→5"  # сдвиг не общий — ничего не выдаём за общее
