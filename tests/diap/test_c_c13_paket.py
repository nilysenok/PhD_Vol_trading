"""Ц18г: пакет «для лучшего варианта» с полем `portfel` — соседи (сдвиг всего портфеля) и фразы (ДОП6 раздел 6). Синтетика, данных и сети нет.
Каталог кода — `C_DIAP_SKRIPTY` (мутации подкладываются в копию): сдвинута только база; сдвинут один участник; фраза без доли; приставка потеряна."""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_portfel as CP  # noqa: E402
import c_variant as V  # noqa: E402
import luchshij_c_portfel as PF  # noqa: E402
import luchshij_c_tekst as TX  # noqa: E402
import luchshij_c_ustoj as US  # noqa: E402
from test_c_c13_polya import B6, ZAMENY_1304  # noqa: E402

OP = V.normalizovat({**B6, "portfel": ZAMENY_1304})
KUDA = {0.4: "0,4→0,3", 0.6: "0,6→0,7"}


def po_parametru(ss, imya):
    return [s for s in ss if s["parametr"] == "portfel." + imya]


def test_sosedi_1304_po_otkl_atr_vse_devyat_sdvinuty_na_shag():
    uch0 = CP.uchastniki(OP)
    ss = po_parametru(US.sosedi(OP), "otkl_atr")
    assert len(ss) == 2
    for s, d in zip(ss, (-0.1, 0.1)):  # порядок прежнего списка: вниз, затем вверх
        uch = CP.uchastniki(s["opisanie"])
        assert len(uch) == 9 and s["hash"] != V.hash_opisaniya(OP) and s["hash"] == V.hash_opisaniya(s["opisanie"])
        assert sorted(round(u["otkl_atr"], 6) for u in uch) == sorted(round(u["otkl_atr"] + d, 6) for u in uch0)
        assert sorted(u["filtr_obem"] for u in uch) == sorted(u["filtr_obem"] for u in uch0)  # остальные поля не тронуты
        assert s["opisanie"]["razmer"] == OP["razmer"] and len(s["opisanie"]["portfel"]) == 9  # K и размер не сдвигаются


def test_sosedi_1304_kuda_i_prefiks_podpis_do_60_znakov():
    ss = US.sosedi(OP)
    assert ss and all(s["parametr"].startswith("portfel.") for s in ss)
    assert [s["kuda"] for s in po_parametru(ss, "otkl_atr")] == ["все→−0,1", "все→+0,1"]  # у участников otkl_atr 0,4 / 0,5 / 0,6 (разные) — подпись общего сдвига, а не только первого (Ц21а)
    for s in ss:
        t = TX.opisat_soseda(s["parametr"], s["kuda"])
        if len(t) > 60:  # приставка к длинной подписи второго правила: прежний отказ по ширине (ДОП6 раздел 6)
            assert "(второе правило)" in t
            with pytest.raises(ValueError, match="длиннее 60"):
                TX.stroka(t)
        else:
            assert len(TX.stroka(t)) <= 60 and t.count("(портфель)") == 1
    assert TX.opisat_soseda("portfel.otkl_atr", "0,4→0,3") == "Порог отклонения от VWAP, ATR (портфель): 0,4 → 0,3"
    assert TX.opisat_soseda("portfel.vtoroe.otkl_atr", "1→0,9").endswith("(второе правило) (портфель): 1 → 0,9")
    assert {s["parametr"] for s in ss} >= {"portfel.filtr_obem", "portfel.vtoroe.otkl_atr", "portfel.vtoroe.ves_pervogo", "portfel.top_n"}


def test_sosed_baza_sdvinuta_vmeste_s_uchastnikami():
    s = po_parametru(US.sosedi(OP), "otkl_atr")[1]
    assert s["opisanie"]["otkl_atr"] == pytest.approx(0.6)  # база B: её сдвиг +0,1
    assert sorted({round(u["otkl_atr"], 6) for u in CP.uchastniki(s["opisanie"])}) == [0.5, 0.6, 0.7]


def test_uchastnik_bez_parametra_ne_menyaetsya():
    op = V.normalizovat({**B6, "portfel": [{"top_n": 3}, {"top_n": None}]})
    ss = po_parametru(US.sosedi(op), "top_n")
    assert [s["kuda"] for s in ss] == ["3→2", "3→4"]
    for s, n in zip(ss, (2, 4)):
        a, b = CP.uchastniki(s["opisanie"])
        assert {a.get("top_n"), b.get("top_n")} == {n, None}


def sdvigi_bez_vtorogo_u(nazvanie_polya, znachenie):
    """Обёртка прежнего списка сдвигов: у описания с `polem = znachenie` второй сдвиг параметра `otkl_atr` отброшен."""
    def f(op, bar):
        res = US.sdvigi_opisaniya(op, bar)
        if op.get(nazvanie_polya) == znachenie:
            res = [r for r in res if not (r[0] == "otkl_atr" and r[1].endswith("0,5"))]
        return res
    return f


def test_raznoe_chislo_sdvigov_soseda_net():
    op = V.normalizovat({**B6, "portfel": [{"otkl_atr": 0.4}, {"otkl_atr": 0.6}]})
    assert len(po_parametru(PF.sosedi(op, V, US.sdvigi_opisaniya), "otkl_atr")) == 2
    ss = PF.sosedi(op, V, sdvigi_bez_vtorogo_u("otkl_atr", 0.4))
    assert po_parametru(ss, "otkl_atr") == [] and po_parametru(ss, "filtr_obem")  # другие параметры — как были


def test_sovpavshie_uchastniki_soseda_net():
    op = V.normalizovat({**B6, "portfel": [{"otkl_atr": 0.4}, {"otkl_atr": 0.6}]})

    def vse_v_odno(o, bar):  # подложенный сдвиг: оба участника сдвигаются в одно и то же описание
        return [(p, k, {**n, "otkl_atr": 0.3} if p == "otkl_atr" else n) for p, k, n in US.sdvigi_opisaniya(o, bar)]
    assert po_parametru(PF.sosedi(op, V, vse_v_odno), "otkl_atr") == []


def test_nedopustimyj_uchastnik_soseda_net():
    op = V.normalizovat({**B6, "portfel": [{"otkl_atr": 0.4}, {"otkl_atr": 0.6}]})

    def otricatelnyj(o, bar):
        return [(p, k, {**n, "otkl_atr": -1.0} if p == "otkl_atr" else n) for p, k, n in US.sdvigi_opisaniya(o, bar)]
    assert po_parametru(PF.sosedi(op, V, otricatelnyj), "otkl_atr") == []


def test_bez_portfelya_sosedi_prezhnie(monkeypatch):
    baza = V.normalizovat(B6)
    monkeypatch.setattr(PF, "sosedi", lambda *a: pytest.fail("портфель не задан — код портфеля не зовётся"))
    ss = US.sosedi(baza)
    assert ss and not [s for s in ss if "portfel" in s["parametr"]] and "portfel" not in ss[0]["opisanie"]
    assert {(s["parametr"], s["kuda"]) for s in ss} >= {("otkl_atr", "0,5→0,4"), ("otkl_atr", "0,5→0,6")}


def test_fraza_nazyvaet_k_dolyu_i_otlichiya_kazhdogo():
    s = "\n".join(TX.pravila_slovami(OP))
    assert "9 участников" in s and "доля каждого 1/9" in s
    for i in range(1, 10):
        assert f"Участник {i}:" in s
    assert "Участник 1: порог объёма, ×: 2; порог отклонения от VWAP, ATR: 0,4." in s and "Участник 9: как база." in s  # центр {}
    assert "не больше N бумаг" in s and "комиссия — с изменения суммарной позиции" in s and "сделка участника с его долей" in s


def test_fraza_okno_vhoda_i_slovarnoe_pole_po_klyucham():
    op = V.normalizovat({**B6, "portfel": [{"okno_vhoda": ["11:00", "15:00"]}, {"propusk_indeks": {"rost_pct": 1.0}}]})
    s = "\n".join(PF.slovami(op))
    assert "2 участников" in s and "доля каждого 1/2" in s
    assert "Окно сигнала, конец: 15:00" not in s and "окно сигнала, конец: 15:00" in s  # начало 11:00 как у базы — не называется
    assert "окно сигнала, начало" not in s and "порог роста индекса, %: 1" in s


def test_pole_bez_nazvaniya_otkaz_teksta():
    op = V.normalizovat({**B6, "portfel": [{"vwap": "ned"}, {}]})
    with pytest.raises(TX.OtkazTeksta, match="vwap"):
        TX.pravila_slovami(op)


def test_bez_portfelya_tekst_bez_abzaca():
    assert "Портфель правил" not in "\n".join(TX.pravila_slovami(V.normalizovat(B6)))
    assert "portfel" in TX.POLYA_C13


def test_sverka_sdelok_dopisyvaet_vzaimozachet():
    import luchshij_c as LC
    vk = {"sdelok": 3, "k1": 1, "k5": 1, "dolya_1": 0.5, "dolya_5": 0.5, "sharpe_bez_luchshej": 1.0, "sharpe_bez_1": 1.0, "sharpe_bez_5": 1.0,
          "summa_rezultatov": 0.1, "summa_net": 0.09}
    sp = {"sharpe_osnovnoj": 1.0, "sharpe_diss": 1.0, "sharpe_bez_stavki": 1.0}
    s_portfel = "\n".join(LC._tekst_vklada(vk, sp, OP))
    assert "разность — комиссия, снятая взаимозачётом" in s_portfel
    assert "взаимозачёт" not in "\n".join(LC._tekst_vklada(vk, sp, V.normalizovat(B6))) + "\n".join(LC._tekst_vklada(vk, sp))
