"""M9a, замечание 8 аналитика кода круга 4: мутации кода отчёта, выжившие в кругах 2–3 (m_otchet_chtenie.py, m_otchet_pravilo.py,
m_otchet_glavnoe.py, m_itog_fakty.py, m_otchet_prilozhenie.py). Файлы кода отчёта правит другой лист — здесь только тесты на их
публичные функции; отдельный файл, чтобы смена отчёта не красила тесты движка. Синтетика: словари вариантов и маленький каталог diap."""
import sys
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))

import m_itog_fakty as K  # noqa: E402
import m_itog_znachit as Z  # noqa: E402
import m_otchet_chtenie as C  # noqa: E402
import m_otchet_glavnoe as G  # noqa: E402
import m_otchet_pravilo as P  # noqa: E402
import m_otchet_prilozhenie as PR  # noqa: E402
from test_m_otchet_pomoshch import ZHURNAL, postroit, stroka  # noqa: E402

D = Decimal


def variant(krug, nomer, mera, s="S5", otkl=None, chestnyj=True, pustoj=False):
    otkl = otkl or {p: D("0.1") for p in C.POKAZ}
    return {"krug": krug, "nomer": nomer, "strategiya": s, "mera": D(mera), "chestnyj": chestnyj, "pustoj": pustoj, "otkl": otkl}


# --- мера строки таблицы — наибольшее из шести отклонений (ch2_otchet_mera_ne_max) --------------------------------------------
def test_m_krug5_vo_mera_ne_ravna_naibolshemu_otkloneniyu_otkaz(tmp_path):
    zn = [0.3, 2.0, 1.0, 1.0, -2.0, 50.0]  # S5: отклонения 0,7 / 0 / 0 / 0 / 0 / 0
    for isporcheno, ozhidanie in (({}, True), ({"mera_strategii": "0.500000"}, False), ({"mera_strategii": "0.700001"}, True)):
        r = {**stroka(1, 1, "S5", zn), **isporcheno}
        diap = postroit(tmp_path / f"{len(isporcheno)}{isporcheno.get('mera_strategii', '')}", krug1=[r, stroka(1, 1, "S6", [0.3, 4.0, 3.0, 2.0, -5.0, 60.0])])
        ctx = C.Kontekst(diap)
        if ozhidanie:
            assert C.varianty(ctx)[0]["mera"] == D(r["mera_strategii"])
        else:
            with pytest.raises(C.Otkaz, match="мера не равна наибольшему из шести отклонений"):
                C.varianty(ctx)


# --- база — круг 1, № 1 своей стратегии (ch2_otchet_baza_ne_krug1_pravilo / _glavnoe) -------------------------------------------
def test_m_krug5_vo_uluchshil_bazu_baza_tolko_iz_kruga_1():
    chuzhaya = variant(2, 1, "0.30")  # № 1 круга 2 стоит в списке раньше — но базой не является
    baza = variant(1, 1, "0.50")
    v = variant(2, 5, "0.40")
    assert P.uluchshil_bazu([chuzhaya, baza, v], v) is True  # 0,40 < 0,50 (база круга 1), а не 0,40 < 0,30
    assert P.uluchshil_bazu([chuzhaya, baza, variant(2, 6, "0.55")], variant(2, 6, "0.55")) is False
    assert P.uluchshil_bazu([chuzhaya, variant(1, 1, "0.50", s="S6"), v], v) is False  # база другой стратегии не берётся


def test_m_krug5_vo_za_schet_chego_snizilos_otnositelno_bazy_kruga_1():
    chuzhaya = variant(2, 1, "0.30", otkl={**{p: D("0.30") for p in C.POKAZ}, "sharpe_ew": D("0.01")})
    baza = variant(1, 1, "0.50", otkl={**{p: D("0.10") for p in C.POKAZ}, "dohodnost_pct": D("0.50")})
    v = variant(2, 5, "0.40", otkl={**{p: D("0.10") for p in C.POKAZ}, "dohodnost_pct": D("0.20")})
    t = G._za_schet([chuzhaya, baza, v], v)
    assert "против базы мера 50,0 % → 40,0 %" in t and "доходность" in t, t  # снижение — по базе круга 1 (доходность 50 → 20 %)
    assert "это сама база" in G._za_schet([chuzhaya, baza], baza)


# --- «формально»: экспозиция — строго меньше десятой части цели (n_formalno_ekspoziciya_le) -------------------------------------
@pytest.mark.parametrize("expo,formalno", [("0.0999", True), ("0.1", False), ("0.1001", False)])
def test_m_krug5_vo_formalno_granica_desyatoj_chasti_celi(monkeypatch, expo, formalno):
    monkeypatch.setattr(K, "dolya_krupnejshej", lambda ctx, v: None)
    v = {"strategiya": "S5", "krug": 2, "nomer": 1, "vhodov": 17, "pokaz": {"ekspoziciya_pct": D(expo)}}
    prichiny = K.prichiny_formalnosti(None, v, {("S5", "ekspoziciya_pct"): D("1.0")})
    assert bool(prichiny) is formalno, prichiny
    assert not K.prichiny_formalnosti(None, {**v, "vhodov": 17, "pokaz": {"ekspoziciya_pct": D("1.0")}}, {("S5", "ekspoziciya_pct"): D("1.0")})  # ровно 17 входов — не формально
    assert K.prichiny_formalnosti(None, {**v, "vhodov": 16, "pokaz": {"ekspoziciya_pct": D("1.0")}}, {("S5", "ekspoziciya_pct"): D("1.0")})


# --- один факт про меру и Шарп: «ниже 100 %» — строго (n_mera_menshe_100_le) -------------------------------------------------------
def test_m_krug5_vo_mera_rovno_100_procentov_ne_nizhe_100(monkeypatch):
    def s(mera, sharpe_vyshe):
        return {**variant(1, 1, mera), "sharpe_vyshe": sharpe_vyshe, "pokaz": {"dohodnost_pct": D(0)}}

    vs = [s("1", False), {**s("0.9", True), "nomer": 2}]  # № 1: мера ровно 100 % и Шарп не выше нуля — в оба множества не входит
    monkeypatch.setattr(K.C, "varianty", lambda ctx: [{**v, "strategiya": st} for st in C.STRATEGII for v in vs])
    t = K.odin_fakt_mera_i_sharpe(None)
    assert "одни и те же честные торгующие варианты" in t and "S5: 1 из 2" in t, t


# --- хэш журнала содержит слова владельца о тексте диссертации (n_hesh_zhurnala_bez_resheniya) ------------------------------------
def test_m_krug5_vo_hesh_zhurnala_menyaetsya_ot_citaty_resheniya(tmp_path):
    diap1 = postroit(tmp_path / "a")
    diap2 = postroit(tmp_path / "b")
    (diap2 / "ZHURNAL.md").write_text(ZHURNAL + f"\n- Решение владельца: «{Z.FRAZA_VLADELCA}» (текст диссертации).\n", encoding="utf-8")
    assert Z.tsitata_resheniya(C.Kontekst(diap1)) is None and Z.tsitata_resheniya(C.Kontekst(diap2)) == Z.FRAZA_VLADELCA
    h1, h2 = PR.hesh_zhurnala(C.Kontekst(diap1)), PR.hesh_zhurnala(C.Kontekst(diap2))
    assert h1 and h2 and h1 != h2  # цитируемые части журнала те же, различие — только решение владельца
    assert PR.tsitaty(C.Kontekst(diap1)) == PR.tsitaty(C.Kontekst(diap2))
