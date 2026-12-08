"""Ц32б: поле `vyhod_rost` (ДОП7, C_KONTRAKT_DOP7.md) — синтетика с известным ответом, ответ посчитан руками в комментариях.

Конвенция баров (c_posle): poz[t] — позиция с открытия бара t; kod[t] — причина выхода на баре РЕШЕНИЯ t, исполнение — на баре t+1.
Ядро не считается: позиции и коды ядра заданы руками (правило действует поверх готового ядра, шаг 1б c_posle); поэтому «порча баров»
в тесте заглядывания меняет только бары, а не ядро. Лента: 2 бара дня входа (18:30, 18:40) и 6 баров дня выхода (10:00 … 10:50).

Проверки `prov_*` принимают модуль: тот же код гоняется на настоящем модуле и на мутантах (`test_c_c23_vyhod_rost_mut.py`).
Модули `c_vyhod_rost` и `c_variant` для мутантов грузятся из ТЕКСТА файла (`zagruzit`), без sys.path (как test_c_c14_blok_dni).
"""
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SK = Path(os.environ.get("C_DIAP_SKRIPTY") or Path(__file__).resolve().parents[2] / "scripts/diap")
sys.path.insert(0, str(SK))
import c_ispolnenie as I  # noqa: E402
import c_portfel as PF  # noqa: E402
import c_posle as P  # noqa: E402
import c_variant as V  # noqa: E402
import c_vyhod_rost as RV  # noqa: E402
import luchshij_c_tekst as TX  # noqa: E402

VREMYA, STOP, ROST = 1, 2, 9
KARTOCHKA = Path(__file__).resolve().parents[2] / "docs/plany/diap/kartochki/C14_varianty.json"
VREM = ["2021-03-01 18:30", "2021-03-01 18:40"] + [f"2021-03-02 10:{m:02d}" for m in range(0, 60, 10)]  # idx 0..7; 10:00 = idx 2
BAZA = {"strategiya": "S5", "tf": "M10", "storony": "long", "perenos": True, "derzhat_dnej": 1, "vremya_vyhoda": "10:30"}
S_DO = {"s": "10:00", "do": "10:50"}


def zagruzit(imya="c_vyhod_rost", zamena=()):
    """Модуль из текста файла с заменами (каждая — ровно одно вхождение)."""
    src = (SK / f"{imya}.py").read_text(encoding="utf-8")
    for staroe, novoe in zamena:
        assert src.count(staroe) == 1, staroe
        src = src.replace(staroe, novoe)
    m = types.ModuleType(imya + "_kopiya")
    exec(compile(src, imya + "_kopiya", "exec"), m.__dict__)
    return m


def lenta(o, c):
    t = pd.to_datetime(VREM)
    return pd.DataFrame({"vremya": t, "den": t.normalize(), "open": np.array(o, float), "close": np.array(c, float),
                         "i_setki": np.arange(8), "i_dnya": np.array([0, 0, 1, 1, 1, 1, 1, 1])})


def po_znaku(zn):
    """open = 100 + idx, close = open + zn[idx]: +1 растущий, −1 падающий, 0 — close == open."""
    o = 100.0 + np.arange(8)
    return lenta(o, o + np.array(zn, float))


def yadro(poz, e, kod_e=VREMYA):
    kod = np.zeros(8, np.int8)
    kod[e] = kod_e
    return np.array(poz, float), kod


def prim(VR, b, poz_kod, s="10:00", do="10:50"):
    poz, kod = VR.primenit(b, poz_kod[0].copy(), poz_kod[1].copy(), {"s": s, "do": do})
    return poz, kod


# ---------- проверки по поведению (на модуле VR) ----------

def prov_izvestnyj_otvet(VR):
    # Ядро держит до бара 10:20 (idx4), выход ядра исполнился бы на 10:30. День выхода: 10:00 падающий (103→102), 10:10 растущий (102→104).
    # Решение на закрытии 10:10 (idx3), исполнение по открытию 10:20 (idx4, open 105): poz = [1,1,1,1,0,0,0,0], причина rost на idx3.
    b = lenta([100, 101, 103, 102, 105, 107, 108, 109], [101, 102, 102, 104, 106, 108, 109, 109])
    poz, kod = prim(VR, b, yadro([1, 1, 1, 1, 1, 0, 0, 0], 4))
    np.testing.assert_array_equal(poz, [1, 1, 1, 1, 0, 0, 0, 0])
    assert kod[3] == ROST and kod[4] == 0 and (kod != VREMYA).all()
    sd = I.sdelki_iz_pozicij({"A": b}, {"A": poz}, {"A": kod})
    # раздел 3: Σ ln-частей = ln(101/100)+ln(102/101)+ln(103/102)+ln(102/103)+ln(104/102)+ln(105/104) = ln(1,05);
    # комиссия 0,0005·(|вход 1| + |выход 1|) = 0,001; цена выхода — open idx4 = 105; баров 4
    assert len(sd) == 1
    r = sd.iloc[0]
    assert (r["storona"], r["ves"], r["cena_vhoda"], r["cena_vyhoda"], r["barov"], r["prichina"]) == ("long", 1.0, 100.0, 105.0, 4, "rost")
    assert pd.Timestamp(r["vyhod"]) == pd.Timestamp("2021-03-02 10:20")
    assert r["rezultat"] == pytest.approx(np.log(1.05) - 0.001, abs=1e-12)


def prov_srok(VR):
    # Растущих до do = 10:40 нет (idx2…5 падающие); бар 10:40 (idx6) растущий, но он не раньше do. Ядро держит до idx6 (исполнение 10:50).
    # Решение на последнем баре до do (idx5, 10:30), исполнение по открытию бара do (idx6): poz = [1,1,1,1,1,1,0,0], причина vremya на idx5.
    b = po_znaku([1, 1, -1, -1, -1, -1, 1, 0])
    poz, kod = prim(VR, b, yadro([1] * 7 + [0], 6), do="10:40")
    np.testing.assert_array_equal(poz, [1, 1, 1, 1, 1, 1, 0, 0])
    assert kod[5] == VREMYA and kod[6] == 0 and (kod != ROST).all()


def prov_den_vhoda(VR):
    # (а) вход и выход ядра в один день (вход idx2 10:00, выход исполняется 10:40): растущий 10:10 в день входа выхода не вызывает.
    b = po_znaku([-1, -1, -1, 1, -1, -1, -1, 0])
    ya = yadro([0, 0, 1, 1, 1, 1, 0, 0], 5)
    poz, kod = prim(VR, b, ya)
    np.testing.assert_array_equal(poz, ya[0])
    np.testing.assert_array_equal(kod, ya[1])
    # (б) растущие бары дня входа (18:30, 18:40) при ночном отрезке не берутся: в день выхода растущего до do нет → vremya на последнем баре до do
    b = po_znaku([1, 1, -1, -1, -1, -1, 1, 0])
    poz, kod = prim(VR, b, yadro([1] * 7 + [0], 6), do="10:40")
    np.testing.assert_array_equal(poz[:2], [1, 1])
    assert (kod[:2] == 0).all() and kod[5] == VREMYA


def prov_close_ravno_open(VR):
    # Бар 10:10 (idx3) с close == open растущим не считается; других растущих до do = 10:40 нет → причина vremya, выход по открытию бара do.
    b = po_znaku([1, 1, -1, 0, -1, -1, -1, 0])
    poz, kod = prim(VR, b, yadro([1] * 7 + [0], 6), do="10:40")
    np.testing.assert_array_equal(poz, [1, 1, 1, 1, 1, 1, 0, 0])
    assert kod[5] == VREMYA and (kod != ROST).all()


def prov_bar_ranshe_s(VR):
    # s = 10:20: растущий 10:10 (idx3) раньше s не считается; 10:20 падающий; первый подходящий — 10:30 (idx5, растущий): решение на нём,
    # исполнение по открытию 10:40 (idx6): poz = [1,1,1,1,1,1,0,0], rost на idx5.
    b = po_znaku([1, 1, -1, 1, -1, 1, -1, 0])
    poz, kod = prim(VR, b, yadro([1] * 7 + [0], 6), s="10:20")
    np.testing.assert_array_equal(poz, [1, 1, 1, 1, 1, 1, 0, 0])
    assert kod[5] == ROST and kod[6] == 0


def prov_vyhod_pozzhe_yadra(VR):
    # Ядро выходит рано (последний бар idx3, исполнение 10:20 idx4), но растущий бар только 10:30 (idx5): позиция достраивается единицей
    # на барах 4 и 5, выход по открытию idx6: poz = [1,1,1,1,1,1,0,0], rost на idx5, код ядра на idx3 снят.
    b = po_znaku([1, 1, -1, -1, -1, 1, -1, 0])
    poz, kod = prim(VR, b, yadro([1, 1, 1, 1, 0, 0, 0, 0], 3))
    np.testing.assert_array_equal(poz, [1, 1, 1, 1, 1, 1, 0, 0])
    assert kod[5] == ROST and kod[3] == 0


def prov_prichina_yadra(VR):
    # Стоп ядра (kod=STOP на idx3, исполнение 10:20) раньше растущего бара 10:30 (idx5): ядро и причина не меняются.
    b = po_znaku([1, 1, -1, -1, -1, 1, -1, 0])
    ya = yadro([1, 1, 1, 1, 0, 0, 0, 0], 3, STOP)
    poz, kod = prim(VR, b, ya)
    np.testing.assert_array_equal(poz, ya[0])
    np.testing.assert_array_equal(kod, ya[1])


def prov_zaglyadyvanie(VR):
    # Чистая лента: решение на idx4 (10:20, первый растущий). Порча баров с номера k и позже (инверсия приращений; все растущие; все падающие)
    # не меняет poz[:k+1] (poz[t] зависит от баров ≤ t−1) и kod[:k] (kod[t] — решение на t).
    zn = np.array([1, 1, -1, -1, 1, -1, 1, 0])
    ya = yadro([1] * 7 + [0], 6)
    chist = prim(VR, po_znaku(zn), ya)
    assert chist[0].tolist() == [1, 1, 1, 1, 1, 0, 0, 0] and chist[1][4] == ROST
    for k in range(2, 8):
        for por in (-zn, np.ones(8), -np.ones(8)):
            z2 = np.where(np.arange(8) >= k, por, zn)
            poz, kod = prim(VR, po_znaku(z2), ya)
            np.testing.assert_array_equal(poz[:k + 1], chist[0][:k + 1], err_msg=f"k={k}")
            np.testing.assert_array_equal(kod[:k], chist[1][:k], err_msg=f"k={k}")


PROVERKI = {"izvestnyj_otvet": prov_izvestnyj_otvet, "srok": prov_srok, "den_vhoda": prov_den_vhoda, "close_ravno_open": prov_close_ravno_open,
            "bar_ranshe_s": prov_bar_ranshe_s, "vyhod_pozzhe_yadra": prov_vyhod_pozzhe_yadra, "prichina_yadra": prov_prichina_yadra,
            "zaglyadyvanie": prov_zaglyadyvanie}


def prov_hash_null(Var):
    """null = нет поля: канон без ключа, хэш прежний (на синтетике и на описании без portfel)."""
    for op in (BAZA, {**BAZA, "rezhim": "proboj", "filtr_obem": 2.0, "urovni": ["R3"], "podtverzhdenie": True}, {"strategiya": "S6"}):
        s_null = {**op, "vyhod_rost": None}
        assert "vyhod_rost" not in Var.normalizovat(s_null)
        assert Var.normalizovat(s_null) == Var.normalizovat(op)
        assert Var.hash_opisaniya(s_null) == Var.hash_opisaniya(op)


@pytest.mark.parametrize("imya", sorted(PROVERKI))
def test_povedenie_pravila(imya):
    PROVERKI[imya](RV)


def test_hash_null_sintetika():
    prov_hash_null(V)


# ---------- полный путь c_posle (ядро подменено заготовкой) ----------

def rynok_iz(b):
    return {"bumagi": ["A"], "bary": {"A": b}, "setka": pd.DatetimeIndex(b["vremya"]), "dni": pd.DatetimeIndex(b["den"].unique()),
            "tf": "M10", "klyuch": "sintetika"}


@pytest.fixture
def jadro(monkeypatch):
    def ustanovit(poz, kod):
        monkeypatch.setattr(P, "_pravila", lambda rynok, op, zapret=None: [{"op": op, "poz": {"A": poz.copy()}, "kod": {"A": kod.copy()}, "sob": None}])
    return ustanovit


def test_izvestnyj_otvet_cherez_c_posle(jadro):
    b = lenta([100, 101, 103, 102, 105, 107, 108, 109], [101, 102, 102, 104, 106, 108, 109, 109])
    jadro(*yadro([1, 1, 1, 1, 1, 0, 0, 0], 4))
    poz, sd = P.schitat(rynok_iz(b), V.normalizovat({**BAZA, "vyhod_rost": S_DO}))
    np.testing.assert_array_equal(poz["A"], [1, 1, 1, 1, 0, 0, 0, 0])
    assert sd.iloc[0]["prichina"] == "rost" and sd.iloc[0]["rezultat"] == pytest.approx(np.log(1.05) - 0.001, abs=1e-12)


def test_poryadok_prichin_stop_ranshe_rosta(jadro):
    # Ядро держит до idx4. Вход open[0] = 100, стоп 1 % → уровень 99; close idx2 = 98 → стоп на idx2 (падающий бар), раньше растущего idx3.
    # Шаг 1б: решение на idx3 (rost), poz = [1,1,1,1,0,…]; шаг 4: стоп на idx2 → poz[3] = 0, kod[2] = STOP, rost на idx3 снят.
    b = lenta([100, 101, 103, 102, 105, 107, 108, 109], [101, 102, 98, 104, 106, 108, 109, 109])
    jadro(*yadro([1, 1, 1, 1, 1, 0, 0, 0], 4))
    poz, sd = P.schitat(rynok_iz(b), V.normalizovat({**BAZA, "vyhod_rost": S_DO, "stop_pct": 1.0}))
    np.testing.assert_array_equal(poz["A"], [1, 1, 1, 0, 0, 0, 0, 0])
    assert len(sd) == 1 and sd.iloc[0]["prichina"] == "stop"


def test_null_pozicii_pobitno_prezhnie_i_pravilo_ne_vyzyvaetsya(jadro, monkeypatch):
    b = po_znaku([1, 1, -1, 1, -1, -1, -1, 0])
    jadro(*yadro([1, 1, 1, 1, 1, 0, 0, 0], 4))
    op = V.normalizovat(BAZA)
    monkeypatch.setattr(RV, "primenit", lambda *a: pytest.fail("правило вызвано при vyhod_rost = null"))
    p0, s0 = P.schitat(rynok_iz(b), op)
    p1, s1 = P.schitat(rynok_iz(b), {**op, "vyhod_rost": None})
    np.testing.assert_array_equal(p0["A"], p1["A"])
    np.testing.assert_array_equal(p0["A"], [1, 1, 1, 1, 1, 0, 0, 0])
    pd.testing.assert_frame_equal(s0, s1)


def test_null_hash_gotovogo_varianta_14xx():
    kart = json.loads(KARTOCHKA.read_text(encoding="utf-8"))["varianty"]
    assert kart
    for v in kart:
        assert V.hash_opisaniya({**v["opisanie"], "vyhod_rost": None}) == V.hash_opisaniya(v["opisanie"])
        assert "vyhod_rost" not in V.normalizovat({**v["opisanie"], "vyhod_rost": None})


def test_pole_zadano_kanon_i_hash_menyayutsya():
    k = V.normalizovat({**BAZA, "vyhod_rost": S_DO})
    assert k["vyhod_rost"] == S_DO
    assert V.hash_opisaniya({**BAZA, "vyhod_rost": S_DO}) != V.hash_opisaniya(BAZA)
    assert V.hash_opisaniya({**BAZA, "vyhod_rost": {"s": "10:10", "do": "10:50"}}) != V.hash_opisaniya({**BAZA, "vyhod_rost": S_DO})


# ---------- портфель (ДОП6) ----------

def _odin(rynok, ok):
    poz, sd = P.schitat(rynok, ok)
    return poz, sd, None


def test_portfel_pole_v_zamene_dejstvuet_na_svoego_uchastnika(jadro):
    # Участник 1 (замена с полем): poz = [1,1,1,1,0,0,0,0]; участник 2 ({}): ядро [1,1,1,1,1,0,0,0]; доли 1/2 → [1,1,1,1,0.5,0,0,0].
    b = po_znaku([1, 1, -1, 1, -1, -1, -1, 0])
    jadro(*yadro([1, 1, 1, 1, 1, 0, 0, 0], 4))
    op = V.normalizovat({**BAZA, "portfel": [{"vyhod_rost": S_DO}, {}]})
    assert sum("vyhod_rost" in z for z in op["portfel"]) == 1 and "vyhod_rost" not in op
    poz, _, _ = PF.schitat(rynok_iz(b), op, _odin)
    np.testing.assert_allclose(poz["A"], [1, 1, 1, 1, 0.5, 0, 0, 0])


def test_portfel_pole_v_obshchem_opisanii_u_vseh_uchastnikov(jadro):
    b = po_znaku([1, 1, -1, 1, -1, -1, -1, 0])
    jadro(*yadro([1, 1, 1, 1, 1, 0, 0, 0], 4))
    op = V.normalizovat({**BAZA, "vyhod_rost": S_DO, "portfel": [{}, {"filtr_obem": 2.0}]})
    assert op["vyhod_rost"] == S_DO and all("vyhod_rost" not in z for z in op["portfel"])
    assert all(u["vyhod_rost"] == S_DO for u in PF.uchastniki(op))
    poz, _, _ = PF.schitat(rynok_iz(b), op, _odin)
    np.testing.assert_allclose(poz["A"], [1, 1, 1, 1, 0, 0, 0, 0])


# ---------- нормализация ----------

OTKAZY = {
    "s_ravno_do": {**BAZA, "vyhod_rost": {"s": "10:30", "do": "10:30"}},
    "s_posle_do": {**BAZA, "vyhod_rost": {"s": "11:00", "do": "10:30"}},
    "s_ne_na_setke_m10": {**BAZA, "vyhod_rost": {"s": "10:05", "do": "10:30"}},
    "do_ne_na_setke_m10": {**BAZA, "vyhod_rost": {"s": "10:00", "do": "10:35"}},
    "ne_na_setke_h1": {**BAZA, "tf": "H1", "vyhod_rost": {"s": "10:00", "do": "10:30"}},
    "lishnij_klyuch": {**BAZA, "vyhod_rost": {**S_DO, "x": 1}},
    "net_do": {**BAZA, "vyhod_rost": {"s": "10:00"}},
    "ne_slovar": {**BAZA, "vyhod_rost": "10:00"},
    "plohoe_vremya": {**BAZA, "vyhod_rost": {"s": "10:0", "do": "10:50"}},
    "s6": {**BAZA, "strategiya": "S6", "vyhod_rost": S_DO},
    "bez_perenosa": {**BAZA, "perenos": False, "derzhat_dnej": None, "vyhod_rost": S_DO},
    "bez_derzhat_dnej": {**BAZA, "derzhat_dnej": None, "vyhod_rost": S_DO},
    "s_vyhod_okno": {**BAZA, "vremya_vyhoda": "10:00", "okno_vhoda": ["10:30", "17:00"], "vyhod_okno": ["10:00", "10:30"], "vyhod_rost": S_DO},
    "s_dopusk_bumagi": {**BAZA, "dopusk_bumagi": {"okno_dnej": 20, "porog": 0.0}, "vyhod_rost": S_DO},
    "s_vybor": {**BAZA, "vybor": {"kandidaty": [{"filtr_obem": 1.0}, {"filtr_obem": 2.0}], "po": "vse", "okno_dnej": 60, "shag": "mesyac",
                                  "kriterij": "sharp"}, "vyhod_rost": S_DO},
    "vo_vtorom": {**BAZA, "vtoroe": {"opisanie": {"vyhod_rost": S_DO}, "ves_pervogo": 1.0}},
}


@pytest.mark.parametrize("imya", sorted(OTKAZY))
def test_nevernoe_znachenie_otklonyaetsya(imya):
    with pytest.raises(V.OtkazVarianta, match="vyhod_rost"):
        V.normalizovat(OTKAZY[imya])


def test_kontrol_dopustimye_opisaniya_prinimayutsya():
    # без этого отказы выше могли бы быть по другой причине
    V.normalizovat({**BAZA, "vyhod_rost": S_DO})
    V.normalizovat({**BAZA, "tf": "H1", "vyhod_rost": {"s": "10:00", "do": "12:00"}})
    for imya in ("s_vyhod_okno", "s_dopusk_bumagi", "s_vybor"):
        V.normalizovat({k: v for k, v in OTKAZY[imya].items() if k != "vyhod_rost"})


# ---------- фраза пакета ----------

def test_russkaya_fraza_paketa_est():
    op = V.normalizovat({**BAZA, "vyhod_rost": {"s": "10:10", "do": "10:40"}})
    TX.proverit_polya(op)  # поле известно тексту (иначе OtkazTeksta и пакет не соберётся)
    tekst = " ".join(TX._vyhody(op))
    assert "Утренний выход" in tekst and "10:10" in tekst and "10:40" in tekst
    assert "Утренний выход" not in " ".join(TX._vyhody(V.normalizovat(BAZA)))
    assert {"vyhod_rost", "vyhod_rost.s", "vyhod_rost.do"} <= set(TX.NAZVANIYA)
