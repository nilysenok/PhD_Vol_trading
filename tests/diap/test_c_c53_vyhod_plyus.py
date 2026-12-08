"""Ц65б: поле `vyhod_plyus` (ДОП9, C_KONTRAKT_DOP9.md) — синтетика с известным ответом, ответ посчитан руками по контракту.

Конвенция баров (c_posle): poz[t] — позиция с открытия бара t; kod[t] — причина выхода на баре РЕШЕНИЯ t, исполнение — на баре t+1.
Ядро задано руками (правило действует поверх готового ядра, шаг 1в c_posle). Лента T8: бары 0, 1 — день входа (18:30, 18:40; close бара 1 —
опорная цена), бары 2…7 — день выхода (10:00 … 10:50). Ядро держит до бара e включительно, выход ядра исполняется на открытии бара e+1;
решением может стать бар j ∈ [2, e−1] с началом в [s, do) (следующий бар j+1 ≤ e). Порог ln(close_j / close_ref) ≥ porog_pct / 100.

Проверки `prov_*` принимают модуль: тот же код гоняется на настоящем модуле и на мутантах (`test_c_c53_vyhod_plyus_mut.py`).
Модули для мутантов грузятся из ТЕКСТА файла (`zagruzit`), без правки исходников.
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
import c_vyhod_plyus as VPL  # noqa: E402
import luchshij_c_tekst as TX  # noqa: E402

VREMYA, STOP, PLYUS = 1, 2, 10
KARTOCHKA = Path(__file__).resolve().parents[2] / "docs/plany/diap/kartochki/C14_varianty.json"
VREM8 = ["2021-03-01 18:30", "2021-03-01 18:40"] + [f"2021-03-02 10:{m:02d}" for m in range(0, 60, 10)]  # idx 0..7; 10:00 = idx 2
BAZA = {"strategiya": "S5", "tf": "M10", "storony": "long", "perenos": True, "derzhat_dnej": 1, "vremya_vyhoda": "10:30"}
VP = {"porog_pct": 1.0, "s": "10:00", "do": "10:50"}
KOM = I.KOMISSIYA


def zagruzit(imya="c_vyhod_plyus", zamena=()):
    """Модуль из текста файла с заменами (каждая — ровно одно вхождение)."""
    src = (SK / f"{imya}.py").read_text(encoding="utf-8")
    for staroe, novoe in zamena:
        assert src.count(staroe) == 1, staroe
        src = src.replace(staroe, novoe)
    m = types.ModuleType(imya + "_kopiya")
    exec(compile(src, imya + "_kopiya", "exec"), m.__dict__)
    return m


def lenta(vrem, o, c):
    t = pd.to_datetime(vrem)
    return pd.DataFrame({"vremya": t, "den": t.normalize(), "open": np.array(o, float), "close": np.array(c, float),
                         "i_setki": np.arange(len(t)), "i_dnya": pd.factorize(t.normalize())[0]})


def lenta8(o, c):
    return lenta(VREM8, o, c)


def yadro(n, e, kod_e=VREMYA, s=0):
    """Позиция 1 с бара s по e включительно; код причины на e (исполнение выхода на e+1)."""
    poz, kod = np.zeros(n), np.zeros(n, np.int8)
    poz[s:e + 1] = 1.0
    kod[e] = kod_e
    return poz, kod


def prim(VR, b, e, vp=VP, **kw):
    poz, kod = yadro(len(b), e, **kw)
    return VR.primenit(b, poz, kod, vp)


def vp(**kw):
    return {**VP, **kw}


# ---------- проверки по поведению (на модуле VR) ----------

def prov_izvestnyj_otvet(VR):
    # Ядро держит до бара 10:20 (idx4), выход ядра исполнился бы на 10:30. Опорная цена — close idx1 = 100. Бар 10:00 (idx2): close 102,
    # ln(1,02) = 1,98 % ≥ 1 % → решение на закрытии 10:00; исполнение по open 10:10 (idx3) = 103: poz = [1,1,1,0,0,0,0,0], причина plyus на idx2.
    b = lenta8([100, 100, 101, 103, 104, 105, 106, 107], [100, 100, 102, 103, 104, 105, 106, 107])
    poz, kod = prim(VR, b, 4)
    np.testing.assert_array_equal(poz, [1, 1, 1, 0, 0, 0, 0, 0])
    assert kod[2] == PLYUS and kod[4] == 0 and (kod != VREMYA).all()
    sd = I.sdelki_iz_pozicij({"A": b}, {"A": poz}, {"A": kod})
    # вход по open idx0 = 100, выход по open idx3 = 103; Σ ln-частей = ln(103/100); комиссия 0,0005·(1 + 1) = 0,001; баров 3
    assert len(sd) == 1
    r = sd.iloc[0]
    assert (r["storona"], r["ves"], r["cena_vhoda"], r["cena_vyhoda"], r["barov"], r["prichina"]) == ("long", 1.0, 100.0, 103.0, 3, "plyus")
    assert pd.Timestamp(r["vyhod"]) == pd.Timestamp("2021-03-02 10:10")
    assert r["rezultat"] == pytest.approx(np.log(1.03) - 2 * KOM, abs=1e-12)


def prov_porog_ne_dostignut(VR):
    # ln(100,5 / 100) = 0,50 % < 1 % на каждом баре решения (idx2, idx3): позиции и коды те же, что у ядра; причина vremya.
    b = lenta8([100, 100, 100.5, 100.5, 100.5, 100.5, 100.5, 100.5], [100, 100, 100.5, 100.5, 100.5, 100.5, 100.5, 100.5])
    ya = yadro(8, 4)
    poz, kod = VR.primenit(b, ya[0].copy(), ya[1].copy(), VP)
    np.testing.assert_array_equal(poz, ya[0])
    np.testing.assert_array_equal(kod, ya[1])
    assert kod[4] == VREMYA


def porog_tochno(ref, p):
    """Наименьший c с np.log(c / ref) ≥ p (по плавающим числам, как в реализации)."""
    c = ref * np.exp(p)
    while np.log(np.nextafter(c, 0.0) / ref) >= p:
        c = np.nextafter(c, 0.0)
    while np.log(c / ref) < p:
        c = np.nextafter(c, np.inf)
    return float(c)


def prov_granica_poroga(VR):
    zakr = lambda x: lenta8([100] * 8, [100, 100, x, x, x, x, x, x])  # noqa: E731
    # (а) porog_pct = 0: close == ref (ln = 0 = порог) — выход есть; чуть ниже (ln < 0) — нет. Решение на idx2, выход по open idx3.
    poz, kod = prim(VR, zakr(100.0), 4, vp(porog_pct=0.0))
    np.testing.assert_array_equal(poz, [1, 1, 1, 0, 0, 0, 0, 0])
    assert kod[2] == PLYUS
    nizhe = float(np.nextafter(100.0, 0.0))
    poz, kod = prim(VR, zakr(nizhe), 4, vp(porog_pct=0.0))
    np.testing.assert_array_equal(poz, [1, 1, 1, 1, 1, 0, 0, 0])
    assert kod[4] == VREMYA and (kod != PLYUS).all()
    # (б) порог 1 %: наименьший close, у которого ln(close/100) ≥ 0,01, — выход; предыдущее число с плавающей точкой — нет.
    p = 1.0 / 100.0
    c0 = porog_tochno(100.0, p)
    assert np.log(c0 / 100.0) >= p > np.log(np.nextafter(c0, 0.0) / 100.0)
    poz, kod = prim(VR, zakr(c0), 4, vp(porog_pct=1.0))
    assert kod[2] == PLYUS and poz.tolist() == [1, 1, 1, 0, 0, 0, 0, 0]
    poz, kod = prim(VR, zakr(float(np.nextafter(c0, 0.0))), 4, vp(porog_pct=1.0))
    assert (kod != PLYUS).all() and poz.tolist() == [1, 1, 1, 1, 1, 0, 0, 0]


def prov_vtoroj_bar(VR):
    # 10:00 (idx2): close 100,5 — ниже порога; 10:10 (idx3): close 102 — выше. Решение на idx3, исполнение по open 10:20 (idx4) = 104.
    b = lenta8([100, 100, 100, 101, 104, 105, 106, 107], [100, 100, 100.5, 102, 104, 105, 106, 107])
    poz, kod = prim(VR, b, 4)
    np.testing.assert_array_equal(poz, [1, 1, 1, 1, 0, 0, 0, 0])
    assert kod[3] == PLYUS and kod[2] == 0 and kod[4] == 0
    r = I.sdelki_iz_pozicij({"A": b}, {"A": poz}, {"A": kod}).iloc[0]
    assert r["cena_vyhoda"] == 104.0 and pd.Timestamp(r["vyhod"]) == pd.Timestamp("2021-03-02 10:20") and r["prichina"] == "plyus"


def prov_ispolnenie_po_otkrytiyu(VR):
    # решение на закрытии 10:00 (close 102), исполнение — по open 10:10 = 104 (не по close 102 бара решения и не по close бара 10:10 = 103)
    b = lenta8([100, 100, 101, 104, 104, 105, 106, 107], [100, 100, 102, 103, 104, 105, 106, 107])
    poz, kod = prim(VR, b, 4)
    r = I.sdelki_iz_pozicij({"A": b}, {"A": poz}, {"A": kod}).iloc[0]
    assert r["cena_vyhoda"] == 104.0 and r["rezultat"] == pytest.approx(np.log(1.04) - 2 * KOM, abs=1e-12)
    assert poz[2] == 1.0 and poz[3] == 0.0  # бар решения ещё в позиции, со следующего — нет


def prov_granicy_s_do(VR):
    # Ядро держит до idx6 (исполнение 10:50): бары решения — idx2…5 (10:00…10:30).
    # (а) s = 10:10: растёт только бар 10:00 (раньше s) — выхода по полю нет; остальные бары ниже порога.
    b = lenta8([100] * 8, [100, 100, 102, 100.5, 100.5, 100.5, 100.5, 100.5])
    poz, kod = prim(VR, b, 6, vp(s="10:10", do="10:50"))
    np.testing.assert_array_equal(poz, yadro(8, 6)[0])
    assert kod[6] == VREMYA and (kod != PLYUS).all()
    # (б) do = 10:20: растёт только бар 10:20 (idx4, начало ≥ do) — решением не становится, выхода по полю нет.
    b = lenta8([100] * 8, [100, 100, 100.5, 100.5, 102, 100.5, 100.5, 100.5])
    poz, kod = prim(VR, b, 6, vp(s="10:00", do="10:20"))
    np.testing.assert_array_equal(poz, yadro(8, 6)[0])
    assert kod[6] == VREMYA and (kod != PLYUS).all()
    # контроль: тот же ряд при do = 10:30 — бар 10:20 решение, выход по open 10:30 (idx5)
    poz, kod = prim(VR, b, 6, vp(s="10:00", do="10:30"))
    np.testing.assert_array_equal(poz, [1, 1, 1, 1, 1, 0, 0, 0])
    assert kod[4] == PLYUS
    # (в) бар e (idx4, 10:20) — последний перед выходом ядра: следующего бара до исполнения выхода ядра нет → не решение; причина vremya.
    b = lenta8([100] * 8, [100, 100, 100.5, 100.5, 102, 100.5, 100.5, 100.5])
    poz, kod = prim(VR, b, 4)
    np.testing.assert_array_equal(poz, yadro(8, 4)[0])
    assert kod[4] == VREMYA and (kod != PLYUS).all()


def prov_opornaya_cena(VR):
    # (А) вход по open 98 (idx0), опорный close дня входа (idx1) = 100, open дня выхода (idx2) = 95; close баров решения 100,5 → от опоры
    # +0,50 % < 1 % — выхода нет (от цены входа было бы +2,5 %, от open дня выхода +5,6 %).
    b = lenta8([98, 100, 95, 100.5, 100.5, 100.5, 100.5, 100.5], [98, 100, 100.5, 100.5, 100.5, 100.5, 100.5, 100.5])
    poz, kod = prim(VR, b, 4)
    np.testing.assert_array_equal(poz, yadro(8, 4)[0])
    assert kod[4] == VREMYA and (kod != PLYUS).all()
    # (Б) вход по open 102, опора 100, open дня выхода 103; close 101,5 → от опоры +1,5 % ≥ 1 % — выход есть
    # (от цены входа было бы −0,5 %, от open дня выхода −1,5 %).
    b = lenta8([102, 100, 103, 101.5, 101.5, 101.5, 101.5, 101.5], [102, 100, 101.5, 101.5, 101.5, 101.5, 101.5, 101.5])
    poz, kod = prim(VR, b, 4)
    np.testing.assert_array_equal(poz, [1, 1, 1, 0, 0, 0, 0, 0])
    assert kod[2] == PLYUS


def prov_opornaya_cena_den_vhoda(VR):
    # Удержание две ночи: день входа 03-01 (close последнего бара 100), промежуточный 03-02 (close последнего бара 110), день выхода 03-03.
    # Опора — день входа (100), не день перед выходом (110): close 101,5 от 100 = +1,5 % → решение на idx4 (10:00 дня выхода); от 110 выхода бы не было.
    vr = ["2021-03-01 18:30", "2021-03-01 18:40", "2021-03-02 18:30", "2021-03-02 18:40"] + [f"2021-03-03 10:{m:02d}" for m in range(0, 40, 10)]
    c = [100, 100, 105, 110, 101.5, 101.5, 101.5, 101.5]
    b = lenta(vr, c, c)
    poz, kod = prim(VR, b, 6)  # ядро держит до idx6 (10:20), выход на open idx7
    np.testing.assert_array_equal(poz, [1, 1, 1, 1, 1, 0, 0, 0])
    assert kod[4] == PLYUS and kod[6] == 0


def prov_usloviya(VR):
    c = [100, 100, 102, 102, 102, 102, 102, 102]
    b = lenta8(c, c)
    # (а) выход ядра не по `vremya` (стоп на idx4): позиции и коды без изменений, хотя бар 10:00 выше порога
    ya = yadro(8, 4, STOP)
    poz, kod = VR.primenit(b, ya[0].copy(), ya[1].copy(), VP)
    np.testing.assert_array_equal(poz, ya[0])
    np.testing.assert_array_equal(kod, ya[1])
    # (б) позиция открыта в день выхода (вход idx2, выход ядра idx4 → исполнение idx5): поле не действует
    ya = yadro(8, 4, s=2)
    poz, kod = VR.primenit(b, ya[0].copy(), ya[1].copy(), VP)
    np.testing.assert_array_equal(poz, ya[0])
    np.testing.assert_array_equal(kod, ya[1])
    # (в) исполнение выхода ядра в 12:00 (бар e+1 = 12:00) — не утреннее: не действует; в 11:50 — действует.
    vr = VREM8[:2] + [f"2021-03-02 {10 + m // 60}:{m % 60:02d}" for m in range(0, 140, 10)]  # 10:00 … 12:10: idx 2…15
    n = len(vr)
    c = [100, 100] + [102] * (n - 2)
    b = lenta(vr, c, c)
    assert vr[14].endswith("12:00") and vr[13].endswith("11:50")
    ya = yadro(n, 13)
    poz, kod = VR.primenit(b, ya[0].copy(), ya[1].copy(), VP)
    np.testing.assert_array_equal(poz, ya[0])
    np.testing.assert_array_equal(kod, ya[1])
    ya = yadro(n, 12)
    poz, kod = VR.primenit(b, ya[0].copy(), ya[1].copy(), {**VP, "do": "12:00"})
    np.testing.assert_array_equal(poz, [1, 1, 1] + [0] * (n - 3))
    assert kod[2] == PLYUS and kod[12] == 0


def prov_porog_v_procentah(VR):
    # porog_pct = 0,1 → 0,1 % : +0,5 % выше порога — выход (в долях 0,1 = 10 % выхода бы не было).
    b = lenta8([100] * 8, [100, 100, 100.5, 100.5, 100.5, 100.5, 100.5, 100.5])
    poz, kod = prim(VR, b, 4, vp(porog_pct=0.1))
    np.testing.assert_array_equal(poz, [1, 1, 1, 0, 0, 0, 0, 0])
    assert kod[2] == PLYUS
    # porog_pct = 10: ln(1,10) = 9,53 % < 10 % — выхода нет; ln(1,11) = 10,4 % ≥ 10 % — выход.
    for x, ozhid in ((110.0, False), (111.0, True)):
        b = lenta8([100] * 8, [100, 100, x, x, x, x, x, x])
        poz, kod = prim(VR, b, 4, vp(porog_pct=10))
        assert bool(kod[2] == PLYUS) is ozhid


def prov_zaglyadyvanie(VR):
    # Чистая лента: 10:00 — ниже порога, решение на idx3 (10:10, close 102). Порча close баров с номера k и позже (всё вниз, всё вверх,
    # зеркально) не меняет poz[:k+1] (poz[t] зависит от баров ≤ t−1) и kod[:k] (kod[t] — решение на t).
    c0 = np.array([100, 100, 100.5, 102, 104, 105, 106, 107], float)
    chist = prim(VR, lenta8(c0, c0), 4)
    assert chist[0].tolist() == [1, 1, 1, 1, 0, 0, 0, 0] and chist[1][3] == PLYUS
    for k in range(2, 8):
        for por in (np.full(8, 90.0), np.full(8, 120.0), 200.0 - c0):
            c = np.where(np.arange(8) >= k, por, c0)
            poz, kod = prim(VR, lenta8(c0, c), 4)
            np.testing.assert_array_equal(poz[:k + 1], chist[0][:k + 1], err_msg=f"k={k}")
            np.testing.assert_array_equal(kod[:k], chist[1][:k], err_msg=f"k={k}")


PROVERKI = {"izvestnyj_otvet": prov_izvestnyj_otvet, "porog_ne_dostignut": prov_porog_ne_dostignut, "granica_poroga": prov_granica_poroga,
            "vtoroj_bar": prov_vtoroj_bar, "ispolnenie_po_otkrytiyu": prov_ispolnenie_po_otkrytiyu, "granicy_s_do": prov_granicy_s_do,
            "opornaya_cena": prov_opornaya_cena, "opornaya_cena_den_vhoda": prov_opornaya_cena_den_vhoda, "usloviya": prov_usloviya,
            "porog_v_procentah": prov_porog_v_procentah, "zaglyadyvanie": prov_zaglyadyvanie}


def prov_hash_null(Var):
    """null = нет поля: канон без ключа, хэш прежний."""
    for op in (BAZA, {**BAZA, "rezhim": "proboj", "filtr_obem": 2.0, "urovni": ["R3"], "podtverzhdenie": True}, {"strategiya": "S6"}):
        s_null = {**op, "vyhod_plyus": None}
        assert "vyhod_plyus" not in Var.normalizovat(s_null)
        assert Var.normalizovat(s_null) == Var.normalizovat(op)
        assert Var.hash_opisaniya(s_null) == Var.hash_opisaniya(op)


@pytest.mark.parametrize("imya", sorted(PROVERKI))
def test_povedenie_pravila(imya):
    PROVERKI[imya](VPL)


def test_hash_null_sintetika():
    prov_hash_null(V)


def test_prichina_plyus_svoj_kod_prezhnie_perechni_ne_izmenilis():
    assert I.PRICHINY_VSE[PLYUS] == "plyus" and VPL.PLYUS == PLYUS and VPL.VREMYA == VREMYA
    assert I.PRICHINY_VSE[9] == "rost" and len(I.PRICHINY_VSE) == 11
    assert len(I.PRICHINY) == 9 and "plyus" not in I.PRICHINY and "rost" not in I.PRICHINY
    assert list(I.PRICHINY_VSE[:9]) == list(I.PRICHINY)


def test_komissiya_odna_prodazha_pri_rannem_vyhode():
    # ранний выход: позиция меняется ровно дважды (вход +1, выход −1) → комиссия 2 · 0,0005 = 0,001 один раз, без второй продажи
    b = lenta8([100, 100, 101, 103, 104, 105, 106, 107], [100, 100, 102, 103, 104, 105, 106, 107])
    poz, kod = prim(VPL, b, 4)
    assert np.abs(np.diff(np.concatenate([[0.0], poz, [0.0]]))).sum() == 2.0
    sd = I.sdelki_iz_pozicij({"A": b}, {"A": poz}, {"A": kod})
    net = I.v_dni(b, poz)["net"].sum()
    assert len(sd) == 1 and sd.iloc[0]["rezultat"] == pytest.approx(np.log(103 / 100) - 0.001, abs=1e-12)
    assert net == pytest.approx(sd.iloc[0]["rezultat"], abs=1e-12)


# ---------- полный путь c_posle (ядро подменено заготовкой) ----------

def rynok_iz(b):
    return {"bumagi": ["A"], "bary": {"A": b}, "setka": pd.DatetimeIndex(b["vremya"]), "dni": pd.DatetimeIndex(b["den"].unique()),
            "tf": "M10", "klyuch": "sintetika"}


@pytest.fixture
def jadro(monkeypatch):
    def ustanovit(poz, kod):
        monkeypatch.setattr(P, "_pravila", lambda rynok, op, zapret=None: [{"op": op, "poz": {"A": poz.copy()}, "kod": {"A": kod.copy()}, "sob": None}])
    return ustanovit


B_OTVET = ([100, 100, 101, 103, 104, 105, 106, 107], [100, 100, 102, 103, 104, 105, 106, 107])


def test_izvestnyj_otvet_cherez_c_posle(jadro):
    jadro(*yadro(8, 4))
    poz, sd = P.schitat(rynok_iz(lenta8(*B_OTVET)), V.normalizovat({**BAZA, "vyhod_plyus": VP}))
    np.testing.assert_array_equal(poz["A"], [1, 1, 1, 0, 0, 0, 0, 0])
    assert sd.iloc[0]["prichina"] == "plyus" and sd.iloc[0]["rezultat"] == pytest.approx(np.log(1.03) - 0.001, abs=1e-12)


def test_porog_ne_dostignut_pozicii_i_prichina_pobitno_kak_bez_polya(jadro):
    c = [100, 100, 100.5, 100.5, 100.5, 100.5, 100.5, 100.5]
    jadro(*yadro(8, 4))
    r = rynok_iz(lenta8(c, c))
    p0, s0 = P.schitat(r, V.normalizovat(BAZA))
    p1, s1 = P.schitat(r, V.normalizovat({**BAZA, "vyhod_plyus": VP}))
    np.testing.assert_array_equal(p0["A"], p1["A"])
    pd.testing.assert_frame_equal(s0, s1)
    assert s1.iloc[0]["prichina"] == "vremya"


def test_null_pozicii_pobitno_prezhnie_i_pravilo_ne_vyzyvaetsya(jadro, monkeypatch):
    jadro(*yadro(8, 4))
    r = rynok_iz(lenta8(*B_OTVET))
    op = V.normalizovat(BAZA)
    monkeypatch.setattr(VPL, "primenit", lambda *a: pytest.fail("правило вызвано при vyhod_plyus = null"))
    p0, s0 = P.schitat(r, op)
    p1, s1 = P.schitat(r, {**op, "vyhod_plyus": None})
    np.testing.assert_array_equal(p0["A"], p1["A"])
    np.testing.assert_array_equal(p0["A"], [1, 1, 1, 1, 1, 0, 0, 0])
    pd.testing.assert_frame_equal(s0, s1)


def test_null_hash_gotovogo_varianta_14xx():
    kart = json.loads(KARTOCHKA.read_text(encoding="utf-8"))["varianty"]
    assert kart
    for v in kart:
        assert V.hash_opisaniya({**v["opisanie"], "vyhod_plyus": None}) == V.hash_opisaniya(v["opisanie"])
        assert "vyhod_plyus" not in V.normalizovat({**v["opisanie"], "vyhod_plyus": None})


def test_pole_zadano_kanon_i_hash_menyayutsya():
    k = V.normalizovat({**BAZA, "vyhod_plyus": {"porog_pct": 1, "s": "10:00", "do": "10:50"}})
    assert k["vyhod_plyus"] == VP and isinstance(k["vyhod_plyus"]["porog_pct"], float) and list(k["vyhod_plyus"]) == ["porog_pct", "s", "do"]
    assert V.hash_opisaniya({**BAZA, "vyhod_plyus": VP}) != V.hash_opisaniya(BAZA)
    assert V.hash_opisaniya({**BAZA, "vyhod_plyus": vp(porog_pct=1.5)}) != V.hash_opisaniya({**BAZA, "vyhod_plyus": VP})
    assert V.hash_opisaniya({**BAZA, "vyhod_plyus": vp(s="10:10")}) != V.hash_opisaniya({**BAZA, "vyhod_plyus": VP})
    assert V.normalizovat({**BAZA, "vyhod_plyus": vp(porog_pct=0)})["vyhod_plyus"]["porog_pct"] == 0.0


# ---------- портфель (ДОП6) ----------

def _odin(rynok, ok):
    poz, sd = P.schitat(rynok, ok)
    return poz, sd, None


def test_portfel_pole_v_zamene_dejstvuet_na_svoego_uchastnika(jadro):
    # Участник 1 (замена с полем): [1,1,1,0,0,0,0,0]; участник 2 ({}): ядро [1,1,1,1,1,0,0,0]; доли 1/2 → [1,1,1,0.5,0.5,0,0,0].
    jadro(*yadro(8, 4))
    op = V.normalizovat({**BAZA, "portfel": [{"vyhod_plyus": VP}, {}]})
    assert sum("vyhod_plyus" in z for z in op["portfel"]) == 1 and "vyhod_plyus" not in op
    poz, _, _ = PF.schitat(rynok_iz(lenta8(*B_OTVET)), op, _odin)
    np.testing.assert_allclose(poz["A"], [1, 1, 1, 0.5, 0.5, 0, 0, 0])


def test_portfel_pole_v_obshchem_opisanii_u_vseh_uchastnikov(jadro):
    jadro(*yadro(8, 4))
    op = V.normalizovat({**BAZA, "vyhod_plyus": VP, "portfel": [{}, {"filtr_obem": 2.0}]})
    assert op["vyhod_plyus"] == VP and all("vyhod_plyus" not in z for z in op["portfel"])
    assert all(u["vyhod_plyus"] == VP for u in PF.uchastniki(op))
    poz, _, _ = PF.schitat(rynok_iz(lenta8(*B_OTVET)), op, _odin)
    np.testing.assert_allclose(poz["A"], [1, 1, 1, 0, 0, 0, 0, 0])


# ---------- нормализация ----------

VYBOR = {"kandidaty": [{"filtr_obem": 1.0}, {"filtr_obem": 2.0}], "po": "vse", "okno_dnej": 60, "shag": "mesyac", "kriterij": "sharp"}
OTKAZY = {
    "lishnij_klyuch": {**BAZA, "vyhod_plyus": {**VP, "x": 1}},
    "net_porog": {**BAZA, "vyhod_plyus": {"s": "10:00", "do": "10:50"}},
    "net_do": {**BAZA, "vyhod_plyus": {"porog_pct": 1.0, "s": "10:00"}},
    "porog_otricatelnyj": {**BAZA, "vyhod_plyus": vp(porog_pct=-0.1)},
    "porog_bool": {**BAZA, "vyhod_plyus": vp(porog_pct=True)},
    "porog_stroka": {**BAZA, "vyhod_plyus": vp(porog_pct="1.0")},
    "porog_none": {**BAZA, "vyhod_plyus": vp(porog_pct=None)},
    "ne_slovar": {**BAZA, "vyhod_plyus": "10:00"},
    "s_ravno_do": {**BAZA, "vyhod_plyus": vp(s="10:30", do="10:30")},
    "s_posle_do": {**BAZA, "vyhod_plyus": vp(s="11:00", do="10:30")},
    "s_ne_na_setke_m10": {**BAZA, "vyhod_plyus": vp(s="10:05", do="10:30")},
    "do_ne_na_setke_m10": {**BAZA, "vyhod_plyus": vp(s="10:00", do="10:35")},
    "ne_na_setke_h1": {**BAZA, "tf": "H1", "vyhod_plyus": vp(s="10:00", do="10:30")},
    "plohoe_vremya": {**BAZA, "vyhod_plyus": vp(s="10:0")},
    "s6": {**BAZA, "strategiya": "S6", "vyhod_plyus": VP},
    "bez_perenosa": {**BAZA, "perenos": False, "derzhat_dnej": None, "vyhod_plyus": VP},
    "bez_derzhat_dnej": {**BAZA, "derzhat_dnej": None, "vyhod_plyus": VP},
    "s_vyhod_rost": {**BAZA, "vyhod_rost": {"s": "10:00", "do": "10:50"}, "vyhod_plyus": VP},
    "s_vyhod_okno": {**BAZA, "vremya_vyhoda": "10:00", "okno_vhoda": ["10:30", "17:00"], "vyhod_okno": ["10:00", "10:30"], "vyhod_plyus": VP},
    "s_dopusk_bumagi": {**BAZA, "dopusk_bumagi": {"okno_dnej": 20, "porog": 0.0}, "vyhod_plyus": VP},
    "s_vybor": {**BAZA, "vybor": VYBOR, "vyhod_plyus": VP},
    "v_zamene_kandidata_vybor": {**BAZA, "vybor": {**VYBOR, "kandidaty": [{"vyhod_plyus": VP}, {"filtr_obem": 2.0}]}},
    "vo_vtorom": {**BAZA, "vtoroe": {"opisanie": {"vyhod_plyus": VP}, "ves_pervogo": 1.0}},
}


@pytest.mark.parametrize("imya", sorted(OTKAZY))
def test_nevernoe_znachenie_otklonyaetsya(imya):
    with pytest.raises(V.OtkazVarianta, match="vyhod_plyus"):
        V.normalizovat(OTKAZY[imya])


def test_kontrol_dopustimye_opisaniya_prinimayutsya():
    # без этого отказы выше могли бы быть по другой причине
    V.normalizovat({**BAZA, "vyhod_plyus": VP})
    V.normalizovat({**BAZA, "vyhod_plyus": vp(porog_pct=0)})
    V.normalizovat({**BAZA, "tf": "H1", "vyhod_plyus": vp(s="10:00", do="12:00")})
    for imya in ("s_vyhod_rost", "s_vyhod_okno", "s_dopusk_bumagi", "s_vybor"):  # те же описания без поля — допустимы
        V.normalizovat({k: v for k, v in OTKAZY[imya].items() if k != "vyhod_plyus"})
    V.normalizovat({**BAZA, "vtoroe": {"opisanie": {"storony": "long"}, "ves_pervogo": 1.0}})
    V.normalizovat({**BAZA, "vybor": {**VYBOR, "kandidaty": [{"filtr_obem": 1.0}, {"filtr_obem": 2.0}]}})


# ---------- фраза пакета ----------

def test_russkaya_fraza_paketa_est():
    op = V.normalizovat({**BAZA, "vyhod_plyus": {"porog_pct": 1.5, "s": "10:10", "do": "10:40"}})
    TX.proverit_polya(op)  # поле известно тексту (иначе OtkazTeksta и пакет не соберётся)
    tekst = " ".join(TX._vyhody(op))
    assert "Закрепление плюса утром" in tekst and "10:10" in tekst and "10:40" in tekst and "1,5 %" in tekst
    assert "Закрепление плюса" not in " ".join(TX._vyhody(V.normalizovat(BAZA)))
    assert {"vyhod_plyus", "vyhod_plyus.porog_pct", "vyhod_plyus.s", "vyhod_plyus.do"} <= set(TX.NAZVANIYA)
