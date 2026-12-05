"""M6a, раздел В: новые поля движка круга 3 (карточка K3) — vybor_ex / vybor_sig = "blok_obshchij" (одна точка на все бумаги) и
min_dolya_let. Известный ответ на синтетике (независимый эталон test_m_sintez.otbor_etalon + ручной кэш), честность (подмена
цен с даты T), крайние случаи (ничья → меньший номер, ошибка вызова без точек, неверные значения полей).
Мутации (ловятся тестами ниже и в test_m_mutacii.py): «точка по бумаге вместо общей», «окно с баром T», «порог ≥ → >»."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))

import m_krug as K  # noqa: E402
import m_obshchij as OB  # noqa: E402
import m_otbor as M  # noqa: E402
import test_m_chestnost as CH  # noqa: E402
import test_m_sintez as S  # noqa: E402
from m_chtenie import data_v_indeks  # noqa: E402

TIKERY = ("AAA", "BBB", "CCC")
N_SIG, N_RM, N_EX = 3, 2, 2  # сетка игрушечной стратегии S5 (test_m_sintez.RAZMERY)


@pytest.fixture(scope="module")
def kesh():
    return S.kesh_iz_cen({t: S.ceny(300 + i) for i, t in enumerate(TIKERY)})


def _karta(k, v):
    karta = []
    M.pozicii_strategii(k, "S5", M.normirovat(v), karta=karta)
    return karta


def _tochki_etalon(k, T, v, ex_on, sig_on):
    """Независимый эталон: средний Шарп окна по конфигурациям точки, затем по бумагам; argmax (равенство — меньший номер)."""
    vs = M.normirovat(dict(v, kriterij="sharp"))
    sh = [np.array([-x[0] for x in sorted(S.otbor_etalon(k, t, data_v_indeks(k.daty(t), T), vs), key=lambda x: x[2])]).reshape(
        N_SIG, N_RM, N_EX) for t in TIKERY]
    ex = int(np.argmax(np.mean([x.mean(axis=(0, 1)) for x in sh], axis=0))) if ex_on else None
    if not sig_on:
        return ex, None
    vnutri = [x.mean(axis=(1, 2)) for x in sh] if ex is None else [x[:, :, ex].mean(axis=1) for x in sh]
    return ex, int(np.argmax(np.mean(vnutri, axis=0)))


def _ozhidaemye(k, T, v, ex, sig, kk):
    """Эталон K лучших конфигураций бумаги внутри выбранных точек: {бумага: [номера]}."""
    vn = M.normirovat(v)

    def dop(x):
        c = x[2]
        return (ex is None or c % N_EX == ex) and (sig is None or c // (N_RM * N_EX) == sig) and x[3] >= vn["min_sdelok"]
    return {t: S.top_etalon(S.otbor_etalon(k, t, data_v_indeks(k.daty(t), T), vn), kk, dop) for t in TIKERY}


def narushenie_obshchego(k, ex_on, sig_on, kk, kriterij="sharp", **dop):
    """None, если выбор движка на каждой дате и бумаге совпал с эталоном; иначе описание. Возвращает также число дат, где обе
    выбранные точки не равны точкам «по умолчанию» (предпосылка осмысленности)."""
    v = {"ansambl": kk, "kriterij": kriterij, "komissiya_otbora": 0.0005, **dop}
    if ex_on:
        v["vybor_ex"] = "blok_obshchij"
    if sig_on:
        v["vybor_sig"] = "blok_obshchij"
    po_datam = {}
    for (_, t, d, cfgs) in _karta(k, v):
        po_datam.setdefault(d, {})[t] = cfgs
    for d, cfg in po_datam.items():
        ex, sig = _tochki_etalon(k, pd.Timestamp(d), v, ex_on, sig_on)
        ozh = _ozhidaemye(k, pd.Timestamp(d), v, ex, sig, kk)
        if cfg != ozh:
            return f"{d}: движок {cfg}, эталон {ozh} (точки {ex}, {sig})"
    return None


@pytest.mark.parametrize("ex,sig,kk", [(True, False, 5), (True, False, 1), (False, True, 5), (True, True, 5), (True, True, 1)])
def test_m_krug3_blok_obshchij_izvestnyj_otvet(kesh, ex, sig, kk):
    assert narushenie_obshchego(kesh, ex, sig, kk) is None


def test_m_krug3_blok_obshchij_kriterij_dohodnost_k_prosadke_i_min_sdelok(kesh):
    assert narushenie_obshchego(kesh, True, True, 5, "dohodnost_k_prosadke") is None
    assert narushenie_obshchego(kesh, True, False, 5, "dohodnost_k_prosadke", min_sdelok=3) is None


def test_m_krug3_blok_obshchij_menyaet_vybor_a_tochka_odna_na_vse_bumagi(kesh):
    """Предпосылка: на синтетике общий выбор отличается от обычного и точка слоя исполнения у всех бумаг на дате одна."""
    v = {"ansambl": 5, "komissiya_otbora": 0.0005}
    obychnyj, obshchij = _karta(kesh, v), _karta(kesh, dict(v, vybor_ex="blok_obshchij"))
    assert sum(a[3] != b[3] for a, b in zip(obychnyj, obshchij)) > 0
    po_datam = {}
    for (_, t, d, cfgs) in obshchij:
        po_datam.setdefault(d, set()).update(c % N_EX for c in cfgs)
    assert all(len(x) == 1 for x in po_datam.values())  # на дате — одна точка слоя исполнения на все бумаги


def _ruchnoj_kesh():
    """Три бумаги, точка слоя исполнения 1 прибыльна у AAA и BBB, точка 0 — у CCC (позиции с предвидением: только для известного
    ответа по статистикам окна). Общая точка — 1 (две бумаги из трёх); по бумаге у CCC выбрали бы точку 0."""
    ceny = {t: S.ceny(40 + i) for i, t in enumerate(TIKERY)}
    poz, lr = {}, {}
    for t, cena in ceny.items():
        dohod = S.lr_iz_cen(cena)
        znak = np.sign(dohod).astype(np.int8)  # позиция по знаку доходности того же бара — всегда в плюс
        horoshaya = 0 if t == "CCC" else 1
        poz[t] = np.array([znak if c % N_EX == horoshaya else -znak for c in range(N_SIG * N_RM * N_EX)])
        lr[t] = dohod
    return S.kesh_iz_rjadov(poz, lr, 20, S.ANAL, S.RAZMERY)


def test_m_krug3_obshchaya_tochka_ruchnoj_kesh_izvestnyj_otvet():
    k = _ruchnoj_kesh()
    obshchij = _karta(k, {"ansambl": 1, "komissiya_otbora": 0.0005, "vybor_ex": "blok_obshchij"})
    assert obshchij and all(c % N_EX == 1 for (_, t, d, cfgs) in obshchij for c in cfgs)  # CCC тоже в общей точке 1
    po_bumage = _karta(k, {"ansambl": 1, "komissiya_otbora": 0.0005, "vybor_ex": "blok"})
    assert all(c % N_EX == 0 for (_, t, d, cfgs) in po_bumage if t == "CCC" for c in cfgs)  # а «по бумаге» — точка 0


def test_m_krug3_nichya_tochek_menshij_nomer():
    """Все конфигурации дают один ряд позиций (нули): Шарп всех точек равен 0 — выбираются точка исполнения 0 и сигнальная 0."""
    c = {t: S.ceny(60 + i) for i, t in enumerate(TIKERY)}
    k = S.kesh_iz_rjadov({t: np.zeros((12, len(x)), dtype=np.int8) for t, x in c.items()}, {t: S.lr_iz_cen(x) for t, x in c.items()},
                         20, S.ANAL, S.RAZMERY)
    v = M.normirovat({"vybor_ex": "blok_obshchij", "vybor_sig": "blok_obshchij"})
    okna = {t: (20, 1000) for t in TIKERY}
    assert OB.vybrat_tochki(k, M.Statistiki(), "S5", okna, v, np.ones(12, dtype=bool)) == {"ex": 0, "sig": 0}


def test_m_krug3_tochki_nuzhny_pri_vyzove_bez_nih_oshibka(kesh):
    v = M.normirovat({"vybor_ex": "blok_obshchij"})
    with pytest.raises(ValueError, match="blok_obshchij"):
        M.vybrat_po_bumage(kesh, M.Statistiki(), "S5", "AAA", 20, 500, v, np.ones(12, dtype=bool))  # молча «без сужения» нельзя


def test_m_krug3_bumaga_s_korotkim_oknom_v_srednee_ne_vhodit():
    c = {t: S.ceny(70 + i) for i, t in enumerate(TIKERY)}
    k = S.kesh_iz_cen(c)
    v = M.normirovat({"vybor_ex": "blok_obshchij"})
    maska = np.ones(12, dtype=bool)
    polnye = OB.vybrat_tochki(k, M.Statistiki(), "S5", {t: (20, 900) for t in TIKERY}, v, maska)
    s_korotkim = OB.vybrat_tochki(k, M.Statistiki(), "S5", {"AAA": (20, 900), "BBB": (20, 900), "CCC": (20, 25)}, v, maska)
    bez_ccc = OB.vybrat_tochki(k, M.Statistiki(), "S5", {"AAA": (20, 900), "BBB": (20, 900)}, v, maska)
    assert s_korotkim == bez_ccc and isinstance(polnye["ex"], int)
    assert OB.vybrat_tochki(k, M.Statistiki(), "S5", {t: (20, 30) for t in TIKERY}, v, maska) == {"ex": None, "sig": None}


# --- честность: подмена цен с даты T -------------------------------------------------------------------------------------
@pytest.mark.parametrize("v", [{"vybor_ex": "blok_obshchij", "ansambl": 5}, {"vybor_ex": "blok_obshchij", "vybor_sig": "blok_obshchij",
                                                                              "ansambl": 5, "kriterij": "dohodnost_k_prosadke"},
                               {"vybor_ex": "blok_obshchij", "pereotbor": "kvartal", "ansambl": 5},
                               {"okno": "fiks_do_2021", "min_dolya_let": 0.5, "ansambl": 5}])
def test_m_krug3_podmena_cen_s_T_ne_menyaet_vybor(v):
    for T in CH._daty_proverki(v):
        assert CH.narushenie(v, T) is None, (v, T)


def test_m_krug3_mutaciya_okno_s_barom_T_dlya_obshchej_tochki_lovitsya(monkeypatch):
    v = {"vybor_ex": "blok_obshchij", "vybor_sig": "blok_obshchij", "ansambl": 5}
    assert all(CH.narushenie(v, T) is None for T in CH._daty_proverki(v))
    ish = M.okno_otbora
    monkeypatch.setattr(M, "okno_otbora", lambda daty, T, vv, ns=None, warmup=200: (lambda a, b: (a, b + 1))(*ish(daty, T, vv, ns, warmup)))
    assert any(CH.narushenie(v, T) is not None for T in CH._daty_proverki(v)), "тест не поймал окно с баром T"


# --- min_dolya_let -------------------------------------------------------------------------------------------------------------
def _dolya_let(k, t, a, b, comm, cfg):
    pos, index = k.poz("S5", t)
    net = S.chistaya(pos[index[cfg]][a:b].astype(float), k.lr(t)[a:b], comm)
    god = k.daty(t).astype("datetime64[Y]").astype(int)[a:b] + 1970
    pr = [net[god == g].sum() > 0 for g in np.unique(god) if (god == g).sum() >= 60]
    return (sum(pr) / max(len(pr), 1)), len(pr)


def narushenie_dolya_let(k, porog, kk=5):
    """None, если K лучших по критерию среди конфигураций с долей прибыльных лет ≥ порога совпали с эталоном на всех датах."""
    v = M.normirovat({"ansambl": kk, "komissiya_otbora": 0.0005, "kriterij": "dohodnost", "min_dolya_let": porog})
    chislo_isklyuchennyh = 0
    for (_, t, d, cfgs) in _karta(k, v):
        iT = data_v_indeks(k.daty(t), pd.Timestamp(d))
        dolya = {c: _dolya_let(k, t, k.warmup, iT - 1, 0.0005, c)[0] for c in range(12)}
        chislo_isklyuchennyh += sum(x < porog for x in dolya.values())
        ozh = S.top_etalon(S.otbor_etalon(k, t, iT, v), kk, lambda x: dolya[x[2]] >= porog)
        if cfgs != ozh:
            return f"{t} {d}: движок {cfgs}, эталон {ozh}"
    return None if chislo_isklyuchennyh else "предпосылка: порог ничего не исключает"


def test_m_krug3_min_dolya_let_izvestnyj_otvet_i_granica_vklyuchena(kesh):
    for porog in (0.5, 0.34, 0.7):
        assert narushenie_dolya_let(kesh, porog) is None, porog


def test_m_krug3_min_dolya_let_ravno_poroga_dopuskaetsya():
    """Предпосылка: доля прибыльных лет ровно 0,5 встречается; конфигурация с ровно 0,5 допускается (граница включена)."""
    k = S.kesh_iz_cen({t: S.ceny(300 + i) for i, t in enumerate(TIKERY)})
    iT = data_v_indeks(k.daty("AAA"), pd.Timestamp("2022-01-01"))
    doli = [_dolya_let(k, "AAA", k.warmup, iT - 1, 0.0005, c) for c in range(12)]
    ravnye = [c for c, (d, n) in enumerate(doli) if n and d == 0.5]
    assert ravnye, "предпосылка: нужна конфигурация с долей ровно 0,5 (подберите зерно)"
    v = M.normirovat({"ansambl": 20, "komissiya_otbora": 0.0005, "min_dolya_let": 0.5})  # 20 > 12 конфигураций: берутся все допущенные
    karta = [x for x in _karta(k, v) if x[1] == "AAA" and x[2] == "2022-01-01"][0][3]
    assert set(ravnye) <= set(karta)  # ровно 0,5 — допущены; с «>» их бы не было


@pytest.mark.parametrize("polya,ozhidanie", [({"min_dolya_let": 0}, "min_dolya_let"), ({"min_dolya_let": 1.5}, "min_dolya_let"),
                                             ({"min_dolya_let": "a"}, "min_dolya_let"),
                                             ({"vybor_ex": "blok_obshchij", "ob_ekt": "obshchie"}, "vybor_ex"),
                                             ({"vybor_ex": "blok_obshchij", "ansambl": "vse"}, "vybor_ex"),
                                             ({"vybor_ex": "blok", "vybor_sig": "blok_obshchij"}, "смешивать"),
                                             ({"vybor_sig": "drugoj"}, "vybor_sig")])
def test_m_krug3_normirovat_otkazyvaet_nevernye_polya(polya, ozhidanie):
    with pytest.raises(ValueError, match=ozhidanie):
        M.normirovat(polya)


def test_m_krug3_hashi_opisanij_v_reestre_ne_izmenilis():
    """Новые поля не входят в описание, пока не заданы: повторная нормализация описания каждой строки реестра (кроме потолков круга 0
    с перечнем конфигураций) даёт тот же хэш — хэши прежних кругов прежние."""
    import json
    chislo = 0
    for r in K.chitat_reestr():
        opis = json.loads(r["opisanie"])
        if "konfiguracii" in opis:
            continue
        assert M.hash_opisaniya(M.normirovat(opis)) == r["hash"], r["hash"]
        chislo += 1
    assert chislo >= 87
    assert "min_dolya_let" not in M.normirovat({}) and "vybor_ex" not in M.normirovat({})
    assert M.hash_opisaniya(M.normirovat({"vybor_ex": "blok"})) != M.hash_opisaniya(M.normirovat({"vybor_ex": "blok_obshchij"}))
