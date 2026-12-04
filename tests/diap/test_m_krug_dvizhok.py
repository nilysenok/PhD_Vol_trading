"""M2, поля движка под карточку K1 — по известному ответу на синтетическом кэше: ansambl="vse", ансамбль по разным рядам
позиций, критерий «доля прибыльных бумаг» (толкование 4), узкая сетка S5/S6 условием на поля (12 и 24 конфигурации),
честность новых полей (подмена цен с даты T). Мутации: «дубликаты не убраны», «узкая сетка берёт не то условие»."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))

import m_chtenie as C  # noqa: E402
import m_otbor as M  # noqa: E402
import test_m_chestnost as CH  # noqa: E402
import test_m_sintez as S  # noqa: E402
from m_chtenie import data_v_indeks  # noqa: E402

KARTOCHKA = json.loads((Path(__file__).resolve().parents[2] / "docs/plany/diap/kartochki/K1_varianty.json").read_text())


def _lr():
    t = np.arange(len(S.DNI))
    return 0.01 * (1.5 + np.sin(t)) * np.where(t % 3 == 0, -1.0, 1.0)


def _karta(k, v, tikery=None):
    karta = []
    M.pozicii_strategii(k, "S5", M.normirovat(v), tikery=tikery, karta=karta)
    return karta


# --- ansambl = "vse" ---------------------------------------------------------------------------------------------
def test_m_krug_ansambl_vse_golosuyut_vse_a_ne_luchshaya():
    lr = _lr()
    ideal = np.sign(lr).astype(np.int8)
    nul = np.zeros(len(lr), np.int8)
    k = S.kesh_iz_rjadov({"AAA": np.array([ideal, nul, nul])}, {"AAA": lr})
    i0, p_vse = M.pozicii_strategii(k, "S5", M.normirovat({"ansambl": "vse"}), tikery=["AAA"])["AAA"]
    i0, p_1 = M.pozicii_strategii(k, "S5", M.normirovat({"ansambl": 1}), tikery=["AAA"])["AAA"]
    assert np.array_equal(p_1, ideal[i0:])  # одна лучшая — идеальная
    assert np.abs(p_vse).sum() == 0  # все три: средняя |позиция| 1/3 ≤ 0,5 — позиции нет (голос большинства)
    assert all(len(x[3]) == 3 for x in _karta(k, {"ansambl": "vse"}))  # голосуют все три конфигурации в каждом периоде


def test_m_krug_ansambl_vse_uzkaya_setka_golosuyut_konfiguracii_maski():
    k = S.kesh_iz_cen({t: S.ceny(30 + i) for i, t in enumerate(("AAA", "BBB"))})
    uslovie = {"sig.L": [20], "rm.napr": [1]}
    karta = _karta(k, {"setka": "uzkaya", "setka_uslovie": uslovie, "ansambl": "vse"})
    ok = [c for c in range(12) if k.opisat_konfig("S5", c)["sig"]["L"] == 20 and k.opisat_konfig("S5", c)["rm"]["napr"] == 1]
    assert ok and all(x[3] == ok for x in karta)  # без отбора: ровно конфигурации маски, в каждом периоде и у каждой бумаги
    with pytest.raises(ValueError):
        M.normirovat({"ansambl": "vse", "ansambl_po_raznym_ryadam": True})


# --- ансамбль по разным рядам позиций ---------------------------------------------------------------------------------
def _kesh_dubli():
    """Строки: R0 = идеал; R1 = R0 до даты первого переотбора и нули после (на окне первого периода совпадает с R0);
    R2 = R0 в точности (тот же ряд кэша); R3 = идеал на каждом втором баре (слабее); R4 = нули."""
    lr = _lr()
    r0 = np.sign(lr).astype(np.int8)
    iT = data_v_indeks(S.DNI, "2022-01-01")
    r1 = r0.copy()
    r1[iT:] = 0
    r3 = np.where(np.arange(len(lr)) % 2 == 0, r0, 0).astype(np.int8)
    return S.kesh_iz_rjadov({"AAA": np.array([r0, r1, r0.copy(), r3, np.zeros_like(r0)])}, {"AAA": lr}), iT


def narushenie_raznyh_ryadov():
    """None, если К лучших (К = 5 из пяти строк) по разным рядам даёт [R0, R3, R4] на первом периоде (R1 — тот же ряд на
    окне, R2 — тот же ряд кэша)."""
    k, _ = _kesh_dubli()
    obychnyj = _karta(k, {"ansambl": 5, "komissiya_otbora": 0.0005})[0][3]
    raznye = _karta(k, {"ansambl": 5, "ansambl_po_raznym_ryadam": True, "komissiya_otbora": 0.0005})[0][3]
    if obychnyj != [0, 1, 2, 3, 4]:
        return f"предпосылка: без флага берутся все пять строк по порядку оценки, получено {obychnyj}"
    if raznye != [0, 3, 4]:
        return f"с флагом ожидалось [0, 3, 4] (идеал, слабая, нули), получено {raznye}"
    return None


def test_m_krug_raznye_ryady_ubiraet_dubli_kesha_i_okna():
    assert narushenie_raznyh_ryadov() is None
    k, iT = _kesh_dubli()
    pos, index = k.poz("S5", "AAA")
    assert index[0] == index[2] and index[0] != index[1]  # R0 и R2 — один ряд кэша; R1 в кэше отдельный, но на окне равен R0
    a, b = M.okno_otbora(k.daty("AAA"), M.daty_pereotbora(M.normirovat({}))[0], M.normirovat({}), None, k.warmup)
    assert np.array_equal(pos[index[0]][a:b], pos[index[1]][a:b])
    # следующий период: окно уже включает зону, где R1 ≠ R0 → R1 перестаёт быть дублем
    vtoroj = _karta(k, {"ansambl": 5, "ansambl_po_raznym_ryadam": True, "komissiya_otbora": 0.0005})[1][3]
    assert 1 in vtoroj and 2 not in vtoroj


def test_m_krug_mutaciya_dubli_ne_ubrany_lovitsya(monkeypatch):
    assert narushenie_raznyh_ryadov() is None
    monkeypatch.setattr(M, "_top_raznye", lambda sc, sec, valid, k, pos, index, a, b: M._top(sc, sec, valid, k))
    assert narushenie_raznyh_ryadov() is not None, "тест не поймал ансамбль, в котором дубликаты не убраны"


# --- критерий «доля прибыльных бумаг» -------------------------------------------------------------------------------------
def _kesh_dolya():
    """Две бумаги с одним рядом доходностей. Строки: X — идеал у A, малый убыток у B; Y — слабая прибыль у обеих;
    U — «средняя» прибыль у A, большой убыток у B. Средний ранг по Шарпу: X 1,5; Y 2,0; U 2,5. Доля прибыльных бумаг: Y 1,0; X, U 0,5."""
    lr = _lr()
    ideal = np.sign(lr).astype(np.int8)
    slabaya = np.where(np.arange(len(lr)) % 5 == 0, ideal, 0).astype(np.int8)
    sredn = np.where(np.arange(len(lr)) % 2 == 0, ideal, 0).astype(np.int8)
    a = np.array([ideal, slabaya, sredn])
    b = np.array([-slabaya, slabaya, -ideal])
    return S.kesh_iz_rjadov({"AAA": a, "BBB": b}, {"AAA": lr, "BBB": lr}), (a, b)


def test_m_krug_dolya_pribylnyh_bumag_izvestnyj_otvet():
    k, _ = _kesh_dolya()
    c = {"ob_ekt": "obshchie", "ansambl": 1, "komissiya_otbora": 0.0005}
    sharp = _karta(k, {**c, "kriterij": "sharp"})[0]
    dolya = _karta(k, {**c, "kriterij": "dolya_pribylnyh_bumag"})
    assert sharp[3] == [0], "предпосылка: по среднему рангу Шарпа лучшая X"
    assert all(x[3] == [1] for x in dolya)  # Y прибыльна на обеих бумагах окна — доля 1,0, у X и U по 0,5
    # равенство доли (0,5 у X и U) → лучший средний ранг по Шарпу → X; затем меньший номер
    top3 = _karta(k, {**c, "kriterij": "dolya_pribylnyh_bumag", "ansambl": 5})[0][3]
    assert top3 == [1, 0, 2]  # Y (доля 1,0), затем X (доля 0,5, ранг 1,5) и U (доля 0,5, ранг 2,5)


def test_m_krug_dolya_pribylnyh_bumag_tolko_dlya_obshchih():
    with pytest.raises(ValueError):
        M.normirovat({"kriterij": "dolya_pribylnyh_bumag"})
    M.normirovat({"kriterij": "dolya_pribylnyh_bumag", "ob_ekt": "obshchie"})


# --- узкая сетка S5/S6 (толкование 3) ---------------------------------------------------------------------------------------
def _perechislit(kesh, s, sig_ok, rm_ok, ex_ok):
    """Независимый перебор: номера конфигураций, у которых сигнальная, управляющая и исполняющая точки проходят условия."""
    sig, rm, ex = kesh.opisanie(s)
    _, n2, n3 = kesh.razmer(s)
    return {(i * n2 + j) * n3 + k for i, a in enumerate(sig) if sig_ok(a) for j, b in enumerate(rm) if rm_ok(b)
            for k, c in enumerate(ex) if ex_ok(c)}


def _kesh_setok():
    import m_kesh
    return C.Kesh(poz={}, ryady={}, razmery={"S5": None, "S6": None}, opisanie=m_kesh.setki)


def _ex0(c):
    return c["consec_entry"] == 1 and c["min_hold"] == 0 and c["cooldown_bars"] == 0 and c["min_strength"] == 0.0


ZHDU = {"S5": lambda k: _perechislit(
            k, "S5", lambda a: a["pivot_type"] == "classic" and a["pivot_period"] in ("weekly", "monthly") and a["filter_set"] == 2,
            lambda b: b["_rm_type"] == "pivot" and b["sl_target"] == "next_level" and b["tp_target"] == "P"
            and b["buffer"] in (0, 0.1) and b["max_hold"] in (5, 8, 10) and b["breakeven"] is False and b["cooldown_bars"] == 0, _ex0),
        "S6": lambda k: _perechislit(
            k, "S6", lambda a: a["vwap_window"] in (10, 20) and a["dev_mult"] in (1.5, 2.0) and a["filter_set"] == 1
            and a["dir_bias"] == "OFF",
            lambda b: b["_rm_type"] == "vwap" and b["sl_dev"] in (2.5, 3.0) and b["max_hold"] in (5, 8, 10)
            and b["breakeven"] is False and b["cooldown_bars"] == 0, _ex0)}


def narushenie_uzkoj(kesh, s, uslovie):
    """None, если маска по условию на поля — ровно независимо перечисленное множество конфигураций; иначе описание."""
    maska = set(np.flatnonzero(kesh.maska_setki(s, uslovie)).tolist())
    ozhid = ZHDU[s](kesh)
    return None if maska == ozhid else f"{s}: маска {len(maska)} конфигураций, ожидалось {len(ozhid)}"


@pytest.mark.parametrize("s,chislo", [("S5", 12), ("S6", 24)])
def test_m_krug_uzkaya_setka_chislo_konfiguracij(s, chislo):
    k = _kesh_setok()
    uslovie = KARTOCHKA[f"uzkaya_{s}"]
    assert int(k.maska_setki(s, uslovie).sum()) == chislo == KARTOCHKA["chislo_konfiguracij_uzkoj"][s]
    assert narushenie_uzkoj(k, s, uslovie) is None


@pytest.mark.parametrize("s,pole,znach", [("S5", "sig.pivot_type", ["fibonacci"]), ("S5", "rm.buffer", [0.1, 0.2]),
                                          ("S5", "rm.max_hold", [5, 8]), ("S6", "sig.dir_bias", ["ON"]),
                                          ("S6", "rm.sl_dev", [1.5, 2.0]), ("S6", "sig.dev_mult", [1.5, 2.0, 1.0])])
def test_m_krug_mutaciya_uzkaya_setka_ne_to_uslovie_lovitsya(s, pole, znach):
    k = _kesh_setok()
    plohoe = {**KARTOCHKA[f"uzkaya_{s}"], pole: znach}
    assert narushenie_uzkoj(k, s, plohoe) is not None, f"тест не поймал подмену условия {pole}"


# --- честность новых полей ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("v", [{"ansambl": "vse", "setka": "uzkaya", "setka_uslovie": {"sig.L": [5, 20]}},
                               {"ansambl": 5, "ansambl_po_raznym_ryadam": True, "pereotbor": "kvartal"},
                               {"ob_ekt": "obshchie", "kriterij": "dolya_pribylnyh_bumag", "ansambl": 5},
                               {"kriterij": "dolya_pribylnyh_let", "min_sdelok": 3},
                               {"ansambl": 5, "okno": "fiks_do_2021"}])
def test_m_krug_chestnost_novyh_poley_podmena_cen(v):
    for T in CH._daty_proverki(v):
        assert CH.narushenie(v, T) is None, (v, T)
