"""G3: честность отбора. Подмена цен с даты T и позже не меняет ни выбранные конфигурации на датах переотбора ≤ T, ни
позиции до T — для каждого значения okno и pereotbor. Мутация «окно включает бар с ценой даты T» тестом ловится."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))

import m_otbor as M  # noqa: E402
import test_m_sintez as S  # noqa: E402
from m_chtenie import data_v_indeks  # noqa: E402

TIKERY = ("AAA", "BBB", "CCC")
OKNA = ("rasshir", "poslednie_2_let", "poslednie_3_let", "poslednie_5_let", "fiks_do_2021")
PERIODY = ("god", "polgoda", "kvartal")


def _ceny():
    return {t: S.ceny(100 + i) for i, t in enumerate(TIKERY)}


def _podmena(ceny, T, mnozhitel=3.0):
    """Цены с даты T и позже заменены: скачок в mnozhitel раз и другой случайный путь (дальше путь меняется целиком)."""
    iT = data_v_indeks(S.DNI, T)
    novye = {}
    for t, c in ceny.items():
        c2 = c.copy()
        c2[iT:] = c[iT - 1] * mnozhitel * np.exp(np.cumsum(np.random.default_rng(7).normal(0, 0.03, len(c) - iT)))
        novye[t] = c2
    return novye


def nablyudenie(ceny, v):
    kesh = S.kesh_iz_cen(ceny)
    karta = []
    itog = M.pozicii_strategii(kesh, "S5", M.normirovat(v), karta=karta)
    return kesh, karta, itog


def narushenie(v, T, ceny=None):
    """None, если подмена цен с T не меняет выбор на датах ≤ T и позиции до T; иначе описание нарушения."""
    ceny = ceny or _ceny()
    k1, m1, i1 = nablyudenie(ceny, v)
    k2, m2, i2 = nablyudenie(_podmena(ceny, T), v)
    a = {(t, d): c for (_, t, d, c) in m1 if pd.Timestamp(d) <= T}
    b = {(t, d): c for (_, t, d, c) in m2 if pd.Timestamp(d) <= T}
    if a != b:
        return f"выбор на датах ≤ {T.date()} изменился: {[(k, a[k], b[k]) for k in a if a[k] != b[k]][:2]}"
    for t in TIKERY:
        n = data_v_indeks(k1.daty(t), T) - i1[t][0]
        if n > 0 and not np.array_equal(i1[t][1][:n], i2[t][1][:n]):
            return f"позиции {t} до {T.date()} изменились"
    return None


def _daty_proverki(v):
    Ts = M.daty_pereotbora(M.normirovat(v))
    return [Ts[0], Ts[len(Ts) // 2], Ts[-1]]


@pytest.mark.parametrize("okno", OKNA)
@pytest.mark.parametrize("per", PERIODY)
def test_m_chestnost_podmena_cen_ne_menyaet_vybor(okno, per):
    v = {"okno": okno, "pereotbor": per, "ansambl": 1}
    for T in _daty_proverki(v):
        assert narushenie(v, T) is None, (okno, per, T)


def test_m_chestnost_obshchie_i_ansambl():
    for v in ({"ob_ekt": "obshchie", "ansambl": 5}, {"ansambl": 10, "kriterij": "dohodnost"},
              {"sostav": "tolko_pribylnye_na_okne", "komissiya_otbora": 0.0005}):
        for T in _daty_proverki(v):
            assert narushenie(v, T) is None, (v, T)


def test_m_chestnost_myutaciya_okno_s_barom_T_lovitsya(monkeypatch):
    """Подложенная ошибка: окно отбора включает бар iT − 1, доходность которого считается по цене закрытия даты T."""
    sluchai = [({"okno": o, "pereotbor": p, "ansambl": 1}, T) for o in ("rasshir", "poslednie_3_let")
               for p in ("god", "kvartal") for T in _daty_proverki({"pereotbor": p})]
    assert all(narushenie(v, T) is None for v, T in sluchai)  # на исправленном движке нарушений нет

    def oshibochnoe(daty, T, v, nachalo_sled=None, warmup=200):
        a, b = chestnoe(daty, T, v, nachalo_sled, warmup)
        return a, b + 1  # b = индекс(T): включён бар индекс(T) − 1

    chestnoe = M.okno_otbora
    monkeypatch.setattr(M, "okno_otbora", oshibochnoe)
    nar = [narushenie(v, T) for v, T in sluchai]
    assert any(x is not None for x in nar), "тест не поймал окно, включающее бар с ценой даты T"


def test_m_chestnost_okno_do_T_ne_vklyuchaet_bar_T_minus_1():
    d = S.DNI
    T = pd.Timestamp("2023-01-01")
    a, b = M.okno_otbora(d, T, M.normirovat({}), None, 20)
    iT = data_v_indeks(d, T)
    assert b == iT - 1 and d[b - 1 + 1] < np.datetime64(T.date(), "D")  # дата бара b (t+1 для последнего бара окна) < T
