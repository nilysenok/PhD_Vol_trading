"""M7, таблица 5: сдвиг параметров на один шаг сетки — соседи, замена конфигураций, позиции по большинству голосов из кэша;
мутация «сдвиг параметра берёт ту же конфигурацию» тестом ловится."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))

import m_otbor as M  # noqa: E402
import m_ustojch_sdvig as SD  # noqa: E402
import m_ustojch_varianty as V  # noqa: E402
import test_m_sintez as S  # noqa: E402
from m_chtenie import data_v_indeks  # noqa: E402

SPISOK = [{"a": 1, "b": "x"}, {"a": 2, "b": "x"}, {"a": 3, "b": "x"}, {"a": 1, "b": "y"}, {"a": 2, "b": "y"}]


def test_m_ustojch_sdvig_sosedi_chislovogo_polya():
    r = SD.sosedi_polya(SPISOK, "a")
    assert set(r) == {"+1", "-1"}
    assert list(r["+1"]) == [1, 2, 2, 4, 4]  # край сетки (a = 3 у «x», a = 2 у «y») — остаётся
    assert list(r["-1"]) == [0, 0, 1, 3, 3]


def test_m_ustojch_sdvig_sosedi_nechislovogo_polya():
    r = SD.sosedi_polya(SPISOK, "b")
    assert set(r) == {"другое значение 1"}
    assert list(r["другое значение 1"]) == [3, 4, 2, 0, 1]  # {a: 3, b: y} в сетке нет — остаётся


def test_m_ustojch_sdvig_bool_none_i_trivialnye_polya():
    sp = [{"f": True, "x": 1}, {"f": False, "x": 1}, {"g": None, "x": 1}, {"g": 1.0, "x": 1}, {"x": 5}]
    assert list(SD.sosedi_polya(sp, "f")["другое значение 1"]) == [1, 0, 2, 3, 4]  # bool — нечисловое
    assert list(SD.sosedi_polya(sp, "g")["другое значение 1"]) == [0, 1, 3, 2, 4]  # None среди значений — нечисловое
    assert SD.sosedi_polya(sp, "h") == {}  # поля нет ни у одной точки
    assert SD.sosedi_polya([{"x": 1}, {"x": 1}], "x") == {}  # одно значение — сдвигать нечего
    tri = [{"c": "p"}, {"c": "q"}, {"c": "r"}]
    assert sorted(SD.sosedi_polya(tri, "c")) == ["другое значение 1", "другое значение 2"]
    assert list(SD.sosedi_polya(tri, "c")["другое значение 1"]) == [1, 0, 0]  # «другое № 1» — первое из остальных по порядку


def test_m_ustojch_sdvig_zamenit_chetvertuyu_stupen():
    razm = (3, 2, 2)
    cfg = lambda i, j, k: (i * 2 + j) * 2 + k  # noqa: E731
    nb = np.array([1, 2, 2])
    assert list(SD.zamenit([cfg(0, 0, 0), cfg(1, 1, 1), cfg(2, 0, 1)], razm, 0, nb)) == [cfg(1, 0, 0), cfg(2, 1, 1), cfg(2, 0, 1)]
    assert list(SD.zamenit([cfg(2, 1, 0)], razm, 2, np.array([1, 0]))) == [cfg(2, 1, 1)]


def test_m_ustojch_sdvig_spisok_po_opisaniyu_setki():
    kesh = S.kesh_iz_cen({"A": S.ceny(1)})
    sd = SD.spisok_sdvigov(kesh.opisanie("S5"))
    assert [(a, b, c) for a, b, c, _ in sd] == [("sig", "L", "+1"), ("sig", "L", "-1"), ("rm", "napr", "+1"), ("rm", "napr", "-1"),
                                                 ("ex", "por", "+1"), ("ex", "por", "-1")]


def _zadacha():
    c = {"A": S.ceny(21), "B": S.ceny(22)}
    kesh = S.kesh_iz_cen(c)
    karta = {"A": [("2020-01-01", [0, 5]), ("2021-01-01", [3])], "B": [("2020-01-01", [8]), ("2021-01-01", [2, 10, 11])]}
    return c, kesh, karta


def _ozhidaemye(c, kesh, karta, novye):
    """Независимо: позиции бумаги по голосованию строк игрушечной стратегии с номерами novye[(бумага, дата)]."""
    itog = {}
    for t, zapisi in karta.items():
        P = S.pozicii_igr(c[t])
        iT = [data_v_indeks(kesh.daty(t), pd.Timestamp(d)) for d, _ in zapisi]
        p = np.zeros(len(P[0]) - iT[0], dtype=np.int8)
        for k, (d, _) in enumerate(zapisi):
            a, b = iT[k], iT[k + 1] if k + 1 < len(iT) else len(P[0])
            p[a - iT[0]:b - iT[0]] = M.golos(P[novye[(t, d)], a:b])
        itog[t] = (iT[0], p)
    return itog


NOVYE = {("A", "2020-01-01"): [4, 9], ("A", "2021-01-01"): [7], ("B", "2020-01-01"): [8], ("B", "2021-01-01"): [6, 10, 11]}


def _proverka_zameny():
    c, kesh, karta = _zadacha()
    vid = V.Vid(kesh, "2026-02-03")
    nb = SD.sosedi_polya(kesh.opisanie("S5")[0], "L")["+1"]  # i_sig: 0 → 1, 1 → 2, 2 → 2
    itog, (vsego, izm) = SD.pozicii_s_zamenoj(kesh, vid, "S5", karta, lambda x: SD.zamenit(x, kesh.razmer("S5"), 0, nb))
    ozh = _ozhidaemye(c, kesh, karta, {k: v for k, v in NOVYE.items()})
    for t in karta:
        assert itog[t][0] == ozh[t][0] and np.array_equal(itog[t][1], ozh[t][1]), t
    assert vsego == 7 and izm == 4  # записей 7; у конфигураций 8, 10, 11 (L = 20) соседа нет — остаются
    assert any(not np.array_equal(itog[t][1], SD.pozicii_s_zamenoj(kesh, vid, "S5", karta, lambda x: x)[0][t][1]) for t in karta)


def test_m_ustojch_sdvig_zamena_konfiguracij_izvestnyj_otvet():
    _proverka_zameny()


def test_m_ustojch_myutaciya_sdvig_beryot_tu_zhe_konfiguraciyu_lovitsya(monkeypatch):
    """Подложенная ошибка: «соседняя» конфигурация — та же самая (сдвиг ничего не меняет)."""
    _proverka_zameny()
    monkeypatch.setattr(SD, "zamenit", lambda cfgs, razmery, stupen, nb: np.asarray(cfgs))
    with pytest.raises(AssertionError):
        _proverka_zameny()


def test_m_ustojch_sdvig_baza_sovpadaet_s_pozicijami_chasti():
    c, kesh, karta = _zadacha()
    vid = V.Vid(kesh, "2026-02-03")
    sobrano, _ = SD.pozicii_s_zamenoj(kesh, vid, "S5", karta, lambda x: x)
    assert SD.sverit_bazu(kesh, vid, "S5", karta, sobrano) == 7
    isporchennyj = {t: (i0, p.copy()) for t, (i0, p) in sobrano.items()}
    isporchennyj["A"][1][5] = 1 - isporchennyj["A"][1][5]
    with pytest.raises(V.OtkazVarianta):
        SD.sverit_bazu(kesh, vid, "S5", karta, isporchennyj)


def test_m_ustojch_sdvig_stroki_i_svodka():
    c, kesh, karta = _zadacha()
    vid = V.Vid(kesh, "2025-12-30")
    rf = pd.Series(0.07, index=pd.date_range("2021-06-01", "2026-02-03"))
    rows = SD.stroki_sdvigov(kesh, vid, "S5", karta, rf, pd.Timestamp("2025-12-30"), [2022, 2023, 2024, 2025])
    assert len(rows) == 6 and all(r["tip"] == "sdvig" for r in rows)
    assert all(0.0 <= r["dolya_zamenennyh"] <= 1.0 for r in rows)
    sv = SD.svodka(rows)
    pol = [r["sharpe_ew"] for r in rows if r["dolya_zamenennyh"] > 0]
    assert sv["chislo_sdvigov"] == len(pol) and sv["chislo_bez_zameny"] == 6 - len(pol)
    assert sv["sharpe_min"] == min(pol) and sv["sharpe_max"] == max(pol) and sv["sharpe_mediana"] == pytest.approx(np.median(pol))
    assert sv["dolya_sharpe_vyshe_nulya"] == pytest.approx(np.mean([x > 0 for x in pol]))


def test_m_ustojch_sdvig_svodka_bez_zamen_i_dolya_vyshe_nulya():
    rows = [{"dolya_zamenennyh": 0.0, "sharpe_ew": 9.0}, {"dolya_zamenennyh": 0.5, "sharpe_ew": -1.0},
            {"dolya_zamenennyh": 1.0, "sharpe_ew": 3.0}, {"dolya_zamenennyh": 0.2, "sharpe_ew": 1.0}]
    sv = SD.svodka(rows)
    assert (sv["chislo_sdvigov"], sv["chislo_bez_zameny"]) == (3, 1)  # сдвиг без единой замены в сводку не входит
    assert (sv["sharpe_min"], sv["sharpe_max"], sv["sharpe_mediana"]) == (-1.0, 3.0, 1.0)
    assert sv["dolya_sharpe_vyshe_nulya"] == pytest.approx(2 / 3)
    assert np.isnan(SD.svodka([{"dolya_zamenennyh": 0.0, "sharpe_ew": 1.0}])["sharpe_mediana"])
