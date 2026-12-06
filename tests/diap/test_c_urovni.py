"""Ц1: уровни дня, ATR, средний объём, флаги, VWAP (Т1.5–Т1.7 контракта `C_KONTRAKT.md`, раздел 5). Синтетика с известным ответом;
файлов проекта и сети нет."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))
import c_urovni as U  # noqa: E402


def _bary(dni, chasy=(10, 11, 12), tsena=None, obem=None, razmah=None):
    """Бары одной бумаги: на каждый день `dni` по бару в каждый час `chasy`. tsena(i, j) — закрытие, obem(i, j) — объём, razmah(i) — полуразмах."""
    ts = tsena or (lambda i, j: 100.0)
    ob = obem or (lambda i, j: 10.0)
    rz = razmah or (lambda i: 1.0)
    rows = []
    for i, d in enumerate(dni):
        for j, h in enumerate(chasy):
            c = ts(i, j)
            rows.append({"vremya": pd.Timestamp(d) + pd.Timedelta(hours=h), "den": pd.Timestamp(d), "open": c, "high": c + rz(i),
                         "low": c - rz(i), "close": c, "volume": float(ob(i, j))})
    return pd.DataFrame(rows)


def _imoex(dni, f):
    return pd.Series([float(f(i)) for i in range(len(dni))], index=pd.DatetimeIndex(dni), name="close")


def _den_stolbec(urov, bary, den, col):
    """Значения столбца у баров дня `den` (все бары дня обязаны иметь одно значение для уровней дня)."""
    v = urov.loc[bary["den"] == pd.Timestamp(den), col].to_numpy()
    return v


def test_t15_pivot_po_vcherashnemu_dnyu():
    """Т1.5: H 110, L 90, C 100 → на следующий день P 100, R1 110, S1 90, R2 120, S2 80; в день 1 уровней нет; уровни постоянны в дне."""
    dni = pd.bdate_range("2024-03-04", periods=3)
    rows = [(10, 105.0, 95.0, 102.0), (11, 110.0, 90.0, 99.0), (12, 100.0, 92.0, 100.0)]  # день 1: H 110, L 90, C (последний) 100
    d1 = pd.DataFrame([{"vremya": dni[0] + pd.Timedelta(hours=h), "den": dni[0], "open": c, "high": hi, "low": lo, "close": c, "volume": 5.0}
                       for h, hi, lo, c in rows])
    b = pd.concat([d1, _bary(dni[1:], tsena=lambda i, j: 200.0, razmah=lambda i: 3.0)], ignore_index=True)
    u = U.urovni_bumagi(b, _imoex([], lambda i: 0))
    assert np.isnan(_den_stolbec(u, b, dni[0], "P")).all()
    for col, ozhid in (("P", 100.0), ("R1", 110.0), ("S1", 90.0), ("R2", 120.0), ("S2", 80.0)):
        v = _den_stolbec(u, b, dni[1], col)
        assert len(v) == 3 and np.allclose(v, ozhid, atol=1e-12), col
    p3 = (203.0 + 197.0 + 200.0) / 3  # день 3 — по дню 2: H 203, L 197, C 200
    assert np.allclose(_den_stolbec(u, b, dni[2], "P"), p3) and np.allclose(_den_stolbec(u, b, dni[2], "R2"), p3 + 6.0)


def _dni_atr(n):
    dni = pd.bdate_range("2024-01-01", periods=n)
    b = _bary(dni, tsena=lambda i, j: 100.0, razmah=lambda i: (i + 1) / 2.0, obem=lambda i, j: 10.0 * (i + 1))  # H−L дня i = i+1
    return dni, b


def test_t16_atr_prostoe_srednee_14_tr_do_dnya():
    """Т1.6: H−L дня k (k = 1…) равен k, закрытие 100 → TR_k = k (k ≥ 2). ATR дня D = среднее TR_{D−14}…TR_{D−1}: ATR_16 = 8,5, ATR_17 = 9,5."""
    dni, b = _dni_atr(20)
    u = U.urovni_bumagi(b, _imoex([], lambda i: 0))
    for k in range(1, 16):
        assert np.isnan(_den_stolbec(u, b, dni[k - 1], "atr")).all(), k  # раньше 16-го дня ATR нет
    assert np.allclose(_den_stolbec(u, b, dni[15], "atr"), 8.5)
    assert np.allclose(_den_stolbec(u, b, dni[16], "atr"), 9.5)
    assert np.allclose(_den_stolbec(u, b, dni[19], "atr"), np.mean(range(6, 20)))


def test_t16_atr_tr_uchityvaet_razryv():
    """TR = max(H−L, |H−C₋₁|, |L−C₋₁|): разрыв вверх на 20 при H−L = 2 даёт TR 21 (а не 2)."""
    dni = pd.bdate_range("2024-01-01", periods=17)
    b = _bary(dni, tsena=lambda i, j: 100.0 if i < 5 else 120.0, razmah=lambda i: 1.0)
    u = U.urovni_bumagi(b, _imoex([], lambda i: 0))
    # TR (индекс дня): 1…4 = 2; 5 = max(2, |121−100|, |119−100|) = 21; 6…16 = 2; ATR дня 16 = среднее TR дней 2…15 = (13·2 + 21)/14
    assert np.allclose(_den_stolbec(u, b, dni[16], "atr"), (13 * 2 + 21) / 14.0)


def test_t16_obem_sr_summa_na_chislo_barov():
    """Т1.6: obem_sr = Σобъёмов 20 предыдущих дней / число баров этих дней (не среднее дневных средних)."""
    dni = pd.bdate_range("2024-01-01", periods=25)
    b = _bary(dni, obem=lambda i, j: 10.0 * (i + 1))
    b = b[~((b["den"] == dni[2]) & (b["vremya"].dt.hour == 12))].reset_index(drop=True)  # в дне 3 только два бара
    u = U.urovni_bumagi(b, _imoex([], lambda i: 0))
    for D in (20, 21, 24):  # индекс дня (0-based); окно — дни D−20…D−1
        summa, chislo = 0.0, 0
        for i in range(D - 20, D):
            n_bar = 2 if i == 2 else 3
            summa += 10.0 * (i + 1) * n_bar
            chislo += n_bar
        assert np.allclose(_den_stolbec(u, b, dni[D], "obem_sr"), summa / chislo), D
    assert np.isnan(_den_stolbec(u, b, dni[19], "obem_sr")).all()  # 19 предыдущих дней — окна нет


def test_t16_flagi_trenda_bumagi():
    """Т1.6: tr_bum_50 дня D — знак (закрытие D−1 − SMA50 на D−1): до 51-го дня 0; рост — +1; после падения закрытия ниже SMA — −1."""
    n = 60
    dni = pd.bdate_range("2023-01-02", periods=n)
    b = _bary(dni, tsena=lambda i, j: 100.0 + i if i < 55 else 50.0)
    u = U.urovni_bumagi(b, _imoex([], lambda i: 0))
    f = lambda k: int(_den_stolbec(u, b, dni[k], "tr_bum_50")[0])  # noqa: E731
    assert [f(k) for k in (0, 1, 49)] == [0, 0, 0]
    assert [f(k) for k in (50, 54, 55)] == [1, 1, 1]
    assert f(56) == -1 and f(59) == -1  # закрытие дня 55 (индекс) = 50 < SMA
    assert (u["tr_bum_100"] == 0).all() and (u["tr_bum_200"] == 0).all()  # SMA 100 и 200 ещё нет
    assert u["tr_bum_50"].dtype == np.int8


def test_t16_flag_ravenstva_nol():
    """Закрытие равно SMA — флаг 0 (не +1)."""
    dni = pd.bdate_range("2023-01-02", periods=60)
    u = U.urovni_bumagi(_bary(dni), _imoex([], lambda i: 0))
    assert (u["tr_bum_50"] == 0).all()


def test_t16_flagi_rynka_tolko_zavershennye_dni():
    """Т1.6: tr_rynok_50 дня D — по IMOEX на последний день строго раньше D. Порча IMOEX в день D флага дня D не меняет, дня D+1 — меняет."""
    n = 60
    dni = pd.bdate_range("2023-01-02", periods=n)
    b = _bary(dni)
    im = _imoex(dni, lambda i: 100.0 + i)
    u0 = U.urovni_bumagi(b, im)
    f = lambda u, k: int(_den_stolbec(u, b, dni[k], "tr_rynok_50")[0])  # noqa: E731
    assert f(u0, 49) == 0 and f(u0, 50) == 1  # SMA50 IMOEX есть с 50-го дня индекса (индекс 49) → флаг со следующего дня
    im2 = im.copy()
    im2.iloc[55] = 1.0  # IMOEX дня 55 обвалился
    u1 = U.urovni_bumagi(b, im2)
    assert f(u1, 55) == f(u0, 55) == 1  # день 55 использует IMOEX дня 54
    assert f(u1, 56) == -1  # день 56 уже видит обвал
    assert (u1["tr_rynok_50"].to_numpy()[b["den"].to_numpy() <= np.datetime64(dni[55])] == u0["tr_rynok_50"].to_numpy()[b["den"].to_numpy() <= np.datetime64(dni[55])]).all()


def test_t16_poroha_baro_dnya_i_pozzhe_ne_menyaet_dnya():
    """Т1.6: порча баров дня D и позже не меняет значений уровней и флагов дня D."""
    dni, b = _dni_atr(30)
    u0 = U.urovni_bumagi(b, _imoex(dni, lambda i: 100.0 + i))
    D = 24
    b2 = b.copy()
    m = b2["den"] >= dni[D]
    b2.loc[m, ["open", "high", "low", "close"]] *= 7.0
    b2.loc[m, "volume"] *= 9.0
    u1 = U.urovni_bumagi(b2, _imoex(dni, lambda i: 100.0 + i))
    uroven_polya = U.STOLBCY_URONI + U.STOLBCY_FLAGI
    ok = (b["den"] <= dni[D]).to_numpy()
    pd.testing.assert_frame_equal(u0.loc[ok, uroven_polya], u1.loc[ok, uroven_polya])
    assert not np.allclose(u0.loc[(b["den"] == dni[D + 1]).to_numpy(), "atr"], u1.loc[(b["den"] == dni[D + 1]).to_numpy(), "atr"])


def test_dnevnye_ruchnoj_primer():
    """Дневной бар: open — первого бара, high/low — экстремумы, close — последнего, volume — сумма, nbar — число баров."""
    dni = pd.bdate_range("2024-03-04", periods=2)
    rows = [(10, 100.0, 105.0, 99.0, 102.0, 5.0), (11, 102.0, 110.0, 101.0, 108.0, 7.0), (12, 108.0, 109.0, 95.0, 97.0, 8.0)]
    b = pd.DataFrame([{"vremya": dni[0] + pd.Timedelta(hours=h), "den": dni[0], "open": o, "high": hi, "low": lo, "close": c, "volume": v}
                      for h, o, hi, lo, c, v in rows])
    d = U.dnevnye(b)
    assert d.loc[dni[0]].to_dict() == {"open": 100.0, "high": 110.0, "low": 95.0, "close": 97.0, "volume": 20.0, "nbar": 3}


def _vwap_primer():
    """Чт 30.05.2024, пт 31.05, пн 03.06, вт 04.06 (неделя меняется 03.06, месяц — 03.06). Цена бара = c (H = c+1, L = c−1)."""
    dni = [pd.Timestamp(x) for x in ("2024-05-30", "2024-05-31", "2024-06-03", "2024-06-04")]
    ceny = {0: (100.0, 110.0), 1: (120.0, 100.0), 2: (90.0, 130.0), 3: (70.0, 80.0)}
    vol = {0: (1.0, 3.0), 1: (0.0, 4.0), 2: (2.0, 2.0), 3: (5.0, 5.0)}  # пятница: первый бар без объёма
    rows = []
    for i, d in enumerate(dni):
        for j, h in enumerate((10, 11)):
            c = ceny[i][j]
            rows.append({"vremya": d + pd.Timedelta(hours=h), "den": d, "open": c, "high": c + 1, "low": c - 1, "close": c, "volume": vol[i][j]})
    return pd.DataFrame(rows)


def test_t17_vwap_tri_yakorya_ruchnoj_primer():
    """Т1.7: VWAP дня/недели/месяца по ручному примеру; сброс на первом баре дня, недели (понедельник), месяца."""
    b = _vwap_primer()
    u = U.urovni_bumagi(b, _imoex([], lambda i: 0))
    # бары 0…7: чт (100·1, 110·3), пт (120·0, 100·4), пн (90·2, 130·2), вт (70·5, 80·5); пятница: первый бар без объёма
    ozhid_den = [100.0, 430 / 4, np.nan, 400 / 4, 90.0, 440 / 4, 70.0, 750 / 10]
    ozhid_ned = [100.0, 430 / 4, 430 / 4, 830 / 8, 90.0, 440 / 4, 790 / 9, 1190 / 14]  # чт+пт — одна неделя; пн+вт — следующая
    np.testing.assert_allclose(u["vwap_den"].to_numpy(), ozhid_den, equal_nan=True)
    np.testing.assert_allclose(u["vwap_ned"].to_numpy(), ozhid_ned, equal_nan=True)
    np.testing.assert_allclose(u["vwap_mes"].to_numpy(), ozhid_ned, equal_nan=True)  # здесь месяц меняется в понедельник — совпадает с неделей


def test_t17_vwap_mesyac_sbrasyvaetsya_sredi_nedeli():
    """Месяц сбрасывается 01.05 (среда), неделя — по понедельникам: пн 29.04…чт 02.05 — одна неделя, два месяца."""
    dni = [pd.Timestamp(x) for x in ("2024-04-29", "2024-04-30", "2024-05-01", "2024-05-02")]
    b = _bary(dni, chasy=(10,), tsena=lambda i, j: (50.0, 70.0, 90.0, 110.0)[i], obem=lambda i, j: (1.0, 1.0, 1.0, 3.0)[i])
    u = U.urovni_bumagi(b, _imoex([], lambda i: 0))
    np.testing.assert_allclose(u["vwap_ned"].to_numpy(), [50.0, 60.0, 70.0, 540 / 6])
    np.testing.assert_allclose(u["vwap_mes"].to_numpy(), [50.0, 60.0, 90.0, 420 / 4])
    np.testing.assert_allclose(u["vwap_den"].to_numpy(), [50.0, 70.0, 90.0, 110.0])


def test_t17_vwap_ne_zaglyadyvaet():
    """Т1.7: порча баров позже t не меняет vwap[t] (все три якоря)."""
    b = _vwap_primer()
    u0 = U.urovni_bumagi(b, _imoex([], lambda i: 0))
    for k in range(len(b) - 1):
        b2 = b.copy()
        b2.loc[b2.index > k, ["open", "high", "low", "close", "volume"]] *= 13.0
        u1 = U.urovni_bumagi(b2, _imoex([], lambda i: 0))
        pd.testing.assert_frame_equal(u0.loc[:k, U.STOLBCY_VWAP], u1.loc[:k, U.STOLBCY_VWAP])


def test_vwap_neizvestnyj_yakor_otkaz():
    with pytest.raises(ValueError):
        U.vwap(_vwap_primer(), "god")
