"""L7: окно и комиссия отбора параметров A в вариантах V0–V3 (без прогона сеток: рекордер вместо calc_sharpe_v4).

Рекордер подменяет v41.calc_sharpe_v4 (через него идёт весь отбор A: V41:261, 294, 330, 481, 512, 547) и
останавливает отбор после K вызовов. Видно: комиссию отбора (аргумент commission), конец окна (последняя дата
train_mask) и сами значения Шарпа. Мутации: окно V1 включает год Y; комиссия отбора не подменяется.
"""
import contextlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_S = Path(__file__).resolve().parents[2] / "scripts" / "diap"
sys.path[:0] = [str(_S), str(_S / "legacy_c22a4b3")]

import l7_varianty as L  # noqa: E402

K = 60
GOD = 2022
_ISHODNAYA = L.v41.calc_sharpe_v4  # исходная функция отбора (рекордер повторно подменяется в одном тесте)


class Stop(Exception):
    pass


def _ryad(izmenit_god=False):
    """Синтетический ряд 2017–2023 с циклами тренда; при izmenit_god цены года GOD заменены другой траекторией."""
    dni = pd.bdate_range("2017-01-02", "2023-12-29")
    rng = np.random.default_rng(7)
    r = 0.002 * np.sin(np.arange(len(dni)) / 40.0) + rng.normal(0, 0.012, len(dni))
    if izmenit_god:
        m = np.asarray(dni.year == GOD)
        r[m] = np.random.default_rng(99).normal(0.0, 0.03, m.sum())
    c = 100 * np.exp(np.cumsum(r))
    sh = np.abs(rng.normal(0, 0.004, len(dni)))
    return pd.DataFrame({"ticker": "X", "date": dni, "open": c * (1 - sh / 2), "high": c * (1 + sh),
                         "low": c * (1 - sh), "close": c, "volume": 1e6 + rng.integers(0, 1000, len(dni))})


def _zapis(variant, monkeypatch, izmenit_god=False):
    """Первые K вызовов calc_sharpe_v4 при отборе года GOD варианта `variant`: (комиссии, последняя дата окна, Шарпы)."""
    d = L.podgotovka("X", _ryad(izmenit_god))
    comm, konec, sharpe = [], [], []
    orig = _ISHODNAYA

    def rek(pos, lr, mask, ann, commission):
        s = orig(pos, lr, mask, ann, commission)
        comm.append(commission)
        konec.append(d["dates"][np.flatnonzero(mask)[-1]])
        sharpe.append(s)
        if len(sharpe) >= K:
            raise Stop
        return s

    monkeypatch.setattr(L.v41, "calc_sharpe_v4", rek)
    sdvig, komissiya = L.VARIANTY[variant]
    with pytest.raises(Stop):
        L.zapusk_A("S5", d, [L.god_otbora(GOD, sdvig)], komissiya)
    return comm, konec, np.array(sharpe)


def _okno_do_1_yanvarya_Y(konec):
    return max(konec) < pd.Timestamp(f"{GOD}-01-01")


def _okno_vklyuchaet_god_Y(konec):
    return pd.Timestamp(f"{GOD}-01-01") <= max(konec) < pd.Timestamp(f"{GOD + 1}-01-01")


def test_l7_okno_V1_V3_konchaetsya_do_1_yanvarya_Y(monkeypatch):
    for v in ("V1", "V3"):
        _, konec, _ = _zapis(v, monkeypatch)
        assert _okno_do_1_yanvarya_Y(konec), v
        assert max(konec) >= pd.Timestamp(f"{GOD - 1}-12-20")  # окно не урезано сверх нужного


def test_l7_okno_V0_V2_vklyuchaet_god_Y_kak_v_kode(monkeypatch):
    for v in ("V0", "V2"):
        _, konec, _ = _zapis(v, monkeypatch)
        assert _okno_vklyuchaet_god_Y(konec), v


def test_l7_komissiya_otbora(monkeypatch):
    for v, ozhid in (("V0", 0.0040), ("V1", 0.0040), ("V2", 0.0005), ("V3", 0.0005)):
        comm, _, _ = _zapis(v, monkeypatch)
        assert set(comm) == {ozhid}, v


def test_l7_komissiya_vosstanavlivaetsya_posle_vyzova(monkeypatch):
    _zapis("V3", monkeypatch)
    assert L.v41.COMM_DAILY == 0.0040 and L.v4.COMM_DAILY == 0.0040
    assert L.v41.A_TEST_YEARS == list(range(2020, 2027))


def test_l7_izmenenie_cen_goda_Y_ne_menyaet_otbor_V1_V3_no_menyaet_V0(monkeypatch):
    for v in ("V1", "V3"):
        a = _zapis(v, monkeypatch)[2]
        b = _zapis(v, monkeypatch, izmenit_god=True)[2]
        np.testing.assert_array_equal(a, b)
    for v in ("V0", "V2"):
        a = _zapis(v, monkeypatch)[2]
        b = _zapis(v, monkeypatch, izmenit_god=True)[2]
        assert not np.array_equal(a, b), v


def test_l7_mutaciya_okno_V1_vklyuchaet_god_Y_lovitsya(monkeypatch):
    monkeypatch.setattr(L, "god_otbora", lambda god, sdvig: god)  # ошибка: сдвиг окна потерян
    _, konec, _ = _zapis("V1", monkeypatch)
    assert not _okno_do_1_yanvarya_Y(konec)


def test_l7_mutaciya_komissiya_otbora_ne_podmenilas_lovitsya(monkeypatch):
    @contextlib.contextmanager
    def bez_podmeny(years, komissiya, modul_komissii=None):
        saved = L.v41.A_TEST_YEARS
        L.v41.A_TEST_YEARS = list(years)  # годы подменяем, комиссию — нет
        try:
            yield
        finally:
            L.v41.A_TEST_YEARS = saved

    monkeypatch.setattr(L, "podmena", bez_podmeny)
    comm, _, _ = _zapis("V2", monkeypatch)
    assert set(comm) != {0.0005}


def test_l7_varianty_zadany_kak_v_zadanii():
    assert L.VARIANTY == {"V0": (0, 0.0040), "V1": (1, 0.0040), "V2": (0, 0.0005), "V3": (1, 0.0005)}
    assert L.GODA == [2022, 2023, 2024, 2025]
