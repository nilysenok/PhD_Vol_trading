"""Круг 22 (Z49, К25): слой Рс-ш (`pravila_rssh.sloj_rssh` над `pravila_rs.sloj_rs`) на синтетике с известным ответом.
Десять бумаг, 300 торговых дат, tp — следующая сессия, s² = 1е-3 (τ = 1е-3, хвост — строго выше), на дату d* у части бумаг s² поднят до 1е-2; γ — готовая, 1 на всех датах.
Широта хвоста s² меньше 0,5 — Рс-ш равен основе (Э, Э⁰ побитно); 5 и 6 из десяти — Рс-ш равен исходному Рс на ЭТОЙ дате (множитель exp(γ·(s² − s̄²)), s̄² — расширяющееся среднее по строкам с датой ≤ d, оракул «в лоб») у всех бумаг даты, на остальных датах — основе;
до 252 известных дат слой не действует; широта — по бумагам, имеющим строку на d; контроль — s² сдвинут на 250 строк: слой срабатывает на дате сдвинутого хвоста, не на дате настоящего."""
from __future__ import annotations

import numpy as np
import pytest

from models_v2.gl3v.gibrid import pravila_rs as PS, pravila_rssh as RS, pravila_shir as SH
from tests.gl3v_gibrid.test_krug22_oh_sintetika import DSTAR, ND, sint_oh


def sint_rs(spike: dict, drop: dict | None = None, vrem: float = 1.0) -> dict:
    """Панель из `sint_oh` и s²: 1е-3, на строках `spike` {(бумага, номер даты): 1е-2}; E, E0 — 1е-4 (вход слоя)."""
    p = sint_oh({}, drop=drop)
    p["s2"] = np.array([spike.get(r, 1e-3) for r in p["rows"]])
    p["E"], p["E0"] = p["E"] * 1.0, p["E0"] * 1.0
    p["gamma"] = np.full(ND, vrem)
    return p


def rssh(p: dict, sdvig: int = 0) -> dict:
    return RS.sloj_rssh(p["date"], p["tp"], p["rv"], p["tid"], p["E"], p["E0"], p["s2"], p["gamma"], sdvig)


def deistvuet(p: dict, L: dict) -> set:
    """Номера дат, на которых Рс-ш изменил хотя бы одну строку."""
    return {p["rows"][i][1] for i in np.flatnonzero((L["gamma_row"] * L["u"]) != 0)}


def test_uzkaya_shirina_rs_sh_ravno_osnove_pobitno():
    p = sint_rs({(t, DSTAR): 1e-2 for t in range(4)})  # 4 из 10 — широта 0,4
    L = rssh(p)
    np.testing.assert_array_equal(L["E"], p["E"])
    np.testing.assert_array_equal(L["E0"], p["E0"])
    assert (L["gamma_row"] == 0).all() and L["shirina"][DSTAR] == pytest.approx(0.4)
    ish = PS.sloj_rs(p["date"], p["tp"], p["rv"], p["tid"], p["E"], p["E0"], p["s2"], 0, p["gamma"])
    assert np.abs(ish["E"] / p["E"] - 1).max() > 0  # исходный Рс на этих датах меняет прогноз


@pytest.mark.parametrize("k", [5, 6])
def test_shirina_ne_menshe_poloviny_rs_sh_ravno_ishodnomu_rs_na_etoj_date_i_ravno_osnove_na_drugih(k):
    p = sint_rs({(t, DSTAR): 1e-2 for t in range(k)})
    L = rssh(p)
    g = np.zeros(ND)
    g[DSTAR] = 1.0
    ish = PS.sloj_rs(p["date"], p["tp"], p["rv"], p["tid"], p["E"], p["E0"], p["s2"], 0, g)  # исходный Рс только на дате d*
    np.testing.assert_array_equal(L["E"], ish["E"])
    j = np.array([r[1] for r in p["rows"]])
    on = j == DSTAR
    np.testing.assert_array_equal(L["E0"][on], ish["E0"][on])  # на дате условия — исходный Рс побитно
    np.testing.assert_allclose(L["E0"], ish["E0"], rtol=1e-14)  # на остальных датах исходный слой пересчитывает Э⁰ через логарифм (множитель 1), Рс-ш возвращает Э⁰ как есть
    assert deistvuet(p, L) == {DSTAR} and set(L["gamma_row"][on]) == {1.0} and (L["gamma_row"][~on] == 0).all()
    sbar = p["s2"][j <= DSTAR].mean()  # оракул «в лоб»: s̄² — среднее s² по строкам с датой ≤ d*
    np.testing.assert_allclose(L["E"][on], p["E"][on] * np.exp(p["s2"][on] - sbar), rtol=1e-12)
    np.testing.assert_allclose(L["E0"][on], p["E0"][on] * np.exp(p["s2"][on] - sbar), rtol=1e-12)
    np.testing.assert_array_equal(L["E"][~on], p["E"][~on])


def test_shirina_rs_po_bumagam_imeyushchim_stroku_na_d():
    p = sint_rs({(t, DSTAR): 1e-2 for t in range(3)}, drop={DSTAR: [3, 4, 5, 6, 7, 8]})  # на d* строк 4, в хвосте 3 → 0,75
    L = rssh(p)
    assert L["shirina"][DSTAR] == pytest.approx(0.75) and deistvuet(p, L) == {DSTAR}


def test_do_252_izvestnyh_dat_rs_sh_ne_dejstvuet():
    p = sint_rs({(t, 100): 1e-2 for t in range(8)})  # хвост у 8 из 10 на дате 100 — известных дат ~100
    L = rssh(p)
    assert (L["shirina"] == 0).all() and not deistvuet(p, L)
    np.testing.assert_array_equal(L["E"], p["E"])


def test_kontrol_rs_sh_sdvigaet_s2_i_shirina_po_sdvinutomu_ryadu():
    p = sint_rs({(t, 20): 1e-2 for t in range(6)})  # настоящий хвост на дате 20 (до 252 дат — слой не действует); при сдвиге на 250 он попадает на дату 270
    assert not deistvuet(p, rssh(p))
    Lk = rssh(p, 250)
    assert deistvuet(p, Lk) == {270} and Lk["shirina"][270] == pytest.approx(0.6) and Lk["shirina"][20] == 0
    assert RS.SDVIG_KONTROL == 250


def test_porog_shiriny_nol_srabatyvaet_pri_odnoj_iz_desyati(monkeypatch):
    p = sint_rs({(3, DSTAR): 1e-2})
    ish = PS.sloj_rs(p["date"], p["tp"], p["rv"], p["tid"], p["E"], p["E0"], p["s2"], 0, p["gamma"])
    assert (rssh(p)["E"] == p["E"]).all() and (ish["E"] != p["E"]).any()  # при настоящем пороге слой равен основе, исходный Рс — нет
    monkeypatch.setattr(SH, "POROG", 0.0)
    np.testing.assert_array_equal(rssh(p)["E"], ish["E"])  # условие выключено: Рс-ш равен исходному Рс побитно
