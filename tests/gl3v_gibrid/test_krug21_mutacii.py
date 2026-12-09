"""Круг 21 (Z48, К24): мутации (а)–(г) на синтетике — на немутированном коде известный ответ выполнен, на мутированном — нарушен (тест падает на подложенной ошибке).
(а) широта считается с данными дат позже d (`pravila_shir.shirina_po_datam`: широта даты d берётся с даты d + 1) — прогноз на строках date ≤ d меняется при подмене данных после d;
(б) порог широты 0 (`POROG`) — условие выключено, слой равен исходному и срабатывает при хвосте у одной бумаги из десяти; (в) широта по всем бумагам выборки (`znamenatel`), а не по имеющим строку на d — 3 из 4 строк даты не проходят порог;
(г) устойчивость по следующей дате вместо предыдущей (`sosed`) — слой срабатывает на первый день из двух подряд."""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.gibrid import pravila_shir as SH
from tests.gl3v_gibrid.test_krug21_shir_sintetika import DSTAR, ND, sint_og, sloi, srabotal


def vpered(chislo, vsego):
    """Мутация (а): широта даты j — широта даты j + 1 (последняя дата — своя)."""
    sh = np.asarray(chislo, float) / np.maximum(np.asarray(vsego, float), 1.0)
    return np.r_[sh[1:], sh[-1:]]


def utechka_sint() -> float:
    """Макс. |Δ dln| Ог-ш на строках date ≤ d* между панелью A и панелью B, различающимися только данными ПОСЛЕ d* (в A на дату d* + 1 хвост у шести бумаг); у бумаги 0 хвост на d* — один из десяти."""
    a = sint_og({(0, DSTAR): 2.0} | {(t, DSTAR + 1): 2.0 for t in range(6)})
    b = sint_og({(0, DSTAR): 2.0})
    ok = np.array([j <= DSTAR for _, j in a["rows"]])
    return float(np.abs(sloi(a)[1]["dln"][ok] - sloi(b)[1]["dln"][ok]).max())


def uzkaya_shirina_srabotal() -> bool:
    p = sint_og({(3, DSTAR): 2.0})
    return bool(srabotal(p, sloi(p)[1]))


def propusk_srabotal() -> set:
    p = sint_og({(t, DSTAR): 2.0 for t in range(3)}, drop={DSTAR: [3, 4, 5, 6, 7, 8]})
    return srabotal(p, sloi(p)[1])


def ustojchivost_srabotal() -> set:
    p = sint_og({(1, DSTAR - 1): 2.0, (1, DSTAR): 2.0})
    return srabotal(p, sloi(p, ("u",))[1])


def test_mutaciya_a_shirina_s_dannymi_pozzhe_d_lovitsya(monkeypatch):
    assert utechka_sint() == 0.0  # данные после d* на прогноз до d* не влияют
    monkeypatch.setattr(SH, "shirina_po_datam", vpered)
    assert utechka_sint() > 0  # широта d* взята с d* + 1: прогноз на d* зависит от данных после d*


def test_mutaciya_a_invariant_shiriny_po_datam_na_funkcii(monkeypatch):
    fl = np.array([1, 0, 1, 1, 0, 0, 1, 1.0])
    vs = np.full(8, 2.0)
    a, b = fl.copy(), fl.copy()
    b[4:] = 1 - b[4:]  # данные дат позже j = 3 подменены
    ok = lambda f: SH.shirina_po_datam(f, vs)[:4]
    np.testing.assert_array_equal(ok(a), ok(b))
    monkeypatch.setattr(SH, "shirina_po_datam", vpered)
    assert not np.array_equal(SH.shirina_po_datam(a, vs)[:4], SH.shirina_po_datam(b, vs)[:4])


def test_mutaciya_b_porog_nol_sloj_raven_ishodnomu_i_lovitsya(monkeypatch):
    assert uzkaya_shirina_srabotal() is False
    monkeypatch.setattr(SH, "POROG", 0.0)
    assert uzkaya_shirina_srabotal() is True  # условие выключено: срабатывает при хвосте у одной бумаги из десяти
    p = sint_og({(3, DSTAR): 2.0})
    og, sh = sloi(p)
    np.testing.assert_array_equal(sh["dln"], og["dln"])  # слой равен исходному побитно


def test_mutaciya_v_shirina_po_vsem_bumagam_vyborki_lovitsya(monkeypatch):
    assert propusk_srabotal() == {(t, DSTAR) for t in range(3)}
    monkeypatch.setattr(SH, "znamenatel", lambda dj, tid, T: np.full(T, float(len(np.unique(tid)))))
    assert propusk_srabotal() == set()  # 3 из 10, а не 3 из 4 строк даты


def test_mutaciya_g_ustojchivost_po_sleduyushchej_date_lovitsya(monkeypatch):
    assert ustojchivost_srabotal() == {(1, DSTAR)}
    monkeypatch.setattr(SH, "sosed", lambda n: np.arange(n) + 1)
    assert ustojchivost_srabotal() == {(1, DSTAR - 1)}  # срабатывает на первый день из двух подряд — на d, когда второго дня ещё нет


def test_panel_dlinoj_nd_dat_kak_zadano():
    assert len({j for _, j in sint_og({})["rows"]}) == ND
