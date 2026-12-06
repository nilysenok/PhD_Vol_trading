"""K28, G5: фильтры `rynok` и `trend` в блоках `nochnoj` и `razryv_otkr` — дневное значение по дню D−1 (правило K14: для баров дня D виден дневной ряд по D−1); `razryv_otkr` — длинная по допуску
длинных, короткая по допуску коротких; мутант «фильтр рынка берёт день D» (дневной бар дня D виден барам дня D) ловится у обоих блоков и у `trend`."""
import numpy as np
import pytest

import kontr_pr_k28 as K
from moex_volatility.kontr.pravila import nochnoj, razryv_otkr, signaly
from test_kontr_pr_k28_nochnoj_vyhod import D7
from test_kontr_pr_k28_razryv import DOLG, KOR, dni_

RYNOK = {"rynok": {"rezhim": "vyshe", "tf": "1d", "okno": 3}}
NIZHE = {"rynok": {"rezhim": "nizhe", "tf": "1d", "okno": 3}}
VVERH = [1000.0, 1010.0, 1020.0, 1030.0, 1040.0, 1050.0]
VNIZ = VVERH[::-1]
BLOKI = {"nochnoj": (nochnoj, K.nj(), 83.0, K.nochnoj_dni(95.0, D7)), "razryv_otkr": (razryv_otkr, K.ro(), 72.0, dni_(DOLG))}


def est_vhod(imya, indeks, mut=None, **kw):
    """Есть ли сделка дня D = 6 (вход на баре 83 / 72) у блока `imya` при заданных дневных закрытиях индекса (6 дней истории, день D, день D′)."""
    modul, blok, bar, dni = BLOKI[imya]
    ist = K.istochnik(dni, ind=K.indeks_df(8, indeks))
    x = K.baru(ist, K.pravila(imya, blok, **kw), mut or modul)
    return bar in x[3][0]["AFLT"][0][:, 0]


def s_dnem_d(orig):
    """Мутантное отображение: дневной бар дня D виден барам дня D (K14 нарушено)."""
    def f(vh, drugoj):
        if drugoj.tf == "1d" and vh.tf != "1d":
            return (np.searchsorted(drugoj.t, vh.t, side="right") - 1).astype(np.int64), np.ones(vh.n, dtype=bool)
        return orig(vh, drugoj)
    return f


@pytest.mark.parametrize("imya", sorted(BLOKI))
def test_rynok_po_dnyu_d_minus_1(imya):
    """Индекс выше средней на D−1 и ниже на D: `vyshe` пропускает (по D−1), `nizhe` закрывает; ниже на D−1 и выше на D — наоборот."""
    nad_potom_pad, pod_potom_vzlet = VVERH + [900.0, 900.0], VNIZ + [1100.0, 1100.0]
    assert est_vhod(imya, nad_potom_pad, **RYNOK) and not est_vhod(imya, nad_potom_pad, **NIZHE)
    assert not est_vhod(imya, pod_potom_vzlet, **RYNOK) and est_vhod(imya, pod_potom_vzlet, **NIZHE)
    assert est_vhod(imya, nad_potom_pad) and est_vhod(imya, pod_potom_vzlet)         # без фильтра сделка есть всегда


@pytest.mark.parametrize("imya", sorted(BLOKI))
def test_mutant_filtr_rynka_beryot_den_d(imya, monkeypatch):
    """Мутант «фильтр рынка берёт день D»: сделка при падении индекса на D пропадает, при росте на D (индекс ниже средней на D−1) появляется — оба сдвига ловятся."""
    monkeypatch.setattr(signaly, "_otobrazhenie", s_dnem_d(signaly._otobrazhenie))
    assert not est_vhod(imya, VVERH + [900.0, 900.0], **RYNOK)
    assert est_vhod(imya, VNIZ + [1100.0, 1100.0], **RYNOK)


def test_trend_po_dnyu_d_minus_1_nochnoj(monkeypatch):
    """`trend = po_trendu` (цена бумаги выше средней 3 дней): на D−1 цена 101 выше 100,7 — длинная открыта; на D цена 94 была бы ниже — мутант «день D» закрывает вход."""
    tr = {"trend": {"rezhim": "po_trendu", "tf": "1d", "okno": 3}}
    assert est_vhod("nochnoj", VVERH + [1060.0, 1070.0], **tr)
    monkeypatch.setattr(signaly, "_otobrazhenie", s_dnem_d(signaly._otobrazhenie))
    assert not est_vhod("nochnoj", VVERH + [1060.0, 1070.0], **tr)


def test_trend_dlya_koroktikh_i_dlinnykh_razryv():
    """`razryv_otkr`: длинная — по допуску длинных (цена на D−1 выше средней), короткая — по допуску коротких (ниже): при росте на D−1 короткая закрыта, при падении — открыта; длинная наоборот."""
    tr = {"trend": {"rezhim": "po_trendu", "tf": "1d", "okno": 3}}
    pad = [K.pl(c) for c in (100.0, 101.0, 102.0, 101.0, 102.0, 99.0)]             # D−1: 99 ниже средней (101,102,99) = 100,67 — тренд вниз
    rost = [K.pl(c) for c in K.ISTORIYA]                                           # D−1: 101 выше 100,67 — тренд вверх

    def vhody(istoriya, d6, d7, **kw):
        ist = K.istochnik(istoriya + [d6, d7])
        x = K.baru(ist, K.pravila("razryv_otkr", K.ro(), **kw), razryv_otkr)
        return 72.0 in x[3][0]["AFLT"][0][:, 0]
    assert vhody(pad, KOR, K.pl(103.0), **tr) and not vhody(rost, KOR, K.pl(103.0), **tr)      # короткая
    assert vhody(rost, DOLG, K.pl(99.0), **tr) and not vhody(pad, DOLG, K.pl(99.0), **tr)      # длинная (при падении на D−1 длинная закрыта)
    assert vhody(rost, KOR, K.pl(103.0)) and vhody(pad, DOLG, K.pl(99.0))                      # контроль: без фильтра сигналы есть — закрывает именно фильтр
