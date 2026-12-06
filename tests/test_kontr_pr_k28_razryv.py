"""K28, G3: блок `razryv_otkr` — оценки `z` и `polosa` независимой формулой, сигнал (длинная при разрыве вниз, короткая вверх), известный ответ руками при обоих исполнениях,
нет окна / σ = 0 / короткий день, `napravleniya`; мутанты «вход по открытию при следующем баре», «знак короткой перепутан». Синтетика — история 100, 101, 100, 101, 100, 101,
день D = 6 открывается разрывом (95 вниз или 108 вверх от закрытия 101), день 7 — плоский."""
import numpy as np
import pytest

import kontr_pr_k28 as K
from moex_volatility.kontr.pravila import razryv_otkr, vnutridnevnye as vn

DOLG = [(95.0, 95.5, 94.5, 95.2), (95.2, 96.0, 95.0, 95.8)] + K.pl(95.8, 9) + [(95.8, 97.5, 95.8, 97.0)]       # открытие 95, закрытие дня 97; открытие 2-го бара 95,2
KOR = [(108.0, 108.5, 107.0, 107.5), (107.5, 108.0, 106.0, 106.5)] + K.pl(106.5, 9) + [(106.5, 106.5, 104.0, 104.0)]   # открытие 108, закрытие 104; открытие 2-го бара 107,5


def dni_(d6, d7=None):
    return [K.pl(c) for c in K.ISTORIYA] + [d6, d7 or K.pl(99.0)]


def sdelki(dni, blok=None, sid="S1", e=0, modul=razryv_otkr, napravleniya="obe", **kw):
    ist = K.istochnik(dni)
    x = K.baru(ist, K.pravila("razryv_otkr", blok or K.ro(), sid, napravleniya=napravleniya, **kw), modul)
    return ist, x, x[3][e]["AFLT"][0]


@pytest.mark.parametrize("sid", ["S1", "S2"])
def test_dlinnaya_izvestnyj_otvet(sid):
    """Разрыв вниз (O = 95, z ≈ −5,5): «закрытие t» — вход по O = 95, «открытие t+1» — по открытию второго бара 95,2; выход по закрытию дня 97. День 7 сделок не даёт; позиция до конца дня D."""
    for e, vhod, bar in ((0, 95.0, 72), (1, 95.2, 73)):
        ist, x, tr = sdelki(dni_(DOLG), sid=sid, e=e)
        g = np.log(97.0 / vhod)
        assert tr.tolist() == [[float(bar), 1.0, pytest.approx(g), 2 * K.COMM]]
        net = K.dnevnoj(ist, x, e)
        assert net["2015-01-13"] == pytest.approx(g - 2 * K.COMM) and net["2015-01-14"] == 0.0
        assert np.flatnonzero(x[0][e]["AFLT"]).tolist() == list(range(bar, 83))        # позиция на конец баров до последнего (на последнем — выход по закрытию)
        assert np.flatnonzero(x[2][e]["AFLT"]).tolist() == [bar, 83]


@pytest.mark.parametrize("sid", ["S1", "S2"])
def test_korotkaya_izvestnyj_otvet_i_napravleniya(sid):
    """Разрыв вверх (O = 108): короткая, доход −ln(выход / вход) = +; при `napravleniya = dlinnye` короткая убрана."""
    for e, vhod in ((0, 108.0), (1, 107.5)):
        _, _, tr = sdelki(dni_(KOR, K.pl(103.0)), sid=sid, e=e)
        assert tr.tolist() == [[72.0 + e, -1.0, pytest.approx(-np.log(104.0 / vhod)), 2 * K.COMM]]
        assert tr[0][2] > 0
        assert len(sdelki(dni_(KOR, K.pl(103.0)), sid=sid, e=e, napravleniya="dlinnye")[2]) == 0


def zakr_i_o(rng, dney=120):
    zakr = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.015, dney)))
    o = np.r_[zakr[0], zakr[:-1]] * np.exp(rng.normal(0, 0.015, dney))
    return zakr, o, [[(a, max(a, c), min(a, c), c)] + K.pl(c, 11) for a, c in zip(o, zakr)]


@pytest.mark.parametrize("sila,okno,porog", [("z", 5, 1.0), ("z", 8, 1.0), ("z", 12, 0.5), ("polosa", 5, 1.0), ("polosa", 8, 1.5), ("polosa", 12, 0.5)])
def test_ocenki_nezavisimaya_formula(sila, okno, porog):
    """Сигнал `razryv_otkr.signal` (длинная, короткая) на 120 случайных днях = формула циклами: σ ddof = 1 по `okno` доходностям, SMA и σ_C по `okno` закрытиям дней ≤ D−1 (O не входит)."""
    zakr, o, dni = zakr_i_o(np.random.default_rng(5))
    vh = K.istochnik(dni).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    dl, kr = razryv_otkr.signal(vh, vn.Dni(vh), razryv_otkr.RazryvOtkr(sila, okno, porog))
    ozh = [K.signal_ruchnoj(zakr, k, okno, porog, sila, o[k], kratko=True) for k in range(len(zakr))]
    assert dl.tolist() == [s == 1 for s in ozh] and kr.tolist() == [s == -1 for s in ozh]
    assert dl.sum() >= 1 and kr.sum() >= 1


def test_net_okna_sigma_nul_korotkij_den():
    """Нет окна (D = 5 при okno = 5) — нет сигнала; плоская история (σ = 0 и σ_C = 0, при σ_C = 0 без охраны было бы O ≤ SMA) — нет; день из 9 баров — нет, из 10 — есть."""
    dni = dni_(DOLG)
    assert len(sdelki(dni[:5] + dni[6:])[2]) == 0
    for sid in ("S1", "S2"):
        assert 72.0 not in sdelki([K.pl(100.0)] * 6 + [DOLG, K.pl(97.0)], sid=sid)[2][:, 0]      # на дне 7 оценка есть (σ > 0) — это другая сделка
    korotkij = lambda n: dni_(DOLG[:2] + K.pl(95.8, n - 3) + [(95.8, 97.5, 95.8, 97.0)])
    assert len(sdelki(korotkij(9))[2]) == 0 and len(sdelki(korotkij(10))[2]) == 1


def test_mutant_vhod_po_otkrytiyu_pri_sleduyushchem_bare():
    """Мутант «вход по открытию при следующем баре» (вход на первом баре при обоих исполнениях): сделка e = 1 на баре 72 вместо 73 — ловится."""
    mut = K.mut(razryv_otkr, "ie = f if e == 0 else f + 1", "ie = f")
    assert sdelki(dni_(DOLG), e=1)[2][0][0] == 73.0
    assert sdelki(dni_(DOLG), e=1, modul=mut)[2][0][0] == 72.0


def test_mutant_znak_korotkoj_pereputan(monkeypatch):
    """Мутант «знак короткой перепутан» (доход короткой считается как у длинной): gross короткой −0,038 вместо +0,038 — ловится; длинная та же."""
    mv = K.mut(vn, "s * np.log(konec / nach)", "np.log(konec / nach)")
    chisto = sdelki(dni_(KOR, K.pl(103.0)))[2][0][2]
    dl = sdelki(dni_(DOLG))[2][0][2]
    monkeypatch.setattr(razryv_otkr, "vn", mv)
    assert sdelki(dni_(KOR, K.pl(103.0)))[2][0][2] == pytest.approx(-chisto) and chisto > 0
    assert sdelki(dni_(DOLG))[2][0][2] == pytest.approx(dl)
