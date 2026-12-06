"""K28, G2: блок `nochnoj` — выход `otkrytie` и `bar` (закрытие бара с началом `vyhod_vremya`; запасные правила), позиция живёт одну ночь, дивиденд через ночь отсечки при `dividendy` true
и false, позиция в конце ряда не закрывается; мутант «выход по закрытию первого бара вместо открытия». Известные ответы — руками (цены сценария `kontr_pr_k28.nochnoj_dni`)."""
import numpy as np
import pytest

import kontr_pr_k28 as K
from moex_volatility.kontr.pravila import nochnoj, signaly

# день D′ = 7: открытие первого бара 96,0; закрытия баров 0…11: 96,5; 97,0; 97,2; 97,4; 97,6; 97,8 (бар 5 — 10:40); 98,0 …
D7 = [(96.0, 96.5, 95.5, 96.5)] + [(c, c, c, c) for c in (97.0, 97.2, 97.4, 97.6, 97.8, 98.0, 98.1, 98.2, 98.3, 98.4, 98.5)]


def sdelki(dni, blok, e=0, ist=None, **kw):
    ist = ist or K.istochnik(dni)
    x = K.baru(ist, K.pravila("nochnoj", blok), nochnoj, **kw)
    return ist, x, x[3][e]["AFLT"][0]


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("blok,cena", [(K.nj(), 96.0), (K.nj(vyhod="bar", vyhod_vremya="09:50"), 96.5), (K.nj(vyhod="bar", vyhod_vremya="10:40"), 97.8)])
def test_vyhod_po_otkrytiyu_i_po_zakrytiyu_bara(e, blok, cena):
    """Выход `otkrytie` — по открытию F(D′) = 96; `bar` 09:50 — по закрытию первого бара 96,5; `bar` 10:40 — по закрытию бара 5 = 97,8; одинаков при обоих исполнениях."""
    ist, x, tr = sdelki(K.nochnoj_dni(95.0, D7), blok, e)
    assert tr.tolist() == [[83.0, 1.0, pytest.approx(np.log(cena / 94.0)), 2 * K.COMM]]
    assert K.dnevnoj(ist, x, e)["2015-01-14"] == pytest.approx(np.log(cena / 94.0) - K.COMM)


def ist_bez(dni, udalit):
    """Источник, у которого удалены бары с глобальными номерами `udalit` (дни по 12 баров)."""
    df = K.df_iz(dni).drop(index=list(udalit)).reset_index(drop=True)
    return signaly.Istochnik(lambda tf: {"AFLT": df}, lambda tf: K.indeks_df(len(dni)), None)


def test_zapasnye_pravila_vyhoda_bar():
    """Нет бара 10:40: по закрытию последнего бара с началом раньше (бар 4 — 97,6); нет и такого (бары 0…5 удалены): по открытию первого бара дня (бар 6 — 98,0)."""
    dni = K.nochnoj_dni(95.0, D7)
    blok = K.nj(vyhod="bar", vyhod_vremya="10:40")
    _, _, tr = sdelki(dni, blok, ist=ist_bez(dni, [7 * 12 + 5]))
    assert tr[0][2] == pytest.approx(np.log(97.6 / 94.0))
    _, _, tr = sdelki(dni, blok, ist=ist_bez(dni, range(7 * 12, 7 * 12 + 6)))
    assert tr[0][2] == pytest.approx(np.log(98.0 / 94.0))


def test_pozitsiya_zhivet_odnu_noch_i_vecherom_novyj_vhod():
    """День D′ тоже падает к 88 (z ≈ −2,0 при пороге 1,0): сделка 1 — вход на L(D) = бар 83, выход по открытию 96; сделка 2 — вход вечером D′ (бар 95), выход по открытию дня 8 (89)."""
    d7 = [(96.0, 97.0, 95.5, 96.5)] + K.pl(97.0, 9) + [(97.0, 97.0, 89.5, 89.5), (89.5, 89.5, 87.5, 88.0)]
    dni = K.nochnoj_dni(95.0, d7) + [K.pl(89.0)]
    assert K.signal_ruchnoj([100, 101, 100, 101, 100, 101, 94, 88], 7, 5, 1.0, "z", 88.0) == 1      # условие сценария (независимая формула)
    ist, x, tr = sdelki(dni, K.nj(porog=1.0))
    assert tr.tolist() == [[83.0, 1.0, pytest.approx(np.log(96.0 / 94.0)), 2 * K.COMM], [95.0, 1.0, pytest.approx(np.log(89.0 / 88.0)), 2 * K.COMM]]
    assert np.flatnonzero(x[0][0]["AFLT"]).tolist() == [83, 95]


@pytest.mark.parametrize("div", [True, False])
def test_dividend_cherez_noch_otsechki(div):
    """Выплата 1 руб., последний день с дивидендом — D (бар отсечки — первый бар D′): при `dividendy = true` ночь = ln(96/94) + ln(1 + 1/94) (дивиденд получает позиция на начало бара отсечки),
    при `false` дивидендный разрыв виден как обычная ночь ln(96/94) (справочное определение)."""
    dni = K.nochnoj_dni(95.0, D7)
    ist = K.istochnik(dni, sob=K.vyplaty((6, 1.0)))
    x = K.baru(ist, K.pravila("nochnoj", K.nj()), nochnoj, div=div)
    ozh = np.log(96.0 / 94.0) + (np.log(1 + 1.0 / 94.0) if div else 0.0)
    for e in (0, 1):
        assert x[3][e]["AFLT"][0][0][2] == pytest.approx(ozh)
        assert K.dnevnoj(ist, x, e, div=div)["2015-01-14"] == pytest.approx(ozh - K.COMM)


def test_pozitsiya_v_konce_ryada_ne_zakryvaetsya():
    """Вход на последнем дне ряда: выхода нет — сделка с комиссией только входа, gross 0, позиция последнего бара = 1 (как у `rang`)."""
    ist, x, tr = sdelki(K.nochnoj_dni(95.0)[:7], K.nj())
    assert tr.tolist() == [[83.0, 1.0, 0.0, K.COMM]] and x[0][0]["AFLT"][83] == 1.0 and x[2][0]["AFLT"][83] == K.COMM


def test_mutant_vyhod_po_zakrytiyu_pervogo_bara():
    """Мутант «выход по закрытию первого бара вместо открытия»: gross ln(96,5/94) вместо ln(96/94) — ловится."""
    mut = K.mut(nochnoj, "return int(d.nach[k]), vh.o[d.nach[k]]", "return int(d.nach[k]), vh.c[d.nach[k]]")
    dni = K.nochnoj_dni(95.0, D7)
    assert sdelki(dni, K.nj())[2][0][2] == pytest.approx(np.log(96.0 / 94.0))
    gryaz = K.baru(K.istochnik(dni), K.pravila("nochnoj", K.nj()), mut)[3][0]["AFLT"][0][0][2]
    assert gryaz == pytest.approx(np.log(96.5 / 94.0)) and gryaz != pytest.approx(np.log(96.0 / 94.0))
