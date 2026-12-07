"""K42, `razryv_otkr.podtverzhdenie`: известные ответы (`kontr_pr_k42`: `DL` — длинная, открытие 95, U = 98; `KR` — короткая, открытие 107, U = 104; бар сигнала — бар 0 дня, подтверждения — бар 1).
Индекс бара в ряду — 72 + номер бара в дне. Сделка — (бар входа, цена входа, бар выхода, цена выхода, сторона).
«Закрытие t» (e = 0): вход по закрытию бара 1 (бар 73), цель — с бара 2; «следующий бар» (e = 1): вход по открытию бара 2 (бар 74), цель — с него же. Без цели и выхода по уровню — закрытие дня (бар 83)."""
import math
import types

import pytest

import kontr_pr_k28 as K
import kontr_pr_k42 as T
from moex_volatility.kontr.pravila import podtverzhdenie, razryv_otkr, variant

BAZA = [(0, [(73, 95.8, 83, 96.0, 1)]), (1, [(74, 96.0, 83, 96.0, 1)])]
KRAT = [(0, [(73, 106.2, 83, 106.0, -1)]), (1, [(74, 106.0, 83, 106.0, -1)])]


@pytest.mark.parametrize("e,ozhid", BAZA)
def test_vhod_dlinnaya_posle_podtverzhdeniya(e, ozhid):
    assert T.sdelki_blok(T.DL, e) == ozhid


@pytest.mark.parametrize("e,ozhid", KRAT)
def test_vhod_korotkaya_posle_podtverzhdeniya(e, ozhid):
    assert T.sdelki_blok(T.KR, e) == ozhid


@pytest.mark.parametrize("e,ozhid", [(0, [(73, 95.8, 76, 98.0, 1)]), (1, [(74, 96.0, 76, 98.0, 1)])])
def test_cel_posle_vhoda_vyhod_po_urovnyu(e, ozhid):
    """Бар 4 доходит до U = 98 — выход по цене уровня (открытие бара 96 ниже U)."""
    assert T.sdelki_blok(T.den_(T.DL, b4=(96.0, 98.5, 96.0, 98.0)), e) == ozhid


@pytest.mark.parametrize("e,ozhid", [(0, [(73, 95.8, 74, 98.0, 1)]), (1, [(74, 96.0, 74, 98.0, 1)])])
def test_cel_v_bare_2_srabatyvaet_posle_vhoda(e, ozhid):
    """Цель достигнута на баре 2: при e = 0 вход (закрытие бара 1) был раньше — выход на баре 2; при e = 1 бар 2 — бар входа, выход по уровню внутри него."""
    assert T.sdelki_blok(T.den_(T.DL, b2=(96.0, 98.0, 95.5, 96.0)), e) == ozhid


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("izm", [{"b0": (95.0, 98.2, 94.5, 95.2)}, {"b1": (95.2, 98.0, 95.0, 95.8)}, {"b0": (95.0, 98.0, 94.5, 95.2)}])
def test_cel_v_bare_signala_ili_podtverzhdeniya_otmenyaet_sdelku(izm, e):
    """Цель (U = 98) достигнута в баре сигнала либо в баре подтверждения (граница включена) — сделки нет."""
    assert T.sdelki_blok(T.den_(T.DL, **izm), e) == []


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("izm", [{"b1": (95.8, 96.0, 95.0, 95.2)}, {"b1": (95.5, 96.0, 95.0, 95.5)}])
def test_bez_podtverzhdeniya_sdelki_net(izm, e):
    """Бар подтверждения закрылся ниже открытия (против возврата) либо равно открытию — сделки нет."""
    assert T.sdelki_blok(T.den_(T.DL, **izm), e) == []


@pytest.mark.parametrize("e", [0, 1])
def test_korotkaya_cel_i_otmena(e):
    ie, pe = (73, 106.2) if e == 0 else (74, 106.0)
    assert T.sdelki_blok(T.den_(T.KR, b4=(106.0, 106.0, 103.5, 104.0)), e) == [(ie, pe, 76, 104.0, -1)]
    assert T.sdelki_blok(T.den_(T.KR, b1=(106.8, 107.0, 104.0, 106.2)), e) == []             # цель в баре подтверждения (low 104 ≤ U)
    assert T.sdelki_blok(T.den_(T.KR, b1=(106.8, 107.2, 106.5, 107.0)), e) == []             # закрытие выше открытия — продолжение разрыва


def test_bez_celi_vhod_ostaetsya_i_vysokij_high_ne_otmenyaet():
    p = T.pravila_pod(cel=None)
    assert T.sdelki_blok(T.den_(T.DL, b1=(95.2, 99.0, 95.0, 95.8)), 0, p) == BAZA[0][1]


def test_bez_podtverzhdeniya_prezhnee_povedenie():
    """Контроль: без поля вход — по открытию первого бара (e = 0) и второго (e = 1), без отмены по подтверждению."""
    p = K.pravila("razryv_otkr", K.ro("z", 5, 1.5, 0.5), "S1")
    assert T.sdelki_blok(T.den_(T.DL, b1=(95.8, 96.0, 95.0, 95.2)), 0, p) == [(72, 95.0, 83, 96.0, 1)]
    assert T.sdelki_blok(T.DL, 1, p) == [(73, 95.2, 83, 96.0, 1)]


def test_sdelka_cherez_dvizhok_dohod():
    """Через движок (`razryv_otkr.baru`): сделка e = 0 — бар 73, длинная, доход ln(98 / 95,8) (выход по цели на баре 4), комиссия на вход и выход."""
    ist = K.istochnik(T.dni(T.den_(T.DL, b4=(96.0, 98.5, 96.0, 98.0))))
    x = K.baru(ist, T.pravila_pod(), razryv_otkr, es=(0,))
    (sd,) = x[3][0]["AFLT"]
    assert sd.shape == (1, 4) and sd[0, 0] == 73 and sd[0, 1] == 1.0
    assert sd[0, 2] == pytest.approx(math.log(98.0 / 95.8), abs=1e-12) and sd[0, 3] == pytest.approx(2 * K.COMM)


def test_vhod_edinichnyj_unit_i_net_bara():
    """Прямые вызовы `podtverzhdenie.vhod`: бар подтверждения последний в дне (e = 1 — бара после него нет) — сделки нет; при e = 0 — есть."""
    vh = types.SimpleNamespace(o=[10.0, 10.0], h=[10.5, 10.6], l=[9.5, 9.9], c=[10.1, 10.4])
    assert podtverzhdenie.vhod(vh, 0, 1, 1, None, 0) == (1, 10.4, 1)
    assert podtverzhdenie.vhod(vh, 0, 1, 1, None, 1) is None
    assert podtverzhdenie.vhod(vh, 1, 1, 1, None, 0) is None                                  # бара подтверждения в дне нет


def test_maks_signalov_schitaet_signaly_do_podtverzhdeniya():
    """Две бумаги с сигналом, у ALRS подтверждения нет. При `maks_signalov` 1 сигналов дня 2 (до подтверждения) — сделок нет ни у кого; при 2 — AFLT торгует, ALRS — нет."""
    ist = T.ist_dvuh(T.DL, T.den_(T.DL, b1=(95.8, 96.0, 95.0, 95.2)))
    for m, ozhid in ((1, []), (2, ["AFLT"])):
        x = K.baru(ist, T.pravila_pod(maks_signalov=m), razryv_otkr, es=(0,), bumagi=("AFLT", "ALRS"))
        assert [t for t, s in x[3][0].items() if len(s[0])] == ozhid, m


def test_oshibki_zagruzki():
    def p(**kw):
        return T.pravila_pod(**kw)

    assert p().razryv_otkr.podtverzhdenie is True and K.pravila("razryv_otkr", K.ro("z", 5, 1.5)).razryv_otkr.podtverzhdenie is None
    for kw in ({"podtverzhdenie": False}, {"podtverzhdenie": 1.0}, {"stop": 1.0}, {"otn_10": True}):
        with pytest.raises(variant.VariantOshibka, match="podtverzhdenie"):
            p(**kw)
