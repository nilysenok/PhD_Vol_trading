"""K36, поле `razryv_otkr.stop`: известные ответы руками — уровень W = O·(1 ∓ stop·|g|), g = O / C(D−1) − 1; выход по W (бар задел уровень), по открытию (бар открылся за уровнем), цель и остановка
в одном баре — остановка, остановка не проверяется в баре входа (оба исполнения), проверяется на баре выхода по времени, обе стороны, обе стратегии. Длинная: O = 95, C(D−1) = 101;
короткая: O = 108. День D: бары 0, 1, 2 заданы, дальше плоские; день 7 плоский по закрытию дня D (сделок не даёт)."""
import numpy as np
import pytest

import kontr_pr_k28 as K
from moex_volatility.kontr.pravila import razryv_otkr

B0L = (95.0, 95.5, 94.5, 95.2)
B0K = (108.0, 108.5, 107.0, 107.5)


def den(b0, b1, b2=None, b11=None, hvost=96.0):
    bars = [b0, b1, b2 or (b1[3],) * 4] + [(hvost,) * 4] * 9
    if b11:
        bars[11] = b11
    return bars


def sd(d6, blok, e=0, sid="S1"):
    dni = [K.pl(c) for c in K.ISTORIYA] + [d6, K.pl(d6[-1][3])]
    ist = K.istochnik(dni)
    x = K.baru(ist, K.pravila("razryv_otkr", blok, sid, napravleniya="obe"), razryv_otkr)
    tr = x[3][e]["AFLT"][0]
    return x, tr[tr[:, 0] < 84]                                # только сделки дня D (у S2 день 7 по полосе может дать свою)


def uroven(o, stop, s):
    return o * (1.0 - s * stop * abs(o / 101.0 - 1.0))


def proverit(x, tr, e, bar_vyhoda, storona, vhod, vyhod):
    gross = storona * np.log(vyhod / vhod)
    assert tr.tolist() == [[72.0 + e, float(storona), pytest.approx(gross), 2 * K.COMM]]
    assert [b for b in np.flatnonzero(x[2][e]["AFLT"]) if b < 84] == [72 + e, bar_vyhoda]


@pytest.mark.parametrize("sid", ["S1", "S2"])
@pytest.mark.parametrize("e,vhod", [(0, 95.0), (1, 95.2)])
def test_dlinnaya_po_urovnyu(sid, e, vhod):
    """W = 95·(1 − 0,5·|95/101 − 1|) = 92,178. Бар 2 (после бара входа при e = 0 — бар 1) задевает W (low 92) и открылся выше — выход по W."""
    W = uroven(95.0, 0.5, 1)
    assert W == pytest.approx(92.1782178, rel=1e-6)
    d6 = den(B0L, (95.2, 95.5, 94.9, 95.0), (95.0, 95.3, 92.0, 93.0))
    x, tr = sd(d6, {**K.ro(), "stop": 0.5}, e, sid)
    proverit(x, tr, e, 74, 1, vhod, W)


@pytest.mark.parametrize("e,vhod,bar", [(0, 95.0, 73), (1, 95.2, 74)])
def test_dlinnaya_po_otkrytiyu_pri_razryve_cherez_uroven(e, vhod, bar):
    """Бар открылся ниже W (91 ≤ 92,178) — выход по открытию 91 (хуже уровня)."""
    d6 = den(B0L, (95.2, 95.5, 94.9, 95.0), (91.0, 91.5, 90.0, 90.5)) if e == 1 else den(B0L, (91.0, 91.5, 90.0, 90.5))
    x, tr = sd(d6, {**K.ro(), "stop": 0.5}, e)
    proverit(x, tr, e, bar, 1, vhod, 91.0)


@pytest.mark.parametrize("e,vhod,bar", [(0, 95.0, 73), (1, 95.2, 74)])
def test_cel_i_ostanovka_v_odnom_bare_ostanovka(e, vhod, bar):
    """U = 95 + 0,5·(101 − 95) = 98; бар: high 99 ≥ U и low 92 ≤ W — исполняется остановка (W), не цель; без `stop` тот же бар даёт цель (98)."""
    W = uroven(95.0, 0.5, 1)
    b = (95.2, 99.0, 92.0, 95.0)
    d6 = den(B0L, b) if e == 0 else den(B0L, (95.2, 95.5, 94.9, 95.0), b)
    x, tr = sd(d6, {**K.ro(cel=0.5), "stop": 0.5}, e)
    proverit(x, tr, e, bar, 1, vhod, W)
    x, tr = sd(d6, K.ro(cel=0.5), e)
    proverit(x, tr, e, bar if e == 0 else 74, 1, vhod, 98.0)


@pytest.mark.parametrize("e,vhod", [(0, 95.0), (1, 95.2)])
def test_v_bare_vhoda_ostanovka_ne_proveryaetsya(e, vhod):
    """Бар входа задевает W (low 90), но проверка — с бара после; дальше бары плоские — выход по закрытию дня 96."""
    d6 = den((95.0, 95.5, 90.0, 95.2), (95.2, 96.0, 95.0, 95.8)) if e == 0 else den(B0L, (95.2, 96.0, 90.0, 95.8))
    x, tr = sd(d6, {**K.ro(), "stop": 0.5}, e)
    proverit(x, tr, e, 83, 1, vhod, 96.0)


def test_ostanovka_na_bare_vyhoda_po_vremeni():
    """Последний бар дня (выход по закрытию) задевает W: выход по W на баре 83, а не по закрытию 92,5."""
    W = uroven(95.0, 0.5, 1)
    d6 = den(B0L, (95.2, 96.0, 95.0, 95.8), b11=(96.0, 96.5, 91.0, 92.5))
    x, tr = sd(d6, {**K.ro(), "stop": 0.5}, 0)
    proverit(x, tr, 0, 83, 1, 95.0, W)
    x, tr = sd(d6, K.ro(), 0)
    proverit(x, tr, 0, 83, 1, 95.0, 92.5)


def test_stop_daleko_ne_menyaet_sdelok_i_none_to_zhe():
    d6 = den(B0L, (95.2, 96.0, 90.0, 95.8))
    assert sd(d6, {**K.ro(cel=0.5), "stop": 10.0})[1].tolist() == sd(d6, K.ro(cel=0.5))[1].tolist()


@pytest.mark.parametrize("sid", ["S1", "S2"])
def test_korotkaya_po_urovnyu_i_po_otkrytiyu(sid):
    """O = 108, C(D−1) = 101: W = 108·(1 + 0,5·0,0693) = 111,743. Бар задел W (high 112, открылся ниже) — по W; бар открылся выше W (113) — по открытию 113; доход −ln(выход / вход)."""
    W = uroven(108.0, 0.5, -1)
    assert W == pytest.approx(111.7425743, rel=1e-6)
    x, tr = sd(den(B0K, (107.5, 112.0, 107.0, 111.0), hvost=111.0), {**K.ro(), "stop": 0.5}, 0, sid)
    proverit(x, tr, 0, 73, -1, 108.0, W)
    x, tr = sd(den(B0K, (113.0, 114.0, 112.5, 113.0), hvost=113.0), {**K.ro(), "stop": 0.5}, 0, sid)
    proverit(x, tr, 0, 73, -1, 108.0, 113.0)
    assert tr[0][2] < 0                                                    # убыток


def test_korotkaya_cel_i_ostanovka_v_odnom_bare_i_bar_vhoda():
    """Цель U = 108 + 0,5·(101 − 108) = 104,5: бар (high 112, low 104) — остановка W; бар входа с high 115 остановку не вызывает."""
    W = uroven(108.0, 0.5, -1)
    x, tr = sd(den(B0K, (108.0, 112.0, 104.0, 106.0)), {**K.ro(cel=0.5), "stop": 0.5}, 0)
    proverit(x, tr, 0, 73, -1, 108.0, W)
    x, tr = sd(den(B0K, (108.0, 112.0, 104.0, 106.0)), K.ro(cel=0.5), 0)
    proverit(x, tr, 0, 73, -1, 108.0, 104.5)
    x, tr = sd(den((108.0, 115.0, 107.0, 107.5), (107.5, 108.0, 106.0, 106.5), hvost=106.5), {**K.ro(), "stop": 0.5}, 0)
    proverit(x, tr, 0, 83, -1, 108.0, 106.5)


def test_stop_zavisit_ot_razmera_razryva_i_znachenie_menyaet_uroven():
    """low 90,5 на баре 2: stop 0,5 (W = 92,18) и 1,0 (W = 89,36 — не задет, выход по закрытию 93 бара… дальше плоские 96) дают разные выходы."""
    d6 = den(B0L, (95.2, 95.5, 94.9, 95.0), (95.0, 95.3, 90.5, 93.0))
    _, t05 = sd(d6, {**K.ro(), "stop": 0.5}, 0)
    _, t10 = sd(d6, {**K.ro(), "stop": 1.0}, 0)
    assert t05[0][2] == pytest.approx(np.log(uroven(95.0, 0.5, 1) / 95.0))
    assert uroven(95.0, 1.0, 1) < 90.5 and t10[0][2] == pytest.approx(np.log(96.0 / 95.0))      # W = 89,36 ниже low 90,5 — уровень не задет, выход по закрытию дня
