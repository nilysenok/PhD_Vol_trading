"""K35, блок `lozhnyj_proboj`: известные ответы руками (вход, выход по уровню и по времени, обе стороны, одна сделка в день, «день открылся ниже уровня — сигнала нет», `do_vremeni` на границе,
окно уровней, нет окна / S = 0), уровни независимой формулой, противоречие обеих сторон. Синтетика: D = день 5 (база 60 баров), Lн = 98, Lв = 102 при `ekstremum` (день 4 с low 98 / high 102)
и при `polosa` (закрытия дней 0…4: 100, 102, 98, 102, 98; M = 100, S = 2, k = 1)."""
import numpy as np
import pytest

import kontr_pr_k35 as K
from moex_volatility.kontr.pravila import lozhnyj_proboj as lp, vnutridnevnye as vn

S1 = dict(sid="S1")
S2 = dict(sid="S2")


def sd_(d6, blok=None, okno=1, e=0, **kw):
    blok = blok or (K.lp_() if kw.get("sid", "S1") == "S1" else K.lp_("polosa", 5, 1.0))
    return K.sdelki(K.lozh_dni(d6, okno), "lozhnyj_proboj", blok, lp, e=e, **kw)


def tr_(s, vhod, px, bar):
    return [[float(bar), float(s), pytest.approx(s * np.log(px / vhod)), 2 * K.COMM]]


VARIANTY = [(S1, K.lp_(), 1), (S2, K.lp_("polosa", 5, 1.0), 5)]


@pytest.mark.parametrize("kw,blok,okno", VARIANTY)
def test_dlinnaya_vyhod_po_zakrytiyu_dnya(kw, blok, okno):
    """Закрытие бара 1 = 97 < Lн = 98 (пробой), закрытие бара 2 = 98,5 > Lн (возврат): «закрытие t» — вход по 98,5 на баре 62; «следующий бар» — по открытию бара 3 (98,6); выход по закрытию дня 99,5."""
    for e, vhod, bar in ((0, 98.5, 62), (1, 98.6, 63)):
        _, x, tr = sd_(K.DLONG, blok, okno, e=e, **kw)
        assert tr.tolist() == tr_(1, vhod, 99.5, bar)
        assert np.flatnonzero(x[2][e]["AFLT"]).tolist() == [bar, 71]


@pytest.mark.parametrize("kw,blok,okno", VARIANTY)
def test_korotkaya_i_napravleniya(kw, blok, okno):
    for e, vhod, bar in ((0, 101.5, 62), (1, 101.4, 63)):
        tr = sd_(K.DSHORT, blok, okno, e=e, **kw)[2]
        assert tr.tolist() == tr_(-1, vhod, 99.0, bar) and tr[0][2] > 0
        assert len(sd_(K.DSHORT, blok, okno, e=e, napravleniya="dlinnye", **kw)[2]) == 0


def test_vyhod_po_urovnyu_L_plus_cel_na_dalnij_ekstremum():
    """Длинная: m = 96,0 (low бара 2 — бара сигнала, входит), U = 98 + 1·(98 − 96) = 100: «закрытие t» — бар 3 (high 100,2) по U; «следующий бар» — бар входа 3 не проверяется, бар 5 (high 100,1) по U.
    cel 0,5: U = 99 — бары 3 и 4. Короткая: M = 104, U = 102 − (104 − 102) = 100: бар 3 (low 99,9) / бар 5 (low 99,8); у e = 1 бар входа 3 не проверяется, бар 4 (low 100,2) не касается."""
    kw = dict(blok=K.lp_(cel=1.0))
    assert sd_(K.DLONG, e=0, **kw)[2].tolist() == tr_(1, 98.5, 100.0, 62)
    assert sd_(K.DLONG, e=1, **kw)[2].tolist() == tr_(1, 98.6, 100.0, 63)
    assert sd_(K.DLONG, e=0, blok=K.lp_(cel=0.5))[2].tolist() == tr_(1, 98.5, 99.0, 62)
    assert sd_(K.DLONG, e=1, blok=K.lp_(cel=0.5))[2].tolist() == tr_(1, 98.6, 99.0, 63)
    assert sd_(K.DSHORT, e=0, **kw)[2].tolist() == tr_(-1, 101.5, 100.0, 62)
    assert sd_(K.DSHORT, e=1, **kw)[2].tolist() == tr_(-1, 101.4, 100.0, 63)


def test_vyhod_po_urovnyu_vremya_vyhoda_i_otkrytie():
    """Бар ix выхода: проверяем по строке `x[2]` (комиссия на входе и выходе): U = 100 достигнут на баре 63 / 65 (длинная); vyhod_vremya 10:50 (бар 6) ранее уровня на баре 65 не мешает уровню на баре 63."""
    for e, bar_in, bar_out in ((0, 62, 63), (1, 63, 65)):
        _, x, _ = sd_(K.DLONG, e=e, blok=K.lp_(cel=1.0))
        assert np.flatnonzero(x[2][e]["AFLT"]).tolist() == [bar_in, bar_out]
        _, x, _ = sd_(K.DLONG, e=e, blok=K.lp_(cel=1.0, vyhod_vremya="10:50"))
        assert np.flatnonzero(x[2][e]["AFLT"]).tolist() == [bar_in, bar_out]       # уровень (бар 63 / 65) раньше бара 66 по времени
    _, x, tr = sd_(K.DLONG, e=0, blok=K.lp_(vyhod_vremya="11:20"))
    assert tr.tolist() == tr_(1, 98.5, 99.3, 62) and np.flatnonzero(x[2][0]["AFLT"]).tolist() == [62, 69]
    gap = K.lozh_den(list(K.DLONG[:4]) + [(99.8, 100.0, 99.7, 99.9)] + list(K.DLONG[5:]))
    assert sd_(gap, e=1, blok=K.lp_(cel=1.0))[2].tolist() == tr_(1, 98.6, 100.0, 63)       # бар 4: открытие 99,8 < U, high ровно 100 = U — касание уровня (high ≥ U) исполняет по U
    gap2 = K.lozh_den(list(K.DLONG[:4]) + [(100.4, 100.6, 100.3, 100.5)] + list(K.DLONG[5:]))
    assert sd_(gap2, e=1, blok=K.lp_(cel=1.0))[2].tolist() == tr_(1, 98.6, 100.4, 63)      # открылся выше U — выход по открытию


def test_do_vremeni_granica_vklyuchena():
    assert len(sd_(K.DLONG, blok=K.lp_(do_vremeni="10:00"))[2]) == 0         # сигнал на баре 2 (10:10) позже допустимого
    assert len(sd_(K.DLONG, blok=K.lp_(do_vremeni="10:10"))[2]) == 1         # начало бара = do_vremeni — допустим
    assert len(sd_(K.DSHORT, blok=K.lp_(do_vremeni="10:00"))[2]) == 0 and len(sd_(K.DSHORT, blok=K.lp_(do_vremeni="10:10"))[2]) == 1


def test_den_otkrylsya_za_urovnem_signala_net():
    """Открытие 97 < Lн = 98 (разрыв, не пробой): закрытие 98,5 после закрытия 97 сигнала не даёт; зеркально — открытие 103 > Lв = 102."""
    nizhe = K.lozh_den([(97.0, 97.0, 97.0, 97.0), (97.0, 97.0, 96.0, 96.5), (96.5, 99.0, 96.5, 98.5)])
    vyshe = K.lozh_den([(103.0, 103.0, 103.0, 103.0), (103.0, 104.0, 102.5, 103.5), (103.5, 103.6, 101.0, 101.5)])
    for d6 in (nizhe, vyshe):
        assert len(sd_(d6)[2]) == 0 and len(sd_(d6, e=1)[2]) == 0
    assert len(sd_(K.lozh_den([(98.0, 98.0, 98.0, 98.0)] + list(K.DLONG[1:])))[2]) == 1         # открытие ровно на уровне допустимо (≥ Lн)


def test_probij_bez_vozvrata_i_vozvrat_bez_probiya():
    bez_vozvrata = K.lozh_den([(100.0,) * 4, (100.0, 100.0, 96.5, 97.0), (97.0, 97.9, 96.5, 97.5)])
    bez_probiya = K.lozh_den([(100.0,) * 4, (100.0, 100.0, 98.2, 98.5), (98.5, 99.0, 98.3, 98.8)])
    grani = K.lozh_den([(100.0,) * 4, (100.0, 100.0, 97.9, 98.0), (98.0, 98.5, 98.0, 98.4)])          # закрытие ровно на Lн — не пробой
    for d6 in (bez_vozvrata, bez_probiya, grani):
        assert len(sd_(d6)[2]) == 0


def test_pervyj_signal_lyuboj_storony_odna_sdelka():
    """Закрытия 100, 103 (над Lв), 97 (бар 2: короткий сигнал — возврат под Lв), 99 (бар 3: длинный — возврат над Lн): в день одна сделка — первая, короткая; при `dlinnye` — длинная на баре 3."""
    d6 = K.lozh_den([(100.0,) * 4, (100.0, 103.5, 100.0, 103.0), (103.0, 103.0, 96.8, 97.0), (97.0, 99.2, 97.0, 99.0)])
    tr = sd_(d6)[2]
    assert tr[:, 0].tolist() == [62.0] and tr[0][1] == -1.0
    tr = sd_(d6, napravleniya="dlinnye")[2]
    assert tr[:, 0].tolist() == [63.0] and tr[0][1] == 1.0


def test_protivorechie_oboih_storon_na_odnom_bare_sdelki_net():
    """Фильтры (dop) разрешают обе стороны только на баре 3: там и длинный (закрытие 100 > Lн, раньше 97), и короткий (100 < Lв, раньше 103) — сделки нет; без фильтров — длинный на баре 2."""
    d6 = K.lozh_den([(100.0,) * 4, (100.0, 100.0, 96.8, 97.0), (97.0, 103.5, 97.0, 103.0), (103.0, 103.0, 99.8, 100.0)])
    ist = K.istochnik(K.lozh_dni(d6))
    vh = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    d, r = vn.Dni(vh), lp.LozhnyjProboj(okno=1)
    ln, lv = lp.urovni(vh, d, r)
    vse = [np.ones(vh.n, bool), np.ones(vh.n, bool)]
    assert lp.signaly_dnya(vh, d, 5, r, ln[5], lv[5], vse, False, 0) == (62, 1, 98.0)
    tolko3 = [np.zeros(vh.n, bool), np.zeros(vh.n, bool)]
    tolko3[0][63], tolko3[1][63] = True, True
    assert lp.signaly_dnya(vh, d, 5, r, ln[5], lv[5], tolko3, False, 0) is None
    assert lp.signaly_dnya(vh, d, 5, r, ln[5], lv[5], tolko3, True, 0) == (63, 1, 98.0)          # короткие закрыты `dlinnye` — длинный на баре 3


def test_okno_urovnej_ekstremum_chitaet_proshlye_dni():
    """okno = 2: Lн = min(low дней 3 и 4) = 97 — закрытие 97,0 не ниже уровня, пробоя нет; okno = 1 — Lн = 98 (день 3 не виден), сделка есть."""
    dni = [K.pl(100.0)] * 3 + [K.pl(100.0, 3) + [(100.0, 100.0, 97.0, 100.0)] + K.pl(100.0, 8), K.ekstr_den(None), K.DLONG, K.pl(100.0)]
    assert len(K.sdelki(dni, "lozhnyj_proboj", K.lp_(okno=2), lp)[2]) == 0
    assert len(K.sdelki(dni, "lozhnyj_proboj", K.lp_(okno=1), lp)[2]) == 1


def test_net_okna_i_S_nol():
    dni4 = [K.pl(100.0)] * 3 + [K.ekstr_den(None), K.DLONG, K.pl(100.0)]
    assert len(K.sdelki(dni4, "lozhnyj_proboj", K.lp_(okno=5), lp)[2]) == 0              # ekstremum: 4 прошлых дня при okno = 5 (нужно 5)
    ploskie = [K.pl(100.0)] * 5 + [K.DLONG, K.pl(100.0)]
    assert len(K.sdelki(ploskie, "lozhnyj_proboj", K.lp_("polosa", 5, 1.0), lp, sid="S2")[2]) == 0       # все закрытия равны: S = 0


def test_signal_na_poslednem_bare_dnya():
    d6 = K.lozh_den([(100.0,) * 4, (100.0, 100.0, 96.5, 97.0)] + [(97.0, 97.0, 96.5, 97.0)] * 9 + [(97.0, 98.8, 97.0, 98.5)])
    assert len(sd_(d6, blok=K.lp_(do_vremeni="18:50"), e=1)[2]) == 0                         # бара b + 1 в дне нет
    tr = sd_(d6, blok=K.lp_(do_vremeni="18:50"), e=0)[2]
    assert tr.tolist() == tr_(1, 98.5, 98.5, 71)


@pytest.mark.parametrize("uroven,okno,porog", [("ekstremum", 1, None), ("ekstremum", 3, None), ("polosa", 5, 1.0), ("polosa", 8, 1.5)])
def test_urovni_nezavisimaya_formula(uroven, okno, porog):
    """Уровни дня D = формула циклами по дням d < D: min low / max high либо среднее ± k·σ (ddof = 1) закрытий; D в окно не входит."""
    rng, dni, lows, highs, cl = np.random.default_rng(8), [], [], [], []
    for _ in range(60):
        o = 100.0 * np.exp(rng.normal(0, 0.02))
        bars = [(o * (1 + rng.normal(0, 0.004)),) * 4 for _ in range(12)]
        bars = [(c, c * 1.002, c * 0.998, c) for (c, *_r) in bars]
        dni.append(bars)
        lows.append(min(b[2] for b in bars)), highs.append(max(b[1] for b in bars)), cl.append(bars[-1][3])
    vh = K.istochnik(dni).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    ln, lv = lp.urovni(vh, vn.Dni(vh), lp.LozhnyjProboj(uroven, okno, porog))
    for k in range(60):
        if k < okno:
            assert np.isnan(ln[k]) and np.isnan(lv[k])
        elif uroven == "ekstremum":
            assert ln[k] == min(lows[k - okno:k]) and lv[k] == max(highs[k - okno:k])
        else:
            w = cl[k - okno:k]
            m, s = sum(w) / okno, K.sd(w)
            assert ln[k] == pytest.approx(m - porog * s) and lv[k] == pytest.approx(m + porog * s)
