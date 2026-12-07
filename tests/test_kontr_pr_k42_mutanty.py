"""K42, мутанты (подложенные ошибки): сценарии с известным ответом (правильный результат доказан тестами `_doh.py`, `_podtv.py`) обязаны на мутанте дать ДРУГОЙ результат; на настоящем модуле
сценарий даёт ожидаемое. Поля: `sila = polosa_doh` (7 мутантов), `podtverzhdenie` (6)."""
import numpy as np
import pytest

import kontr_pr_k42 as T
from kontr_pr_k25 import mutirovat
from moex_volatility.kontr.pravila import podtverzhdenie, polosa_doh, razryv_otkr

R = razryv_otkr.RazryvOtkr("polosa_doh", 5, 1.0)
OKNO = "w = vn.okna(np.r_[np.nan, cl[1:] / cl[:-1] - 1.0], okno)"
STORONY = "return g < m - porog * s, g > m + porog * s"
GRANICA = np.array([-1.0000001, -1.0, 1.0, 1.0000001])


def podpis_doh(ro=razryv_otkr):
    """Всё, что видно из сценариев `polosa_doh`: сигналы при разных открытиях, плоское окно, граница `storony`; ro — модуль с `signal` (настоящий либо мутантная копия)."""
    out = [tuple(bool(x[6]) for x in T.signal(T.dni_doh(o), R, ro)) for o in (98.0, 98.3, 99.0, 107.811, 121.6, 122.0)]
    out.append(tuple(bool(x[6]) for x in T.signal(T.dni_doh(95.0, (100.0,) * 6), R, ro)))
    out.append(tuple(T.signal(T.dni_doh(98.0), R, ro)[0][:6].tolist()))
    dl, kr = razryv_otkr.pd_.storony(GRANICA, 0.0, 0.5, 2.0)
    return out + [dl.tolist(), kr.tolist()]


DOH = {
    "okno_vklyuchaet_den_D": (OKNO, "w = vn.okna(np.r_[np.nan, cl[1:] / cl[:-1] - 1.0, np.nan], okno)[1:]"),
    "okno_na_den_ranshe": (OKNO, "w = vn.okna(np.r_[np.nan, np.nan, cl[1:] / cl[:-1] - 1.0], okno)[:len(cl)]"),
    "ddof_0": ("np.std(w, axis=1, ddof=1))", "np.std(w, axis=1, ddof=0))"),
    "ploskoe_okno_daet_signal": ("np.where(np.ptp(w, axis=1) == 0.0, np.nan, np.std(w, axis=1, ddof=1))", "np.std(w, axis=1, ddof=1)"),
    "granica_vklyuchena": (STORONY, "return g <= m - porog * s, g >= m + porog * s"),
    "storony_perepytany": (STORONY, "return g > m + porog * s, g < m - porog * s"),
    "logarifm_vmesto_prostoj_dohodnosti": (OKNO, "w = vn.okna(np.r_[np.nan, np.log(cl[1:] / cl[:-1])], okno)"),
}


def test_doh_nastoyashchij_dayot_ozhidaemoe():
    p = podpis_doh()
    assert p[:6] == [(True, False), (False, False), (False, False), (False, False), (False, False), (False, True)] and p[6] == (False, False)
    assert p[7] == (False,) * 6 and p[8] == [True, False, False, False] and p[9] == [False, False, False, True]


@pytest.mark.parametrize("imya", sorted(DOH))
def test_mutant_polosa_doh_lovitsya(imya, monkeypatch):
    nastoyashchij = podpis_doh()
    monkeypatch.setattr(razryv_otkr, "pd_", mutirovat(polosa_doh, *DOH[imya]))
    assert podpis_doh() != nastoyashchij, imya


def test_mutant_g_logarifm_lovitsya():
    """Разрыв g = ln(O / C) вместо O / C − 1 (в модуле `razryv_otkr`): короткая при O = 122,0 пропадает (ln 1,1316 = 0,1237 < 0,1295)."""
    mut = mutirovat(razryv_otkr, "O / np.r_[np.nan, d.cl[:-1]] - 1.0, *pd_.polosa", "np.log(O / np.r_[np.nan, d.cl[:-1]]), *pd_.polosa")
    assert podpis_doh(mut) != podpis_doh()


# ---- podtverzhdenie -----------------------------------------------------------------------------------------------------------------------------------------------------
def podpis_pod():
    """Сделки сценариев: база и короткая, цель в барах 0 / 1 / 2, нет подтверждения (против возврата, равенство) — при e = 0 и e = 1."""
    sc = [T.DL, T.KR, T.den_(T.DL, b4=(96.0, 98.5, 96.0, 98.0)), T.den_(T.DL, b0=(95.0, 98.2, 94.5, 95.2)), T.den_(T.DL, b1=(95.2, 98.0, 95.0, 95.8)),
          T.den_(T.DL, b2=(96.0, 98.0, 95.5, 96.0)), T.den_(T.DL, b1=(95.8, 96.0, 95.0, 95.2)), T.den_(T.DL, b1=(95.5, 96.0, 95.0, 95.5))]
    return [T.sdelki_blok(d, e) for d in sc for e in (0, 1)]


POD = {
    "vhod_po_otkrytiyu_podtverzhdeniya": ("return b, vh.c[b], 1", "return b, vh.o[b], 1"),
    "vhod_e1_po_otkrytiyu_podtverzhdeniya": ("return (b + 1, vh.o[b + 1], 0) if b + 1 <= l else None", "return (b, vh.o[b], 0) if b + 1 <= l else None"),
    "cel_v_podtverzhdenii_ne_otmenyaet": ("for x in (f, b))", "for x in (f,))"),
    "cel_v_bare_signala_ne_otmenyaet": ("for x in (f, b))", "for x in (b,))"),
    "storona_podtverzhdeniya_perepytana": ("s * (vh.c[b] - vh.o[b]) <= 0", "s * (vh.c[b] - vh.o[b]) >= 0"),
    "ravenstvo_podtverzhdaet": ("s * (vh.c[b] - vh.o[b]) <= 0", "s * (vh.c[b] - vh.o[b]) < 0"),
}


def test_pod_nastoyashchij_dayot_ozhidaemoe():
    p = podpis_pod()
    assert p[0] == [(73, 95.8, 83, 96.0, 1)] and p[1] == [(74, 96.0, 83, 96.0, 1)] and p[2] == [(73, 106.2, 83, 106.0, -1)]
    assert p[4] == [(73, 95.8, 76, 98.0, 1)] and p[10] == [(73, 95.8, 74, 98.0, 1)] and p[11] == [(74, 96.0, 74, 98.0, 1)]
    assert all(x == [] for x in p[6:10]) and all(x == [] for x in p[12:])           # цель в барах 0, 1; нет подтверждения (против возврата, равенство)


@pytest.mark.parametrize("imya", sorted(POD))
def test_mutant_podtverzhdenie_lovitsya(imya, monkeypatch):
    nastoyashchij = podpis_pod()
    monkeypatch.setattr(razryv_otkr, "pt", mutirovat(podtverzhdenie, *POD[imya]))
    assert podpis_pod() != nastoyashchij, imya
