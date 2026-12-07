"""K41, мутанты (подложенные ошибки): сценарии с известным ответом (правильный результат доказан тестами `_pozicij.py`, `_polosa.py`) обязаны на мутанте дать ДРУГОЙ результат; на настоящем
модуле сценарий даёт ожидаемое. Поля: `maks_pozicij` (12 мутантов), `razryv_otkr.vnutri` (5), `sila = polosa_10m` (7)."""
import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k41 as T
import test_kontr_pr_k41_polosa as P
from kontr_pr_k25 import mutirovat
from moex_volatility.kontr.pravila import maks_pozicij, pokazateli_schet as ps, polosa_10m, razryv_otkr

A4 = {"AFLT": {100: 90.0}, "ALRS": {100: 92.0}, "HYDR": {100: 94.0}, "IRAO": {100: 96.0}}
OSV = {"AFLT": {100: 90.0}, "ALRS": {100: 92.0}, "HYDR": {100: 94.0}, "IRAO": {105: 90.0}, "LKOH": {106: 90.0}}
RAVN = {"ALRS": {100: 90.0}, "AFLT": {100: 90.0}, "IRAO": {100: 96.0}}
OBR = tuple(reversed(T.BUMAGI))


def podpis_pozicij():
    """Всё, что видно из сценариев `maks_pozicij`: допущенные при обоих исполнениях, суммы позиции, дохода, комиссии, число сделок; равная сила — в обоих порядках бумаг."""
    out = []
    for dips, bu in ((A4, T.BUMAGI), (OSV, T.BUMAGI), (RAVN, T.BUMAGI), (RAVN, OBR)):
        x = T.baru(T.istochnik(dips, bu), T.pravila(1 if dips is RAVN else 3), bumagi=bu)
        for e in (0, 1):
            out.append((T.torgovali(x, e), round(sum(np.abs(a).sum() for a in x[0][e].values()), 9), round(sum(np.abs(a).sum() for a in x[1][e].values()), 9),
                        round(sum(np.abs(a).sum() for a in x[2][e].values()), 9), sum(len(a) for a in T.sdelki(x, e).values())))
    dips = {"AFLT": {100: 121.0}, "ALRS": {100: 90.0}, "HYDR": {100: 92.0}, "IRAO": {100: 94.0}}      # рывок вверх — короткая, сильнейшая по модулю
    out.append(T.torgovali(T.baru(T.istochnik(dips), T.pravila(1)), 0))
    return out


POZICIJ = {
    "slabye_pervye": ("-float(sila[t][j])", "float(sila[t][j])"),
    "sila_so_znakom": ("z = np.abs(nab.zz[", "z = (nab.zz["),
    "mesto_ne_osvobozhdaetsya": ("otkr = [y for y in otkr if y >= d]", "otkr = list(otkr)"),
    "vyhod_v_den_D_osvobozhdaet": ("otkr = [y for y in otkr if y >= d]", "otkr = [y for y in otkr if y > d]"),
    "bez_imeni_pri_ravnoj_sile": ("kand.sort(key=lambda c: c[:3])", "kand.sort(key=lambda c: c[:2])"),
    "reshenie_v_den_vhoda": ("int(daty[t][max(ent[j] - e, 0)])", "int(daty[t][ent[j]])"),
    "vyhod_bez_sdviga_pri_e1": ("int(daty[t][x[j] - e])", "int(daty[t][x[j]])"),
    "dohod_otklonyonnoj_ostaetsya": ("g[b] -= dg", "g[b] -= 0.0"),
    "komissiya_otklonyonnoj_ostaetsya": ("k[b] -= dk", "k[b] -= 0.0"),
    "pozicii_otklonyonnoj_ostayutsya": ("p[ent[j]:x[j]] = 0.0", "p[ent[j]:x[j]] = p[ent[j]:x[j]]"),
    "sdelka_otklonyonnoj_v_spiske": ("a = tr[t][~otkl[t]]", "a = tr[t]"),
    "m_plyus_odin": ("if len(otkr) < m:", "if len(otkr) <= m:"),
}


def test_pozicij_nastoyashchij_dayot_ozhidaemoe():
    p = podpis_pozicij()
    assert p[0][0] == p[1][0] == ["AFLT", "ALRS", "HYDR"] and p[2][0] == p[3][0] == ["AFLT", "ALRS", "HYDR", "LKOH"]
    assert p[4][0] == p[6][0] == ["AFLT"] and p[-1] == ["AFLT"]


@pytest.mark.parametrize("imya", sorted(POZICIJ))
def test_mutant_maks_pozicij_lovitsya(imya, monkeypatch):
    staroe, novoe = POZICIJ[imya]
    nastoyashchij = podpis_pozicij()
    monkeypatch.setattr(ps, "mp", mutirovat(maks_pozicij, staroe, novoe))
    assert podpis_pozicij() != nastoyashchij, imya


# ---- vnutri -------------------------------------------------------------------------------------------------------------------------------------------------------------------
def podpis_vnutri(modul):
    out = []
    for zakr, o in ((P.DL, 95.0), (P.KR, 105.0)):
        for v in (None, 1.0, 0.99, 0.0):
            dl, kr = P.signal(P.dni_v(zakr, o), modul.RazryvOtkr("polosa", 5, 1.5, vnutri=v), modul)
            out.append((bool(dl[6]), bool(kr[6])))
    return out


VNUTRI = {
    "granica_strogaya": ("<= r.vnutri * sd", "< r.vnutri * sd"),
    "segodnya_vmesto_vchera": ("np.abs(np.r_[np.nan, d.cl[:-1]] - sma)", "np.abs(d.cl - sma)"),
    "ne_primenyaetsya": ("dl, kr = dl & vnutri, kr & vnutri", "dl, kr = dl, kr"),
    "tolko_dlinnaya": ("dl, kr = dl & vnutri, kr & vnutri", "dl, kr = dl & vnutri, kr"),
    "bez_sigmy": ("<= r.vnutri * sd", "<= r.vnutri"),
}


def test_vnutri_nastoyashchij():
    assert podpis_vnutri(razryv_otkr) == [(True, False), (True, False), (False, False), (False, False)] * 1 + [(False, True), (False, True), (False, False), (False, False)]


@pytest.mark.parametrize("imya", sorted(VNUTRI))
def test_mutant_vnutri_lovitsya(imya):
    staroe, novoe = VNUTRI[imya]
    m = mutirovat(razryv_otkr, staroe, novoe)
    assert podpis_vnutri(m) != podpis_vnutri(razryv_otkr), imya


# ---- polosa_10m ---------------------------------------------------------------------------------------------------------------------------------------------------------------
def podpis_10m():
    """Сценарии `_polosa.py` и точная граница (окно [97, 101, 101, 99, 102]: SMA 100, σ = 2; порог 2,0 — нижняя граница ровно 96): (длинная, короткая) каждого дня."""
    out = []
    for o in (95.0, 95.3, 104.7, 105.0, 100.0):
        d, k = P.signal(P.dni_10(o), razryv_otkr.RazryvOtkr("polosa_10m", 5, 3.0))
        out.append((bool(d[1]), bool(k[1])))
    for okno in (12, 13, 30):
        d, _ = P.signal(P.dni_10(1.0, d0=[100.0 + (i % 3) for i in range(12)]), razryv_otkr.RazryvOtkr("polosa_10m", okno, 3.0))
        out.append(bool(d[1]))
    d, k = P.signal(P.dni_10(50.0, d0=[100.0] * 12), razryv_otkr.RazryvOtkr("polosa_10m", 5, 3.0))
    out.append((bool(d[1]), bool(k[1])))
    d0 = [200.0] * 7 + [97.0, 101.0, 101.0, 99.0, 102.0]
    for o in (96.0, 95.9, 104.0, 104.1):
        d, k = P.signal([K.pl(1.0) if False else P.bary(d0), P.bary([o] * 12)], razryv_otkr.RazryvOtkr("polosa_10m", 5, 2.0))
        out.append((bool(d[1]), bool(k[1])))
    for z in (95.0, 500.0):
        d, k = P.signal(P.dni_10(95.0, z), razryv_otkr.RazryvOtkr("polosa_10m", 5, 3.0))
        out.append(bool(d[1]))
    d, _ = P.signal([P.bary([100.0 + (i % 3) for i in range(12)]), P.bary([150.0] * 12, 1.0)], razryv_otkr.RazryvOtkr("polosa_10m", 13, 3.0))      # до дня 1 только 12 баров, окно 13
    out.append(bool(d[1]))
    return out


P10M = {
    "okno_vklyuchaet_bar_dnya": ("[d.nach[ok] - okno]", "[d.nach[ok] - okno + 1]"),
    "ddof_0": ("ddof=1", "ddof=0"),
    "granica_vklyuchena": ("o < sma - porog * sd, o > sma + porog * sd", "o <= sma - porog * sd, o >= sma + porog * sd"),
    "nehvatka_na_bar": ("ok = d.nach >= okno", "ok = d.nach >= okno - 1"),
    "ploskoe_okno_s_signalom": ("np.where(np.ptp(w, axis=1) == 0.0, np.nan,", "np.where(False, np.nan,"),
    "storony_pereputany": ("o < sma - porog * sd, o > sma + porog * sd", "o > sma + porog * sd, o < sma - porog * sd"),
    "okno_ot_nachala_dnya_nazad_na_den": ("sliding_window_view(vh.c, okno)[d.nach[ok] - okno]", "sliding_window_view(vh.c, okno)[np.maximum(d.nach[ok] - okno - 12, 0)]"),
}


def test_10m_nastoyashchij():
    p = podpis_10m()
    assert p[:5] == [(True, False), (False, False), (False, False), (False, True), (False, False)] and p[5:8] == [True, False, False]
    assert p[8] == (False, False) and p[9:13] == [(False, False), (True, False), (False, False), (False, True)] and p[13:] == [True, True, False]


@pytest.mark.parametrize("imya", sorted(P10M))
def test_mutant_polosa_10m_lovitsya(imya, monkeypatch):
    staroe, novoe = P10M[imya]
    nastoyashchij = podpis_10m()
    monkeypatch.setattr(razryv_otkr, "p10", mutirovat(polosa_10m, staroe, novoe))
    assert podpis_10m() != nastoyashchij, imya
