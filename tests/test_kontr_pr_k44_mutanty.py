"""K44, мутанты (подложенные ошибки): сценарии с известным ответом (правильный результат доказан тестами `_obem.py`, `_vchera.py`) обязаны на мутантной копии модуля дать ДРУГОЙ результат;
на настоящем модуле сценарий даёт ожидаемое. Поля: `obem_otkr` (8 мутантов), `vchera` / `vchera_sigma` (7)."""
import kontr_pr_k28 as K
import kontr_pr_k42 as T42
import kontr_pr_k44 as T
import pytest

from kontr_pr_k25 import mutirovat
from moex_volatility.kontr.pravila import obem_otkr, razryv_otkr, vchera

MAKS, MIN = {"okno": 5, "maks": 1.5}, {"okno": 5, "min": 1.5}
GAP0 = T42.den_(T.DL, b0=(95.0, 98.0, 94.5, 95.2))          # цель U = 98 достигнута в первом баре
ZAKR_N = (100.0, 101.0, 100.0, 101.0, 101.0, 100.0)         # r(D−1) < 0
ZAKR_0 = (100.0, 101.0, 100.0, 101.0, 101.0, 101.0)         # r(D−1) = 0
Z22 = T.zakr_22(103.0)
KK = abs(Z22[21] / Z22[20] - 1.0) / T.ruchnoj_sigma(Z22, 22)


def ob_podpis():
    """Всё, что видно из сценариев `obem_otkr`: допуск при разных V(D) (maks / min), окно, нулевая медиана, вход, цель в первом баре."""
    s = lambda vD, e=0, den=T.DL, **kw: T.sdelki_ob(den, vD, e, **kw)
    return [bool(s(v, obem=o)) for o in (MAKS, MIN) for v in (44.9, 45.0, 45.1, 60.0)] + [
        bool(s(60.0, obem={"okno": 5, "min": 1.9})), bool(s(60.0, obem={"okno": 5, "min": 2.5})),
        bool(s(45.0, vist=(0.0,) * 6, obem=MIN)), bool(s(45.0, obem={"okno": 7, "maks": 99.0})),
        s(45.0, obem=MAKS), s(45.0, 1, obem=MAKS), s(45.0, den=GAP0, obem=MAKS), s(45.0, 1, den=GAP0, obem=MAKS),
        bool(s(45.0, vist=(1.0, 10.0, 20.0, 30.0, 40.0, 1000.0), obem=MIN))]          # медиана 30 (среднее было бы 220)


def vc_podpis(m=vchera):
    """Сценарии `vchera` и `vchera_sigma`: знаки, r = 0, окно σ, граница, разрыв по открытию (а не по закрытию дня D)."""
    out = []
    for z in (K.ISTORIYA, ZAKR_N, ZAKR_0):
        for vch in ("po", "protiv"):
            for bary in (T.DL, T.KR):
                out.append(bool(T.maska_vchera(T.dni_zakr(z, bary), vch, modul=m)[6]))
    out.append(bool(T.maska_vchera(T.dni_zakr(K.ISTORIYA, T42.den_(T.DL, b11=(96.0, 96.5, 95.5, 102.0))), "po", modul=m)[6]))      # открытие 95 < 101 < закрытие дня 102
    dni = T.dni_zakr(Z22, K.pl(95.0))
    for kk in (KK * 1.0001, KK * 0.9999):
        for f in ("maks", "min"):
            out.append(bool(T.maska_vchera(dni, None, {f: kk}, modul=m)[22]))
    return out


OB = {
    "okno_vklyuchaet_den_D": ("m = np.median(vn.okna(v, okno), axis=1)", "m = np.median(vn.okna(np.r_[v, np.nan], okno)[1:], axis=1)"),
    "okno_na_den_ranshe": ("m = np.median(vn.okna(v, okno), axis=1)", "m = np.median(vn.okna(np.r_[np.nan, v], okno)[:len(v)], axis=1)"),
    "srednee_vmesto_mediany": ("m = np.median(vn.okna(v, okno), axis=1)", "m = np.mean(vn.okna(v, okno), axis=1)"),
    "maks_i_min_perepytany": ("return rho <= o.maks if o.maks is not None else rho >= o.min", "return rho >= o.maks if o.maks is not None else rho <= o.min"),
    "granica_isklyuchena": ("return rho <= o.maks if o.maks is not None else rho >= o.min", "return rho < o.maks if o.maks is not None else rho > o.min"),
    "nulevaya_mediana_dopuskaetsya": ("ok = np.isfinite(v) & np.isfinite(m) & (m > 0)", "ok = np.isfinite(v) & np.isfinite(m) & (m >= 0)"),
}
VHOD = {
    "vhod_po_otkrytiyu_pervogo_bara": ("return f, vh.c[f], 1", "return f, vh.o[f], 1"),
    "cel_v_pervom_bare_ne_otmenyaet": ("if U is not None and ((vh.h[f] >= U) if s > 0 else (vh.l[f] <= U)):", "if False:"),
}
VC = {
    "vcherashnij_den_v_okne_sigma": ("w = np.r_[np.full((1, OKNO), np.nan), w[:-1]]", "w = w"),
    "sigma_ddof_0": ("np.std(w, axis=1, ddof=1)", "np.std(w, axis=1, ddof=0)"),
    "po_i_protiv_perepytany": ('(rr * g > 0) if r.vchera == "po" else (rr * g < 0)', '(rr * g < 0) if r.vchera == "po" else (rr * g > 0)'),
    "nulevaya_dohodnost_dopuskaetsya": ('(rr * g > 0) if r.vchera == "po" else (rr * g < 0)', '(rr * g >= 0) if r.vchera == "po" else (rr * g <= 0)'),
    "dohodnost_pozavchera": ("return np.r_[np.nan, r[:-1]]", "return np.r_[np.nan, np.nan, r[:-2]]"),
    "maks_i_min_perepytany": ("(np.abs(rr) <= s.maks * sigma(d)) if s.maks is not None else (np.abs(rr) >= s.min * sigma(d))",
                              "(np.abs(rr) >= s.maks * sigma(d)) if s.maks is not None else (np.abs(rr) <= s.min * sigma(d))"),
    "razryv_po_zakrytiyu_dnya_D": ("g = vh.o[d.nach] / np.r_[np.nan, d.cl[:-1]] - 1.0", "g = d.cl / np.r_[np.nan, d.cl[:-1]] - 1.0"),
}


def test_obem_nastoyashchij_dayot_ozhidaemoe():
    p = ob_podpis()
    assert p[:8] == [True, True, False, False, False, True, True, True] and p[8:10] == [True, False]
    assert p[10:12] == [False, False] and p[12] == [(72, 95.2, 83, 96.0, 1)] and p[13] == [(73, 95.2, 83, 96.0, 1)] and p[14] == [] and p[15] == [(73, 95.2, 83, 96.0, 1)] and p[16] is True


@pytest.mark.parametrize("imya", sorted(OB))
def test_mutant_obem_lovitsya(imya, monkeypatch):
    nastoyashchij = ob_podpis()
    monkeypatch.setattr(razryv_otkr, "oo", mutirovat(obem_otkr, *OB[imya]))
    assert ob_podpis() != nastoyashchij, imya


@pytest.mark.parametrize("imya", sorted(VHOD))
def test_mutant_vhoda_pri_obyome_lovitsya(imya, monkeypatch):
    """Обязательный мутант «вход по цене открытия при фильтре объёма» (заглядывание: объём бара известен на его закрытии) и «цель в первом баре не отменяет»."""
    nastoyashchij = ob_podpis()
    monkeypatch.setattr(razryv_otkr, "oo", mutirovat(obem_otkr, *VHOD[imya]))
    assert ob_podpis() != nastoyashchij, imya


def test_vchera_nastoyashchij_dayot_ozhidaemoe():
    assert vc_podpis() == [False, True, True, False,  True, False, False, True,  False, False, False, False,  False,  True, False, False, True]


@pytest.mark.parametrize("imya", sorted(VC))
def test_mutant_vchera_lovitsya(imya):
    mut = mutirovat(vchera, *VC[imya])
    assert vc_podpis(mut) != vc_podpis(), imya
