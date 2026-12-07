"""K35: мутанты блоков `impuls` и `lozhnyj_proboj` (подмена текста модуля, замена обязана найтись ровно один раз). Для каждого мутанта сценарий с известным ответом (его правильный результат
доказан тестами `_impuls.py`, `_lozhnyj.py`) обязан дать на мутанте ДРУГОЙ результат — иначе тесты мутанта не ловят. Мутанты `dop.obem_z` — в `test_kontr_pr_k35_obem.py`."""
import numpy as np
import pytest

import kontr_pr_k35 as K
from moex_volatility.kontr.pravila import impuls, lozhnyj_proboj as lp, vnutridnevnye as vn

LONG = K.den_i(100.0, 95.0, K.HVOST_DOLG)
SHORT = K.den_i(100.0, 106.0, K.HVOST_KOR)
NIZHE = K.lozh_den([(97.0, 97.0, 97.0, 97.0), (97.0, 97.0, 96.0, 96.5), (96.5, 99.0, 96.5, 98.5)])


def sluchajnye(seed=3, n=90):
    rng, dni = np.random.default_rng(seed), []
    for _ in range(n):
        o = 100.0 * np.exp(rng.normal(0, 0.012))
        p = o * np.exp(rng.normal(0, 0.012))
        hvost = [(c, c, c, c) for c in p * np.exp(rng.normal(0, 0.01, 5))]            # бары после бара B — случайные (мутант «закрытие бара после B» обязан их увидеть)
        dni.append(K.den_i(o, p, hvost, b=6))
    return dni


def sdelki_impuls(modul):
    """Все сделки на LONG и SHORT: оба исполнения, уровень 0,5 и выход по закрытию дня."""
    out = []
    for d6 in (LONG, SHORT):
        for e in (0, 1):
            for cel in (None, 0.5):
                out.append(K.sdelki(K.impuls_dni(d6), "impuls", K.ip_(cel=cel), modul, e=e)[2].tolist())
    return out


def signaly_impuls(modul):
    vh = K.istochnik(sluchajnye()).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    return [x.tolist() for x in modul.signal(vh, vn.Dni(vh), modul.Impuls("polosa", "10:50", 5, 1.0))]


MUTANTY_IMPULS = {
    "okno_s_tekushchim_dnem": ("m, s = ro.polosa_razryva(imp, r.okno)", "m, s = ro.polosa_razryva(np.r_[imp[1:], np.nan], r.okno)", signaly_impuls),
    "zakrytie_posle_bara_resheniya": ("imp[ok] = np.log(vh.c[b[ok]] / vh.o[d.nach[ok]])", "imp[ok] = np.log(vh.c[np.minimum(b[ok] + 1, vh.n - 1)] / vh.o[d.nach[ok]])", signaly_impuls),
    "vhod_v_bare_signala_pri_sleduyushchem_bare": ("ie = bb + e", "ie = bb", sdelki_impuls),
    "znak_storony": ("(1 if dl[k] else -1)", "(-1 if dl[k] else 1)", sdelki_impuls),
    "uroven_v_bare_vhoda": ("for b in range(ie + 1, x + 1):", "for b in range(ie, x + 1):", sdelki_impuls),
}


@pytest.mark.parametrize("imya", sorted(MUTANTY_IMPULS))
def test_mutant_impuls_lovitsya(imya):
    staroe, novoe, scenarij = MUTANTY_IMPULS[imya]
    pravilnyj = scenarij(impuls)
    assert any(pravilnyj if isinstance(pravilnyj, list) else [])                      # сценарий содержательный (сделки или сигналы есть)
    assert scenarij(K.mut(impuls, staroe, novoe)) != pravilnyj


def sdelki_lozh(modul):
    out = []
    for d6 in (K.DLONG, K.DSHORT, NIZHE):
        for e in (0, 1):
            for cel in (None, 1.0):
                out.append(K.sdelki(K.lozh_dni(d6), "lozhnyj_proboj", K.lp_(cel=cel), modul, e=e)[2].tolist())
    out.append(K.sdelki(K.lozh_dni(K.DLONG), "lozhnyj_proboj", K.lp_(do_vremeni="10:10"), modul)[2].tolist())
    out.append(K.sdelki(K.lozh_dni(K.DLONG), "lozhnyj_proboj", K.lp_(do_vremeni="10:00"), modul)[2].tolist())
    return out


def urovni_lozh(modul):
    rng, dni = np.random.default_rng(8), []
    for _ in range(40):
        o = 100.0 * np.exp(rng.normal(0, 0.02))
        dni.append([(o * (1 + e), o * (1 + e) * 1.002, o * (1 + e) * 0.998, o * (1 + e)) for e in rng.normal(0, 0.004, 12)])
    vh = K.istochnik(dni).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    return [x.tolist() for x in modul.urovni(vh, vn.Dni(vh), modul.LozhnyjProboj("ekstremum", 3, None))]


MUTANTY_LOZH = {
    "uroven_s_tekushchim_dnem": ("vn.okna(np.minimum.reduceat(vh.l, d.nach), r.okno).min(axis=1)", "vn.okna(np.r_[np.minimum.reduceat(vh.l, d.nach)[1:], np.nan], r.okno).min(axis=1)", urovni_lozh),
    "otkrytie_za_urovnem_dopuskaetsya": ("(vh.o[f] >= ln)", "(vh.o[f] >= -1.0)", sdelki_lozh),
    "do_vremeni_isklyuchaya_granicu": ("(mn <= vn.vremya(r.do_vremeni))", "(mn < vn.vremya(r.do_vremeni))", sdelki_lozh),
    "vhod_v_bare_signala_pri_sleduyushchem_bare": ("ie = bb + e", "ie = bb", sdelki_lozh),
    "ekstremum_bez_bara_signala": ("vh.l[d.nach[k]:bb + 1].min()", "vh.l[d.nach[k]:bb].min()", sdelki_lozh),
    "znak_dlinnoj": ("return (f + il, 1, ln) if", "return (f + il, -1, ln) if", sdelki_lozh),
}


@pytest.mark.parametrize("imya", sorted(MUTANTY_LOZH))
def test_mutant_lozhnyj_proboj_lovitsya(imya):
    staroe, novoe, scenarij = MUTANTY_LOZH[imya]
    pravilnyj = scenarij(lp)
    assert any(pravilnyj)
    assert scenarij(K.mut(lp, staroe, novoe)) != pravilnyj


def test_mutant_obshchego_vyhoda_cherez_impuls_lovitsya_i_u_lozhnogo_proboya(monkeypatch):
    """`lozhnyj_proboj` берёт выход из `impuls.vyhod_dnya`: мутант «уровень с бара входа» там меняет и сделки ложного пробоя (cel = 1,0, «следующий бар»)."""
    sd = lambda: K.sdelki(K.lozh_dni(K.DLONG), "lozhnyj_proboj", K.lp_(cel=1.0), lp, e=1)[2].tolist()
    pravilnyj = sd()
    monkeypatch.setattr(lp, "ip", K.mut(impuls, "for b in range(ie + 1, x + 1):", "for b in range(ie, x + 1):"))
    assert sd() != pravilnyj
