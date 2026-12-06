"""K22: результат варианта не зависит от того, какие варианты считали раньше на том же `signaly.Istochnik` (в круге один источник на все варианты).
Дефект (расследование R2, `RASSLEDOVANIE_KRUG_8.md`): `signaly._usloviya_signala` кэшировал среднюю и σ ряда x под ключом `("sma_x", w)` /
`("std_x", w)` на общем ряде бумаги — без базы; второй вариант с тем же окном получал статистики чужого x. Синтетика, сети и настоящих данных нет.
Мутант «ключ без базы» (возврат дефекта) должен ловиться тестом порядка."""
import itertools
import json

import numpy as np
import pandas as pd
import pytest

import kontr_pr_sint as S
from moex_volatility.kontr.pravila import indikatory as ik, krug, signaly, variant

T = "SBER"                                           # есть и в `otrasli`, и в `pary` (сосед VTBR) — группы дают сигналы
ZAKR = {"srednyaya": {"tip": "z", "z": 0.5}, "max_bar": 5}
NET = {"srednyaya": {"tip": "net"}, "max_bar": 3}
N = 700


def ist_nov():
    """Новый источник (пустые кэши); данные детерминированы."""
    b, i = S.bary_1d(N, 5, start="2014-06-02"), S.indeks_1d(N, start="2014-06-02")
    return signaly.Istochnik(lambda tf: b, lambda tf: i)


def pr(baza, okno=20, dop=None, **vhod):
    s = {"vhod": {"okno": okno, "porog": 1.2, "baza": baza, **vhod}, "vyhod": NET if baza.startswith("dohodnost") else ZAKR}
    if dop:
        s["dop"] = dop
    return variant.iz_slovarya({"id": "t", "S1": s, "S2": s}).S1


BAZY = {
    "cena": lambda: pr("cena"),
    "cena_cena_z": lambda: pr("cena", dop={"cena_z": {"okno": 20, "porog": 0.5}}),
    "indeks": lambda: pr("otnositelno_indeksa"),
    "indeks_cena_z": lambda: pr("otnositelno_indeksa", dop={"cena_z": {"okno": 20, "porog": 0.5}}),
    "beta60": lambda: pr("ostatok_beta", beta_okno=60),
    "beta120": lambda: pr("ostatok_beta", beta_okno=120),
    "otrasli": lambda: pr("otnositelno_gruppy", gruppy="otrasli"),
    "pary": lambda: pr("otnositelno_gruppy", gruppy="pary"),
    "dohodnost": lambda: pr("dohodnost"),
    "dohodnost_otn": lambda: pr("dohodnost_otn"),
}
PARY = [(a, b) for a, b in itertools.permutations(sorted(BAZY), 2)]


def sravnit(fakt, ozh):
    assert np.array_equal(fakt.sig, ozh.sig)
    assert np.allclose(fakt.zz, ozh.zz, equal_nan=True)
    assert np.allclose(fakt.sila, ozh.sila)
    assert np.array_equal(fakt.vyh, ozh.vyh)


def test_ozhidaniya_ne_pustye():
    """Эталон на чистом источнике даёт входы у каждой базы — иначе сравнение «пусто = пусто» ничего не доказывает."""
    for imya in ("indeks", "beta60", "beta120", "otrasli", "pary", "dohodnost", "dohodnost_otn", "indeks_cena_z"):
        assert (signaly.gotovit(ist_nov(), T, "S1", BAZY[imya]()).sig != 0).any(), imya


@pytest.mark.parametrize("pervyj,vtoroj", PARY)
def test_porjadok_ne_menyaet_signal_na_tom_zhe_istochnike(pervyj, vtoroj):
    ozh = signaly.gotovit(ist_nov(), T, "S1", BAZY[vtoroj]())
    ist = ist_nov()
    signaly.gotovit(ist, T, "S1", BAZY[pervyj]())
    sravnit(signaly.gotovit(ist, T, "S1", BAZY[vtoroj]()), ozh)


@pytest.mark.parametrize("poryadok", ["pryamoj", "obratnyj"])
@pytest.mark.parametrize("sid", ["S1", "S2"])
def test_vse_bazy_podryad_na_odnom_istochnike(poryadok, sid):
    imena = sorted(BAZY) if poryadok == "pryamoj" else sorted(BAZY, reverse=True)
    ist = ist_nov()
    for imya in imena:
        sravnit(signaly.gotovit(ist, T, sid, BAZY[imya]()), signaly.gotovit(ist_nov(), T, sid, BAZY[imya]()))


def _staryj_usloviya_signala(sg, sid, p, x=None):
    """Дефектная версия (до K22): средняя и σ x кэшируются на ряде бумаги только по окну."""
    w, por = p.vhod.okno, p.vhod.porog
    if x is None:
        r, m, s = sg.c, sg.sma("c", w), sg.std(w)
    else:
        r, m, s = x, sg.kesh(("sma_x", w), lambda: ik.sma(x, w)), sg.kesh(("std_x", w), lambda: ik.std(x, w))
    z = (r - m) / s
    valid = ~np.isnan(m)
    cl, cs = (valid & (z < -por), valid & (z > por)) if sid == "S1" else (valid & (r <= m - por * s), valid & (r >= m + por * s))
    pc, pm = np.r_[r[0], r[:-1]], np.r_[m[0], m[:-1]]
    per = np.zeros(sg.n, dtype=bool)
    per[1:] = (((pc[1:] < pm[1:]) & (r[1:] >= m[1:])) | ((pc[1:] > pm[1:]) & (r[1:] <= m[1:])))
    return cl, cs, z, valid, per


def test_mutant_klyuch_bez_bazy_lovitsya(monkeypatch):
    """С дефектной `_usloviya_signala` хотя бы одна пара «первым другая база» даёт сигнал, не равный свежему источнику."""
    monkeypatch.setattr(signaly, "_usloviya_signala", _staryj_usloviya_signala)
    rashozhdenij = 0
    for pervyj, vtoroj in PARY:
        ozh = signaly.gotovit(ist_nov(), T, "S1", BAZY[vtoroj]())
        ist = ist_nov()
        signaly.gotovit(ist, T, "S1", BAZY[pervyj]())
        f = signaly.gotovit(ist, T, "S1", BAZY[vtoroj]())
        rashozhdenij += not (np.array_equal(f.sig, ozh.sig) and np.allclose(f.zz, ozh.zz, equal_nan=True))
    assert rashozhdenij >= 9


def _krug(tmp_path, imya, poryadok):
    var, out = tmp_path / f"var_{imya}", tmp_path / f"out_{imya}"
    var.mkdir()
    sl = {"a": ("ostatok_beta", {"beta_okno": 100}), "b": ("otnositelno_indeksa", {}), "c": ("dohodnost", {})}
    for k in poryadok:
        baza, kw = sl[k]
        s = {"vhod": {"okno": 20, "porog": 1.2, "baza": baza, **kw}, "vyhod": NET if baza == "dohodnost" else ZAKR}
        (var / f"k22{k}.json").write_text(json.dumps({"id": f"k22{k}", "S1": s, "S2": s}), encoding="utf-8")
    (var / "KARTOCHKA_9.json").write_text(json.dumps({"karta": 9, "varianty": [f"k22{k}" for k in poryadok]}), encoding="utf-8")
    krug.schitat_kartochku(9, var, out, ist=ist_nov(), stavka_fn=S.stavka_const, log=lambda *a: None)
    t = pd.read_csv(out / "KRUG_9.csv").drop(columns=["popytka"])           # номер попытки зависит от места варианта в карточке — не от счёта
    return t.sort_values(["variant", "ispolnenie", "period_pokazatelej"]).reset_index(drop=True)


def test_krug_poryadok_variantov_ne_menyaet_stroki(tmp_path):
    pryamo, obratno = _krug(tmp_path, "p", "abc"), _krug(tmp_path, "o", "cba")
    assert len(pryamo) > 0 and (pryamo["sdelok_vsego_S1"] > 0).any()
    pd.testing.assert_frame_equal(pryamo, obratno)
