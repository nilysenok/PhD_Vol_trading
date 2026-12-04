"""K2 / G1, G2, G3: C, D и B «как напечатано» на реальной бумаге (MOEX) = эталонные позиции; подложенные ошибки.

MOEX — бумага, где A, C и D торгуют (в отличие от SBER); счёт одной бумаги ≈ 15 с. Полный набор 17 бумаг — команда
`pereschet` (см. `test_kontr_bcd_pereschet_slow.py`, `KONTR_SLOW=1`).
"""
import numpy as np
import pandas as pd
import pytest

from moex_volatility.kontr import dannye, pozicii_a, pozicii_b, pozicii_c, pozicii_d, prognozy, sverka

TK = "MOEX"
WF = dannye.DATA / "walkforward"


@pytest.fixture(scope="module")
def mir():
    ceny = dannye.zagruzit_ceny()
    prog, _ = prognozy.chitat(dannye.DATA / "data" / "vpred_aligned.parquet", pozicii_a.spisok_bumag())
    return {"ceny": ceny, "prog": prog, "ctx": pozicii_c.kontekst_bumagi(TK, ceny, prog)}


def etalon(imya):
    e = dannye.obrezat_granitsu(pd.read_parquet(WF / f"{imya}.parquet"))
    return e[(e["ticker"] == TK) & e["strategy"].isin(sverka.STRAT)].sort_values(["strategy", "date"]).reset_index(drop=True)


def ravny(kod, et):
    k = kod.sort_values(["strategy", "date"]).reset_index(drop=True)
    return (len(k) == len(et) and k["date"].equals(et["date"]) and k["strategy"].equals(et["strategy"])
            and k["position"].equals(et["position"]) and k["daily_gross_return"].equals(et["daily_gross_return"]))


def chislo_rashozhdenij(kod, et):
    m = kod.merge(et, on=["strategy", "ticker", "date"], suffixes=("_k", "_e"), how="outer")
    return int((m["position_k"] != m["position_e"]).sum())


def test_c_ravno_etalonu(mir):
    c, _ = pozicii_c.pozicii_c(mir["ctx"])
    assert ravny(c, etalon("wf_positions_C")) and len(c) == 2124


def test_d_ravno_etalonu(mir):
    d, _ = pozicii_d.pozicii_d(mir["ctx"])
    assert ravny(d, etalon("wf_positions_D")) and len(d) == 2124


def test_b_pechat_ravno_etalonu(mir):
    b = pozicii_b.pozicii_b_umnozhitel(mir["ctx"], mir["prog"][mir["prog"]["ticker"] == TK], False)
    assert ravny(b, etalon("wf_positions_B")) and len(b) == 2124


def test_b_bez_zagl_otlichaetsya_ot_pechatnogo_no_ne_bolshe_edinicy_znaka(mir):
    pr = mir["prog"][mir["prog"]["ticker"] == TK]
    p, z = (pozicii_b.pozicii_b_umnozhitel(mir["ctx"], pr, f) for f in (False, True))
    assert (p["position"] != z["position"]).any()                          # вариант действительно другой
    assert ((np.sign(p["position"]) == np.sign(z["position"]))).all()      # знак и дни входа те же: меняется только размер
    assert z["position"].abs().max() < 1.5


def _sdvig_vpered(sigma_dict):
    """Прогноз «видит завтра»: σ на баре t := σ на баре t+1."""
    return {h: np.append(a[1:], np.nan) for h, a in sigma_dict.items()}


def _kontekst_s_sdvigom(mir, monkeypatch):
    orig = pozicii_c.sigma_na_bary
    monkeypatch.setattr(pozicii_c, "sigma_na_bary", lambda p, d: _sdvig_vpered(orig(p, d)))
    return pozicii_c.kontekst_bumagi(TK, mir["ceny"], mir["prog"])


def test_mutaciya_prognoz_sdvinut_na_plyus_den_lovitsya_c_i_d(mir, monkeypatch):
    ctx = _kontekst_s_sdvigom(mir, monkeypatch)
    c, _ = pozicii_c.pozicii_c(ctx)
    d, _ = pozicii_d.pozicii_d(ctx)
    assert chislo_rashozhdenij(c, etalon("wf_positions_C")) > 0
    assert chislo_rashozhdenij(d, etalon("wf_positions_D")) > 0


def _eto_zatvor(poz_podhoda, a):
    """Позиция подхода в каждый день либо равна позиции A, либо нулю (затвор/маска, размер не меняется)."""
    m = poz_podhoda.merge(a, on=["strategy", "ticker", "date"], suffixes=("", "_a"))
    return bool(((m["position"] == 0) | (m["position"] == m["position_a"])).all()) and len(m) == len(poz_podhoda)


def _a_kadr(ctx):
    return pd.concat([pd.DataFrame(pozicii_c.stroki(ctx["A"][sid][0], ctx, sname), columns=pozicii_c.COLS)
                      for sid, sname in pozicii_a.STRATEGII], ignore_index=True)


def test_d_i_c_eto_zatvor_a_ne_razmer(mir):
    a = _a_kadr(mir["ctx"])
    d, _ = pozicii_d.pozicii_d(mir["ctx"])
    c, _ = pozicii_c.pozicii_c(mir["ctx"])
    assert _eto_zatvor(d, a) and _eto_zatvor(c, a)
    assert (d["position"] != 0).any() and (d["position"] == 0).any() and (a["position"] != 0).any()   # тест не пустой


def test_mutaciya_d_menyaet_razmer_vmesto_zatvora_lovitsya(mir):
    a = _a_kadr(mir["ctx"])
    d, _ = pozicii_d.pozicii_d(mir["ctx"])
    myut = d.assign(position=np.where(d["position"] != 0, d["position"] * 0.5, 0.0))      # размер вместо затвора
    assert not _eto_zatvor(myut, a)
    assert not ravny(myut, etalon("wf_positions_D"))


def test_c_s_massivami_a_celikom_ne_ravno_etalonu(mir):
    """V4.1 читает A только в своём тестовом году; если передать массивы целиком, позиции C другие (диагноз K2)."""
    c, _ = pozicii_c.pozicii_c(mir["ctx"], a_polnyj=True)
    assert chislo_rashozhdenij(c, etalon("wf_positions_C")) > 0
