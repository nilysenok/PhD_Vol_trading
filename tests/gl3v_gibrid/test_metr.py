"""М17 и ряд d_t гибрида: синтетика с известным ответом и мутации (Z01). Сети нет, файлов компонент не читаем."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import metr
from models_v2.gl3v.stat import core

LN2 = math.log(2.0)
Q_HALF = 0.5 + LN2 - 1.0  # QLIKE при r = 0.5 (f = 2, rv = 1)


def q(r: float) -> float:
    return r - math.log(r) - 1.0


def panel17(counts, rv_of, f_cols, year=2020) -> pd.DataFrame:
    """17 бумаг; бумага i имеет counts[i] рабочих дней года `year`; rv бумаги — rv_of(i); f_cols: имя → f(i)."""
    rows = []
    for i in range(17):
        days = pd.bdate_range(f"{year}-01-03", periods=counts[i])
        for d in days:
            rows.append(dict(ticker=f"T{i:02d}", date=d, tp=d + pd.Timedelta(days=1), rv=rv_of(i), **{c: g(i) for c, g in f_cols.items()}))
    return pd.DataFrame(rows)


def neravnye():
    """Бумага i: r_i = 1 + i/10 (f = 1), строк 2 + i — среднее по строкам и по бумагам различаются."""
    return panel17([2 + i for i in range(17)], lambda i: 1.0 + i / 10, {"f": lambda i: 1.0})


def ozhidaemoe_neravnye():
    return sum(q(1.0 + i / 10) for i in range(17)) / 17


def test_qlike_izvestnyj_otvet():
    assert metr.qlike(2.0, 1.0) == pytest.approx(Q_HALF, abs=1e-15)
    assert metr.qlike(1.0, 1.0) == 0.0


def test_m17_srednee_po_bumagam():
    assert metr.m17(neravnye(), "f") == pytest.approx(ozhidaemoe_neravnye(), abs=1e-12)


def test_mutaciya_srednee_po_strokam_vmesto_bumag(monkeypatch):
    p = neravnye()
    monkeypatch.setattr(metr, "_po_bumagam", lambda loss, ticker: pd.Series({t: loss.mean() for t in ticker.unique()}))
    got = metr.m17(p, "f")  # пул всех строк: другое число
    assert abs(got - ozhidaemoe_neravnye()) > 1e-3


def test_rv_nol_i_minus_ischezayut_iz_m17():
    p = neravnye()
    ref = metr.m17(p, "f")
    extra = p.iloc[:3].copy()
    extra["rv"] = [0.0, -1.0, float("nan")]
    extra["date"] = extra["date"] + pd.Timedelta(days=200)
    got = metr.m17(pd.concat([p, extra], ignore_index=True), "f")
    assert got == pytest.approx(ref, abs=1e-15)


def test_mutaciya_rv_le_0_ne_isklyuchen(monkeypatch):
    p = neravnye()
    ref = metr.m17(p, "f")
    extra = p.iloc[:1].copy()
    extra["rv"] = 0.0  # r = 0, QLIKE = +inf
    extra["date"] = extra["date"] + pd.Timedelta(days=200)
    monkeypatch.setattr(metr, "_rv_ok", lambda panel: pd.Series(True, index=panel.index))
    got = metr.m17(pd.concat([p, extra], ignore_index=True), "f")
    assert not got == pytest.approx(ref, abs=1e-6)  # inf или nan


def god_panel():
    """Строка 2016-12-30 (цель 2017) — вне чтения А; 2025-12-30 (цель 2026) — в А, не в Б; 2020 — обычные."""
    rows = []
    for i in range(17):
        t = f"T{i:02d}"
        rows += [dict(ticker=t, date=pd.Timestamp("2016-12-30"), tp=pd.Timestamp("2017-01-03"), rv=1.0, f=0.01),  # огромная потеря
                 dict(ticker=t, date=pd.Timestamp("2020-03-02"), tp=pd.Timestamp("2020-03-03"), rv=1.0, f=1.0),
                 dict(ticker=t, date=pd.Timestamp("2025-12-30"), tp=pd.Timestamp("2026-01-05"), rv=1.0, f=2.0)]
    return pd.DataFrame(rows)


def test_chtenie_A_po_godu_daty_prognoza():
    assert metr.m17(god_panel(), "f") == pytest.approx(Q_HALF / 2, abs=1e-12)  # 2020 → 0, 2025-12-30 → Q_HALF


def test_chtenie_B_snimaet_cel_posle_2025():
    assert metr.m17(god_panel(), "f", chtenie="B") == pytest.approx(0.0, abs=1e-15)


def test_mutaciya_god_celi_vmesto_goda_daty(monkeypatch):
    monkeypatch.setattr(metr, "_god", lambda panel: panel["tp"].dt.year)
    got = metr.m17(god_panel(), "f")  # 2017-ая цель попала, 2026-ая выпала
    assert abs(got - Q_HALF / 2) > 1e-2


def test_17_bumag_inache_otkaz():
    p = neravnye()
    with pytest.raises(metr.M17Refusal):
        metr.m17(p[p["ticker"] != "T00"], "f")
    with pytest.raises(metr.M17Refusal):
        metr.m17(p.iloc[0:0], "f")


def test_f_nepolozhitelnyj_pri_rv_polozhitelnom_oshibka():
    p = neravnye()
    p.loc[p.index[0], "f"] = 0.0
    with pytest.raises(ValueError):
        metr.m17(p, "f")


def test_zerna_srednee_poter_a_ne_poterya_srednego():
    p = panel17([3] * 17, lambda i: 1.0, {"z1": lambda i: 1.0, "z2": lambda i: 2.0, "geo": lambda i: math.sqrt(2.0)})
    assert metr.m17(p, ["z1", "z2"]) == pytest.approx(Q_HALF / 2, abs=1e-12)
    geo = q(1 / math.sqrt(2.0))
    assert metr.m17(p, "geo") == pytest.approx(geo, abs=1e-12)
    assert metr.m17(p, ["z1", "z2"]) > metr.m17(p, "geo")  # Йенсен: 0.0965736 > 0.0536


def dve_modeli(counts):
    return panel17(counts, lambda i: 1.0, {"a": lambda i: 1.0, "b": lambda i: 2.0})


def test_d_t_izvestnyj_otvet():
    d = metr.d_t(dve_modeli([5] * 17), "a", "b")
    assert len(d) == 5
    assert np.allclose(d.to_numpy(), Q_HALF / 5, atol=1e-15)  # 17 · Q/(17·5) на дату
    assert d.sum() == pytest.approx(metr.m17(dve_modeli([5] * 17), "b") - metr.m17(dve_modeli([5] * 17), "a"), abs=1e-14)


def test_d_t_summa_ravna_raznosti_m17_pri_nerovnom_n():
    rng = np.random.default_rng(1)
    p = panel17([2 + i for i in range(17)], lambda i: 1.0, {"a": lambda i: 1.0})
    p["rv"] = rng.uniform(0.5, 2.0, len(p))
    p["b"] = rng.uniform(0.5, 2.0, len(p))
    assert metr.d_t(p, "a", "b").sum() == pytest.approx(metr.m17(p, "b") - metr.m17(p, "a"), abs=1e-12)


def test_mutaciya_d_t_srednee_po_strokam_lomaet_tozhdestvo(monkeypatch):
    p = panel17([2 + i for i in range(17)], lambda i: 1.0 + i / 10, {"a": lambda i: 1.0, "b": lambda i: 2.0})
    ok = metr.d_t(p, "a", "b").sum() - (metr.m17(p, "b") - metr.m17(p, "a"))
    assert abs(ok) < 1e-12

    def po_strokam(L):  # вес 1 / число строк вместо 1 / (17·n бумаги)
        return pd.Series(((L["b"] - L["a"]) / len(L)).to_numpy(), index=L["date"].to_numpy()).groupby(level=0).sum().sort_index()

    monkeypatch.setattr(metr.core, "d_series", po_strokam)
    bad = metr.d_t(p, "a", "b").sum() - (metr.m17(p, "b") - metr.m17(p, "a"))
    assert abs(bad) > 1e-3


def test_d_t_znak_plyus_model_a_luchshe():
    p = dve_modeli([4] * 17)
    assert (metr.d_t(p, "a", "b") > 0).all()  # a без ошибки, b хуже
    assert (metr.d_t(p, "b", "a") < 0).all()  # перепутанный знак — минус


def test_d_t_tolko_obshchie_stroki_i_rv_pozitivnyj():
    p = dve_modeli([4] * 17)
    p.loc[p.index[0], "b"] = np.nan  # у b нет прогноза на строке
    p.loc[p.index[1], "rv"] = 0.0
    d = metr.d_t(p, "a", "b")
    # общие строки: T00 теряет две первые даты (n = 2), остальные бумаги — по 4; на этих двух датах T00 не вносит вклада
    assert d.iloc[0] == pytest.approx(Q_HALF * 16 / (17 * 4), abs=1e-14)
    assert d.iloc[2] == pytest.approx(Q_HALF * (1 / (17 * 2) + 16 / (17 * 4)), abs=1e-14)
    assert d.sum() == pytest.approx(Q_HALF, abs=1e-12)


def test_dm_ispolzuet_gotovyj_core_i_znak():
    rng = np.random.default_rng(7)
    p = dve_modeli([60] * 17)
    p["a"] = 1.0 + rng.normal(0, 0.05, len(p))
    r = metr.dm(p, "a", "b", 1)
    assert r == core.dm_from_d(metr.d_t(p, "a", "b").to_numpy(), 1)
    assert r["mean_d"] > 0 and r["p1"] < 0.01
    assert metr.dm(p, "b", "a", 1)["mean_d"] == pytest.approx(-r["mean_d"], abs=1e-15)
