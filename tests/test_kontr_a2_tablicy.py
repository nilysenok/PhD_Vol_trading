"""K4: таблицы A2 — определения и «попробуй сломать» (пустая лента, перепутанный знак, год не тот)."""
import numpy as np
import pandas as pd

from moex_volatility.kontr import a_tablicy, sverka

PECH = {("S1", "sharpe_izbytochnyj"): 2.00, ("S1", "dohodnost_pct"): 4.3, ("S1", "ekspoziciya_pct"): 4.1,
        ("S1", "sdelok_v_god"): 2.1, ("S1", "prosadka_pct"): -6.0, ("S1", "pribylnyh_pct"): 57.1,
        ("S2", "sharpe_izbytochnyj"): 1.98, ("S2", "dohodnost_pct"): 4.4, ("S2", "ekspoziciya_pct"): 3.9,
        ("S2", "sdelok_v_god"): 1.6, ("S2", "prosadka_pct"): -4.8, ("S2", "pribylnyh_pct"): 58.8,
        ("S1/S2", "korrelyaciya"): 0.67}


def test_itog_13_strok_vse_v_predelah_i_do_goda_bez_priznaka():
    t = a_tablicy.tablica_itog(PECH, {k: 0.0 for k in PECH})
    assert len(t) == 13 and (t.v_predelah_5pct == "да").all() and (t.do_goda_Y == 0.0).all()


def test_itog_perepytannyj_znak_prosadki_i_vyhod_za_5pct_lovyatsya():
    bad = dict(PECH)
    bad[("S1", "prosadka_pct")] = 6.0                  # перепутан знак
    bad[("S2", "sdelok_v_god")] = 1.6 * 1.06           # +6 %
    t = a_tablicy.tablica_itog(bad, PECH).set_index(["strategiya", "pokazatel"])
    assert t.loc[("S1", "просадка, %"), "v_predelah_5pct"] == "нет"
    assert t.loc[("S2", "сделок в год"), "v_predelah_5pct"] == "нет"
    assert t.loc[("S1", "Шарп избыточный"), "v_predelah_5pct"] == "да"


def kod_sint(gde):
    """2 бумаги, S1 и S2, 2022–2025 (по 10 сессий в год); позиция 1 в середине каждого года."""
    rows = []
    for s in ("S1", "S2"):
        for t in ("A", "B"):
            for y in (2022, 2023, 2024, 2025):
                d = pd.bdate_range(f"{y}-03-01", periods=10)
                pos = np.array([0, 0, 1, 1, 1, 0, 0, 0, 0, 0.0])
                rng = np.random.default_rng(y + len(t) + (s == "S2"))
                g = rng.normal(0.001, 0.01, 10) * gde
                rows += [(a, t, s, y, p, p * r) for a, p, r in zip(d, pos, g)]
    return pd.DataFrame(rows, columns=["date", "ticker", "strategy", "year", "position", "daily_gross_return"])


def test_gody_sharpe_ravno_nezavisimomu_raschetu_i_sessii_pravilnye():
    kod = kod_sint(1.0)
    daty = pd.DatetimeIndex(sorted(kod.date.unique()))
    nol = pd.Series(0.0, index=daty)
    g = a_tablicy.tablica_gody({"v": kod}, nol, nol)
    assert len(g) == 8 and (g.sessij == 10).all()
    s = kod[kod.strategy == "S1"]
    port = []
    for t, d in s.groupby("ticker"):
        d = d.sort_values("date")
        pos = d.position.values
        n = d.daily_gross_return.values - np.abs(np.diff(pos, prepend=0.0)) * 0.0005
        port.append(pd.Series(n, index=d.date.values))
    tr = pd.concat(port, axis=1).mean(axis=1)
    y = tr[tr.index.year == 2023]
    ozhid = float(y.mean() * np.sqrt(252) / y.std(ddof=1))   # rf = 0: excess = total = торговая (экспозиция < 1)
    poluch = g[(g.strategiya == "S1") & (g.god == 2023)].sharpe_izbytochnyj.iloc[0]
    assert abs(poluch - ozhid) < 1e-9


def test_gody_perepytannyj_znak_dohodnosti_menyaet_znak_sharpe():
    res = []
    for znak in (1.0, -1.0):
        kod = kod_sint(znak)
        nol = pd.Series(0.0, index=pd.DatetimeIndex(sorted(kod.date.unique())))
        res.append(np.array(a_tablicy.tablica_gody({"v": kod}, nol, nol).sharpe_izbytochnyj))
    assert (np.sign(res[0]) == -np.sign(res[1])).all() and (res[0] != res[1]).all()
