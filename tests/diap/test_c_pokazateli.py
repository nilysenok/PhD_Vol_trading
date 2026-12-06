"""Ц1: показатели, отставания, мера, планка, DSR, доля совпавших знаков (Т1.9–Т1.12 контракта `C_KONTRAKT.md`, раздел 5).
Синтетика с известным ответом; настоящих позиций и сети нет (`celi_chestnyj.csv` — числа владельца, читаются как есть)."""
from __future__ import annotations

import sys
from math import erf, sqrt
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import pandas as pd
import pytest

_S = Path(__file__).resolve().parents[2] / "scripts" / "diap"
sys.path[:0] = [str(_S), str(_S / "legacy_c22a4b3")]

import c_pokazateli as P  # noqa: E402
from c_dannye import Otkaz  # noqa: E402

DNI5 = pd.bdate_range("2022-01-10", periods=5)  # пн…пт
OKNO5 = (pd.Timestamp("2022-01-10"), pd.Timestamp("2022-01-16"))  # L = 7 дней / 365,25
L5 = 7 / 365.25


def _stavka(nachalo="2021-12-01", konec="2022-03-31", v=0.07):
    return pd.Series(v, index=pd.date_range(nachalo, konec, freq="D"), name="stavka")


def _stroki(tk, dni, net, eksp, vhody):
    return pd.DataFrame({"ticker": tk, "den": pd.DatetimeIndex(dni), "net": net, "eksp": eksp, "vhody": vhody,
                         "oborot": 0.0, "komissiya": 0.0})


def _dni_primer():
    """Две бумаги из трёх (C без строк), у B нет строки на 4-й день. Известные числа — `_ozhid5`."""
    a = _stroki("A", DNI5, [0.01, -0.02, 0.03, 0.0, 0.01], [1, 1, 1, 0, 1], [1, 0, 0, 0, 1])
    b = _stroki("B", DNI5[[0, 1, 2, 4]], [0.0, 0.02, -0.01, 0.005], [0, 1, 1, 1], [0, 1, 0, 1])
    return pd.concat([a, b], ignore_index=True)


def _ozhid5(kr=0.07):
    """Ручной расчёт на чистом Python (statistics, без numpy): шесть показателей и служебные."""
    net = {"A": [0.01, -0.02, 0.03, 0.0, 0.01], "B": [0.0, 0.02, -0.01, 0.0, 0.005], "C": [0.0] * 5}
    eks = {"A": [1, 1, 1, 0, 1], "B": [0, 1, 1, 0, 1], "C": [0] * 5}
    vh = {"A": 2, "B": 2, "C": 0}
    stav = kr / 365.0
    r = [sum(net[t][i] for t in net) / 3 for i in range(5)]
    e = [min(1.0, sum(eks[t][i] for t in net) / 3) for i in range(5)]
    tot = [r[i] + (1 - e[i]) * stav for i in range(5)]
    exc = [t - stav for t in tot]
    n = 5
    sh_ew = mean(exc) * sqrt(n / L5) / stdev(tot)

    def dd(x):
        cum, pik, m = 0.0, -1e9, 0.0
        for v in x:
            cum += v
            pik = max(pik, cum)
            m = max(m, pik - cum)
        return m

    def dolya(t):
        akt = [i for i in range(5) if eks[t][i] > 0]
        return sum(1 for i in akt if net[t][i] > 0) / len(akt) if akt else 0.0

    return {"sharpe_ew": sh_ew, "sharpe_ew_252": mean(exc) * sqrt(252) / stdev(tot), "sharpe_den": mean(exc) / stdev(tot),
            "dohodnost_pct": mean(sum(net[t]) / L5 * 100 for t in net), "prosadka_pct": -mean(dd(net[t]) * 100 for t in net),
            "dolya_pribylnyh_dnej_pct": mean(dolya(t) * 100 for t in net), "ekspoziciya_pct": mean(sum(eks[t]) / n * 100 for t in net),
            "sdelok_vhodov_v_god": mean(vh[t] / L5 for t in net)}


def test_t19_ruchnoj_primer_shest_pokazatelej():
    """Т1.9: две бумаги из трёх, пропущенный день, ставка 7 %: все шесть показателей и служебные — по ручному расчёту."""
    pk = P.pokazateli(_dni_primer(), _stavka(), OKNO5, ["A", "B", "C"])
    ozh = _ozhid5()
    for k, v in ozh.items():
        assert pk[k] == pytest.approx(v, rel=1e-10, abs=1e-12), k
    assert (pk["n_dnej"], pk["vhodov"], pk["dnej_v_pozicii"], pk["bumag_s_vhodami"]) == (5, 4, 7, 2)
    assert pk["let"] == pytest.approx(L5)
    assert pk["prosadka_pct"] <= 0 and list(pk)[:6] == P.KLYUCHI
    assert pk["sharpe_ew"] != pytest.approx(pk["sharpe_ew_252"], rel=1e-6)  # √(n/L) ≠ √252


def test_t19_po_bumagam_ruchnoj_primer():
    """Показатели по бумагам: A — доходность Σnet/L, просадка −2 %, прибыльных 3 из 4 дней в позиции; C без строк — нули."""
    t = P.po_bumagam(_dni_primer(), OKNO5, ["A", "B", "C"])
    assert list(t.index) == ["A", "B", "C"]
    assert t.loc["A", "dohodnost_pct"] == pytest.approx(0.03 / L5 * 100)
    assert t.loc["A", "prosadka_pct"] == pytest.approx(-2.0)
    assert t.loc["B", "prosadka_pct"] == pytest.approx(-1.0)
    assert t.loc["A", "dolya_pribylnyh_dnej_pct"] == pytest.approx(75.0)
    assert t.loc["B", "dolya_pribylnyh_dnej_pct"] == pytest.approx(200 / 3)
    assert t.loc["C"].tolist() == [0.0] * 8 or (t.loc["C", ["dohodnost_pct", "prosadka_pct", "dolya_pribylnyh_dnej_pct", "vhodov"]] == 0).all()
    assert t.loc["A", "ekspoziciya_pct"] == pytest.approx(80.0) and t.loc["B", "ekspoziciya_pct"] == pytest.approx(60.0)
    assert (t["vhodov"].tolist(), t["dnej_v_pozicii"].tolist()) == ([2, 2, 0], [4, 3, 0])
    assert t.loc["A", "summa_net"] == pytest.approx(0.03)


def test_t19_pribylnyj_den_pri_nulevom_rezultate_ne_pribylnyj():
    """Ц5а (мутация M7 ревизора): день в позиции (eksp > 0) с net = 0 прибыльным не считается; день вне позиции (eksp = 0) — тоже не в счёт."""
    d = _stroki("D", DNI5, [0.0, 0.01, 0.0, -0.01, 0.0], [1.0, 1.0, 1.0, 1.0, 0.0], [1, 0, 0, 0, 0])
    # в позиции 4 дня: прибыльный один (0,01); нулевой результат и убыток — нет; пятый день вне позиции в знаменатель не входит
    assert P.po_bumagam(d, OKNO5, ["D"]).loc["D", "dolya_pribylnyh_dnej_pct"] == pytest.approx(25.0)
    assert P.pokazateli(d, _stavka(), OKNO5, ["D"])["dolya_pribylnyh_dnej_pct"] == pytest.approx(25.0)
    z = _stroki("Z", DNI5, [0.0] * 5, [1.0] * 5, [1, 0, 0, 0, 0])                      # в позиции весь период и ни рубля результата
    assert P.po_bumagam(z, OKNO5, ["Z"]).loc["Z", "dolya_pribylnyh_dnej_pct"] == 0.0


def test_t19_prosadka_pik_s_pervogo_dnya_okna():
    """Просадка как в печати: пик — с первого дня окна, не с нуля: убыток первого дня просадкой не считается."""
    d = _stroki("D", DNI5, [-0.03, 0.01, 0.0, -0.01, 0.02], [1, 1, 0, 1, 1], [1, 0, 0, 1, 0])
    # cum: −0,03 −0,02 −0,02 −0,03 −0,01; пик с первого дня: −0,03 −0,02 −0,02 −0,02 −0,01 → просадки 0 0 0 0,01 0
    assert P.po_bumagam(d, OKNO5, ["D"]).loc["D", "prosadka_pct"] == pytest.approx(-1.0)


def test_t19_okno_vklyuchitelno_i_bumagi_vne_spiska_ne_vhodyat():
    """Окно включительно с обоих концов; бумага вне списка в расчёт не входит; повтор (ticker, den) — отказ."""
    d = _dni_primer()
    pk = P.pokazateli(d, _stavka(), (DNI5[1], DNI5[3]), ["A", "B"])
    assert pk["n_dnej"] == 3  # дни 2, 3, 4 (у дня 4 есть строка A)
    pk2 = P.pokazateli(d, _stavka(), OKNO5, ["A"])
    assert pk2["dohodnost_pct"] == pytest.approx(0.03 / L5 * 100)
    with pytest.raises(Otkaz):
        P.po_bumagam(pd.concat([d, d.iloc[:1]], ignore_index=True), OKNO5, ["A", "B"])


def test_t19_pustoe_okno_ne_padaet():
    """Пустая лента: нулевых дней нет — Шарп NaN, число дней 0, исключения нет."""
    pk = P.pokazateli(_dni_primer().iloc[0:0], _stavka(), OKNO5, ["A", "B"])
    assert pk["n_dnej"] == 0 and np.isnan(pk["sharpe_ew"]) and pk["vhodov"] == 0


def test_t19_eksp_obrezana_edinicej():
    """e = min(1, Σeksp/N): день с переносом на всех бумагах больше 1 — доля свободных денег не уходит в минус."""
    a = _stroki("A", DNI5[:3], [0.0, 0.0, 0.0], [1.0, 1.5, 1.5], [0, 0, 0])
    rp = P.ryad_portfelya(a, _stavka(), (DNI5[0], DNI5[2]), ["A"])
    assert rp["e"].tolist() == [1.0, 1.0, 1.0]
    assert rp["total"].tolist() == pytest.approx([0.0, 0.0, 0.0])  # свободных денег нет: fdr = 0, доход 0


def test_t19_sverka_s_kodom_pechati():
    """Т1.9: 17 бумаг, дни с разрывами календаря: sharpe_ew_252 = l2_yadro.metrics(portfel_ravnye(...))["sharpe"] до 1e-10, пять средних —
    средние l2_yadro.stats_table с пересчётом шкалы (n/252)/L."""
    import a_obshchee as G
    import l2_yadro as Y
    rng = np.random.default_rng(20261206)
    dates = pd.bdate_range("2022-01-03", "2022-09-30")
    dates = dates[np.sort(rng.choice(len(dates), size=len(dates) - 12, replace=False))]  # 12 выпавших рабочих дней: разрывы календаря
    n = len(dates)
    tickers = ["T%02d" % i for i in range(17)]
    ps, mine = [], []
    for tk in tickers:
        seg = np.repeat(rng.choice([-1.0, 0.0, 1.0, 0.0], size=n), rng.integers(1, 7, size=n))[:n]
        pos = np.concatenate([[0.0], seg[1:]])
        gross = pos * rng.normal(0.0005, 0.01, n)
        dp = np.abs(np.diff(pos, prepend=0.0))
        ps.append(pd.DataFrame({"date": dates, "ticker": tk, "position": pos, "daily_gross_return": gross}))
        vh = ((pos != 0) & (np.concatenate([[0.0], pos[:-1]]) == 0)).astype(float)
        mine.append(_stroki(tk, dates, gross - dp * Y.COMM, np.abs(pos), vh))
    d, dni = pd.concat(ps, ignore_index=True), pd.concat(mine, ignore_index=True)
    kal = pd.date_range("2021-12-01", "2022-10-31", freq="D")
    rf = pd.Series(np.where(kal < pd.Timestamp("2022-05-01"), 0.085, 0.11), index=kal)
    okno = (dates[0], dates[-1])
    pk = P.pokazateli(dni, rf, okno, tickers)
    port = G.portfel_ravnye(d, rf, years=[2022])
    assert pk["sharpe_ew_252"] == pytest.approx(Y.metrics(port)["sharpe"], abs=1e-10, rel=1e-10)
    st = Y.stats_table(d)
    masshtab = (n / 252.0) / pk["let"]
    assert pk["dohodnost_pct"] == pytest.approx(st["ann_ret_pct"].mean() * masshtab, rel=1e-9)
    assert pk["sdelok_vhodov_v_god"] == pytest.approx(st["trades_yr"].mean() * masshtab, rel=1e-9)
    assert pk["ekspoziciya_pct"] == pytest.approx(st["exposure"].mean(), rel=1e-9)
    assert pk["prosadka_pct"] == pytest.approx(-st["max_dd_pct"].mean(), rel=1e-9)
    assert pk["dolya_pribylnyh_dnej_pct"] == pytest.approx(st["win_rate"].mean(), rel=1e-9)
    assert pk["sharpe_ew"] == pytest.approx(pk["sharpe_ew_252"] * sqrt(n / pk["let"]) / sqrt(252.0), rel=1e-12)


def _pok(strategiya, **izm):
    """Показатели ровно на цели (числа владельца) с заменами."""
    c = P.celi()[strategiya]
    p = {k: c[k] for k in P.KLYUCHI}
    p.update(izm)
    return p


def test_celi_chisla_vladeltsa():
    c = P.celi()
    assert c["S5"] == {"sharpe_ew": 1.28, "dohodnost_pct": 1.8, "ekspoziciya_pct": 1.1, "sdelok_vhodov_v_god": 0.74, "prosadka_pct": -1.9,
                       "dolya_pribylnyh_dnej_pct": 57.8}
    assert c["S6"]["sharpe_ew"] == 2.06 and c["S6"]["prosadka_pct"] == -4.7 and c["S6"]["sdelok_vhodov_v_god"] == 2.0


def test_t110_otstavaniya_granicy_i_prevyshenie():
    """Т1.10: превышение цели — отставание 0; просадка глубже цели — относительная; ровно цель — 0."""
    assert P.otstavaniya("S5", _pok("S5")) == {k: 0.0 for k in P.KLYUCHI_OTST}
    o = P.otstavaniya("S5", _pok("S5", sharpe_ew=2.56, dohodnost_pct=9.0, prosadka_pct=-0.5, dolya_pribylnyh_dnej_pct=99.0))
    assert o == {k: 0.0 for k in P.KLYUCHI_OTST}  # лучше цели — отставания нет (не модуль отклонения)
    o = P.otstavaniya("S5", _pok("S5", sharpe_ew=0.64, prosadka_pct=-3.8, dolya_pribylnyh_dnej_pct=40.46, dohodnost_pct=0.0))
    assert o["sharpe_ew"] == pytest.approx(0.5) and o["prosadka_pct"] == pytest.approx(1.0)
    assert o["dolya_pribylnyh_dnej_pct"] == pytest.approx(0.3) and o["dohodnost_pct"] == pytest.approx(1.0)
    assert set(o) == set(P.KLYUCHI_OTST)  # экспозиция и сделки в год — справочно, в меру не входят
    assert np.isnan(P.otstavaniya("S6", _pok("S6", sharpe_ew=float("nan")))["sharpe_ew"])


def test_t110_mera_i_mera_pary():
    assert P.mera("S5", _pok("S5")) == 0.0
    assert P.mera("S5", _pok("S5", sharpe_ew=0.64, prosadka_pct=-3.8)) == pytest.approx(1.0)  # наибольшее из четырёх
    assert P.mera_pary(_pok("S5", dohodnost_pct=1.44), _pok("S6", dolya_pribylnyh_dnej_pct=30.7)) == pytest.approx(0.5, abs=2e-3)
    assert np.isnan(P.mera("S6", _pok("S6", dohodnost_pct=float("nan"))))
    with pytest.raises(Otkaz):
        P.otstavaniya("S7", _pok("S5"))


def test_t110_planka_granicy():
    """Т1.10: мера ровно 0,20 — планка 3; Шарп ровно 0,5 — планка 0 (строго); ступени 4, 5, 6; −1 при Шарпе ≤ 0 или NaN."""
    p6 = _pok("S6")
    assert P.planka(_pok("S5", dohodnost_pct=1.8 * 0.8), p6) == 3
    assert P.planka(_pok("S5", dohodnost_pct=1.43), p6) == 2
    assert P.planka(_pok("S5", dohodnost_pct=1.8 * 0.9), p6) == 4
    assert P.planka(_pok("S5", dohodnost_pct=1.8 * 0.95), p6) == 5
    assert P.planka(_pok("S5"), p6) == 6
    assert P.planka(_pok("S5", dohodnost_pct=1.8 - 1e-9), p6) == 5  # мера не нуль — не шестая
    assert P.planka(_pok("S5", sharpe_ew=0.5), p6) == 0
    assert P.planka(_pok("S5", sharpe_ew=0.5000001), p6) == 1
    assert P.planka(_pok("S5", sharpe_ew=1.0), p6) == 1
    assert P.planka(_pok("S5", sharpe_ew=1.0000001), p6) == 2
    assert P.planka(_pok("S5"), _pok("S6", sharpe_ew=0.3)) == 0
    assert P.planka(_pok("S5", sharpe_ew=0.0), p6) == -1 and P.planka(_pok("S5", sharpe_ew=-0.1), p6) == -1
    assert P.planka(_pok("S5", sharpe_ew=float("nan")), p6) == -1


def _psr_ruchnoj(sr, t, sk, ku):
    """PSR против нуля через erf — независимо от statistics.NormalDist модуля."""
    x = sr * sqrt(t - 1) / sqrt(1 - sk * sr + (ku - 1) / 4 * sr ** 2)
    return 0.5 * (1 + erf(x / sqrt(2)))


def test_t111_dsr_odna_popytka_eto_psr():
    """Т1.11: N = 1 — SR0 = 0, DSR = PSR против нуля (ручное число 0,942625…, дневной Шарп 0,1, T = 251)."""
    v = P.dsr(0.1, 251, 0.0, 3.0, 1, float("nan"))
    assert v == pytest.approx(0.9426253291, abs=1e-9) and v == pytest.approx(_psr_ruchnoj(0.1, 251, 0.0, 3.0), abs=1e-12)
    assert P.dsr(0.08, 500, -0.5, 5.0, 1, 0.0) == pytest.approx(0.9596808039, abs=1e-9)  # асимметрия и эксцесс входят в знаменатель


def test_t111_dsr_rost_chisla_popytok_snizhaet():
    """Т1.11: при V = 0,0004 (σ дневных Шарпов 0,02): N = 10, 62, 136 — 0,8600, 0,7977, 0,7720; убывает по N."""
    v = [P.dsr(0.1, 251, 0.0, 3.0, n, 0.0004) for n in (1, 10, 62, 136)]
    assert v[1:] == pytest.approx([0.8600422587, 0.7977256196, 0.7719848294], abs=1e-9)
    assert v[0] > v[1] > v[2] > v[3]
    assert P.dsr(0.1, 251, 0.0, 3.0, 10, 0.0016) < v[1]  # больше разброс попыток — выше SR0 — ниже DSR


def test_t111_dsr_nan_usloviya():
    assert np.isnan(P.dsr(0.1, 29, 0.0, 3.0, 1, 0.0))  # меньше 30 дней
    assert np.isnan(P.dsr(0.1, 251, 0.0, 3.0, 5, float("nan")))  # разброс не определён при N > 1
    assert np.isnan(P.dsr(0.5, 251, 3.0, 3.0, 1, 0.0))  # знаменатель 1 − 1,5 + 0,125 < 0


def test_t111_chislo_popytok_vklyuchaet_prezhnie():
    """Т1.11: N = попытки Ц + прежние 62 (S5) / 74 (S6)."""
    assert P.chislo_popytok("S5", 3) == 65 and P.chislo_popytok("S6", 3) == 77 and P.chislo_popytok("S5", 0) == 62
    with pytest.raises(Otkaz):
        P.chislo_popytok("S7", 1)


def test_dolya_sovpavshih_znakov():
    """k из m: ноль и NaN — не совпал."""
    assert P.dolya_sovpavshih_znakov([(1.0, 2.0), (-1.0, -0.5), (0.0, 1.0), (0.5, -0.5), (float("nan"), 1.0), (0.0, 0.0)]) == (2, 6)
    assert P.dolya_sovpavshih_znakov([]) == (0, 0)


def test_t112_cal_posle_razryva_27_dnej():
    """Т1.12: после разрыва в 27 дней cal = 27, у первой даты окна 1; fdr считается за все дни разрыва."""
    dni = _stroki("A", [pd.Timestamp("2022-01-10"), pd.Timestamp("2022-02-06")], [0.0, 0.0], [0.0, 0.0], [0, 0])
    rp = P.ryad_portfelya(dni, _stavka(), (pd.Timestamp("2022-01-10"), pd.Timestamp("2022-02-06")), ["A"])
    assert rp["cal"].tolist() == [1.0, 27.0]
    assert rp["total"].tolist() == pytest.approx([0.07 / 365, 0.07 / 365 * 27])  # без позиции — только ставка на свободные деньги
    assert rp["excess"].tolist() == pytest.approx([0.0, 0.0])


def test_t112_stavka_ne_pokryvaet_otkaz():
    """Т1.12: ставки на дату окна нет — отказ, не заполнение назад."""
    s = _stavka(nachalo="2022-01-12")
    with pytest.raises(Otkaz):
        P.ryad_portfelya(_dni_primer(), s, OKNO5, ["A", "B"])
