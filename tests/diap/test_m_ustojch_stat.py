"""M7: годы, портфель без бумаги, бутстрап, исполнение на d+1, хвост — по известному ответу на синтетике; три мутации из задания
(делитель 17 вместо 16; сдвиг исполнения назад; бутстрап разными индексами) тестом ловятся."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))

import a_obshchee as A  # noqa: E402
import m_ustojch_stat as ST  # noqa: E402
import m_ustojch_varianty as V  # noqa: E402
import test_m_sintez as S  # noqa: E402

RF = 0.07
DNI = pd.bdate_range("2022-01-03", "2025-12-30")
COMM = 0.0005


def ryad_rf(nachalo="2021-06-01", konec="2026-02-03"):
    return pd.Series(RF, index=pd.date_range(nachalo, konec))


def sintez(tikery, dni=DNI, seed=5):
    """{бумага: (позиции, lr)}: позиции — ступеньки разной длины и знака, lr — случайные; на последнем баре lr = 0."""
    r = np.random.default_rng(seed)
    n, res = len(dni), {}
    for i, t in enumerate(tikery):
        pos = np.array([((k // (7 + 3 * i)) % (2 + i % 2)) % 2 * (1 if i % 2 == 0 else -1) for k in range(n)], dtype=float)
        lr = r.normal(0.0004, 0.012, n)
        lr[-1] = 0.0
        res[t] = (pos, lr)
    return res


def tablica(dannye, dni=DNI):
    return pd.concat([pd.DataFrame({"variant": "v", "strategy": "S5_PivotPoints", "ticker": t, "test_year": dni.year,
                                    "date": dni, "position": p, "daily_gross_return": p * lr})
                      for t, (p, lr) in dannye.items()], ignore_index=True)


def ozhidaemyj_sharpe(dannye, tikery, dni=DNI, god=None):
    """Независимый расчёт Шарпа портфеля равных весов по tikery (делитель len(tikery)), ставка RF; срез года — после расчёта."""
    net = [p * lr - COMM * np.abs(np.diff(p, prepend=0.0)) for p, lr in (dannye[t] for t in tikery)]
    ex = np.mean([np.abs(dannye[t][0]) for t in tikery], axis=0)
    ret = np.mean(net, axis=0)
    cal = np.ones(len(dni))
    cal[1:] = np.diff(dni.values).astype("timedelta64[D]").astype(int)
    rf_d = RF / 365.0
    total = ret + np.maximum(0.0, 1.0 - ex) * rf_d * cal - np.maximum(0.0, ex - 1.0) * (RF + 0.02) / 365.0
    excess = total - rf_d * cal
    m = np.ones(len(dni), dtype=bool) if god is None else (dni.year == god)
    return float(excess[m].mean() * np.sqrt(252) / total[m].std(ddof=1))


def test_m_ustojch_gody_izvestnyj_otvet():
    d = sintez(["A", "B"])
    rows = ST.stroki_godov(tablica(d), ryad_rf())
    assert [r["god"] for r in rows] == [2022, 2023, 2024, 2025]
    for r in rows:
        assert r["sharpe_ew"] == pytest.approx(ozhidaemyj_sharpe(d, ["A", "B"], god=r["god"]), abs=1e-9)
        ozh = sum(int((p[i] != 0) and (p[i - 1] == 0)) for p, _ in d.values() for i in range(1, len(DNI)) if DNI[i].year == r["god"])
        assert r["vhodov_v_godu"] == ozh
        assert r["dnej"] == int((DNI.year == r["god"]).sum())
    assert sum(r["vhodov_v_godu"] for r in rows) == sum(int(((p[1:] != 0) & (p[:-1] == 0)).sum()) for p, _ in d.values())


def _proverka_bez_bumagi():
    d = sintez(["A", "B", "C"])
    rows = ST.stroki_bez_bumagi(tablica(d), ryad_rf())
    por = [r for r in rows if r["tip"] == "bumaga"]
    assert [r["bez_bumagi"] for r in por] == ["A", "B", "C"] and all(r["bumag_v_portfele"] == 2 for r in por)
    for r in por:
        ost = [t for t in "ABC" if t != r["bez_bumagi"]]
        assert r["sharpe_ew"] == pytest.approx(ozhidaemyj_sharpe(d, ost), abs=1e-9)  # делитель 2, не 3
    sv = rows[-1]
    sh = [r["sharpe_ew"] for r in por]
    assert sv["tip"] == "svodka" and sv["sharpe_min"] == min(sh) and sv["sharpe_max"] == max(sh)
    assert sv["vyshe_nulya"] == sum(x > 0 for x in sh) and sv["iz"] == 3


def test_m_ustojch_bez_bumagi_izvestnyj_otvet_delitel_chislo_ostavshihsya():
    _proverka_bez_bumagi()


def test_m_ustojch_myutaciya_delitel_vseh_bumag_lovitsya(monkeypatch):
    """Подложенная ошибка: бумага «убрана» обнулением (портфель делится на все бумаги, 17 вместо 16)."""
    def oshibochnyj(d, rf, bumaga, goda):
        d2 = d.copy()
        m = d2["ticker"] == bumaga
        d2.loc[m, ["position", "daily_gross_return"]] = 0.0
        return A.portfel_ravnye(d2, rf, goda)

    _proverka_bez_bumagi()
    monkeypatch.setattr(ST, "portfel_bez", oshibochnyj)
    with pytest.raises(AssertionError):
        _proverka_bez_bumagi()


def test_m_ustojch_sdvinut_pozicii_izvestnyj_otvet():
    assert list(ST.sdvinut_pozicii(np.array([1, 1, 0, -1], dtype=np.int8))) == [0, 1, 1, 0]
    assert ST.sdvinut_pozicii(np.array([], dtype=np.int8)).size == 0


def _kesh_dlya_ispolneniya():
    c = {"A": S.ceny(11), "B": S.ceny(12)}
    kesh = S.kesh_iz_cen(c)
    itog = {t: (data_i0(kesh, t), S.pozicii_igr(c[t])[3][data_i0(kesh, t):]) for t in c}
    return kesh, itog


def data_i0(kesh, t):
    return int(np.searchsorted(kesh.daty(t), np.datetime64("2022-01-03")))


def _proverka_ispolneniya():
    kesh, itog = _kesh_dlya_ispolneniya()
    vid = V.Vid(kesh, "2025-12-30")
    tab = V.tablica(vid, ST.itog_d_plyus_1(itog), "S5")
    for t, (i0, p) in itog.items():
        i1 = vid.dlina(t)
        pos_d1 = np.concatenate([[0], p[:-1]])[:i1 - i0]
        g = tab[tab["ticker"] == t].sort_values("date")
        assert np.array_equal(g["position"].values, pos_d1)  # позиция[t] = позиция[t−1]
        assert np.allclose(g["daily_gross_return"].values, pos_d1 * kesh.lr(t)[i0:i1], atol=1e-8)
        # причинность: позиция бара t не зависит от позиций баров ≥ t
        p2 = p.copy()
        p2[400:] = -p2[400:]
        assert np.array_equal(ST.sdvinut_pozicii(p2)[:401], ST.sdvinut_pozicii(p)[:401])


def test_m_ustojch_ispolnenie_d_plyus_1_izvestnyj_otvet():
    _proverka_ispolneniya()


def test_m_ustojch_myutaciya_sdvig_ispolneniya_nazad_lovitsya(monkeypatch):
    """Подложенная ошибка: позиция[t] := позиция[t+1] (заглядывание вперёд) вместо позиция[t−1]."""
    _proverka_ispolneniya()
    monkeypatch.setattr(ST, "sdvinut_pozicii", lambda p: np.concatenate([np.asarray(p)[1:], np.zeros(1, dtype=np.asarray(p).dtype)]))
    with pytest.raises(AssertionError):
        _proverka_ispolneniya()


def test_m_ustojch_butstrap_stacionarnyj_dlina_bloka_i_cikl():
    rng = np.random.default_rng(3)
    n = 1000
    dlinnyj = ST.indeksy_stacionarnye(rng, n, 50, 1e12)
    assert np.all((dlinnyj[:, 1:] - dlinnyj[:, :-1]) % n == 1)  # один блок по кругу
    idx = ST.indeksy_stacionarnye(np.random.default_rng(4), n, 2000, 10)
    novyh = (((idx[:, 1:] - idx[:, :-1]) % n) != 1).sum() + idx.shape[0]  # блоков всего (с первым)
    assert n * idx.shape[0] / novyh == pytest.approx(10.0, rel=0.05)
    assert idx.min() >= 0 and idx.max() < n


def _proverka_odnih_indeksov():
    r = np.random.default_rng(9)
    total = r.normal(0.0003, 0.01, 300)
    rf_d = 0.0002
    excess = total - rf_d
    idx = ST.indeksy_prostye(np.random.default_rng(1), 300, 6)
    sh = ST.sharpe_po_indeksam(excess, total, idx)
    for k in range(6):  # избыточная и полная доходность — по одним и тем же дням повтора
        ozh = (total[idx[k]].mean() - rf_d) * np.sqrt(252) / total[idx[k]].std(ddof=1)
        assert sh[k] == pytest.approx(ozh, abs=1e-12)
    ex2 = ST.butstrap(excess, total, "prostoj", 400)
    assert ex2.shape == (400,) and np.array_equal(ex2, ST.butstrap(excess, total, "prostoj", 400))  # зерно фиксировано


def test_m_ustojch_butstrap_izvestnyj_otvet_odni_indeksy():
    _proverka_odnih_indeksov()


def test_m_ustojch_myutaciya_butstrap_raznye_indeksy_lovitsya(monkeypatch):
    """Подложенная ошибка: избыточная доходность пересэмплируется другими индексами, чем полная."""
    iskhodnaya = ST.sharpe_po_indeksam

    def oshibochnaya(excess, total, idx):
        e, t = excess[idx[::-1]], total[idx]  # индексы другого повтора (перестановка в строке не меняла бы среднего)
        s = t.std(axis=1, ddof=1)
        return e.mean(axis=1) * np.sqrt(252) / s

    _proverka_odnih_indeksov()
    monkeypatch.setattr(ST, "sharpe_po_indeksam", oshibochnaya)
    with pytest.raises(AssertionError):
        _proverka_odnih_indeksov()
    monkeypatch.setattr(ST, "sharpe_po_indeksam", iskhodnaya)


def test_m_ustojch_butstrap_znak_i_zerno():
    total = np.abs(np.random.default_rng(2).normal(0, 0.01, 200)) + 0.001
    assert (ST.butstrap(total, total, "stacionarnyj", 300) > 0).all()  # все дни выше нуля — доля повторов выше нуля = 1
    assert (ST.butstrap(-total, total, "prostoj", 300) < 0).all()
    a = ST.butstrap(total - 0.005, total, "stacionarnyj", 300)
    assert np.array_equal(a, ST.butstrap(total - 0.005, total, "stacionarnyj", 300))
    assert not np.array_equal(a, ST.butstrap(total - 0.005, total, "stacionarnyj", 300, zerno=ST.ZERNO + 1))


def test_m_ustojch_butstrap_stroki_polya():
    d = sintez(["A", "B"])
    rows = ST.stroki_butstrap(tablica(d), ryad_rf(), povtorov=500)
    assert [r["metod"] for r in rows] == ["stacionarnyj", "prostoj"] and all(r["zerno"] == ST.ZERNO for r in rows)
    for r in rows:
        assert r["sharpe_ishodnyj"] == pytest.approx(ozhidaemyj_sharpe(d, ["A", "B"]), abs=1e-9)
        assert r["sharpe_p05"] <= r["sharpe_mediana"] <= r["sharpe_p95"] and 0.0 <= r["dolya_vyshe_nulya"] <= 1.0


def test_m_ustojch_hvost_izvestnyj_otvet():
    dni = pd.bdate_range("2025-12-01", "2026-02-03")
    n = len(dni)
    r = np.random.default_rng(8)
    lr = {t: r.normal(0, 0.01, n) for t in "AB"}
    for t in lr:
        lr[t][-1] = 0.0
    posA = np.ones(n)
    posB = np.zeros(n)
    posB[(dni >= "2026-01-12") & (dni <= "2026-01-16")] = 1.0
    d = tablica({"A": (posA, lr["A"]), "B": (posB, lr["B"])}, dni)
    h = ST.hvost(d)
    t = dni >= "2026-01-05"
    ozh = (lr["A"][t].sum() + lr["B"][t].dot(posB[t]) - COMM) / 2 * 100  # вход B на 12.01: комиссия за одну сторону входа и за выход
    ozh -= COMM / 2 * 100  # выход B 19.01 — вторая сторона
    assert h["sessij"] == int(t.sum()) == 22 and h["vhodov"] == 1 and h["dnej_v_pozicii"] == int(t.sum()) + 5
    assert h["bumag_torgovalo"] == 2 and h["dohodnost_torgovaya_pct"] == pytest.approx(ozh, abs=1e-9)
    assert h["data_nachala"] == "2026-01-05" and h["data_konca"] == "2026-02-03" and h["pometka"] == ST.PRIMETKA_HVOST
    assert "sharpe" not in " ".join(h)  # Шарп за отрезок не выводится


def test_m_ustojch_hvost_bez_pozicij_dayot_nol():
    dni = pd.bdate_range("2025-12-01", "2026-02-03")
    z = np.zeros(len(dni))
    h = ST.hvost(tablica({"A": (z, z), "B": (z, z)}, dni))
    assert h["dohodnost_torgovaya_pct"] == 0.0 and h["vhodov"] == 0 and h["bumag_torgovalo"] == 0
