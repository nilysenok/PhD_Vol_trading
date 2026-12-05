"""M8c: вклад отдельных сделок (ch3_chisla № 1) — известный ответ на синтетике и три мутации исходного кода: разворот не делит сделку,
крупнейшая — по модулю дохода, «обнулить сделку» не обнуляет. Контрольные случаи: доход всего ≤ 0, нет сделок."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))

import l2_sdelki as L  # noqa: E402
import m_ustojch_sdelki as SDL  # noqa: E402
import test_m_ustojch_myutacii as MU  # noqa: E402
import test_m_ustojch_stat as TS  # noqa: E402

DNI, COMM = TS.DNI, TS.COMM
GODA = [2022, 2023, 2024, 2025]


def dannye(sdvig=0):
    """A: длинная 100–104 (lr 0,004) и без паузы короткая 105–107 (lr +0,01, то есть −1 % за бар); B: длинная 300–309 (lr 0,0025);
    C без позиций. Доходы после комиссии 0,05 % за сторону (разворот: по одной стороне каждой сделке): A-длинная +0,019,
    A-короткая −0,031, B +0,024; всего +0,012."""
    r = np.random.default_rng(3)
    lr = {t: r.normal(0, 0.01, len(DNI)) for t in "ABC"}
    pos = {t: np.zeros(len(DNI)) for t in "ABC"}
    pos["A"][100:105], pos["A"][105:108], pos["B"][300:310] = 1.0, -1.0, 1.0
    lr["A"][100:105], lr["A"][105:108], lr["B"][300:310] = 0.004, 0.01, 0.0025
    return {t: (pos[t], lr[t]) for t in "ABC"}


def bez_sdelok(d, *spisok):
    """Копия данных, где позиции на барах указанных сделок (бумага, первый бар, последний бар включительно) обнулены."""
    d2 = {t: (p.copy(), lr) for t, (p, lr) in d.items()}
    for t, a, b in spisok:
        d2[t][0][a:b + 1] = 0.0
    return d2


def _proverka_sdelok(SDL_):
    d = dannye()
    tab = TS.tablica(d)
    r = SDL_.stroka_sdelok(tab, TS.ryad_rf(), GODA)
    assert r["sdelok"] == 3  # разворот делит отрезок: длинная и короткая — две сделки
    assert r["vhodov"] == 2  # входы из нуля (разворот входом не считается)
    assert r["bumag_torgovalo"] == 2
    assert r["dohod_vsego_pct"] == pytest.approx(0.012 / 3 * 100.0, abs=1e-9)
    assert r["dolya_dohoda_krupnejshej_sdelki"] == pytest.approx(0.024 / 0.012, abs=1e-9)  # крупнейшая — B (+0,024), не A-короткая (−0,031)
    assert r["krupnejshaya_sdelka"] == f"B, {DNI[300].date()} — {DNI[309].date()}, длинная, +2,40 %"
    assert r["dohod_krupnejshej_pct"] == pytest.approx(0.024 / 3 * 100.0, abs=1e-9)
    assert r["dolya_pribylnyh_sdelok"] == pytest.approx(2 / 3)
    assert r["pometka"] == ""
    base = TS.ozhidaemyj_sharpe(d, list("ABC"))
    bez1, bez2 = TS.ozhidaemyj_sharpe(bez_sdelok(d, ("B", 300, 309)), list("ABC")), \
        TS.ozhidaemyj_sharpe(bez_sdelok(d, ("B", 300, 309), ("A", 100, 104)), list("ABC"))
    assert r["sharpe_bez_krupnejshej_sdelki"] == pytest.approx(bez1, abs=1e-9)
    assert r["sharpe_bez_dvuh_krupnejshih"] == pytest.approx(bez2, abs=1e-9)  # второй по доходу — A-длинная (+0,019)
    assert len({round(base, 6), round(bez1, 6), round(bez2, 6)}) == 3  # три разных числа: проверка не пустая


def test_m_ustojch_sdelki_izvestnyj_otvet():
    _proverka_sdelok(SDL)


def test_m_ustojch_sdelki_summa_dohodov_ravna_chistoj_dohodnosti_bumag():
    tab = TS.tablica(dannye())
    tr = SDL.sdelki(tab.sort_values(["ticker", "date"]).reset_index(drop=True))
    ozh = sum((p * lr - COMM * np.abs(np.diff(p, prepend=0.0))).sum() for p, lr in dannye().values())
    assert tr["rezultat"].sum() == pytest.approx(ozh, abs=1e-12)


def test_m_ustojch_myutaciya_razvorot_ne_delit_sdelku_lovitsya(monkeypatch):
    mut = MU.mutant(L, "flip = np.sign(cur) != np.sign(prev)", "flip = (cur != 0) != (prev != 0)")
    monkeypatch.setattr(SDL, "L", mut)
    with pytest.raises(AssertionError):
        _proverka_sdelok(SDL)


def test_m_ustojch_myutaciya_krupnejshaya_po_modulyu_lovitsya():
    MU.lovitsya(_proverka_sdelok, SDL, 'tr.sort_values(["rezultat", "trade_id"], ascending=[False, True], kind="stable")',
                'tr.assign(m=tr["rezultat"].abs()).sort_values(["m", "trade_id"], ascending=[False, True], kind="stable")')


def test_m_ustojch_myutaciya_obnulenie_sdelki_ne_obnulyaet_lovitsya():
    MU.lovitsya(_proverka_sdelok, SDL, 'd2.loc[m, ["position", "daily_gross_return"]] = 0.0', "pass")


def test_m_ustojch_sdelki_dohod_vsego_ne_plyus_dolya_ne_opredelena():
    d = dannye()
    d["B"][0][300:310] = 0.0  # остаётся A: +0,019 − 0,031 < 0
    r = SDL.stroka_sdelok(TS.tablica(d), TS.ryad_rf(), GODA)
    assert r["dohod_vsego_pct"] < 0 and np.isnan(r["dolya_dohoda_krupnejshej_sdelki"]) and r["pometka"] == SDL.POMETKA_NE_PLYUS
    assert r["krupnejshaya_sdelka"].startswith("A, ") and r["dolya_pribylnyh_sdelok"] == pytest.approx(0.5)
    assert r["bumag_torgovalo"] == 1 and r["sdelok"] == 2


def test_m_ustojch_sdelki_nulevoj_dohod_vsego_dolya_ne_opredelena():
    d = {t: (np.zeros(len(DNI)), np.zeros(len(DNI))) for t in "AB"}
    d["A"][0][50:60] = 1.0  # доход = −0,001 (две стороны комиссии), lr = 0
    r = SDL.stroka_sdelok(TS.tablica(d), TS.ryad_rf(), GODA)
    assert r["dohod_vsego_pct"] == pytest.approx(-0.001 / 2 * 100.0, abs=1e-9) and np.isnan(r["dolya_dohoda_krupnejshej_sdelki"])


def test_m_ustojch_sdelki_net_sdelok():
    z = np.zeros(len(DNI))
    r = SDL.stroka_sdelok(TS.tablica({"A": (z, z), "B": (z, z)}), TS.ryad_rf(), GODA)
    assert r["sdelok"] == 0 and r["vhodov"] == 0 and r["bumag_torgovalo"] == 0 and r["krupnejshaya_sdelka"] == ""
    assert r["dohod_vsego_pct"] == 0.0 and np.isnan(r["sharpe_bez_krupnejshej_sdelki"]) and r["pometka"] == SDL.POMETKA_NET_SDELOK


def test_m_ustojch_sdelki_odna_sdelka_bez_dvuh_net():
    d = {t: (np.zeros(len(DNI)), np.zeros(len(DNI))) for t in "AB"}
    d["A"][0][50:60] = 1.0
    d["A"][1][50:60] = 0.01
    r = SDL.stroka_sdelok(TS.tablica(d), TS.ryad_rf(), GODA)
    assert r["sdelok"] == 1 and np.isnan(r["sharpe_bez_dvuh_krupnejshih"]) and not np.isnan(r["sharpe_bez_krupnejshej_sdelki"])
    assert r["dolya_dohoda_krupnejshej_sdelki"] == pytest.approx(1.0)


def test_m_ustojch_sdelki_zadayut_poryadok_stolbcov():
    r = SDL.stroka_sdelok(TS.tablica(dannye()), TS.ryad_rf(), GODA)
    assert list(r)[:8] == ["vhodov", "bumag_torgovalo", "dohod_vsego_pct", "dolya_dohoda_krupnejshej_sdelki", "krupnejshaya_sdelka",
                           "sharpe_bez_krupnejshej_sdelki", "sharpe_bez_dvuh_krupnejshih", "dolya_pribylnyh_sdelok"]
