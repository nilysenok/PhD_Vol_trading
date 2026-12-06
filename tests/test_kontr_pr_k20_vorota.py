"""K20, G3: ворота считают три среза одного расчёта (`osnovnoj`, `2022_2025`, `2026_01_02`) в календарной шкале. Синтетика во временных каталогах
(среда и фикстуры — из `test_kontr_pr_k19_vorota.py`); настоящие ворота, реестр и данные ≥ 2022 не читаются."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

import kontr_pr_sint as S
from test_kontr_pr_k19_vorota import BAZA, VID, sobytiya, sreda, zapusk, verify  # noqa: F401  (sreda — фикстура pytest)
from moex_volatility.kontr.pravila import krug, para, pokazateli, pokazateli_schet as ps, signaly, srezy, variant, vorota

T = pd.Timestamp
G_OSN, G_25, G_26 = (pokazateli.let_perioda(*srezy.GRANICY[s]) for s in srezy.SREZY)
ISP = ("zakrytie_t", "otkrytie_t1")


def tablica(s, suf=""):
    return pd.read_csv(s["out"] / f"VOROTA_{VID}{suf}.csv")


def stroka(t, srez, isp="zakrytie_t"):
    return t[(t["srez"] == srez) & (t["ispolnenie"] == isp)].iloc[0]


def ist():
    return signaly.Istochnik(lambda tf: S.bary_1d(3000, 5, start="2015-01-05"), lambda tf: S.indeks_1d(3000, start="2015-01-05"), sobytiya())


VARIANT = {}                                                                                      # вариант среды (заполняет фикстура v20)


def pryamo(div=True, per=ps.VOROTA):
    """Расчёт варианта напрямую, одним прогоном, в календарной шкале (независимо от сценария ворот)."""
    return ps.schitat_variant(ist(), dataclasses.replace(VARIANT["v"], dividendy=div), per, S.stavka_const, es=(0, 1), shkala="kalendarnaya")


@pytest.fixture
def v20(sreda):
    VARIANT["v"] = variant.zagruzit(sreda["var"] / f"{VID}.json")
    return sreda


def test_granicy_srezov_i_g():
    assert srezy.GRANICY["osnovnoj"] == (T("2022-01-01"), T("2026-02-03")) and srezy.GRANICY["2022_2025"] == (T("2022-01-01"), T("2025-12-31"))
    assert srezy.GRANICY["2026_01_02"] == (T("2026-01-01"), T("2026-02-03"))
    assert G_25 == 4.0 and G_OSN == pytest.approx(1495 / 365.25) and G_26 == pytest.approx(34 / 365.25)


def test_format_fajlov_srez_x_ispolnenie(v20):
    zapusk(v20)
    for suf in ("", "_bezdiv"):
        t = tablica(v20, suf)
        assert list(t.columns) == srezy.kolonki_vorot() and list(t["srez"]) == [s for s in srezy.SREZY for _ in ISP]
        assert list(t["ispolnenie"]) == list(ISP) * 3
        for s in ("osnovnoj", "2022_2025"):
            r = stroka(t, s)
            assert r[["mera", "planka", "malo_sdelok", "sdelok_vsego_S1"]].notna().all() and r[srezy.KOLONKI_OTREZKA].isna().all()
            assert r[[f"otst_{x}_{k}" for x in ("S1", "S2") for k in ("sharpe", "dohodnost", "prosadka", "pribylnyh")]].notna().all()
        r = stroka(t, "2026_01_02")
        assert r[srezy.PUSTO_V_2026].isna().all() and r[srezy.KOLONKI_OTREZKA].notna().all()      # мера и планка пустые; числа без пересчёта в год — есть
        assert r[[f"{s}_{k}" for s in ("S1", "S2") for k in krug.KL6]].notna().all()                # шесть показателей — есть
    tk = pd.read_csv(v20["out"] / f"VOROTA_{VID}_tikery.csv")
    assert set(tk["srez"]) == {"osnovnoj", "2022_2025"} and len(tk) == 2 * 2 * 2 * 17             # срез × исполнение × стратегия × бумага
    m = pd.read_csv(v20["out"] / f"VOROTA_{VID}_momenty.csv")
    assert set(m["srez"]) == {"osnovnoj", "2022_2025"} and set(m["let"].round(9)) == {round(G_OSN, 9), 4.0}
    g = pd.read_csv(v20["out"] / f"VOROTA_{VID}_gody.csv")
    assert sorted(set(g["god"])) == [2022, 2023, 2024, 2025, 2026]


def test_osnovnoj_srez_raven_odnomu_raschetu_v_kalendarnoj_shkale(v20):
    zapusk(v20)
    r = pryamo()
    t = tablica(v20)
    for e, isp in enumerate(ISP):
        x = stroka(t, "osnovnoj", isp)
        for s in ("S1", "S2"):
            for k in krug.KL6:
                assert x[f"{s}_{k}"] == pytest.approx(getattr(r[e], s).shest[k], rel=1e-8, abs=1e-12)


def test_summa_net_srezov_ravna_osnovnomu_i_sdelki_po_dnyu_vhoda(v20):
    zapusk(v20)
    r = pryamo()
    t = tablica(v20)
    for e, isp in enumerate(ISP):
        o, p, y = (stroka(t, s, isp) for s in srezy.SREZY)
        for s in ("S1", "S2"):
            # доходность % в год × G = сумма net·100 (среднее по бумагам): основной = 2022–2025 + янв.–фев. 2026
            assert o[f"{s}_dohodnost_pct"] * G_OSN == pytest.approx(p[f"{s}_dohodnost_pct"] * G_25 + y[f"otrezok_dohodnost_pct_{s}"], rel=1e-8)
            rs = getattr(r[e], s)
            ch = np.mean([x["net"].sum() for x in rs.ryady.values()]) * 100
            assert o[f"{s}_dohodnost_pct"] * G_OSN == pytest.approx(ch, rel=1e-8)
            # сделки — по дню входа: независимый счёт по датам входа основного расчёта
            dni = np.concatenate([rs.dni_vhoda[t_] for t_ in rs.bumagi])
            assert o[f"sdelok_vsego_{s}"] == len(dni) == p[f"sdelok_vsego_{s}"] + y[f"otrezok_sdelok_{s}"]
            assert y[f"otrezok_sdelok_{s}"] == int((dni >= np.datetime64("2026-01-01")).sum()) and p[f"sdelok_vsego_{s}"] == int((dni <= np.datetime64("2025-12-31")).sum())
        assert y["otrezok_dnej"] == len(r[e].S1.port.index[r[e].S1.port.index >= "2026-01-01"])
    assert stroka(t, "2026_01_02")["otrezok_sdelok_S1"] > 0                                         # в январе 2026 сделки есть: проверка не пустая


def test_sharpe_srezov_po_formule_shkaly(v20):
    zapusk(v20)
    r = pryamo()[0]
    t = tablica(v20)
    for srez, a, b, let in (("2022_2025", None, "2025-12-31", G_25), ("2026_01_02", "2026-01-01", None, G_26)):
        port = r.S1.port[(r.S1.port.index >= (a or "2000-01-01")) & (r.S1.port.index <= (b or "2100-01-01"))]
        ozh = port["excess_ret"].mean() * (len(port) / let) ** 0.5 / port["total_ret"].std(ddof=1)
        assert stroka(t, srez)["S1_sharpe_izbytochnyj"] == pytest.approx(ozh, rel=1e-9)


def pozitsiya_cherez_granitsu(r):
    """Есть бумага с позицией в последний день 2025 и в первый день 2026 (строки дневных рядов)."""
    for rs in (r.S1, r.S2):
        for ry in rs.ryady.values():
            d = pd.DatetimeIndex(ry["dni"])
            i = np.where(d <= "2025-12-31")[0][-1]
            if i + 1 < len(d) and ry["poz"][i] > 0 and ry["poz"][i + 1] > 0 and d[i + 1] >= T("2026-01-01"):
                return True
    return False


def nepreryvnyj_otvet(r):
    """Доходность за отрезок % янв.–фев. 2026 (S1) независимо: сумма net дней с 01.01.2026 основного (непрерывного) расчёта."""
    return float(np.mean([x["net"][pd.DatetimeIndex(x["dni"]) >= "2026-01-01"].sum() for x in r.S1.ryady.values()])) * 100


def bez_nasledstva(rs):
    """Копия RezStr, как если бы срез 2026 был отдельным прогоном с пустой позицией на 01.01.2026: net дней унаследованной позиции (с 01.01.2026
    до её закрытия) обнулён. Автомат отдельного прогона по всему ряду бумаги дал бы то же самое только при общем состоянии — его здесь нет."""
    ry = {}
    for t, x in rs.ryady.items():
        d = pd.DatetimeIndex(x["dni"])
        i0 = int(np.searchsorted(d, T("2026-01-01")))
        net = x["net"].copy()
        if 0 < i0 < len(d) and x["poz"][i0 - 1] > 0:
            j = i0
            while j < len(d) and x["poz"][j] > 0:
                j += 1
            net[i0:j] = 0.0
        ry[t] = {**x, "net": net}
    return dataclasses.replace(rs, ryady=ry)


def otvet_bez_nasledstva(r):
    return float(np.mean([x["net"][pd.DatetimeIndex(x["dni"]) >= "2026-01-01"].sum() for x in bez_nasledstva(r.S1).ryady.values()])) * 100


def test_pozitsiya_cherez_granitsu_goda_prodolzhaetsya(v20):
    zapusk(v20)
    r = pryamo()
    assert pozitsiya_cherez_granitsu(r[0])                                                         # предусловие: на границе есть открытая позиция
    y = stroka(tablica(v20), "2026_01_02")
    assert y["otrezok_dohodnost_pct_S1"] == pytest.approx(nepreryvnyj_otvet(r[0]), rel=1e-9)
    assert otvet_bez_nasledstva(r[0]) != pytest.approx(nepreryvnyj_otvet(r[0]), rel=1e-6)         # отдельный прогон с пустой позицией дал бы другое число


def test_mutant_srezy_otdelnye_progony_pojman(v20, monkeypatch):
    ish = srezy._srez_strategii

    def mutant(rs, a, b, let):                                                                      # мутант: срез 2026 — как отдельный прогон с пустой позицией
        return ish(bez_nasledstva(rs) if a == T("2026-01-01") else rs, a, b, let)
    monkeypatch.setattr(srezy, "_srez_strategii", mutant)
    zapusk(v20)
    y = stroka(tablica(v20), "2026_01_02")
    assert y["otrezok_dohodnost_pct_S1"] != pytest.approx(nepreryvnyj_otvet(pryamo()[0]), rel=1e-6)   # тест непрерывности такой мутант ловит
    assert y["otrezok_dohodnost_pct_S1"] == pytest.approx(otvet_bez_nasledstva(pryamo()[0]), rel=1e-9)


def test_shkala_vorot_vsegda_kalendarnaya_tikery_gody_v_god(v20):
    zapusk(v20)
    tg = pd.read_csv(v20["out"] / f"VOROTA_{VID}_tikery_gody.csv")
    r = pryamo()[0]
    ry = r.S1.ryady["SBER"]
    god = pd.DatetimeIndex(ry["dni"]).year.values
    for g, let in ((2023, 1.0), (2026, G_26)):
        x = tg[(tg["ispolnenie"] == "zakrytie_t") & (tg["strategiya"] == "S1") & (tg["tiker"] == "SBER") & (tg["god"] == g)].iloc[0]
        assert x["dohodnost_pct"] == pytest.approx(ry["net"][god == g].sum() * 100 / let, rel=1e-9)
    assert para.KOLONKI_MOMENTOV_V[-2:] == ["let", "srez"]
