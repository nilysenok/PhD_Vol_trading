"""K20, G1 и G2: шкала «в год» по календарным годам (`PRAVILA_2.md`, дополнение 06.12.2026 16:00, п. 2) и ключ `shkala` карточки круга.
Синтетика; сеть и настоящие данные не нужны. Известный ответ пересчитан руками, мутант «деление на 252 при ключе календарной шкалы» ловится."""
import dataclasses
import json
import statistics

import numpy as np
import pandas as pd
import pytest

import kontr_pr_sint as S
import test_kontr_pr_k19_krug as K
from moex_volatility.kontr import metriki
from moex_volatility.kontr.pravila import krug, para, pokazateli, pokazateli_schet as ps, variant

T = pd.Timestamp


def test_let_perioda_izvestnyj_otvet():
    assert pokazateli.let_perioda("2022-01-01", "2025-12-31") == 4.0                       # 1461 день / 365,25 — ровно 4
    assert pokazateli.let_perioda("2023-01-01", "2023-12-31") == 1.0 and pokazateli.let_perioda("2024-01-01", "2024-12-31") == 1.0   # полный год — 1 (в т. ч. високосный)
    assert pokazateli.let_perioda("2015-03-27", "2015-12-31") == pytest.approx(280 / 365.25, rel=1e-15)
    assert pokazateli.let_perioda("2026-01-01", "2026-02-03") == pytest.approx(34 / 365.25, rel=1e-15)
    assert pokazateli.let_perioda("2022-01-01", "2026-02-03") == pytest.approx(1495 / 365.25, rel=1e-15) and 4.093 < 1495 / 365.25 < 4.094
    assert pokazateli.let_perioda("2015-03-27", "2021-12-31") == pytest.approx(6.768, abs=5e-4)
    assert pokazateli.let_perioda("2015-03-27", "2018-12-31") + 0 == pytest.approx(1376 / 365.25, rel=1e-15)
    with pytest.raises(ValueError):
        pokazateli.let_perioda("2022-02-01", "2022-01-01")


def test_metriki_bumagi_kalendarnaya_shkala_izvestnyj_otvet_i_umolchanie_prezhnee():
    pos = np.array([0, 1, 1, 0, 1, 0, 0, 1, 1, 0], dtype=float)
    net = np.array([0.0, 0.01, -0.005, 0.0, 0.01, 0.0, 0.0, 0.01, -0.005, 0.0])
    m = metriki.metriki_bumagi(pos, net, let=4.0)
    assert m["dohodnost_pct"] == pytest.approx(0.02 / 4.0 * 100)                       # сумма net 0,02 за 4 года: 0,5 % в год
    assert m["sdelok_v_god"] == pytest.approx(3 / 4.0)                                 # входов 3
    sd = statistics.stdev(net)
    assert m["sharpe_torg"] == pytest.approx(statistics.mean(net) * (10 / 4.0) ** 0.5 / sd)    # mean·√(T/G)/std, T = 10 дней
    assert (m["prosadka_pct"], m["pribylnyh_pct"], m["ekspoziciya_pct"]) == (pytest.approx(0.5), pytest.approx(60.0), pytest.approx(50.0))
    p = metriki.metriki_bumagi(pos, net)                                               # без шкалы — прежнее деление на 252, числа прежние
    assert p["dohodnost_pct"] == pytest.approx(0.02 / (10 / 252) * 100) and p["sharpe_torg"] == pytest.approx(statistics.mean(net) * 252 ** 0.5 / sd)
    assert p["sdelok_v_god"] == pytest.approx(3 / (10 / 252))


def test_pokazateli_portfelya_sharpe_s_shkaloj():
    idx = pd.bdate_range("2022-01-03", periods=8)
    ex = np.array([0.01, -0.01, 0.02, 0.0, 0.01, -0.02, 0.0, 0.01])
    port = pd.DataFrame({"excess_ret": ex, "total_ret": ex + 0.0001, "trading_ret": ex, "ekspoziciya": 0.5}, index=idx)
    ozh = ex.mean() * (8 / 2.0) ** 0.5 / statistics.stdev(ex + 0.0001)
    assert metriki.pokazateli_portfelya(port, 2.0)["sharpe_izbytochnyj"] == pytest.approx(ozh, rel=1e-12)
    assert metriki.pokazateli_portfelya(port)["sharpe_izbytochnyj"] == pytest.approx(ex.mean() * 252 ** 0.5 / statistics.stdev(ex + 0.0001), rel=1e-12)


def test_po_godam_god_rovno_edinitse_i_chastichnye_gody():
    idx = pd.bdate_range("2015-03-27", "2016-02-03")                                    # 2015 — с 27.03, 2016 — по 03.02
    rng = np.random.default_rng(1)
    ex = rng.normal(0, 0.01, len(idx))
    port = pd.DataFrame({"excess_ret": ex, "total_ret": ex, "trading_ret": ex, "ekspoziciya": 0.5}, index=idx)
    kal = (T("2015-03-27"), T("2016-02-03"))
    g = pokazateli.po_godam(port, kal)
    for god, let in ((2015, 280 / 365.25), (2016, 34 / 365.25)):
        x = ex[idx.year == god]
        assert g[god] == pytest.approx(x.mean() * (len(x) / let) ** 0.5 / x.std(ddof=1), rel=1e-12)
    pol = pokazateli.po_godam(port.loc["2015"].copy(), (T("2015-01-01"), T("2015-12-31")))     # полный год — G = 1 (не 365/365,25)
    x = ex[idx.year == 2015]
    assert pol[2015] == pytest.approx(x.mean() * len(x) ** 0.5 / x.std(ddof=1), rel=1e-12)


# --- круг ----------------------------------------------------------------------------------------------------------------------------------

def schitat(tmp_path, nazvanie, shkala=None, opr=para.OPREDELENIE):
    kat = tmp_path / f"var_{nazvanie}"
    K.kartochki(kat, opr)
    kart = json.loads((kat / "KARTOCHKA_0.json").read_text(encoding="utf-8"))
    if shkala is not None:
        kart["shkala"] = shkala
    (kat / "KARTOCHKA_0.json").write_text(json.dumps(kart), encoding="utf-8")
    out = tmp_path / nazvanie
    krug.schitat_kartochku(0, kat, out, ist=K.istochnik(), stavka_fn=S.stavka_const, log=lambda *_: None)
    return out, kat


G_RAZR = pokazateli.let_perioda("2015-03-27", "2021-12-31")


def dnej_ryada(tmp_path):
    """Число дней ряда показателей варианта p1 на синтетике (одно у обеих стратегий и всех бумаг: все рабочие дни)."""
    kat = tmp_path / "var_dnej"
    K.kartochki(kat)
    v = dataclasses.replace(variant.zagruzit(kat / "p1.json"), dividendy=True)
    r = ps.schitat_variant(K.istochnik(), v, ps.RAZRABOTKA, S.stavka_const, es=(0,))[0]
    assert len(r.S1.port) == len(r.S2.port)
    return len(r.S1.port)


def proverka_shkaly(out252, outcal, n):
    """True, если файлы круга в календарной шкале связаны со шкалой 252 известными множителями (n — число дней ряда)."""
    a, b = pd.read_csv(out252 / "KRUG_0.csv"), pd.read_csv(outcal / "KRUG_0.csv")
    ta, tb = pd.read_csv(out252 / "KRUG_0_tikery.csv"), pd.read_csv(outcal / "KRUG_0_tikery.csv")
    ok = True
    mnozh = (n / 252) / G_RAZR                                                          # год по 252 → год по календарю: n/252 против G
    for s in ("S1", "S2"):
        ok &= bool(np.allclose(b[f"{s}_dohodnost_pct"], a[f"{s}_dohodnost_pct"] * mnozh, rtol=1e-8))
        ok &= bool(np.allclose(b[f"{s}_sdelok_v_god"], a[f"{s}_sdelok_v_god"] * mnozh, rtol=1e-8))
        ok &= bool(np.allclose(b[f"{s}_sharpe_izbytochnyj"], a[f"{s}_sharpe_izbytochnyj"] * mnozh ** 0.5, rtol=1e-8))
        for k in ("prosadka_pct", "pribylnyh_pct", "ekspoziciya_pct"):
            ok &= bool(np.allclose(b[f"{s}_{k}"], a[f"{s}_{k}"], rtol=1e-10))           # просадка, доля прибыльных, экспозиция — без шкалы
    ok &= bool(np.allclose(tb["dohodnost_pct"], ta["dohodnost_pct"] * mnozh, rtol=1e-8))
    return ok


def test_krug_s_klyuchom_shkala_izvestnyj_otvet(tmp_path):
    out252, _ = schitat(tmp_path, "s252")
    outcal, _ = schitat(tmp_path, "cal", "kalendarnaya")
    assert proverka_shkaly(out252, outcal, dnej_ryada(tmp_path))
    assert (out252 / "KRUG_0.csv").read_bytes() != (outcal / "KRUG_0.csv").read_bytes()
    assert sorted(p.name for p in out252.iterdir()) == sorted(p.name for p in outcal.iterdir())             # состав файлов тот же


def test_krug_momenty_s_klyuchom_stolbec_let_i_sharpe_dnevnoj_bez_shkaly(tmp_path):
    out, kat = schitat(tmp_path, "cal", "kalendarnaya")
    m = pd.read_csv(out / "KRUG_0_momenty.csv")
    assert list(m.columns) == para.KOLONKI_MOMENTOV_K and np.allclose(m["let"], G_RAZR, rtol=1e-12)
    v = dataclasses.replace(variant.zagruzit(kat / "p1.json"), dividendy=True)
    r = ps.schitat_variant(K.istochnik(), v, ps.RAZRABOTKA, S.stavka_const, shkala="kalendarnaya")[1]
    s = m[(m["variant"] == "p1") & (m["ispolnenie"] == "otkrytie_t1") & (m["strategiya"] == "S2") & (m["opredelenie"] == "s_dividendami")].iloc[0]
    assert s["sharpe_dnevnoj"] == pytest.approx(r.S2.port["excess_ret"].mean() / r.S2.port["total_ret"].std(ddof=1), rel=1e-9)
    assert s["sharpe_dnevnoj"] != pytest.approx(r.S2.shest["sharpe_izbytochnyj"] / 252 ** 0.5, rel=1e-3)      # не «годовой / √252»: годовой уже по календарной шкале
    bez, _ = schitat(tmp_path, "bez")                                                   # без ключа — прежние столбцы `_momenty`
    assert list(pd.read_csv(bez / "KRUG_0_momenty.csv").columns) == para.KOLONKI_MOMENTOV


def test_krug_poloviny_i_gody_v_kalendarnoj_shkale(tmp_path):
    out252, _ = schitat(tmp_path, "s252")
    outcal, _ = schitat(tmp_path, "cal", "kalendarnaya")
    p, q = pd.read_csv(out252 / "KRUG_0_poloviny.csv"), pd.read_csv(outcal / "KRUG_0_poloviny.csv")
    assert list(p["period"]) == list(q["period"]) and list(p["dnej"]) == list(q["dnej"])           # отбор дней и подписи прежние
    g1, g2 = pokazateli.let_perioda("2015-03-27", "2018-12-31"), pokazateli.let_perioda("2019-01-01", "2021-12-31")
    for (_, a), (_, b) in zip(p.iterrows(), q.iterrows()):
        let = {"p1": g1, "p2": g2}.get(a["period"][:2], G_RAZR)
        assert b["sharpe_izbytochnyj"] == pytest.approx(a["sharpe_izbytochnyj"] * ((a["dnej"] / let) / 252) ** 0.5, abs=1e-5)       # файлы пишутся с 6 знаками
    ga, gb = pd.read_csv(out252 / "KRUG_0_gody.csv"), pd.read_csv(outcal / "KRUG_0_gody.csv")
    assert list(ga["god"]) == list(gb["god"]) and not np.allclose(ga["sharpe_izbytochnyj"], gb["sharpe_izbytochnyj"])


def test_krug_neizvestnoe_znachenie_shkaly_oshibka_do_scheta(tmp_path):
    kat = tmp_path / "v"
    K.kartochki(kat)
    kart = json.loads((kat / "KARTOCHKA_0.json").read_text(encoding="utf-8"))
    for znachenie in ("252", "godovaya", None):
        (kat / "KARTOCHKA_0.json").write_text(json.dumps({**kart, "shkala": znachenie}), encoding="utf-8")
        with pytest.raises(ValueError, match="shkala"):
            krug.schitat_kartochku(0, kat, tmp_path / "o", ist=K.istochnik(), stavka_fn=S.stavka_const, log=lambda *_: None)
        assert not (tmp_path / "o").exists()


def test_mutant_delenie_na_252_pri_klyuche_pojman(tmp_path, monkeypatch):
    out252, _ = schitat(tmp_path, "s252")
    outcal, _ = schitat(tmp_path, "cal", "kalendarnaya")
    n = dnej_ryada(tmp_path)
    assert proverka_shkaly(out252, outcal, n)
    ish = ps.schitat_variant
    monkeypatch.setattr(ps, "schitat_variant", lambda *a, **k: ish(*a, **{**k, "shkala": "252"}))      # мутант: ключ принят, а делится на 252
    mut, _ = schitat(tmp_path, "mut", "kalendarnaya")
    assert not proverka_shkaly(out252, mut, n)
