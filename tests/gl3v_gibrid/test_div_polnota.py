"""Z21: у части проверенных дивидендных событий нет флага гэпа в панели — причина воспроизведена, правило сверено независимым пересчётом.

Причина: набор событий панели — «строгий набор Д8» (`t4k1.events.load(strict=True)`): из `godna_korr` = 1 убираются события, у которых второй источник — только агрегаторы
(7 событий 2018–2020 годов), плюс `godna_korr` = 0 (TATN 2023, VTBR 2021, HYDR 2022); сборка панели дефекта не имеет.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import div_polnyj_tabl as D, rasshir_kalendar as KL, rasshir_sostoyanie as S
from models_v2.gl3v.t4c5 import events as EV
from models_v2.gl3v.t4k1 import events as E0
from models_v2.gl3v.t4k1s import events as K1S

ADMIN = "https://investfuture.ru/a ; https://smart-lab.ru/q/AAA/dividend/"
NEZAV = "https://www.interfax.ru/business/1"
DANNYE = (D.PANEL / "PANEL_R7_full_h1.parquet").exists() and (S.XB / "period2/matrica_234_period2.parquet").exists()
nuzhny_dannye = pytest.mark.skipif(not DANNYE, reason="нет панели R7 или матрицы period2 в этой копии")
SEM = {("HYDR", "2018-07-07"), ("HYDR", "2020-10-10"), ("IRAO", "2018-06-01"), ("LSRG", "2018-07-10"), ("MTSS", "2018-10-09"), ("OGKB", "2018-07-10"), ("RTKM", "2018-07-08")}


def _nabor(tmp_path, strict: bool) -> pd.DataFrame:
    """Минимальный свод: A — второй источник только агрегаторы (godna = godna_korr = 1), B — независимый источник, C — оба первичных типа."""
    svod = pd.DataFrame([("AAA", "2018-07-10", 78.0, "2018-05-28", 1, "", 1), ("BBB", "2018-07-10", 5.0, "2018-05-28", 1, "", 1), ("CCC", "2018-07-10", 3.0, "2018-05-28", 1, "", 1)],
                        columns=["ticker", "record_date", "dps_rub", "announce_pit", "godna", "prichina", "godna_korr"])
    svod.to_csv(tmp_path / "svod.csv", index=False)
    (tmp_path / "corp.csv").write_text("ticker,date,kind,status\n")
    rows = [dict(ticker="AAA", record_date="2018-07-10", dps_rub="78", tip_istochnika="vtoroy", source2_url=ADMIN),
            dict(ticker="BBB", record_date="2018-07-10", dps_rub="5", tip_istochnika="vtoroy_nezavisimyy", source2_url=NEZAV),
            dict(ticker="CCC", record_date="2018-07-10", dps_rub="3", tip_istochnika="pervichnoe", source2_url=ADMIN)]
    return E0.load(strict, path=tmp_path / "svod.csv", chitat=lambda: rows, corp=tmp_path / "corp.csv")


def test_prichina_agregatory_otsekayut_godnoe_sobytie(tmp_path):
    """Минимальный пример: событие с godna = godna_korr = 1 пропадает из слоя только из-за правила «второй источник — только агрегаторы»."""
    assert sorted(_nabor(tmp_path, True)["ticker"]) == ["BBB", "CCC"]
    assert sorted(_nabor(tmp_path, False)["ticker"]) == ["AAA", "BBB", "CCC"]


def test_net_flaga_gap_tp_iz_za_nabora(tmp_path):
    """Тот же пример через сборку дивидендных столбцов гибрида: у AAA в день перед гэпом флага нет при строгом наборе и есть — при полном."""
    cal = pd.bdate_range("2018-07-02", "2018-07-13").to_numpy("datetime64[ns]")
    p = pd.DataFrame({"ticker": "AAA", "date": pd.DatetimeIndex(cal[:-1]), "tp": pd.DatetimeIndex(cal[1:])})
    close = pd.DataFrame({"ticker": "AAA", "date": pd.DatetimeIndex(cal), "close": 1000.0})
    for strict, flag in ((True, 0), (False, 1)):
        ev = EV.with_gap(K1S.with_approval(_nabor(tmp_path, strict)), cal)
        out = KL.dividendy(p, ev[ev["ticker"] == "AAA"], close)
        assert out["gap_tp"].sum() == flag


@nuzhny_dannye
def test_nabor_sem_sobytij_mutaciya(monkeypatch):
    """Набор панели = все `godna_korr` = 1 минус ровно 7 названных событий; мутация (фильтр агрегаторов выключен) возвращает их в набор — тест на неё падает."""
    korr = pd.read_csv(EV.SVOD, parse_dates=["record_date"]).query("godna_korr == 1")
    full = {(t, str(r.date())) for t, r in zip(korr["ticker"], korr["record_date"])}
    got = {(t, str(r.date())) for t, r in zip(*[E0.load(True)[c] for c in ("ticker", "record_date")])}
    assert full - got == SEM
    monkeypatch.setattr(E0, "strict_set", lambda ev, agg: ev)
    mut = {(t, str(r.date())) for t, r in zip(*[E0.load(True)[c] for c in ("ticker", "record_date")])}
    assert full - mut != SEM


@pytest.fixture(scope="module")
def mir():
    hist = S.istoriya()
    cal = np.sort(hist["date"].unique())
    return hist, cal, hist.set_index(["ticker", "date"])["close"]


@nuzhny_dannye
@pytest.mark.parametrize("period,h", [("full", 1), ("full", 5), ("full", 22), ("Y2026", 1), ("Y2026", 5)])
def test_panel_ravna_pravilu(mir, period, h):
    """Все строки и столбцы `div_s_*`, `div_m_*` панели совпадают (1e-12) с независимым пересчётом по правилу словаря: дефекта сборки нет."""
    hist, cal, close = mir
    p = D.panel(period, h)
    assert D.chislo_rashozhdenij(p, EV.with_gap(K1S.load(True, True), cal), EV.with_gap(K1S.load(True, False), cal), close) == 0


@nuzhny_dannye
def test_pereschet_lovit_sdvig_gap(mir):
    """Мутация: дата гэпа сдвинута на сессию — пересчёт расходится с панелью (тест на панель чувствителен)."""
    hist, cal, close = mir
    ev_s, ev_m = (EV.with_gap(K1S.load(True, a), cal) for a in (True, False))
    nxt = pd.DatetimeIndex(cal)
    bad = ev_s.assign(gap=nxt[nxt.searchsorted(ev_s["gap"]) + 1])
    assert D.chislo_rashozhdenij(D.panel("full", 1), bad, ev_m, close) > 0


@nuzhny_dannye
def test_tablica_vse_prichiny_obyasneny():
    """В 2017–2025 без флага h1 — только названные: 7 событий строгого набора, HYDR 2022, TATN 2023, VTBR 2021, GAZP (нет в истории); необъяснённых нет."""
    tab, god, _ = D.sobrat()
    assert len(tab) == 247 and (tab["prichina"] != "NEOBJASNENO").all()
    bez = tab[(tab["h1_s"] != 1) & (tab["prichina"] != "vne_panelej")]
    assert {(t, str(r)) for t, r in zip(bez["ticker"], bez["record_date"]) if bez.loc[(bez.ticker == t) & (bez.record_date == r), "godna_korr"].iloc[0] == 1} == SEM | {("GAZP", "2022-10-11")}
    for t, r in (("TATN", "2023-07-11"), ("VTBR", "2021-07-15")):
        x = tab[(tab["ticker"] == t) & (tab["record_date"].astype(str) == r)].iloc[0]
        assert x["godna_korr"] == 0 and x["prichina"] == "godna_korr0:reestr_ne_sovpal" and x["h1_s"] == 0
    assert god.set_index("god").loc[2017:2025, "panel_h1_strok_gap_tp"].tolist() == [25, 19, 27, 24, 24, 12, 18, 20, 17]


def _kal():
    return pd.bdate_range("2018-06-01", "2018-07-31").difference(pd.DatetimeIndex(["2018-06-12"])).to_numpy("datetime64[ns]")


@pytest.mark.parametrize("record,gap", [("2018-07-11", "2018-07-10"), ("2018-07-07", "2018-07-05"), ("2018-06-12", "2018-06-08"), ("2018-06-13", "2018-06-11")])
def test_gap_t2_budni_vyhodnoj_prazdnik(record, gap):
    """Известный ответ T+2 (расчёт через сессии): реестр в среду → гэп во вторник; в субботу → в четверг; в праздник 12.06 → в пятницу 08.06; после праздника (13.06) → в понедельник 11.06."""
    assert EV.gap_date(pd.Timestamp(record), _kal()) == pd.Timestamp(gap)


def test_gap_t1_posle_2023():
    """T+1 (реестр после перехода): день гэпа — сам день реестра (ex-дата = дата реестра)."""
    cal = pd.bdate_range("2023-08-01", "2023-08-31").to_numpy("datetime64[ns]")
    assert EV.gap_date(pd.Timestamp("2023-08-09"), cal) == pd.Timestamp("2023-08-09")


def _sobytiya(*dps_gap_ann):
    return pd.DataFrame([("AAA", d, pd.Timestamp(g), pd.Timestamp(a)) for d, g, a in dps_gap_ann], columns=["ticker", "dps", "gap", "announce_pit"])


def _kadr(n=8, h=5):
    d = pd.bdate_range("2018-07-02", periods=n + h)
    return (pd.DataFrame({"ticker": "AAA", "date": d[:-h], "tp": d[h:]}), pd.DataFrame({"ticker": "AAA", "date": d, "close": 100.0}))


def test_dve_vyplaty_v_okne_i_vyplata_bolshe_ceny():
    """Две выплаты в окне — g по сумме; выплата ≥ цены — флаг окна есть, g = NaN, g² = 0 (как в K1)."""
    p, close = _kadr()
    o = KL.dividendy(p, _sobytiya((2.0, "2018-07-09", "2018-06-01"), (3.0, "2018-07-10", "2018-06-01")), close)
    r = o[p["date"] == "2018-07-06"].iloc[0]
    assert r["okno"] == 1 and r["g"] == pytest.approx(np.log(1 - 5.0 / 100.0), abs=1e-12) and r["g2"] == pytest.approx(r["g"] ** 2)
    big = KL.dividendy(p, _sobytiya((150.0, "2018-07-09", "2018-06-01")), close)
    r = big[p["date"] == "2018-07-06"].iloc[0]
    assert r["okno"] == 1 and np.isnan(r["g"]) and r["g2"] == 0


def test_utechka_sobytiya_posle_d_ne_menyayut_flagi_do_d():
    """Подмена событий, известных позже D, не меняет строки с date ≤ D; событие, объявленное позже d, на d флага не даёт."""
    p, close = _kadr()
    D0 = pd.Timestamp("2018-07-05")
    a = KL.dividendy(p, _sobytiya((2.0, "2018-07-10", "2018-07-01"), (9.0, "2018-07-12", "2018-07-06")), close)
    b = KL.dividendy(p, _sobytiya((2.0, "2018-07-10", "2018-07-01"), (1.0, "2018-07-13", "2018-07-20")), close)
    m = (p["date"] <= D0).to_numpy()
    pd.testing.assert_frame_equal(a[m], b[m])
    assert a[p["date"] == "2018-07-05"]["okno"].iloc[0] == 1 and a[p["date"] == "2018-07-05"]["g"].iloc[0] == pytest.approx(np.log(0.98))
