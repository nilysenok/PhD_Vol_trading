"""L6: корреляция, разбивка по годам, нулевая волатильность, справочные строки, таблица по тикерам, параметры, запись CSV.

Известные ответы посчитаны руками (комментарии у данных); ряд REF — как в test_l6_tablicy: 10 дней, комиссия 0,0005.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import l6_a_tablicy as A  # noqa: E402
import l6_param as P  # noqa: E402
import l6_raschet as R  # noqa: E402
import l6_sverka as S  # noqa: E402
import l6_tabl as T  # noqa: E402

Y = R.Y
C = Y.COMM
RET = np.array([0.01, 0.02, -0.01, 0.03, -0.02, 0.01, -0.02, 0.01, 0.02, -0.01])
POS = np.array([0, 1, 1, 0, 0, -1, -1, -1, 0, 0], float)
RF365 = pd.Series(0.365, index=pd.date_range("2023-11-01", "2024-03-31"))  # 36,5 % годовых: 0,001 в день
RF0 = pd.Series(0.0, index=RF365.index)


def mk(pos=POS, tk="AAA", start="2023-12-25", ret=RET):
    pos = np.asarray(pos, float)
    return pd.DataFrame({"date": pd.bdate_range(start, periods=len(pos)), "ticker": tk, "position": pos,
                         "daily_gross_return": pos * np.asarray(ret, float)})


def net(pos):
    pos = np.asarray(pos, float)
    return pos * RET - np.abs(np.diff(pos, prepend=0.0)) * C


# ── корреляция S5–S6 ──────────────────────────────────────────────────────────────────
def test_l6_korrelyaciya_izvestnyj_otvet():
    p6 = [1, 1, 0, 0, -1, -1, 0, 1, 1, 0]
    c = R.korrelyaciya(mk(POS), mk(p6), RF0)
    assert c["portfolio_return"] == pytest.approx(np.corrcoef(net(POS), net(p6))[0, 1], abs=1e-12)
    assert R.korrelyaciya(mk(POS), mk(POS), RF0)["portfolio_return"] == pytest.approx(1.0, abs=1e-12)
    # торговая корреляция (ключ портфеля) от ставки не зависит; корреляция «со ставкой» — другое число
    c3 = R.korrelyaciya(mk(POS), mk(p6), RF365)
    assert c3["portfolio_return"] == pytest.approx(c["portfolio_return"], abs=1e-12)
    assert c3["portfolio_total"] != pytest.approx(c3["portfolio_return"], abs=1e-6)


# ── разбивка по годам ─────────────────────────────────────────────────────────────────────
# 25.12–29.12.2023 (5 дней) и 01.01–05.01.2024 (5 дней): чистая доходность [0,.0195,−.01,−.0005,0 | −.0105,.02,−.01,−.0005,0]
# торговая: 2023 → +0,0090, 2024 → −0,0010 (в %: 0,9 и −0,1); fdr при 36,5 %: (1−|поз|)·0,001·дней: 2023 — 3 дня ×0,001, 2024 — 2 дня
# (01.01 после пятницы, но позиция 1 → 0) → полная: 2023 1,2 %, 2024 0,1 %; экспозиция 40 % и 60 %
def test_l6_po_godam_izvestnyj_otvet():
    r = {x["god"]: x for x in R.po_godam("S5", mk(), RF365, years=[2023, 2024])}
    assert r[2023]["dnej"] == r[2024]["dnej"] == 5
    assert r[2023]["dohodnost_torgovaya_pct"] == pytest.approx(0.9, abs=1e-9) and r[2024]["dohodnost_torgovaya_pct"] == pytest.approx(-0.1, abs=1e-9)
    assert r[2023]["dohodnost_polnaya_pct"] == pytest.approx(1.2, abs=1e-9) and r[2024]["dohodnost_polnaya_pct"] == pytest.approx(0.1, abs=1e-9)
    assert r[2023]["ekspoziciya_pct"] == pytest.approx(40.0) and r[2024]["ekspoziciya_pct"] == pytest.approx(60.0)
    assert r[2023]["sdelok_otrezkov_goda"] == r[2024]["sdelok_otrezkov_goda"] == 1


def test_l6_po_godam_sharpe_srez_ryada_za_ves_period():
    """Шарп года = срез года из ряда всего периода: комиссия на границе года учтена, ряд не пересобирается по году."""
    d = mk()
    r = {x["god"]: x for x in R.po_godam("S6", d, RF365, years=[2023, 2024])}
    ew = R.portfel_ravnye(d, RF365)  # L10: «равные веса» = W1_EW (на одной бумаге совпадает со stage5, число прежнее)
    for y in (2023, 2024):
        assert r[y]["sharpe_ravnye_vesa"] == pytest.approx(Y.metrics(ew[ew.index.year == y])["sharpe"], abs=1e-12)
    god24 = R.portfel_ravnye(d[d["date"].dt.year == 2024], RF365)  # пересборка на строках года: комиссия 01.01 теряется
    assert Y.metrics(god24)["sharpe"] != pytest.approx(r[2024]["sharpe_ravnye_vesa"], abs=1e-6)


def test_l6_sdelki_po_godam_vhody_i_otrezki():
    d = mk([1, 1, -1, -1, 0, 1, 0, 0, 0, 0])  # 2023: лонг с первого бара (не вход из нуля) и разворот; 2024: вход 01.01
    otr, vh = R.sdelok_po_godam(d)
    assert otr == {2023: 2, 2024: 1} and vh == {2024: 1}


# ── нулевая волатильность в обучающем окне ─────────────────────────────────────────────────────
def test_l6_nulevaya_vol_schitaet_bumagi_bez_pozicij():
    dt = pd.bdate_range("2023-11-01", "2024-01-10")  # до 2024 — 43 дня обучения
    rng = np.random.RandomState(5)
    a = pd.DataFrame({"date": dt, "ticker": "AAA", "position": np.where(rng.rand(len(dt)) > 0.5, 1.0, -1.0)})
    a["daily_gross_return"] = a["position"] * rng.normal(0, 0.01, len(dt))
    z = pd.DataFrame({"date": dt, "ticker": "BBB", "position": 0.0, "daily_gross_return": 0.0})
    nv = R.nulevaya_vol(pd.concat([a, z]), years=[2023, 2024])
    assert nv == {2023: None, 2024: 1}  # 2023: окна нет; 2024: одна из двух бумаг не торговала
    assert R.nulevaya_vol(pd.concat([a, z.assign(ticker="CCC"), z]), years=[2024]) == {2024: 2}


def test_l6_plosky_portfel_pomechen():
    """Все бумаги с весом без позиций → Шарп схемы печати 0 по построению: в таблице пометка, не число-оценка."""
    dt = pd.bdate_range("2023-01-02", "2024-02-29")
    rng = np.random.RandomState(9)
    a = pd.DataFrame({"date": dt[dt < "2024-01-01"], "ticker": "AAA", "position": 0.0, "daily_gross_return": 0.0})
    b = pd.DataFrame({"date": dt, "ticker": "BBB", "position": np.where(rng.rand(len(dt)) > 0.5, 1.0, -1.0)})
    b["daily_gross_return"] = b["position"] * rng.normal(0, 0.01, len(dt))
    rf = pd.Series(0.365, index=pd.date_range("2022-12-01", "2024-03-31"))  # со ставкой excess ≈ 0 при весе ~0 на торгующей бумаге
    r = {x["god"]: x for x in R.po_godam("S5", pd.concat([a, b]), rf, years=[2023, 2024])}
    assert r[2024]["bumag_s_nulevoj_vol_v_obuchenii"] == 1
    assert abs(r[2024]["sharpe_skhema_pechati"]) < 1e-3 and "плоский портфель" in r[2024]["pometka"]
    assert r[2023]["pometka"] == ""


# ── схема печати: S6 — W1_EW (пропуск = 0, делитель 17), не равные веса stage5 ──────────────────────────
def test_l6_skhema_pechati_s6_propusk_nol():
    a = mk(np.ones(10), "AAA", start="2024-01-01", ret=np.full(10, 0.01))
    b = mk(np.ones(7), "BBB", start="2024-01-04", ret=np.full(7, 0.01))  # BBB появляется с 4-го дня
    d = pd.concat([a, b], ignore_index=True)
    ew = Y.portfolio_ew(d, RF0)  # stage5: среднее по бумагам со строкой на дату
    pech = R.portfel_pechat("S6", d, RF0, years=[2024])
    assert ew.iloc[1]["portfolio_return"] == pytest.approx(0.01) and pech.iloc[1]["portfolio_return"] == pytest.approx(0.005)
    assert R.portfel_pechat("S6", d, RF0, years=[2024]).iloc[5]["portfolio_return"] == pytest.approx(0.01)  # обе бумаги на месте


# ── справочные строки ──────────────────────────────────────────────────────────────────────────────────
def test_l6_spravochnye_bez_bumagi_dve_bazy():
    d = pd.concat([mk([0, 1, 0, 0, -1, -1, 0, 1, 0, 0], "AAA", start="2024-01-01"), mk(POS, "BBB", start="2024-01-01")], ignore_index=True)
    rf = pd.Series(0.365, index=pd.date_range("2023-12-01", "2024-03-31"))
    dd = {p: {"S5": d, "S6": d} for p in ("P1", "P2")}
    sp = S.spravochnye(dd, rf, rf)
    solo = R.metriki_bumagi(d[d["ticker"] == "BBB"], rf).iloc[0]["sharpe_stavka"]  # портфель из одной бумаги BBB
    for per in ("P1", "P2"):
        for skhema in (S.EW, S.W2):
            s = sp[(sp.tip == "bez_bumagi") & (sp.period == per) & (sp.strategiya == "S5") & (sp.skhema == skhema) & (sp.isklyucheno == "AAA")]
            assert len(s) == 1 and s.iloc[0]["sharpe_stavka"] == pytest.approx(solo, abs=1e-12)
            base = float(s.iloc[0]["bazovyj_sharpe_stavka"])
            assert s.iloc[0]["delta"] == pytest.approx(s.iloc[0]["sharpe_stavka"] - base, abs=1e-12)
    b = sp[(sp.tip == "baza_skhema_pechati") & (sp.period == "P1")]
    assert list(b.strategiya) == ["S5"] and b.iloc[0]["sharpe_stavka"] == pytest.approx(Y.metrics(R.portfel_pechat("S5", d, rf, Y.OOS_YEARS))["sharpe"])
    assert not ((sp.strategiya == "S6") & (sp.skhema == S.W2)).any()  # у S6 без бумаги — только равные веса, как в L6


# ── таблица по тикерам ────────────────────────────────────────────────────────────────────────────────────
def _par(strategiya, bumaga, god, tip="atr"):
    r = {"strategiya": strategiya, "bumaga": bumaga, "god_testa": god, "chislo_konfiguracij": 10, "sig_filter_set": 3.0,
         "rm_rm_type": tip, "rm_max_hold": 5.0, "rm_tp_mult": 0.3, "rm_sl_mult": 0.75, "sig_pivot_period": "monthly",
         "sig_pivot_type": "classic", "rm_tp_target": np.nan, "rm_sl_target": np.nan, "sig_vwap_window": np.nan,
         "sig_dev_mult": np.nan, "sig_dir_bias": np.nan, "rm_sl_dev": np.nan}
    return r


def test_l6_po_tikeram_stolbcy_i_pometki():
    d = pd.concat([mk(POS, "BBB", start="2024-01-01"), mk(np.zeros(10), "CCC", start="2024-01-01")], ignore_index=True)
    t = R.metriki_bumagi(d, RF365)
    par = pd.DataFrame([_par(s, tk, g) for s in ("S5", "S6") for tk in ("BBB", "CCC") for g in (2024, 2026)])
    out = T.po_tikeram({"S5": (None, t, None), "S6": (None, t, None)}, "P1", par)
    assert "sdelok_za_period" not in out.columns and {"sdelok_vhodov", "sdelok_otrezkov"} <= set(out.columns)
    b, c = out[(out.strategiya == "S5") & (out.bumaga == "BBB")].iloc[0], out[(out.strategiya == "S5") & (out.bumaga == "CCC")].iloc[0]
    assert b["prosadka_pct"] == pytest.approx(-2.1) and b["sdelok_vhodov"] == 2 and b["sdelok_otrezkov"] == 2
    assert b["dnej_v_pozicii"] == 5 and b["pometka"] == T.POMETKA_MALO  # L12a: 5 дней в позиции < 10 — помечено, значение осталось
    assert b["sharpe_torgovyj"] == pytest.approx(1.1568490973502976) and b["sharpe_stavka"] == pytest.approx(0.1451087203140073)
    assert np.isnan(c["sharpe_torgovyj"]) and np.isnan(c["sharpe_stavka"]) and c["pometka"] == "нет позиций" and c["prosadka_pct"] == 0.0
    assert "2024: 10 конф." in b["parametry_po_godam"] and "2026" not in b["parametry_po_godam"]  # П1 — без хвоста 2026
    p2 = T.po_tikeram({"S5": (None, t, None), "S6": (None, t, None)}, "P2", par)
    assert "2026: 10 конф." in p2.iloc[0]["parametry_po_godam"]
    assert (out["prosadka_pct"] <= 0).all() and out["parametry_po_godam"].ne("").all()


def test_l6_parametry_kratko():
    s5 = P.kratko(pd.Series(_par("S5", "AAA", 2024)))
    assert s5 == "2024: 10 конф.; pivot monthly classic, фильтры 3; atr tp 0.3 sl 0.75; hold 5"
    r = _par("S5", "AAA", 2023, "pivot") | {"rm_tp_target": "half_to_next", "rm_sl_target": "next_level"}
    assert "pivot tp half_to_next sl next_level" in P.kratko(pd.Series(r))
    v = _par("S6", "AAA", 2025, "vwap") | {"sig_vwap_window": 60.0, "sig_dev_mult": 2.0, "sig_dir_bias": "ON", "rm_sl_dev": 1.5}
    assert P.kratko(pd.Series(v)) == "2025: 10 конф.; VWAP-окно 60, dev 2.0, bias ON, фильтры 3; vwap sl_dev 1.5; hold 5"


def test_l6_parametry_v0_sovpadaet_s_l4():
    cfg = '[[{"filter_set": 3}, {"max_hold": 5}, {"min_hold": 0}]]'
    a = pd.DataFrame({"strategy": ["S5"] * 2, "ticker": ["AAA", "BBB"], "test_year": [2024, 2025], "parametry_json": [cfg, cfg]})
    b = a.assign(variant="V0")
    assert P.sverit_parametry(a, b)[0] == []
    b2 = b.copy()
    b2.loc[0, "parametry_json"] = cfg.replace("5", "8")
    assert P.sverit_parametry(a, b2)[0]  # расхождение состава — ошибка сверки
    assert P.sverit_parametry(a, b.iloc[:1])[0]  # у V0 не хватает ключа — ошибка сверки


def test_l6_chislo_strok_170_i_68():
    ok = {"parametry": pd.DataFrame({"x": range(170)}), "po_tikeram": pd.DataFrame({"parametry_po_godam": ["a"] * 68})}
    assert A.sverit_chislo_strok(ok) == []
    assert A.sverit_chislo_strok({**ok, "parametry": ok["parametry"].iloc[:136]})  # старые 136 строк
    assert A.sverit_chislo_strok({**ok, "po_tikeram": pd.DataFrame({"parametry_po_godam": [""] * 68})})  # без параметров


# ── запись CSV: без экспоненты, 6 знаков (L10; было 4 — отчёт округлял второй раз и ошибался в последней цифре) ────────
def test_l6_tekst_okruglyaet_do_6_znakov_bez_eksponenty():
    t = A.tekst(pd.DataFrame({"a": [9.26028e-08, 1.23456789, 3.0, 2.2194649], "b": ["x", "y", "z", "w"], "n": [1, 2, 3, 4]}))
    assert "e-" not in t and t.splitlines()[1] == "0.0,x,1" and t.splitlines()[2] == "1.234568,y,2"
    assert t.splitlines()[4] == "2.219465,w,4"  # не 2,2195 (4 знака): последняя цифра для округления в отчёте сохранена
