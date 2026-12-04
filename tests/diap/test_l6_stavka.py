"""L10: ставка периода 2 (отрезки, «ставка хвоста как в конце 2025»), причины расхождений периода 2 из данных, допуск ±5 %,
определения «сделок в год» и «доли прибыльных» с двумя столбцами «даёт напечатанное», отказ без выхода L7.

Известные ответы посчитаны руками (комментарии у данных).
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import l6_a_tablicy as A  # noqa: E402
import l6_param as P  # noqa: E402
import l6_prichiny as Pr  # noqa: E402
import l6_raschet as R  # noqa: E402
import l6_stavka as V  # noqa: E402
import l6_tabl as T  # noqa: E402

Y = R.Y


def _ryad(*kuski):
    """kuski: (с, по, ставка) — дневной ряд долей годовых."""
    return pd.concat([pd.Series(v, index=pd.date_range(a, b)) for a, b, v in kuski])


# ── ряд ставки ───────────────────────────────────────────────────────────────────────────────────────
def test_l6_rf_kak_2025_menyaet_tolko_hvost_i_beret_stavku_30_12():
    rf = _ryad(("2025-12-27", "2025-12-30", 0.21), ("2025-12-31", "2026-01-09", 0.16))
    alt = V.rf_kak_2025(rf)
    assert (alt[alt.index <= "2025-12-30"] == 0.21).all()
    assert (alt[alt.index > "2025-12-30"] == 0.21).all()  # 31.12 уже хвост (16 %), берётся ставка 30.12 (21 %), не 31.12
    assert (rf[rf.index > "2025-12-30"] == 0.16).all()  # исходный ряд не изменён


def test_l6_tablica_stavki_otrezki_i_istochnik():
    rf = _ryad(("2022-01-03", "2022-01-04", 0.085), ("2022-01-05", "2022-01-06", 0.085), ("2022-01-07", "2022-01-09", 0.10))
    t = V.tablica_stavki(rf, None, pd.Timestamp("2022-01-04"))
    # одна и та же ставка 8,5 % режется на границе источника: ряд печати до 04.01, календарь с 05.01
    assert t[["data_nachala", "data_konca", "stavka_pct_godovyh", "chislo_dat"]].values.tolist() == [
        ["2022-01-03", "2022-01-04", 8.5, 2], ["2022-01-05", "2022-01-06", 8.5, 2], ["2022-01-07", "2022-01-09", 10.0, 3]]
    assert t["istochnik"].tolist() == [V.S_PECHAT, V.S_KALENDAR, V.S_KALENDAR]
    f = V.tablica_stavki(rf, "/x/stavka_vladelca.csv")
    assert len(f) == 2 and all("stavka_vladelca.csv" in s for s in f["istochnik"])  # --stavka: источник — файл


def _pozicii_hvosta():
    """AAA и BBB: 24.12.2025–09.01.2026 (хвост — 8 дат после 30.12.2025: 31.12, 01.01, 02.01, 05–09.01); AAA лонг весь срок."""
    dt = pd.bdate_range("2025-12-24", "2026-01-09")
    a = pd.DataFrame({"date": dt, "ticker": "AAA", "position": 1.0, "daily_gross_return": 0.001})
    b = a.assign(ticker="BBB", position=0.0, daily_gross_return=0.0)
    return pd.concat([a, b], ignore_index=True)


def test_l6_stroki_hvosta_stavka_hvosta_i_kak_2025():
    d = _pozicii_hvosta()
    dd = {"P1": {"S5": d, "S6": d}, "P2": {"S5": d, "S6": d}}
    rf = _ryad(("2025-12-01", "2025-12-30", 0.21), ("2025-12-31", "2026-02-03", 0.16))
    alt = rf.copy()
    alt[alt.index > "2025-12-30"] = 0.21
    rows = pd.DataFrame(V.stroki_hvosta(dd, rf))
    s = lambda tip, st, sk: rows[(rows.tip == tip) & (rows.strategiya == st) & (rows.skhema == sk)].iloc[0]  # noqa: E731
    k25 = s("p2_stavka_hvosta_kak_2025", "S6", V.EW)
    assert k25["sharpe_stavka"] == pytest.approx(Y.metrics(R.portfel_ravnye(d, alt))["sharpe"], abs=1e-12)
    assert k25["bazovyj_sharpe_stavka"] == pytest.approx(Y.metrics(R.portfel_ravnye(d, rf))["sharpe"], abs=1e-12)
    assert k25["delta"] == pytest.approx(k25["sharpe_stavka"] - k25["bazovyj_sharpe_stavka"], abs=1e-12) and k25["delta"] != 0
    hv = s("hvost_2026_stavka_kak_2025", "S6", V.EW)  # Шарп только за хвост 2026 при ставке 21 %
    e = R.portfel_ravnye(d, alt)
    assert hv["sharpe_stavka"] == pytest.approx(Y.metrics(e[e.index.year == 2026])["sharpe"], abs=1e-12)
    assert s("hvost_2026_stavka_hvosta", "S6", V.EW)["delta"] == 0
    assert set(rows[rows.strategiya == "S5"].skhema) == {V.EW, V.W2} and set(rows[rows.strategiya == "S6"].skhema) == {V.EW}
    assert "16.00 %" in k25["primechanie"] and "21.00 %" in k25["primechanie"]
    assert V.stroki_hvosta({"P2": {"S5": d[d["date"] < "2026-01-01"]}}, rf) == []  # нет хвоста — нет строк


# ── причины расхождений периода 2 ────────────────────────────────────────────────────────────────────
def _tbl(dni, win, n_win=None):
    """Таблица бумаг: ticker, дни в позиции, доля прибыльных дней (для вкладов)."""
    return pd.DataFrame({"ticker": list("ABCD"), "dney_v_pozicii": dni, "win_rate_dney": win, "exposure": [10.0, 20.0, 0.0, 0.0],
                         "trades_yr": 0.0, "ann_ret_pct": 0.0, "max_dd_pct": 0.0})


def test_l6_prichina_vklad_bumagi_izvestnyj_otvet():
    """4 бумаги: у D в хвосте появился один прибыльный день (0 → 100 %): среднее доли прибыльных растёт на 100/4 = 25 п. п.;
    бумаг без позиций 2 → 1."""
    t1 = _tbl([5, 5, 0, 0], [50.0, 60.0, 0.0, 0.0])
    t2 = _tbl([5, 5, 0, 1], [50.0, 60.0, 0.0, 100.0])
    t = Pr._vklady(t1, t2, "win_rate")
    assert "изменение среднего по 4 бумагам +25.0000 п. п." in t
    assert "D: дней в позиции 0 → 1, значение 0.0000 → 100.0000, вклад +25.0000" in t
    assert "остальные 3 бумаг +0.0000" in t and "бумаг без позиций 2 → 1" in t
    assert "A:" not in t  # бумаги без изменения в список не попадают


def test_l6_prichina_obshchaya_chast_iz_dannyh_i_bez_shablona_stavki():
    d = _pozicii_hvosta()
    dd = {"P2": {"S5": d, "S6": d}}
    o = Pr.obshchaya(dd)
    n = d[d["date"] > "2025-12-30"]["date"].nunique()
    assert n == 8  # 31.12, 01.01, 02.01, 05–09.01 (bdate_range не знает праздников)
    assert f"на {n} торговых дней (хвост 31.12–09.01.2026)" in o and "напечатанное относится к периоду 1" in o


def test_l6_svod_p2_prichina_iz_dannyh_a_period1_bez_vklada():
    t1 = _tbl([5, 5, 0, 0], [50.0, 60.0, 0.0, 0.0])
    t2 = _tbl([5, 5, 0, 1], [50.0, 60.0, 0.0, 100.0])
    kont = {"obshchaya": "период 2 длиннее напечатанного на 27 торговых дней", "S5": {"p1": (None, t1, None), "p2": (None, t2, None)}}
    p2 = T._stroka_svoda("P2", "S5", "win_rate", 57.8, 63.69, 1, kont)
    assert "27 торговых дней" in p2["prichina"] and "D: дней в позиции 0 → 1" in p2["prichina"]
    assert "другая ставка" not in p2["prichina"]  # ставка в долю прибыльных не входит
    p1 = T._stroka_svoda("P1", "S5", "win_rate", 57.8, 63.69, 1, kont)
    assert "торговых дней" not in p1["prichina"]  # для периода 1 вклад не строится
    ok = T._stroka_svoda("P2", "S5", "win_rate", 57.8, 57.81, 1, kont)  # при округлении совпало — причины нет
    assert ok["prichina"] == ""


def test_l6_svod_dopusk_pyat_procentov_i_otricatelnoe():
    r = T._stroka_svoda("P1", "S5", "sharpe", 1.28, 1.279, 2, None)
    assert (r["dopusk_min"], r["dopusk_max"]) == pytest.approx((1.216, 1.344))
    r = T._stroka_svoda("P1", "S5", "max_dd_pct", -1.9, -1.85, 1, None)  # у отрицательного min — более отрицательное
    assert (r["dopusk_min"], r["dopusk_max"]) == pytest.approx((-1.995, -1.805))
    assert r["otklonenie_pct"] == pytest.approx((-1.85 + 1.9) / 1.9 * 100) and r["v_predelah_5pct"] == "да"
    assert list(A.SVOD_COLS).index("dopusk_min") == list(A.SVOD_COLS).index("napechatano") + 1


# ── определения: два столбца «даёт напечатанное» ─────────────────────────────────────────────────────────
def test_l6_opredeleniya_dva_stolbca_daet_napechatannoe_i_period():
    def tbl(vh, otr, win):
        return pd.DataFrame({"vhodov_iz_nulya": vh, "sdelok": otr, "n_days": [252, 252], "dney_v_pozicii": [10, 0],
                             "win_rate_dney": win, "sdelok_vyigr": [1, 0], "win_rate_sdelok": [50.0, 0.0]})
    # S5: 2 бумаги, входы 1 и 0 за 252 дня (год) → среднее по 2 = 0,5; S6: входы 4 и 0 → 2,0 (печать 2,0)
    res = {"S5": (None, tbl([1, 0], [1, 0], [57.8, 57.8]), None), "S6": (None, tbl([4, 0], [4, 0], [61.4, 61.4]), None)}
    d = {st: pd.DataFrame({"date": pd.bdate_range("2024-01-01", periods=252)}) for st in ("S5", "S6")}
    o = T.opredeleniya(res, d)
    assert set(o["period"]) == {"P1"}
    std = o[o["stoit_v_per_ticker_stats"] == "да"]
    assert len(std) == 2 and set(std["pokazatel"]) == {"sdelok_v_god", "dolya_pribylnyh"}  # «да» ровно у одного на показатель
    s = std[std["pokazatel"] == "sdelok_v_god"].iloc[0]
    assert (s["S5"], s["S6"]) == pytest.approx((0.5, 2.0)) and (s["daet_napechatannoe_S5"], s["daet_napechatannoe_S6"]) == ("нет", "да")
    w = std[std["pokazatel"] == "dolya_pribylnyh"].iloc[0]
    assert (w["daet_napechatannoe_S5"], w["daet_napechatannoe_S6"]) == ("да", "да")  # 57,8 и 61,4 при округлении до 0,1


# ── записанные таблицы: причины, параметры, ставка ──────────────────────────────────────────────────────
@pytest.mark.skipif(not (A.OUT / "l6_svod.csv").exists(), reason="нет таблиц l6")
def test_l6_tablicy_na_diske_prichiny_parametry_stavka():
    sv = pd.read_csv(A.OUT / "l6_svod.csv")
    p2 = sv[(sv["period"] == "P2") & sv["prichina"].fillna("").str.startswith("не совпадает")]
    assert len(p2) >= 4 and p2["prichina"].str.contains("период 2 длиннее напечатанного на 27 торговых дней").all()
    assert not sv["prichina"].fillna("").str.contains("другая ставка").any()  # прежний шаблон был неверен: ставка в показатели не входит
    aflt = sv[(sv["period"] == "P2") & (sv["pokazatel"] == "dolya_pribylnyh_dnej_pct") & (sv["strategiya"] == "S5")].iloc[0]["prichina"]
    assert "AFLT: дней в позиции 0 → 1" in aflt and "+5.8824" in aflt  # 100/17 п. п.
    assert (sv["dopusk_min"] <= sv["dopusk_max"]).all()
    prm, tik = pd.read_csv(A.OUT / "l6_parametry.csv"), pd.read_csv(A.OUT / "l6_po_tikeram.csv")
    assert not tik["parametry_po_godam"].str.contains("nan").any() and len(prm[prm["god_testa"] == 2026]) == 34
    assert set(prm.loc[prm["god_testa"] == 2026, "dvizhok"]) == {"V4"}
    st = pd.read_csv(A.OUT / "l6_stavka.csv")
    assert st["data_nachala"].iloc[0] == "2022-01-03" and st["data_konca"].iloc[-1] == "2026-02-03"
    assert st["stavka_pct_godovyh"].iloc[-1] == 16.0 and st["istochnik"].iloc[-1] == V.S_KALENDAR


# ── отказ без выхода L7 ──────────────────────────────────────────────────────────────────────────────
def test_l6_net_vyhoda_l7_otkaz_kod_2_s_ukazaniem(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(P, "F_L7", tmp_path / "net" / "parametry_A_varianty.csv")
    assert A.main(["--check"]) == 2
    err = capsys.readouterr().err
    assert "ОТКАЗ" in err and "l7_otbory.py" in err and "20 минут" in err and "Traceback" not in err
    with pytest.raises(ValueError, match="Порядок: L4 → L7 → L6"):
        A.proverit_nalichie()
