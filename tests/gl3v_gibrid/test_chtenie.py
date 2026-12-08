"""Чтение рядов компонент: sha256 по записке, охрана дат, потери из f, М17 по файлам, панель на синтетике (Z01). Сети нет."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import chtenie as C, panel as P, puti

Q_HALF = 0.5 + math.log(2.0) - 1.0


def q(r):
    return r - math.log(r) - 1.0


def frame(dates, rv=1.0, f=2.0, ticker="AFLT"):
    d = pd.to_datetime(dates)
    return pd.DataFrame(dict(ticker=ticker, date=d, tp=d + pd.Timedelta(days=1), f=f, rv=rv, step=2020, repl=False))


def zapis(tmp_path, df, name="X.parquet"):
    p = tmp_path / name
    df.to_parquet(p, index=False)
    return p


@pytest.fixture(autouse=True)
def chistyj_kesh(monkeypatch):
    monkeypatch.setattr(C, "_EXP", {})
    monkeypatch.setattr(C, "SHA_LOG", {})


def test_chitat_sha_sovpal(tmp_path, monkeypatch):
    p = zapis(tmp_path, frame(["2020-01-03"]))
    monkeypatch.setattr(C, "_EXP", {"harj": {"X.parquet": puti.sha256(p)}})
    assert len(C.chitat(p, "harj")) == 1


def test_chitat_sha_ne_sovpal_ili_net_v_zapiske(tmp_path, monkeypatch):
    p = zapis(tmp_path, frame(["2020-01-03"]))
    monkeypatch.setattr(C, "_EXP", {"harj": {"X.parquet": "0" * 64}})
    with pytest.raises(C.ShaMismatch):
        C.chitat(p, "harj")
    monkeypatch.setattr(C, "_EXP", {"harj": {}})
    with pytest.raises(C.ShaMismatch):  # файла нет в записке — тоже отказ, а не молчаливое чтение
        C.chitat(p, "harj")


def test_ohrana_dat_posle_27_02_2026(tmp_path, monkeypatch):
    for kol in ("date", "tp"):
        df = frame(["2020-01-03", "2026-02-02"])
        df.loc[1, kol] = pd.Timestamp("2026-03-02")
        p = zapis(tmp_path, df, f"G_{kol}.parquet")
        monkeypatch.setattr(C, "_EXP", {"harj": {p.name: puti.sha256(p)}})
        with pytest.raises(ValueError):
            C.chitat(p, "harj")


def test_razbor_sha_iz_zapisok(tmp_path, monkeypatch):
    s1, s2 = "a" * 64, "b" * 64
    harj = tmp_path / "h.md"
    harj.write_text(f"HARJ_X_h1.parquet — {s1}\nHARJ_X_h1.csv — {'c' * 64}\n", encoding="utf-8")
    lgbm = tmp_path / "l.txt"
    lgbm.write_text(f"{s2}  ryady_2026/LGBM_NH_Y2026_h1.parquet\n{'d' * 64}  LGBM_NH_full_h1.csv\n", encoding="utf-8")
    monkeypatch.setattr(puti, "ZAPISKI", {"harj": harj, "lgbm": lgbm})
    assert puti.ozhidaemye("harj") == {"HARJ_X_h1.parquet": s1}
    assert puti.ozhidaemye("lgbm") == {"LGBM_NH_Y2026_h1.parquet": s2}


def test_imena_failov():
    assert puti.harj("full", 1).name.endswith("U125_h1.parquet")
    assert puti.harj("T2019", 5).name.endswith("U125_T2019_h5.parquet")
    assert puti.harj("T2019", 5, True).name.endswith("U125_POTERI_T2019_h5.parquet")
    assert puti.harj("Y2026", 22).parent.name == "ryady_2026"
    with pytest.raises(FileNotFoundError):
        puti.harj("Y2026", 1, True)
    assert puti.xgb("full", 1).name == "XGB_X026_h1.parquet"
    assert puti.xgb("full", 1, True).name == "XGB_X026_POTERI_full_h1.parquet"
    assert puti.xgb("T2019", 22, True).name == "XGB_X026_POTERI_T2019_h22.parquet"
    with pytest.raises(FileNotFoundError):
        puti.xgb("Y2026", 1)
    assert puti.lgbm("zerna", "Y2026_h5").parent.name == "ryady_2026"
    assert puti.lgbm("poteri", "full_h22k1").name == "LGBM_NH_POTERI_full_h22k1.parquet"
    assert puti.lgbm_key("full", 22) == "full_h22k1" and puti.lgbm_key("full", 22, True) == "full_h22"


def test_poteri_iz_ryada_izvestnyj_otvet_i_god_po_date():
    ry = frame(["2025-12-30", "2025-12-29", "2026-01-05"], rv=[1.0, 0.0, -1.0], f=2.0)
    ry.loc[0, "tp"] = pd.Timestamp("2026-01-05")  # цель в следующем году
    po = C._poteri_iz_ryada(ry)
    assert po["loss"].iloc[0] == pytest.approx(Q_HALF, abs=1e-15)
    assert po["loss"].iloc[1:].isna().all()  # rv ≤ 0 → пусто
    assert list(po["god"]) == [2025, 2025, 2026]  # год даты прогноза, не цели
    assert list(po["tp_le_2025"]) == [False, True, False]


def po_testovye():
    """Две бумаги, разное число строк: T1 — потери 0 (2 строки), T2 — 1 (3 строки в М17); М17 по бумагам 0.5, по строкам 0.6."""
    rows = [("T1", "2020-01-03", 0.0, True, True), ("T1", "2020-01-06", 0.0, True, True),
            ("T2", "2020-01-03", 1.0, True, True), ("T2", "2020-01-06", 1.0, True, True),
            ("T2", "2020-01-07", 1.0, True, False), ("T2", "2020-01-08", 1.0, True, True),
            ("T2", "2020-01-09", 99.0, False, True)]
    return pd.DataFrame(rows, columns=["ticker", "date", "loss", "v_m17", "tp_le_2025"]).assign(date=lambda d: pd.to_datetime(d["date"]))


def test_m17_files_trebuet_17_bumag_pered_srednim(monkeypatch):
    po = po_testovye()
    monkeypatch.setattr(C, "N_TICKERS", 2)  # в тесте две бумаги
    assert C.m17_files(po) == pytest.approx(0.5, abs=1e-15)  # не 0.6: среднее по бумагам; v_m17 = False не входит
    assert C.m17_files(po, "B") == pytest.approx(0.5, abs=1e-15)
    po.loc[po["ticker"] == "T2", "loss"] = [1.0, 3.0, 3.0, 3.0, 99.0]
    assert C.m17_files(po, "B") == pytest.approx((0.0 + (1.0 + 3.0 + 3.0) / 3) / 2, abs=1e-15)  # строка с tp_le_2025 = False снята
    monkeypatch.setattr(C, "N_TICKERS", 17)
    with pytest.raises(C.M17Refusal):
        C.m17_files(po)


def test_m17_period2_odno_srednee_po_bumage_na_obeikh_chastyah(monkeypatch):
    monkeypatch.setattr(C, "N_TICKERS", 1)
    full = pd.DataFrame(dict(ticker="A", loss=[1.0, 1.0, 1.0], v_m17=True))
    y = pd.DataFrame(dict(ticker="A", loss=[5.0], v_m17=True))
    assert C.m17_period2(full, y) == pytest.approx(2.0, abs=1e-15)  # (1+1+1+5)/4, а не среднее двух средних (3)


def test_sovpadenie_ryada_lovit_izmenenie_f_i_klyuchej():
    ry = frame(["2020-01-03", "2020-01-06", "2020-01-07"])
    po = ry.copy()
    assert C.sovpadenie_ryada(ry, po) == 0
    po.loc[1, "f"] = 3.0
    assert C.sovpadenie_ryada(ry, po) == 1
    assert C.sovpadenie_ryada(ry, po.iloc[:2]) == 1  # нет ключа (в этом случае считается число несовпавших ключей)


def test_panel_vneshnee_ob_edinenie_i_v_m17(monkeypatch):
    dates = ["2020-01-03", "2020-01-06", "2020-01-07", "2019-12-30"]
    h = frame(dates, rv=[1.0, 1.0, 0.0, 1.0], f=2.0)
    l = frame(dates[:2] + dates[3:], rv=[1.0, 1.0, 1.0], f=2.0)  # у LightGBM нет строки 2020-01-07 (rv = 0)
    x = frame(dates[:3], rv=[1.0, 1.0, 0.0], f=2.0)
    x["opora"] = 1.5
    h["loss"], l["loss"], x["loss"] = 0.1, 0.2, 0.3

    def fake(comp, period, hh):
        return {"harj": (h, h), "lgbm": (l, l), "xgb": (x, x)}[comp]

    monkeypatch.setattr(C, "zagruzit", fake)
    p = P.postroit("full", 1)
    assert len(p) == 4
    k = p.set_index("date")
    assert not k.loc["2020-01-07", "in_lgbm"] and k.loc["2020-01-07", "in_harj"]  # расхождение ключей видно, не подавлено
    assert not k.loc["2019-12-30", "in_xgb"] and np.isnan(k.loc["2019-12-30", "f_xgb"])
    assert k.loc["2020-01-03", "f_xgb_opora"] == 1.5
    assert list(k["v_m17"]) == [False, True, True, False]  # 2019-12-30: нет XGBoost; 2020-01-07: rv = 0 и нет LightGBM
    assert k.loc["2020-01-03", "god"] == 2020
