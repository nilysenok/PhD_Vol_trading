"""Ряды Z04: присоединение по ключу, охрана дат, форма T2v опоры `st` (известный ответ и мутация «остатки из будущего»), целостность записанных панелей. Сети нет."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import puti, rasshir_ryady as R, rasshir_sbor as B


def test_prisoedinit_po_klyuchu_i_dubli():
    p = pd.DataFrame({"ticker": ["A", "A", "B"], "date": pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-02"])})
    d = pd.DataFrame({"ticker": ["A", "B"], "date": pd.to_datetime(["2020-01-03", "2020-01-02"]), "f": [5.0, 7.0]})
    q = B.prisoedinit(p.copy(), d, "x")
    assert q["x"].isna().tolist() == [True, False, False] and q["x"].iloc[1] == 5.0 and q["x"].iloc[2] == 7.0  # значение даты d — только на дату d
    with pytest.raises(ValueError):
        B.prisoedinit(p.copy(), pd.concat([d, d]), "x")


def test_sovpalo_po_znakam_istochnika():
    assert R.sovpalo(0.440936, 0.4409, 4) and not R.sovpalo(0.440936, 0.4409, 6)
    assert R.sovpalo(0.4409349, 0.4409, 4) and not R.sovpalo(0.4412, 0.4409, 4)


def test_ohrana_dat(tmp_path):
    ok = pd.DataFrame({"ticker": ["A"], "date": [pd.Timestamp("2026-02-02")], "tp": [pd.Timestamp("2026-02-03")], "f": [1.0]})
    ok.to_parquet(tmp_path / "ok.parquet")
    assert len(R.chitat(tmp_path / "ok.parquet")) == 1
    bad = ok.assign(tp=pd.Timestamp("2026-03-02"))
    bad.to_parquet(tmp_path / "bad.parquet")
    with pytest.raises(ValueError):
        R.chitat(tmp_path / "bad.parquet")


def sintetika(tmp_path, monkeypatch, skolko_let=9):
    """Остатки y − ŷ бумаги A по якорям 2017…: в якоре Y остатки равны ±(Y − 2016) (две строки), rv > 0."""
    for y in range(2017, 2017 + skolko_let):
        a = float(y - 2016)
        pd.DataFrame({"y": [a, -a], "yhat": [0.0, 0.0], "rv": [1.0, 1.0]}).pipe(
            lambda d: (tmp_path / "ostatki/T28st_0").mkdir(parents=True, exist_ok=True) or d.to_parquet(tmp_path / f"ostatki/T28st_0/A_h1_{y}.parquet"))
    (tmp_path / "opora_k14").mkdir()
    o = pd.DataFrame({"ticker": "A", "date": pd.to_datetime(["2017-03-01", "2019-03-01", "2016-03-01"]), "opora": [-8.0, -8.0, -8.0],
                      "yakor": [2017, 2019, 2016], "pravilo": ["st", "st", "st"]})
    o.to_parquet(tmp_path / "opora_k14/opora_st_h1.parquet")
    monkeypatch.setattr(R, "XB", tmp_path)
    R.chitat.cache_clear()


def test_s2v_izvestnyj_otvet_i_tolko_yakorya_do_Y(tmp_path, monkeypatch):
    sintetika(tmp_path, monkeypatch)
    assert R.s2v(1, 2017, "A") == pytest.approx(2.0)  # остатки ±1: дисперсия (ddof = 1) по 2 значениям = 2
    x = np.array([1, -1, 2, -2, 3, -3], float)
    assert R.s2v(1, 2019, "A") == pytest.approx(np.var(x, ddof=1))
    assert R.s2v(1, 2017, "A") != pytest.approx(np.var(x, ddof=1))  # якоря 2018–2019 в оценку для 2017 не входят


def test_forma_T2v_primenyaetsya_k_ryadu(tmp_path, monkeypatch):
    sintetika(tmp_path, monkeypatch)
    f = R.opora_st(1).set_index("date")["f"]
    assert f[pd.Timestamp("2017-03-01")] == pytest.approx(np.exp(-8.0 + 2.0 / 2))
    assert f[pd.Timestamp("2019-03-01")] == pytest.approx(np.exp(-8.0 + np.var([1, -1, 2, -2, 3, -3], ddof=1) / 2))
    assert pd.Timestamp("2016-03-01") not in f.index  # якорь 2016 — формы нет (остатков до 2017 нет)
    assert R.opora_st(1, forma=False).set_index("date")["f"][pd.Timestamp("2016-03-01")] == pytest.approx(np.exp(-8.0))


def test_mutaciya_ostatki_iz_budushchego(tmp_path, monkeypatch):
    sintetika(tmp_path, monkeypatch)
    chestno = R.s2v(1, 2017, "A")
    budushchee = float(np.var(np.array([1, -1, 2, -2, 3, -3], float), ddof=1))  # мутант: якоря до 2019 для якоря 2017
    assert chestno != pytest.approx(budushchee) and abs(chestno - budushchee) > 1.0


@pytest.mark.skipif(not (B.OUT / "PANEL_R_full_h1.parquet").exists(), reason="панели panel_r не собраны")
@pytest.mark.parametrize("period", ["full", "T2019", "Y2026"])
@pytest.mark.parametrize("h", [1, 5, 22])
def test_zapisannye_paneli_klyuch_i_granica(period, h):
    p = pd.read_parquet(B.fajl(period, h))
    base = pd.read_parquet(puti.REPO / f"data/regen/gl3v_gibrid/panel/PANEL_{period}_h{h}.parquet")
    assert not p.duplicated(["ticker", "date"]).any() and len(p) == len(base)
    assert (p[["ticker", "date"]].to_numpy() == base[["ticker", "date"]].to_numpy()).all()
    assert p["date"].max() <= pd.Timestamp("2026-02-27") and p["tp"].max() <= pd.Timestamp("2026-02-27")
    for c in base.columns:  # базовые столбцы не изменены
        assert p[c].equals(base[c]), c
