"""Тесты листа В25-CHTENIE: оценка М17 в двух чтениях на синтетике с известным ответом, подложенные ошибки, граница дат."""
from __future__ import annotations

import math

import pandas as pd
import pytest

from models_v2.gl3v.common import m17 as m17_common
from models_v2.gl3v.lgbm_nhc import chtenie

TICKERS = [f"T{k:02d}" for k in range(17)]


def ql(c: float) -> float:
    """QLIKE при f = rv·c (r = 1/c): известный ответ, считается здесь независимо."""
    r = 1.0 / c
    return r - math.log(r) - 1.0


def c_of(k: int) -> float:
    return 1.0 + 0.1 * k


# три строки на бумагу: обычная 2019, конец 2021 (цель 2022), конец 2025 (цель 2026)
ROWS = [("2019-03-01", "2019-03-04", 1.0), ("2021-12-30", "2022-01-12", 3.0), ("2025-12-30", "2026-01-12", 5.0)]


def make(rows=ROWS, tickers=TICKERS, rv=0.01) -> pd.DataFrame:
    out = []
    for k, t in enumerate(tickers):
        for d, tp, mult in rows:
            c = c_of(k) * mult
            out.append({"date": pd.Timestamp(d), "ticker": t, "rv": rv, "f": rv * c, "tp": pd.Timestamp(tp)})
    return pd.DataFrame(out)


def expect(mults: list) -> float:
    """М17: среднее по бумагам от среднего QLIKE бумаги по выбранным множителям строк."""
    return sum(sum(ql(c_of(k) * m) for m in mults) / len(mults) for k in range(17)) / 17


def test_znanyj_otvet_oba_chteniya_full():
    d = make()
    a = chtenie.m17(d, "A", "full")
    b = chtenie.m17(d, "B", "full")
    assert a["m17"] == pytest.approx(expect([1.0, 3.0, 5.0]), rel=1e-12) and a["n"] == 51
    assert b["m17"] == pytest.approx(expect([1.0, 3.0]), rel=1e-12) and b["n"] == 34  # строка 30.12.2025 с целью в январе 2026 снята
    assert a["m17"] != pytest.approx(b["m17"], rel=1e-6)


def test_znanyj_otvet_dev_i_t2019():
    d = make()
    assert chtenie.m17(d, "A", "dev")["m17"] == pytest.approx(expect([1.0, 3.0]), rel=1e-12)  # год даты 2017–2021: две строки
    assert chtenie.m17(d, "B", "dev")["m17"] == pytest.approx(expect([1.0]), rel=1e-12)  # строка 30.12.2021 с целью 2022 снята
    assert chtenie.m17(d, "A", "t2019")["m17"] == pytest.approx(expect([1.0]), rel=1e-12)
    assert chtenie.m17(d, "B", "t2019")["m17"] == pytest.approx(expect([1.0]), rel=1e-12)  # у теста 2019 чтения равны


def test_zerna_srednyaya_poterya_strok():
    d = make()
    d["g"] = d["f"] * 2.0
    got = chtenie.m17(d, "A", "t2019", fcols=("f", "g"))["m17"]
    want = sum((ql(c_of(k)) + ql(2 * c_of(k))) / 2 for k in range(17)) / 17
    assert got == pytest.approx(want, rel=1e-12)


def test_rv_nol_isklyuchaetsya_i_ne_17_otkaz():
    d = make()
    d.loc[0, "rv"] = 0.0  # у T00 пропала строка 2019; остаются 2 строки, ключ бумаги сохранён
    assert chtenie.m17(d, "A", "full")["n"] == 50
    with pytest.raises(m17_common.M17Refusal):
        chtenie.m17(make(tickers=TICKERS[:16]), "A", "full")


def test_stolbec_celi_h22_tpan():
    d = make().rename(columns={"tp": "tpan"})
    assert chtenie.m17(d, "B", "full", tcol="tpan")["n"] == 34


# --- подложенные ошибки: каждая обязана давать число, отличное от известного ответа ---

def _mutant_rows(kind: str):
    orig = chtenie.rows

    def a_drops_late(df, reading, window, tcol="tp"):
        # мутант: чтение А тоже снимает строку 30.12.2025 с целью в январе 2026 (выпала из чтения А)
        return orig(df, "B" if reading == "A" else reading, window, tcol)

    def b_keeps_late(df, reading, window, tcol="tp"):
        # мутант: чтение Б не снимает такую строку
        return orig(df, "A", window, tcol)

    return a_drops_late if kind == "a" else b_keeps_late


def test_mutant_stroka_vypala_iz_chteniya_A(monkeypatch):
    d = make()
    good = chtenie.m17(d, "A", "full")["m17"]
    assert good == pytest.approx(expect([1.0, 3.0, 5.0]), rel=1e-12)
    monkeypatch.setattr(chtenie, "rows", _mutant_rows("a"))
    bad = chtenie.m17(d, "A", "full")["m17"]
    assert bad != pytest.approx(expect([1.0, 3.0, 5.0]), rel=1e-9)  # известный ответ ловит мутанта


def test_mutant_chtenie_B_ne_snimaet_stroku(monkeypatch):
    d = make()
    monkeypatch.setattr(chtenie, "rows", _mutant_rows("b"))
    bad = chtenie.m17(d, "B", "full")["m17"]
    assert bad != pytest.approx(expect([1.0, 3.0]), rel=1e-9)


def test_mutant_stroka_30_12_2025_imenno_v_A_i_ne_v_B():
    d = make()
    d = d[d["date"] == pd.Timestamp("2025-12-30")]
    assert len(chtenie.rows(d, "A", "full")) == 17
    assert len(chtenie.rows(d, "B", "full")) == 0


# --- граница дат ---

@pytest.mark.parametrize("day,ok", [("2026-02-03", True), ("2026-02-04", False), ("2026-03-02", False)])
def test_granica_dat_prognoza(day, ok):
    d = make()
    d.loc[d["date"] == pd.Timestamp("2025-12-30"), "date"] = pd.Timestamp(day)
    d["tp"] = d["tp"].clip(upper=pd.Timestamp("2026-02-03"))
    if ok:
        chtenie.m17(d, "A", "full")
    else:
        with pytest.raises(chtenie.DateLimit):
            chtenie.m17(d, "A", "full")


@pytest.mark.parametrize("day,ok", [("2026-02-03", True), ("2026-02-04", False), ("2026-03-02", False)])
def test_granica_dat_celi(day, ok):
    d = make()
    d.loc[d["date"] == pd.Timestamp("2025-12-30"), "tp"] = pd.Timestamp(day)
    if ok:
        chtenie.m17(d, "B", "full")
    else:
        with pytest.raises(chtenie.DateLimit):
            chtenie.m17(d, "A", "full")  # отказ и в чтении А: проверка до выбора строк


def test_plohoe_chtenie_i_okno():
    with pytest.raises(ValueError):
        chtenie.m17(make(), "V", "full")
    with pytest.raises(ValueError):
        chtenie.m17(make(), "A", "test")
