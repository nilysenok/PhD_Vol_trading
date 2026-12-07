"""K32a: основной ряд ставки — ключевая по датам вступления (`stavka_klyuchevaya`), прежний ряд рядом (`stavka_razrabotka.stavka(..., ryad="prezhnij")`).
Тесты: ступень действует с даты вступления; rf_cd — календарные дни; равенство на разработке побитно, расхождение на 2025; значение после 03.02.2026 не читается;
мутанты — каждая проверка обязана падать на подложенной ошибке. Только файлы во временных каталогах и файл факта; сеть и открытый период не читаются."""
import numpy as np
import pandas as pd
import pytest

from moex_volatility.kontr import stavka as st
from moex_volatility.kontr.pravila import stavka_klyuchevaya as sk, stavka_razrabotka as sr

CSV = """data_resheniya,data_vstupleniya,stavka_pct,istochnik
,2014-01-01,5.50,x
2015-01-02,2015-01-05,10.00,x
2015-02-06,2015-02-09,12.00,x
2026-02-03,2026-02-03,11.00,x
2026-03-02,2026-03-02,n/a,значение после границы: разбирать нельзя
2026-04-10,2026-04-13,99.00,x
"""


@pytest.fixture
def fajl(tmp_path):
    p = tmp_path / "ks.csv"
    p.write_text(CSV, encoding="utf-8")
    return p


# ---------- (1) с даты вступления, не решения ----------
def proverit_vstuplenie(fajl):
    d = pd.DatetimeIndex(["2015-02-05", "2015-02-06", "2015-02-09", "2015-02-10"])     # решение — пт 06.02, вступление — пн 09.02
    rf, kr = sk.stavka(d, fajl)
    assert kr.values.tolist() == [0.10, 0.10, 0.12, 0.12], kr.values
    assert sk.stavka(pd.DatetimeIndex(["2015-01-05"]), fajl)[1].iloc[0] == 0.10        # день вступления включительно
    assert sk.stavka(pd.DatetimeIndex(["2015-01-02"]), fajl)[1].iloc[0] == 0.055       # день решения ещё прежняя


def test_stupen_s_daty_vstupleniya(fajl):
    proverit_vstuplenie(fajl)


def test_mutant_data_resheniya(fajl, monkeypatch):
    monkeypatch.setattr(sk, "KOLONKA_DATY", "data_resheniya")
    with pytest.raises(Exception):                 # пустые даты решения и сдвиг ступени: проверка обязана упасть (AssertionError либо разбор даты)
        proverit_vstuplenie(fajl)


# ---------- (2) rf_cd — календарные дни ----------
def proverit_rf_cd(fajl):
    d = pd.DatetimeIndex(["2015-02-06", "2015-02-09", "2015-02-10"])                    # пт → пн: 3 календарных дня
    rf, kr = sk.stavka(d, fajl)
    assert rf.values.tolist() == [0.10 / 365 * 1, 0.12 / 365 * 3, 0.12 / 365 * 1], rf.values      # первая дата — 1 день


def test_rf_cd_vyhodnye(fajl):
    proverit_rf_cd(fajl)


def test_mutant_rf_cd_odin_den(fajl, monkeypatch):
    monkeypatch.setattr(sk._st, "kalendarnye_dni", lambda daty: np.ones(len(daty)))
    with pytest.raises(AssertionError):
        proverit_rf_cd(fajl)


# ---------- (3) основной ≠ прежний на 2025, равен на разработке ----------
def proverit_2025_otlichaetsya():
    d = pd.bdate_range("2025-01-09", "2025-12-30")
    (rf_o, kr_o), (rf_p, kr_p) = sr.stavka(d), sr.stavka(d, ryad="prezhnij")
    assert not np.array_equal(kr_o.values, kr_p.values) and not np.array_equal(rf_o.values, rf_p.values)
    assert kr_o["2025-12-30"] == 0.16 and kr_p["2025-12-30"] == pytest.approx(0.21, abs=1e-12)      # основной — ключевая (16 % с 22.12.2025), прежний — «потолок» 21 %
    assert kr_o["2025-06-06"] == 0.21 and kr_o["2025-06-09"] == 0.20            # ступень 09.06.2025 — с даты вступления


def test_2025_otlichaetsya():
    proverit_2025_otlichaetsya()


def test_mutant_osnovnoj_ravnyj_prezhnemu(monkeypatch):
    prezh = sr.stavka_prezhnyaya
    monkeypatch.setattr(sr, "stavka", lambda daty, ryad="osnovnoj": prezh(daty))
    with pytest.raises(AssertionError):
        proverit_2025_otlichaetsya()


def test_razrabotka_pobitovo():
    """2015-03-27 … 2021-12-30: основной ряд равен прежнему побитно (таблицы кругов на разработке не меняются)."""
    d = pd.bdate_range("2015-03-27", "2021-12-30")
    (rf_o, kr_o), (rf_p, kr_p) = sr.stavka(d), sr.stavka(d, ryad="prezhnij")
    assert np.array_equal(kr_o.values, kr_p.values)
    assert np.array_equal(rf_o.values, rf_p.values)
    rf_s, kr_s = sr.stavka(d, ryad="osnovnoj")                # умолчание — основной
    assert np.array_equal(rf_s.values, rf_o.values)


def test_ryad_neizvestnyj_otkaz():
    with pytest.raises(ValueError):
        sr.stavka(pd.bdate_range("2020-01-01", periods=3), ryad="drugoj")


def test_prezhnij_pobitovo_prezhnemu_na_2022_2025():
    """Прежний ряд как раньше: на 2022-01-03 — 1 день, 21 % после 28.10.2024 и до 03.02.2026 (хвост — последнее значение «потолка»)."""
    d = pd.bdate_range("2022-01-03", "2026-02-03")
    rf, kr = sr.stavka(d, ryad="prezhnij")
    assert rf.iloc[0] == pytest.approx(kr.iloc[0] / 365.0 * 1, abs=1e-12) and kr["2026-02-03"] == pytest.approx(0.21, abs=1e-12)


# ---------- (6) значение после 03.02.2026 не читается ----------
def proverit_granicu(fajl):
    s = sk.ryad(fajl)                                         # строка «n/a» после границы не разбирается
    assert s.index.max() == pd.Timestamp("2026-02-03") and 0.99 not in s.values
    assert sk.stavka(pd.DatetimeIndex(["2026-02-03"]), fajl)[1].iloc[0] == 0.11
    with pytest.raises(st.StavkaOtkaz):
        sk.stavka(pd.DatetimeIndex(["2026-02-04"]), fajl)      # даты позже границы — отказ, значение 99 % не подставляется
    assert sk.ryad().index.max() <= pd.Timestamp("2026-02-03")


def test_posle_granicy_ne_chitaetsya(fajl):
    proverit_granicu(fajl)


def test_mutant_granica_snyata(fajl, monkeypatch):
    monkeypatch.setattr(sk, "POSLEDNYAYA_DATA", pd.Timestamp("2100-01-01"))
    with pytest.raises(Exception):
        proverit_granicu(fajl)


# ---------- настоящий файл факта ----------
def test_nastoyashchij_fajl():
    d = pd.DatetimeIndex(["2022-02-11", "2022-02-14", "2022-02-25", "2022-02-28", "2023-08-14", "2023-08-15", "2024-10-25", "2024-10-28", "2025-12-19", "2025-12-22"])
    kr = sk.stavka(d)[1].values * 100
    assert np.allclose(kr, [8.5, 9.5, 9.5, 20.0, 8.5, 12.0, 19.0, 21.0, 16.5, 16.0]), kr
    with pytest.raises(st.StavkaOtkaz):
        sk.stavka(pd.DatetimeIndex(["2014-05-30"]))
    with pytest.raises(ValueError):
        sk.stavka(pd.DatetimeIndex(["2020-01-02", "2020-01-01"]))
