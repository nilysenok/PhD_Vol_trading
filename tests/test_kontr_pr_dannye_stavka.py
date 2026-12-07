"""K12: ставка 2015 – 03.02.2026. На датах 2022+ — побитно прежний ряд «потолок»; 2015–2021 — ключевая ставка ЦБ. Без сети."""
import numpy as np
import pandas as pd
import pytest

from moex_volatility.kontr import sverka
from moex_volatility.kontr import stavka as st
from moex_volatility.kontr.pravila import stavka_razrabotka as S


def proverit_ravenstvo_2022(stavka_fn):
    rf0, kr0 = sverka.stavka_iz_csv()
    rf, kr = stavka_fn(rf0.index)
    assert np.array_equal(rf.values, rf0.values) and np.array_equal(kr.values, kr0.values)


def test_na_2022_plus_pobitno_ravna_prezhnej():
    proverit_ravenstvo_2022(lambda d: S.stavka(d, ryad="prezhnij"))


def test_myutant_ravenstvo_2022_lovitsya(monkeypatch):
    """Мутант: ряд «потолок» искажён на 1e-9 — проверка равенства падает."""
    nastoyashchaya = S.potolok
    monkeypatch.setattr(S, "potolok", lambda: (nastoyashchaya()[0] * (1 + 1e-9), nastoyashchaya()[1]))
    with pytest.raises(AssertionError):
        proverit_ravenstvo_2022(lambda d: S.stavka(d, ryad="prezhnij"))


def test_ravenstvo_ne_zavisit_ot_dat_do_2022():
    """Те же даты 2022+ внутри длинного ряда 2015–2026 дают те же значения."""
    rf0, kr0 = sverka.stavka_iz_csv()
    daty = pd.DatetimeIndex(sorted(set(pd.bdate_range("2015-03-27", "2021-12-30")) | set(rf0.index)
                                   | set(pd.bdate_range("2025-12-31", "2026-02-03"))))
    rf, kr = S.stavka(daty, ryad="prezhnij")
    m = daty.isin(rf0.index)
    assert np.array_equal(rf[m].values, rf0.values) and np.array_equal(kr[m].values, kr0.values)
    assert not rf.isna().any() and not kr.isna().any()


def test_pokrytie_2015_2026_i_znacheniya():
    daty = pd.bdate_range("2015-03-27", "2026-02-03")
    rf, kr = S.stavka(daty)
    assert len(rf) == len(daty) and not rf.isna().any() and not kr.isna().any()
    # ключевая ставка ЦБ (даты вступления в силу): 14 % с 16.03.2015; 11 % с 03.08.2015; 7,75 % с 18.12.2017; 8,5 % с 20.12.2021
    esti = {"2015-03-27": 0.14, "2015-08-04": 0.11, "2016-06-13": 0.11, "2016-06-14": 0.105, "2017-12-15": 0.0825,
            "2017-12-18": 0.0775, "2018-02-09": 0.0775, "2018-02-12": 0.075, "2020-07-27": 0.0425, "2021-12-20": 0.085, "2021-12-30": 0.085}
    for d, v in esti.items():
        assert kr[pd.Timestamp(d)] == pytest.approx(v), d
    # правило rf_cd = kr/365 · календарные дни от предыдущей даты ряда
    cd = np.r_[1.0, np.diff(daty.values).astype("timedelta64[D]").astype(float)]
    pre = daty < pd.Timestamp("2022-01-03")
    assert np.allclose(rf.values[pre], kr.values[pre] / 365.0 * cd[pre], rtol=0, atol=1e-15)
    # после 2025-12-30 — последнее значение «потолка»
    assert (kr["2025-12-31":] == kr[pd.Timestamp("2025-12-30")]).all()


def test_okhvat_dat_i_poryadok():
    with pytest.raises(st.StavkaOtkaz):
        S.stavka(pd.DatetimeIndex(["2026-02-04"]))
    with pytest.raises(st.StavkaOtkaz):
        S.stavka(pd.DatetimeIndex(["2014-01-10"]))
    with pytest.raises(ValueError):
        S.stavka(pd.DatetimeIndex(["2016-01-05", "2016-01-04"]))
    rf, kr = S.stavka(pd.DatetimeIndex([]))
    assert len(rf) == 0 and len(kr) == 0


def test_stik_istochnikov_nepreryvnyj():
    """На стыке источников (2017-12-18) значение то же, что давали бы оба ряда: 7,75 %."""
    s = S.ryad_do_2022()
    assert s.index.is_unique and s.index.is_monotonic_increasing
    assert s[pd.Timestamp("2017-12-18")] == pytest.approx(0.0775)
    assert s.index.max() <= pd.Timestamp("2021-12-31")
