"""xgbtik, лист К8-Л2: метрики пары в двух чтениях (А — по году даты прогноза, Б — цель ≤ 31.12.2025). Известные ответы: синтетика с ручным счётом и ряд HAR-J K14; Б = `pair_metrics` побитно; мутанты."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H

from models_v2.gl3v.common import data, m17
from models_v2.gl3v.xgbtik import otchet_metrika as OM, st26_metrika as MK

TICKERS = list(data.TICKERS)
R1, R2 = 2.0, 4.0  # rv / f регулярных строк и строки конца декабря 2025
L1, L2 = R1 - np.log(R1) - 1.0, R2 - np.log(R2) - 1.0


def known_frame() -> pd.DataFrame:
    """17 бумаг: по строке в середине каждого года 2017–2025 (rv = 2f), строка 30.12.2025 с целью 05.01.2026 (rv = 4f), плюс строки, которые не входят ни в одно чтение:
    rv = 0, пустая цель, пустой rv, строка 2016 года."""
    rows = []
    for t in TICKERS:
        for y in range(2017, 2026):
            rows.append((t, pd.Timestamp(y, 6, 15), pd.Timestamp(y, 6, 16), 1.0, 1.0 / R1))
        rows.append((t, pd.Timestamp(2025, 12, 30), pd.Timestamp(2026, 1, 5), 1.0, 1.0 / R2))  # только в А
        rows.append((t, pd.Timestamp(2018, 3, 1), pd.Timestamp(2018, 3, 2), 0.0, 1.0))  # rv = 0 — не входит
        rows.append((t, pd.Timestamp(2018, 4, 2), pd.NaT, 1.0, 1.0))  # цель неизвестна
        rows.append((t, pd.Timestamp(2018, 5, 2), pd.Timestamp(2018, 5, 3), np.nan, 1.0))  # rv пуст
        rows.append((t, pd.Timestamp(2016, 6, 15), pd.Timestamp(2016, 6, 16), 1.0, 1.0 / 9.0))  # вне full и dev
    return pd.DataFrame(rows, columns=["ticker", "date", "tdate", "rv", "f"])


def check_known(M):
    m = M.metrics_frame(known_frame())
    a, b = (9 * L1 + L2) / 10, L1  # А: девять регулярных + строка конца декабря; Б: без неё
    assert m["full_a"] == pytest.approx(a, abs=1e-12) and m["full_b"] == pytest.approx(b, abs=1e-12)
    assert m["t19"] == pytest.approx(L1, abs=1e-12) and m["dev"] == pytest.approx(L1, abs=1e-12)
    assert m["full_a"] != pytest.approx(m["full_b"], abs=1e-6)  # чтения различаются именно добавленной строкой


def test_known_answer_two_readings():
    check_known(MK)


def test_year_is_forecast_date_year():
    """Строка 30.12.2025 с целью в 2026 году — в 2025 году А (по дате прогноза), а не в 2026."""
    fr = known_frame()
    late = fr[fr["date"] == pd.Timestamp(2025, 12, 30)]
    assert (MK.year_of(late) == 2025).all()


def test_select_rules():
    fr = known_frame()
    a, b = MK.select(fr, "A"), MK.select(fr, "B")
    assert len(a) - len(b) == len(TICKERS)  # А отличается от Б только строками конца декабря 2025
    assert (a["rv"] > 0).all() and a["tdate"].notna().all() and (b["tdate"] <= MK.TMAX_B).all()
    with pytest.raises(ValueError):
        MK.select(fr, "V")


def test_empty_and_sign():
    with pytest.raises(m17.M17Refusal):
        MK.mean_qlike(known_frame().iloc[0:0], MK.YEARS_FULL)  # пустая лента: М17 не считается
    assert MK.deviation(1.1, 1.0) == pytest.approx(10.0) and MK.deviation(0.9, 1.0) == pytest.approx(-10.0)  # знак: выше цели — плюс


MUTANTS = [
    ("return fr[\"date\"].dt.year", "return fr[\"tdate\"].dt.year"),  # год по дате цели вместо даты прогноза
    ("& (fr[\"rv\"] > 0)", "& (fr[\"rv\"] >= 0)"),  # строки rv ≤ 0 входят
    ("ok &= fr[\"tdate\"] <= TMAX_B", "ok &= fr[\"tdate\"] <= pd.Timestamp(\"2099-12-31\")"),  # Б читается как А
]


@pytest.mark.parametrize("old,new", MUTANTS)
def test_mutants_caught(tmp_path, old, new):
    M = H.mod(H.mutant(tmp_path, "st26_metrika.py", old, new), "st26_metrika")
    with pytest.raises((AssertionError, m17.M17Refusal)):
        check_known(M)


def random_rows(seed=7) -> pd.DataFrame:
    """Строки ячейки (как `read_stage`): 17 бумаг, случайные даты 2017–2025 и случайные rv, ŷ, s²; часть строк конца декабря 2025 с целью января 2026."""
    rng = np.random.default_rng(seed)
    parts = []
    for t in TICKERS:
        d = pd.to_datetime(np.sort(rng.choice(pd.bdate_range("2017-01-03", "2025-12-30"), 400, replace=False)))
        d = d.union(pd.DatetimeIndex(["2025-12-29", "2025-12-30"]))
        td = d + pd.Timedelta(days=1)
        td = td.where(d != pd.Timestamp("2025-12-30"), pd.Timestamp("2026-01-05"))
        n = len(d)
        parts.append(pd.DataFrame({"ticker": t, "date": d, "tdate": td, "rv": np.exp(rng.normal(-8, 0.5, n)), "y": 0.0, "yhat": rng.normal(-8, 0.4, n),
                                   "s2_tr": 0.3, "s2_val": 0.4}))
    return pd.concat(parts, ignore_index=True)


def test_reading_b_equals_pair_metrics_bitwise():
    """Чтение Б побитно равно `otchet_metrika.pair_metrics` (full, dev, тест 2019) на строках, очищенных по цели ≤ 31.12.2025."""
    rows = random_rows()
    ref = OM.pair_metrics(OM.clean(rows, OM.TMAX_FULL))
    got = MK.pair_two_readings(rows, ["exp", "T2a", "T2b"])
    assert set(got) == set(ref)
    for f in ref:
        assert got[f]["full_b"] == ref[f]["full"] and got[f]["dev"] == ref[f]["dev"] and got[f]["t19"] == ref[f]["t19"], f
        assert got[f]["full_a"] != ref[f]["full"]  # строки конца декабря 2025 (цель в январе) меняют число А


K14_H = {1: (0.482459, 0.482583), 5: (0.729579, 0.730143), 22: (0.901400, 0.904356)}


@pytest.mark.parametrize("h", sorted(K14_H))
def test_harj_k14_known_answer(h):
    """Ряд HAR-J K14.W62 (parquet записки) как «прогноз»: А и Б full — числа записки до 6 знаков (ITOG2/ZAPISKA_CHATAM.md)."""
    p = MK.K14_DIR / MK.k14_file(h)
    if not p.exists():
        pytest.skip(f"нет {p}")
    d = pd.read_parquet(p).rename(columns={"tp": "tdate"})
    m = MK.metrics_frame(d[["date", "ticker", "rv", "f", "tdate"]])
    a, b = K14_H[h]
    assert round(m["full_a"], 6) == a and round(m["full_b"], 6) == b
