"""L3: выравнивание прогноза σ по дате не смотрит вперёд (dannye.md Д2) — и ТОЛЬКО оно.

Единица: σ на баре t берётся из строки прогноза с датой <= t (V41:1198-1213) и не меняется
при подмене прогнозов дат > t. Интеграция (реальный SBER, ~2.5 мин) — в конце файла.
Что тесты НЕ доказывают (П3, п. 6–7): отсутствие заглядывания через отбор параметров. Окно отбора
в исходном коде диссертации включает год теста Y; это свойство зафиксировано отдельными тестами
`..._okno_otbora_...` (синтетический ряд дат, без прогона сеток) и не исправляется.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_S = Path(__file__).resolve().parents[2] / "scripts" / "diap"
sys.path[:0] = [str(_S), str(_S / "legacy_c22a4b3")]

import l3_dvizhok as dv  # noqa: E402


def _forecast(dates, base=0.01):
    return pd.DataFrame({"date": dates, "ticker": "X",
                         "sigma_h1": base + np.arange(len(dates)) * 1e-4,
                         "sigma_h5": base + np.arange(len(dates)) * 2e-4,
                         "sigma_h22": base + np.arange(len(dates)) * 3e-4})


def test_l3_bezzagljad_vyravnivanie_sigma_to_zhe_chislo_na_date_bara():
    bars = pd.bdate_range("2020-01-06", periods=40)
    vp = _forecast(bars)
    sig = dv._sigma_dict(vp, "X", bars, len(bars))
    np.testing.assert_allclose(sig["h1"], vp["sigma_h1"].values)  # день t -> прогноз дня t, не t+1


def test_l3_bezzagljad_vyravnivanie_podmena_buduschih_dat_ne_menyaet_proshloe():
    bars = pd.bdate_range("2020-01-06", periods=40)
    vp = _forecast(bars)
    vp2 = vp.copy()
    t = 20
    vp2.loc[t + 1:, ["sigma_h1", "sigma_h5", "sigma_h22"]] = 9.9  # подмена дат > t
    a = dv._sigma_dict(vp, "X", bars, 40)
    b = dv._sigma_dict(vp2, "X", bars, 40)
    for h in a:
        np.testing.assert_array_equal(a[h][:t + 1], b[h][:t + 1])
        assert (b[h][t + 1:] == 9.9).all()


def test_l3_bezzagljad_vyravnivanie_bar_bez_prognoza_beret_proshlyj_ne_budushchij():
    bars = pd.bdate_range("2020-01-06", periods=10)
    vp = _forecast(bars[[0, 1, 5, 6, 7, 8, 9]])  # прогнозов за 3–5-й бары нет
    s = dv._sigma_dict(vp, "X", bars, 10)["h1"]
    assert s[3] == s[2] == s[1]                   # дыра: берётся последний известный
    assert s[5] == vp["sigma_h1"].values[2]


def test_l3_bezzagljad_vyravnivanie_do_nachala_prognozov_nan():
    bars = pd.bdate_range("2020-01-06", periods=10)
    vp = _forecast(bars[4:])
    s = dv._sigma_dict(vp, "X", bars, 10)["h1"]
    assert np.isnan(s[:4]).all() and not np.isnan(s[4:]).any()


# ── свойство исходного кода: окно отбора включает год теста Y (П3 п. 6–7; не исправляется) ──
LEG = _S / "legacy_c22a4b3"
DATES_Y = pd.bdate_range("2017-01-02", "2026-01-30")
# файл, номера строк «_, <конец> = _year_bounds(dates, test_year)»: A (train_end), B/C (val_end), D (V4)
ISHODNYE = {"strategies_walkforward_v4_1.py": {"train_end": [207, 426], "val_end": [618, 732, 919]},
            "strategies_walkforward_v4.py": {"val_end": [908]}}


def _vs():
    import strategies_walkforward_v4_1 as v41
    return v41


@pytest.mark.parametrize("y", [2022, 2023, 2024, 2025])
def test_l3_bezzagljad_okno_otbora_vklyuchaet_god_Y(y):
    """_year_bounds(dates, Y)[1] — индекс 1 января Y+1: срез [..:конец] содержит все даты года Y.
    Мутация «конец = 1 января Y» (окно без года Y) делает последнее условие ложным."""
    ys, ye = _vs()._year_bounds(DATES_Y, y)
    assert pd.Timestamp(DATES_Y[ye]) >= pd.Timestamp(f"{y + 1}-01-01")
    last_in = pd.Timestamp(DATES_Y[ye - 1])
    assert last_in.year == y and last_in >= pd.Timestamp(f"{y}-12-25")  # последний день окна — конец года Y
    assert pd.Timestamp(DATES_Y[ys]).year == y                          # а начало года Y внутри окна
    assert ys < ye - 200
    # B/C/D: начало окна — 1 января 2021 (индекс конца 2020 года)
    v0 = _vs()._year_bounds(DATES_Y, 2020)[1]
    assert pd.Timestamp(DATES_Y[v0]).year == 2021 and pd.Timestamp(DATES_Y[v0 - 1]).year == 2020


def test_l3_bezzagljad_okno_otbora_v_ishodnom_kode_beretsya_do_konca_goda_Y():
    """Строки исходного кода (V41:207, 426, 618, 732, 919; V4:908) берут конец окна как _year_bounds(dates, test_year)[1];
    замена на test_year - 1 или test_year + 1 (другое окно) ломает тест. Файлы побайтно равны коммиту c22a4b3 (L3)."""
    for fn, grp in ISHODNYE.items():
        lines = (LEG / fn).read_text().splitlines()
        for kind, nums in grp.items():
            for n in nums:
                assert lines[n - 1].strip() == f"_, {kind} = _year_bounds(dates, test_year)", f"{fn}:{n}: {lines[n - 1]!r}"
    v41 = (LEG / "strategies_walkforward_v4_1.py").read_text().splitlines()
    assert "train_mask[WARMUP:train_end] = True" in "\n".join(v41[210:214])  # A: [WARMUP; 1 января Y+1)
    assert "val_mask[val_start:val_end] = True" in "\n".join(v41[618:624])  # B: [01.01.2021; 1 января Y+1)


def test_l3_bezzagljad_okno_otbora_B_sigma_median_po_vsemu_ryadu():
    """V41 ~648: sigma_median B считается по всему ряду σ, включая будущее после года Y (П3 п. 6)."""
    lines = (LEG / "strategies_walkforward_v4_1.py").read_text().splitlines()
    for n in (664, 778):  # S5, S6: σ без среза по окну отбора и по году
        assert lines[n - 2].strip() == "sigma_pos = sigma[sigma > 1e-6]"
        assert lines[n - 1].strip() == "sigma_median = np.nanmedian(sigma_pos) if len(sigma_pos) > 0 else 0.02"


# ── интеграция: настоящий движок на SBER (~2,5 мин), подмена прогнозов дат >= 2024-01-01 ──
DANNYE = Path(__file__).resolve().parents[2] / "moex_volatility/results/final/strategies/data"
CUT = pd.Timestamp("2024-01-01")


@pytest.mark.skipif(not (DANNYE / "vpred_aligned.parquet").exists(), reason="нет данных диссертации")
def test_l3_bezzagljad_integr_sber_podmena_prognozov_posle_cut():
    daily = pd.read_parquet(DANNYE / "ohlcv_daily_full.parquet")
    vp = pd.read_parquet(DANNYE / "vpred_aligned.parquet")
    vp2 = vp.copy()
    m = vp2["date"] >= CUT
    for c in ("sigma_h1", "sigma_h5", "sigma_h22"):
        vp2.loc[m, c] = vp2.loc[m, c] * 3 + 0.01
    k = ["strategy", "approach", "test_year", "date"]
    base = pd.DataFrame(dv.pozicii_tikera("SBER", daily, vp)[0], columns=dv.COLUMNS)
    new = pd.DataFrame(dv.pozicii_tikera("SBER", daily, vp2)[0], columns=dv.COLUMNS)
    j = base.merge(new, on=k, suffixes=("_b", "_n"))
    assert len(j) == len(base) == len(new)
    izm = (j["position_b"] - j["position_n"]).abs() > 1e-9
    assert not izm[j["date"] < CUT].any(), "позиция дня t < cut изменилась при подмене прогнозов дат >= cut"
    assert izm[j["date"] >= CUT].any(), "тест без силы: подмена не меняет ни одной позиции после cut"
    assert not izm[j["approach"] == "A"].any()  # подход A от прогнозов не зависит
