"""HARJ-CENTR, T9: планки 2 / 1,5 / 1 % по D и условие D_Б ≤ 2 %; граница включается; знак отклонения (факт / цель − 1: ниже цели — минус); чтение Б отбрасывает ровно строки с датой цели `tp` позже 31.12.2025.
Мутанты: граница планки не включается; D_Б не учитывается; знак отклонения потерян; чтение Б по дате прогноза; чтение Б строго «раньше» (теряет 31.12.2025)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_centr import ct_metr as M, ct_spec as S, ct_vyhody as VY
from tests.test_gl3v_harj_centr_kit import cell, killed_assert, load_mutant

MM = "models_v2.gl3v.harj_centr.ct_metr"


def check_bands(Mm) -> None:
    p = Mm.planka
    assert p(2.0, 2.0) == 0 and p(1.5, 1.0) == 1 and p(1.0, 0.5) == 2 and p(0.0, 0.0) == 2  # границы включаются
    assert p(2.0000001, 1.0) is None and p(1.5000001, 1.0) == 0 and p(1.0000001, 1.0) == 1
    assert p(0.5, 2.5) is None and p(1.9, 2.0000001) is None  # планка 0 держится в обоих чтениях; 1 и 2 её требуют
    assert p(1.0, 2.0) == 2 and p(1.4, 1.99) == 1


def check_sign(Mm) -> None:
    dv = Mm.deviations({1: 0.4896, 5: 0.7252, 22: 0.882}, {1: 0.3, 5: 0.41, 22: 0.46})
    assert dv[("F", 1)] == pytest.approx(2.0, abs=1e-9) and dv[("F", 5)] == pytest.approx(-1.99999999, abs=1e-6) and dv[("F", 22)] == pytest.approx(-2.0, abs=1e-9)
    assert dv[("T", 1)] > 0 > dv[("T", 5)] and dv[("T", 22)] > 0
    assert Mm.dist({1: 0.4896, 5: 0.7252, 22: 0.882}, {1: 0.3, 5: 0.41, 22: 0.46}) == pytest.approx(2.0, abs=1e-6)


def frame17() -> pd.DataFrame:
    """17 бумаг: строка 1 (дата 2024, цель 2024, прогноз = факт → потеря 0); строка 2 — дата 30.12.2025, цель 29.01.2026, f = 2·rv; строка 3 — цель РОВНО 31.12.2025, f = 2·rv."""
    rows = []
    for t in S.TICKERS:
        rows += [(t, "2024-03-01", "2024-03-04", 1.0, 1.0), (t, "2025-12-30", "2026-01-29", 1.0, 2.0), (t, "2025-12-02", "2025-12-31", 1.0, 2.0)]
    d = pd.DataFrame(rows, columns=["ticker", "date", "tp", "rv", "f"])
    d["date"], d["tp"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tp"])
    return d


Q = 0.5 + np.log(2.0) - 1.0  # QLIKE строки с f = 2·rv: r − ln r − 1 при r = 0,5


def check_reading_b(Mm) -> None:
    d = frame17()
    kept = Mm.reading_b(d)
    assert len(kept) == 2 * 17 and (kept["tp"] <= pd.Timestamp("2025-12-31")).all()
    assert set(kept["date"].dt.strftime("%Y-%m-%d")) == {"2024-03-01", "2025-12-02"}  # отброшена ровно строка с tp 29.01.2026
    assert Mm.m17_full(d) == pytest.approx((0 + Q + Q) / 3, abs=1e-12)  # чтение А: все три строки
    assert Mm.m17_full_b(d) == pytest.approx((0 + Q) / 2, abs=1e-12)  # чтение Б: без строки с tp в 2026


def test_bands_boundaries_and_d_b():
    check_bands(M)


def test_sign_of_deviation():
    check_sign(M)


def test_reading_b_drops_exactly_rows_with_target_after_2025():
    check_reading_b(M)
    assert M.planka_text(None) == "нет" and M.planka_text(0) == "0"


def test_stupen_row_planka_and_d_b():
    c = cell(0.625, (1, 5), 66, 1.0)
    num = {"full": {1: 0.4896, 5: 0.7252, 22: 0.882}, "full_b": {1: 0.4896, 5: 0.7252, 22: 0.8848}, "test": {1: 0.3, 5: 0.41, 22: 0.46}, "zam": {1: 1, 5: 0, 22: 0}, "zam_up": {1: 1, 5: 0, 22: 0}, "zam_t": {1: 0, 5: 0, 22: 0},
           "zam_up_t": {1: 0, 5: 0, 22: 0}, "new_info": {1: 0, 5: 0, 22: 0}, "sha_full": {1: "a", 5: "b", 22: "c"}, "sha_test": {1: "d", 5: "e", 22: "f"}}
    r = VY.stupen_row(c, num)
    assert r["D_%"] == pytest.approx(2.0, abs=1e-6) and r["D_B_%"] == pytest.approx(max(2.0, abs(0.8848 / 0.9 - 1) * 100), abs=1e-6)
    assert r["planka"] == "0" and r["bez_novoj_informacii_testa"] is True and r["parametrov_na_bumagu"] == 7
    assert r["full_h1"] == 0.4896 and r["otkl_full_h5_%"] < 0


@pytest.mark.parametrize("old,new,tag", [("if d > BANDS[0] + EPS_BAND or d_b > BANDS[0] + EPS_BAND:", "if d >= BANDS[0] or d_b > BANDS[0] + EPS_BAND:", "excl"),
                                         ("if d > BANDS[0] + EPS_BAND or d_b > BANDS[0] + EPS_BAND:", "if d > BANDS[0] + EPS_BAND:", "nodb"),
                                         ("return 2 if d <= BANDS[2] + EPS_BAND else 1 if d <= BANDS[1] + EPS_BAND else 0", "return 2 if d <= BANDS[2] + EPS_BAND else 1 if d <= BANDS[0] + EPS_BAND else 0", "b15")])
def test_mutants_of_bands_caught(old, new, tag):
    assert killed_assert(check_bands, load_mutant(MM, old, new, tag))


def test_mutant_sign_lost_caught():
    m = load_mutant(MM, "    return PM.deviations(full, test)\n\n\ndef dist", "    return {k: abs(v) for k, v in PM.deviations(full, test).items()}\n\n\ndef dist", "sign")
    assert killed_assert(check_sign, m)


@pytest.mark.parametrize("old,new,tag", [('return fr[pd.to_datetime(fr["tp"]) <= LAST_B]', 'return fr[pd.to_datetime(fr["date"]) <= LAST_B]', "bydate"),
                                         ('return fr[pd.to_datetime(fr["tp"]) <= LAST_B]', 'return fr[pd.to_datetime(fr["tp"]) < LAST_B]', "strict")])
def test_mutants_of_reading_b_caught(old, new, tag):
    assert killed_assert(check_reading_b, load_mutant(MM, old, new, tag))
