"""HARJ-OKNO, показатели на синтетике с известным ответом: у всех 17 бумаг одинаковые строки, потеря QLIKE строки = r − ln r − 1 задана через r = rv/f (r = e → e − 2; r = 1 → 0; r = 2 → 1 − ln 2; r = ½ → ln 2 − ½).
Год — по дате прогноза (строка с датой 30.12.2025 и целью в январе 2026 — год 2025); период А не содержит 2026, период Б содержит; строка rv ≤ 0 не входит в потери, но входит в долю замен (замены / все строки ряда); среднее по годам — девять лет 2017–2025, 2026 отдельной строкой.
Мутанты: M10а год по дате цели, M10б 2026 входит в период А; M11 доля замен по строкам rv > 0 (прежнее определение); тест 2019 принимает только отдельный прогон; правила сверки с ожиданиями на границе."""
from __future__ import annotations

import math
from unittest import mock

import numpy as np
import pandas as pd

from models_v2.gl3v.harj_okno import ok_metriki as MK, ok_sverka as SV, ok_spec as S
from tests.s_harj_pod_kit import killed

E = math.e
TICKERS = [f"T{k:02d}" for k in range(17)]
LOSS = {"e": E - 2.0, "one": 0.0, "two": 1.0 - math.log(2.0), "half": math.log(2.0) - 0.5}
RATIO = {"e": E, "one": 1.0, "two": 2.0, "half": 0.5}


def rows(date: str, tp: str, kind: str, n: int, repl_first: bool = False, rv: float = 1.0) -> list:
    out = []
    for i in range(n):
        out.append({"date": pd.Timestamp(date) + pd.Timedelta(days=i), "rv": rv, "f": rv / RATIO[kind], "tp": pd.Timestamp(tp) + pd.Timedelta(days=i), "repl": bool(repl_first and i == 0)})
    return out


def build(extra_zero_rv: bool = True) -> dict:
    """full: 2017 — 2 строки (потеря e − 2, у первой замена), 2018 — 3 (потеря 0), 2025 — 1 (потеря 1 − ln 2; цель — январь 2026); y2026: 2 строки (ln 2 − ½) + строка rv = 0 с заменой."""
    full, y26 = [], []
    for t in TICKERS:
        r = rows("2017-06-01", "2017-06-02", "e", 2, True) + rows("2018-06-01", "2018-06-02", "one", 3) + rows("2025-12-30", "2026-01-05", "two", 1)
        z = rows("2026-01-15", "2026-01-20", "half", 2) + (rows("2026-01-20", "2026-01-21", "half", 1, True, rv=0.0) if extra_zero_rv else [])
        for lst, dst in ((r, full), (z, y26)):
            d = pd.DataFrame(lst)
            d.insert(1, "ticker", t)
            d["step"], d["n_train"], d["anchor"], d["f_nof"] = 2017, 300, "a", d["f"]
            dst.append(d)
    return {"full": {1: pd.concat(full, ignore_index=True)}, "y2026": {1: pd.concat(y26, ignore_index=True)}}


A_POOL = (2 * LOSS["e"] + 0.0 + LOSS["two"]) / 6
B_POOL = (2 * LOSS["e"] + 0.0 + LOSS["two"] + 2 * LOSS["half"]) / 8
A_MEAN_YEARS = (LOSS["e"] + 0.0 + LOSS["two"]) / 3
B_MEAN_YEARS = A_MEAN_YEARS  # определение (журнал, 16:35): среднее по годам — только годы 2017–2025 (здесь годы с данными: 2017, 2018, 2025); 2026 в него не входит
B_MEAN_WITH_2026 = (LOSS["e"] + 0.0 + LOSS["two"] + LOSS["half"]) / 4  # прежнее определение (2026 — десятый год): теперь неверно


def check_periods(R=None) -> None:
    R = R or build()
    a, b, g = MK.row_period(R, 1, "A"), MK.row_period(R, 1, "B"), MK.row_2026(R, 1)
    assert abs(a["m17"] - A_POOL) < 1e-12 and abs(b["m17"] - B_POOL) < 1e-12, (a["m17"], A_POOL, b["m17"], B_POOL)
    assert abs(a["m17_sred_godovykh"] - A_MEAN_YEARS) < 1e-12 and a["n_let"] == 3, a
    assert abs(b["m17_sred_godovykh"] - B_MEAN_YEARS) < 1e-12 and b["n_let"] == 3, b  # 2026 не входит: лет с данными 3, не 4
    assert abs(b["m17_sred_godovykh"] - B_MEAN_WITH_2026) > 1e-2, "в среднее по годам попал неполный 2026 год"
    assert abs(g["m17"] - LOSS["half"]) < 1e-12 and g["n_bumag"] == 17, g  # 2026 — отдельная строка со своим числом
    assert (g["n_strok"], g["n_zamen"]) == (17 * 3, 17), g  # строки якоря 2026: две с потерей half и одна rv = 0 — все в знаменателе
    assert (a["n_strok"], b["n_strok"], a["n_zamen"], b["n_zamen"]) == (17 * 6, 17 * 9, 17, 34), (a, b)  # в А нет строк 2026; в Б — все 9 строк бумаги, включая rv = 0
    y = MK.year_m17(MK.losses(MK.frames(R, 1, "B")), S.YEARS_B)
    assert abs(y[2025] - LOSS["two"]) < 1e-12 and abs(y[2026] - LOSS["half"]) < 1e-12 and abs(y[2017] - LOSS["e"]) < 1e-12, y


def test_periods_years_and_2026_row_known_answer():
    check_periods()


def test_mean_of_years_excludes_incomplete_2026():
    """Меняем только строки 2026 года: среднее по годам периода Б (девять лет 2017–2025) не двигается, строка 2026 — двигается."""
    R = build()
    R2 = {"full": R["full"], "y2026": {1: R["y2026"][1].assign(f=R["y2026"][1]["f"] * 3.0)}}
    b, b2 = MK.row_period(R, 1, "B"), MK.row_period(R2, 1, "B")
    assert b["m17_sred_godovykh"] == b2["m17_sred_godovykh"] and b["n_let"] == b2["n_let"] == 3
    assert MK.row_2026(R, 1)["m17"] != MK.row_2026(R2, 1)["m17"]


def test_m10a_year_by_target_date_is_caught():
    orig = MK.losses
    with mock.patch.object(MK, "losses", lambda fr, nof=False: orig(fr.assign(date=fr["tp"]), nof)):
        assert killed(check_periods), "мутант «год по дате цели» не пойман"


def test_m10b_2026_inside_period_a_is_caught():
    orig = MK.frames
    with mock.patch.object(MK, "frames", lambda r, h, p: orig(r, h, "B")):
        assert killed(check_periods), "мутант «2026 входит в период А» не пойман"


def test_period_a_does_not_change_when_2026_rows_change():
    R = build()
    R2 = {"full": R["full"], "y2026": {1: R["y2026"][1].assign(f=R["y2026"][1]["f"] * 3.0)}}
    assert MK.row_period(R, 1, "A")["m17"] == MK.row_period(R2, 1, "A")["m17"] and MK.row_period(R, 1, "B")["m17"] != MK.row_period(R2, 1, "B")["m17"]


def test_replacement_share_is_over_all_rows_including_rv_nonpositive():
    """Определение (журнал, 16:35): доля замен = замены / ВСЕ строки ряда за период, включая строки rv ≤ 0 (в знаменателе и числителе)."""
    R = build()
    r = MK.repl_stat(pd.concat([R["full"][1], R["y2026"][1]], ignore_index=True))
    # по бумаге: 6 строк full + 3 строки 2026 (в т. ч. одна rv = 0 с заменой) = 9; замены: первая строка 2017 и строка rv = 0 = 2
    assert (r["n_zamen"], r["n_strok"]) == (34, 17 * 9) and abs(r["dolya_zamen_pct"] - 100.0 * 34 / 153) < 1e-12, r
    n_rv0 = int((pd.concat([R["full"][1], R["y2026"][1]])["rv"] <= 0).sum())
    assert n_rv0 == 17 and r["n_strok"] - n_rv0 == 17 * 8, "знаменатель обязан включать 17 строк rv = 0 (153, не 136)"
    a = MK.repl_stat(R["full"][1])
    assert (a["n_zamen"], a["n_strok"]) == (17, 17 * 6) and abs(a["dolya_zamen_pct"] - 100.0 * 17 / 102) < 1e-12, a

    def mutant(fr):  # M11 (прежнее определение): доля по строкам rv > 0
        d = fr[fr["rv"] > 0]
        return {"n_zamen": int(d["repl"].sum()), "n_strok": int(len(d)), "dolya_zamen_pct": 100.0 * int(d["repl"].sum()) / len(d)}

    full_b = pd.concat([R["full"][1], R["y2026"][1]], ignore_index=True)
    assert mutant(full_b)["dolya_zamen_pct"] != r["dolya_zamen_pct"]
    with mock.patch.object(MK, "repl_stat", mutant):
        assert killed(lambda: _assert_share(full_b, r)), "мутант «доля по строкам rv > 0» не пойман"


def _assert_share(fr: pd.DataFrame, want: dict) -> None:
    assert MK.repl_stat(fr)["dolya_zamen_pct"] == want["dolya_zamen_pct"]


def test_pairs_stat_min_and_median():
    fr = pd.DataFrame({"ticker": ["A", "A", "B", "B", "C"], "anchor": ["x", "x", "x", "y", "x"], "n_train": [100, 100, 300, 500, 200]})
    p = MK.pairs_stat(fr)
    assert (p["n_par_min"], p["n_par_med"], p["n_regressij"]) == (100, 250.0, 4)  # регрессии: A/x=100, B/x=300, B/y=500, C/x=200


def test_test2019_accepts_only_separate_run_and_known_value():
    parts = []
    for t in TICKERS:  # 2018 — две строки (потеря 0), 2019 — три (потеря e − 2)
        d = pd.DataFrame(rows("2018-05-01", "2018-05-02", "one", 2) + rows("2019-05-01", "2019-05-02", "e", 3))
        parts.append(d.assign(ticker=t, step=2019, n_train=251, anchor="test2019", f_nof=d["f"]))
    fr = pd.concat(parts, ignore_index=True)
    info = {"min_date": "2017-01-03", "max_date": "2017-12-28", "max_tp": "2017-12-29"}
    R = {S.BASE: {"test": {h: fr for h in S.HORIZONS}, "test_info": {h: info for h in S.HORIZONS}}}
    t = MK.test_table(R)
    assert len(t) == 3 and (abs(t["m17_test2019"] - LOSS["e"]) < 1e-12).all() and (abs(t["m17_val2018"]) < 1e-12).all() and (t["n_2019"] == 17 * 3).all()
    assert (t["otkl_ot_bazy_pct"] == 0.0).all() and (t["n_par_min"] == 251).all() and (t["obuchenie_ot"] == "2017-01-03").all()
    bad = {S.BASE: {"test": {h: fr.assign(anchor="2019-01-01") for h in S.HORIZONS}, "test_info": R[S.BASE]["test_info"]}}
    try:
        MK.test_table(bad)
        raise AssertionError("срез общего ряда принят как тест 2019")
    except ValueError:
        pass


def table(shares: dict) -> pd.DataFrame:
    return pd.DataFrame([{"okno": w, "h": h, "period": "A", "dolya_zamen_pct": v[h]} for w, v in shares.items() for h in S.HORIZONS])


def test_expectation_5_threshold_two_times():
    base = {1: 0.4, 5: 0.1, 22: 0.1}
    assert SV.e5(table({"OK.W1": {h: 2 * v for h, v in base.items()}, S.BASE: base}))[0]
    assert not SV.e5(table({"OK.W1": {1: 0.79, 5: 0.2, 22: 0.2}, S.BASE: base}))[0]
    assert SV.e5(table({"OK.W1": {1: 0.1, 5: 0.1, 22: 0.1}, S.BASE: {1: 0.0, 5: 0.0, 22: 0.0}}))[0]  # у базового нет замен — отношение бесконечно


def test_expectation_3_sign():
    def tt(w_val: float) -> pd.DataFrame:
        r = [{"okno": w, "h": h, "m17_test2019": 1.0 if w == S.BASE else w_val, "otkl_ot_bazy_pct": 0.0 if w == S.BASE else 100 * (w_val - 1.0)} for w in (*S.SHORT, S.BASE) for h in S.HORIZONS]
        return pd.DataFrame(r)

    assert SV.e3(tt(1.1))[0] and not SV.e3(tt(0.9))[0] and not SV.e3(tt(1.0))[0]
    assert np.isfinite(SV.e3(tt(0.9))[2][0].count("%"))
