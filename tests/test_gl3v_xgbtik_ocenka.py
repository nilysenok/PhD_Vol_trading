"""xgbtik: оценка dev — известный ответ перебором, окно по t⁺ при чтении, 2019 не выдаётся, якоря ≥ 2022 не открываются; мутанты."""
from __future__ import annotations

import math

import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import ocenka as O0, store

TICKERS = list(data.TICKERS)
S2TR, S2VAL = 0.4, 0.2
CUT = pd.Timestamp("2021-12-31")


def ql(r):
    return r - math.log(r) - 1.0


def ratio(k, y, j):
    """r = RV / f строки j (0, 1 — внутри года; 2 — цель в следующем году): известна заранее."""
    return (1.0 + 0.1 * k + 0.05 * (y - 2017)) * (1.0 if j < 2 else 5.0)


def make(root, years=range(2017, 2023)):
    for y in years:
        for k, t in enumerate(TICKERS):
            rows = pd.DataFrame({"ticker": t, "date": pd.to_datetime([f"{y}-03-01", f"{y}-06-01", f"{y}-12-30"]),
                                 "tdate": pd.to_datetime([f"{y}-03-08", f"{y}-06-08", f"{y + 1}-01-05"]), "rv": 1.0, "y": 0.0,
                                 "yhat": [-math.log(ratio(k, y, j)) for j in range(3)], "s2_tr": S2TR, "s2_val": S2VAL})
            store.save(rows, {"stage": "T1", "ticker": t, "h": 5, "year": y}, "k", root)


def expected(form_shift):
    """Брутфорс: список (бумага, год даты, потеря) для строк окна dev: год 2017–2021, t⁺ ≤ 31.12.2021."""
    out = []
    for y in range(2017, 2022):
        for k, t in enumerate(TICKERS):
            for j, tp in enumerate([f"{y}-03-08", f"{y}-06-08", f"{y + 1}-01-05"]):
                if pd.Timestamp(tp) <= CUT:
                    out.append((t, y, ql(ratio(k, y, j) * math.exp(-form_shift))))
    return out


def props(o, root):
    opened, orig = [], pd.read_parquet
    pd.read_parquet = lambda p, *a, **k: (opened.append(str(p)), orig(p, *a, **k))[1]
    try:
        res = {(f, m): v for _, _, f, m, v in o.evaluate(o.DEV, ["T1"], root)}
    finally:
        pd.read_parquet = orig
    assert opened and not any("_2022" in p for p in opened), "открыт файл якоря 2022"
    for form, shift in (("exp", 0.0), ("T2a", S2TR / 2), ("T2b", S2VAL / 2)):
        e = expected(shift)
        per = {t: [q for tt, _, q in e if tt == t] for t in TICKERS}
        m17 = sum(sum(v) / len(v) for v in per.values()) / 17
        assert abs(res[(form, "M17")] - m17) < 1e-12, form
        assert abs(res[(form, "M16_bez_IRAO")] - sum(sum(v) / len(v) for t, v in per.items() if t != "IRAO") / 16) < 1e-12
        d1 = sum(sum(q for _, yy, q in e if yy == y) / sum(1 for _, yy, _ in e if yy == y) for y in range(2017, 2022)) / 5
        assert abs(res[(form, "D1")] - d1) < 1e-12
        y18 = [sum(q for tt, yy, q in e if tt == t and yy == 2018) / sum(1 for tt, yy, _ in e if tt == t and yy == 2018) for t in TICKERS]
        assert abs(res[(form, "god_2018")] - sum(y18) / 17) < 1e-12
        assert (form, "god_2019") not in res and (form, "M17_2019") not in res  # 2019 в окне dev не выдаётся
        assert abs(res[(form, "bumaga_SBER")] - sum(per["SBER"]) / len(per["SBER"])) < 1e-12


def test_ocenka_dev_known_answer(tmp_path):
    make(tmp_path)
    props(O0, tmp_path)


def test_ocenka_dev_never_opens_anchor_2022(tmp_path, monkeypatch):
    make(tmp_path)
    opened, orig = [], pd.read_parquet
    monkeypatch.setattr(pd, "read_parquet", lambda p, *a, **k: (opened.append(str(p)), orig(p, *a, **k))[1])
    O0.evaluate(O0.DEV, ["T1"], tmp_path)
    assert opened and not any("_2022" in p for p in opened)


def test_ocenka_dev_filter_at_read(tmp_path, monkeypatch):
    make(tmp_path)
    seen, orig = [], pd.read_parquet
    monkeypatch.setattr(pd, "read_parquet", lambda p, *a, **k: (seen.append(k.get("filters")), orig(p, *a, **k))[1])
    O0.evaluate(O0.DEV, ["T1"], tmp_path)
    assert seen and all(f == [("tdate", "<=", CUT)] for f in seen)


def test_ocenka_incomplete_window_is_skipped(tmp_path):
    make(tmp_path, years=range(2017, 2021))  # нет якоря 2021
    assert O0.evaluate(O0.DEV, ["T1"], tmp_path) == []


@pytest.mark.parametrize("old,new", [
    ('flt = [("tdate", "<=", tmax)] if tmax is not None else None', "flt = None"),  # строки с t⁺ > 2021 читаются
    ('("T2a", rows["s2_tr"] / 2), ("T2b", rows["s2_val"] / 2)', '("T2a", rows["s2_val"] / 2), ("T2b", rows["s2_tr"] / 2)'),  # перепутаны дисперсии
    ('"hide": (2019,)}\nFULL', '"hide": ()}\nFULL'),  # 2019 выдаётся
    ("years\": tuple(range(2017, 2022))", "years\": tuple(range(2017, 2023))"),  # якорь 2022 в dev
])
def test_ocenka_mutants_caught(tmp_path, old, new):
    make(tmp_path / "c")
    pkg = H.mutant(tmp_path, "ocenka.py", old, new)
    with pytest.raises(Exception):
        props(H.mod(pkg, "ocenka"), tmp_path / "c")
