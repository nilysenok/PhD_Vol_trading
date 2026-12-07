"""Помощники тестов листа ИТ-Л1 (сравнение с HAR-J K14): синтетика с известным ответом, независимый расчёт циклами и набор свойств `props(D)` для мутантов `st37_dm`.

Синтетика: 17 бумаг, три даты прогноза в каждом году 2017–2025 (10.01, 15.06, 30.12); у части бумаг июньские даты пропущены (разное число строк у бумаг — вес 1 / (17 · n бумаги) виден);
цель = дата + 2 дня (30.12 → январь следующего года, у 2025 года — 01.01.2026); потеря ряда b — число по бумаге, году и дате, потеря ряда x = b − δ. Ожидаемые числа — циклами по строкам.
"""
from __future__ import annotations

import importlib.util
from collections import defaultdict

import numpy as np
import pandas as pd

TICKERS = [f"T{k:02d}" for k in range(17)]
YEARS = range(2017, 2026)
CUT_DEV = pd.Timestamp("2021-12-31")


def scenario() -> tuple:
    """(x, b): кадры ticker, date, tdate, rv, loss."""
    rx, rb = [], []
    for k, t in enumerate(TICKERS):
        for y in YEARS:
            for j, md in enumerate(("01-10", "06-15", "12-30")):
                if (j == 1 and (k + y) % 3 == 0) or (j == 0 and k == 0 and y == 2018):  # у T00 строк на одну меньше: n бумаг в full не равны
                    continue
                d = pd.Timestamp(f"{y}-{md}")
                lb = 1.0 + 0.01 * k + 0.003 * (y - 2017) + 0.001 * j + (0.5 if y == 2022 else 0.0) + (0.2 if (y == 2021 and j == 2) else 0.0)
                delta = 0.05 * ((k % 4) - 1) + 0.01 * j + 0.002 * (y - 2017) + (0.3 if y == 2022 else 0.0)
                base = {"ticker": t, "date": d, "tdate": d + pd.Timedelta(days=2), "rv": 1.0 + 0.1 * k}
                rb.append({**base, "loss": lb})
                rx.append({**base, "loss": lb - delta})
    return pd.DataFrame(rx), pd.DataFrame(rb)


def in_window(w: str, d: pd.Timestamp, td: pd.Timestamp) -> bool:
    if w == "full":
        return 2017 <= d.year <= 2025
    if w == "bez2022":
        return 2017 <= d.year <= 2025 and d.year != 2022
    if w == "2019":
        return d.year == 2019
    if w == "dev":
        return d.year <= 2021 and td <= CUT_DEV
    raise KeyError(w)


def expected_m17(df: pd.DataFrame, w: str) -> float:
    """М17 окна циклами: среднее по бумагам среднего потери бумаги."""
    acc = defaultdict(list)
    for r in df.itertuples():
        if in_window(w, r.date, r.tdate):
            acc[r.ticker].append(r.loss)
    assert len(acc) == 17
    return float(np.mean([np.mean(v) for v in acc.values()]))


def expected_d(x: pd.DataFrame, b: pd.DataFrame, w: str) -> dict:
    """d_t циклами: {дата: сумма (потеря x − потеря b) / (17 · n бумаги)}."""
    lb = {(r.ticker, r.date): r.loss for r in b.itertuples()}
    rows = [(r.ticker, r.date, r.loss - lb[(r.ticker, r.date)]) for r in x.itertuples() if in_window(w, r.date, r.tdate)]
    n = defaultdict(int)
    for t, _, _ in rows:
        n[t] += 1
    out = defaultdict(float)
    for t, d, diff in rows:
        out[d] += diff / (17 * n[t])
    return dict(out)


def load_module(src_path, tmp_path, name: str, mutations=()):
    """Импорт копии модуля (с подмененными фрагментами) из временного каталога; фрагмент не найден — AssertionError."""
    s = open(src_path, encoding="utf-8").read()
    for old, new in mutations:
        assert old in s, f"фрагмент не найден: {old[:60]}"
        s = s.replace(old, new)
    p = tmp_path / f"{name}.py"
    p.write_text(s, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def props(D) -> dict:
    """Свойства модуля `D` (st37_dm или копия): True — верно. Упавшая функция — False."""
    x, b = scenario()
    out = {}

    def ok(name, fn):
        try:
            out[name] = bool(fn())
        except Exception:  # noqa: BLE001 — мутант может ломать что угодно: свойство не выполнено
            out[name] = False

    def W():
        return D.wide({"x": x, "b": b})

    for w in ("full", "bez2022", "2019", "dev"):
        ok(f"m17_{w}", lambda w=w: abs(D.m17_of(W(), "x", w) - expected_m17(x, w)) < 1e-12 and abs(D.m17_of(W(), "b", w) - expected_m17(b, w)) < 1e-12)
    for w in ("full", "bez2022", "2019"):
        ok(f"d_series_{w}", lambda w=w: _same_d(D.d_series(D.wide({"x": x, "b": b})[lambda t: D.mask(t, w)], "x", "b"), expected_d(x, b, w)))
        ok(f"sum_d_{w}", lambda w=w: abs(D.evaluate(W(), "x", "b", 5, w)["sum_d"] - (expected_m17(x, w) - expected_m17(b, w))) < 1e-12)
        ok(f"razn_znak_{w}", lambda w=w: D.evaluate(W(), "x", "b", 5, w)["razn"] < 0 and D.evaluate(W(), "b", "x", 5, w)["razn"] > 0)
    ok("self_zero", lambda: all(D.evaluate(D.wide({"x": x, "b": x}), "x", "b", 1, w)["razn"] == 0.0 and D.evaluate(D.wide({"x": x, "b": x}), "x", "b", 1, w)["sum_d"] == 0.0 for w in ("full", "bez2022", "2019")))
    ok("chain_additive", lambda: _chain_ok(D, x, b))
    ok("reading_a", lambda: _reading_ok(D))
    ok("refusal_rv", lambda: _refuses(lambda: D.wide({"x": x, "b": b.assign(rv=b["rv"] * 1.001)})))
    ok("refusal_16", lambda: _refuses(lambda: D.m17_of(D.wide({"x": x[x["ticker"] != "T00"], "b": b[b["ticker"] != "T00"]}), "x", "full")))
    return out


def _same_d(got: pd.Series, want: dict) -> bool:
    return len(got) == len(want) and all(abs(got[d] - v) < 1e-12 for d, v in want.items())


def _chain_ok(D, x, b) -> bool:
    mid = x.assign(loss=(x["loss"] + b["loss"]) / 2)
    Wt = D.wide({"k": b, "o": mid, "v": x})
    s1, s2 = D.evaluate(Wt, "o", "k", 5, "full"), D.evaluate(Wt, "v", "o", 5, "full")
    tot = D.evaluate(Wt, "v", "k", 5, "full")
    return abs(s1["razn"] + s2["razn"] - tot["razn"]) < 1e-12 and abs((1 + s1["razn_pct"] / 100) * (1 + s2["razn_pct"] / 100) - (1 + tot["razn_pct"] / 100)) < 1e-12


def _reading_ok(D) -> bool:
    """Строка с целью в январе 2026 входит (чтение А), строка с rv = 0 и строка без цели — нет."""
    fr = pd.DataFrame({"ticker": ["A", "A", "A", "A"], "date": pd.to_datetime(["2025-12-30", "2025-12-29", "2025-12-26", "2025-12-25"]),
                       "tdate": pd.to_datetime(["2026-01-02", "2025-12-31", None, "2025-12-30"]), "rv": [2.0, 2.0, 2.0, 0.0], "f": [1.0, 1.0, 1.0, 1.0]})
    s = D.to_series(fr)
    return len(s) == 2 and pd.Timestamp("2026-01-02") in set(s["tdate"]) and abs(float(s["loss"].iloc[0]) - (2.0 - np.log(2.0) - 1.0)) < 1e-12


def _refuses(fn) -> bool:
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        return type(e).__name__ == "Refusal"
    return False
