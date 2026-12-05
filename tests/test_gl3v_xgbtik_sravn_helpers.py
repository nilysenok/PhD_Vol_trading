"""Помощники тестов сравнения XGBoost / HAR-J: синтетика с известным ответом, независимый расчёт циклами и набор свойств `props(core)` для мутантов.

Синтетика: 17 бумаг, три даты прогноза в каждом году 2017–2025 (10.01, 15.06, 30.12); у части бумаг июньские даты пропущены (разное число строк); цель HAR-J = дата + 3 дня,
цель XGBoost = дата + 2 дня (30.12 → январь следующего года); одна строка с rv = 0 (потеря nan), одна — с repl. Потеря HAR-J — число по бумаге и году, потеря XGBoost = HAR-J − δ.
"""
from __future__ import annotations

import importlib.util
import math
from collections import defaultdict

import numpy as np
import pandas as pd

TICKERS = [f"T{k:02d}" for k in range(17)]
YEARS = range(2017, 2026)
CUT_FULL, CUT_DEV = pd.Timestamp("2025-12-31"), pd.Timestamp("2021-12-31")
REPL_KEY = ("T03", pd.Timestamp("2022-01-10"))
RV0_KEY = ("T05", pd.Timestamp("2020-01-10"))


def scenario() -> tuple:
    """(x, hj) — кадры x: ticker, date, tp, rv, loss; hj: ticker, date, tp, rv, loss, repl."""
    rx, rh = [], []
    for k, t in enumerate(TICKERS):
        for y in YEARS:
            for j, md in enumerate(("01-10", "06-15", "12-30")):
                if j == 1 and (k + y) % 3 == 0:
                    continue
                d = pd.Timestamp(f"{y}-{md}")
                rv = 0.0 if (t, d) == RV0_KEY else 1.0 + 0.1 * k
                lh = 1.0 + 0.01 * k + 0.003 * (y - 2017) + 0.001 * j
                delta = 0.05 * ((k % 4) - 1) + 0.01 * j + 0.002 * (y - 2017)
                nan = rv <= 0
                rh.append({"ticker": t, "date": d, "tp": d + pd.Timedelta(days=3), "rv": rv, "loss": np.nan if nan else lh, "repl": (t, d) == REPL_KEY})
                rx.append({"ticker": t, "date": d, "tp": d + pd.Timedelta(days=2), "rv": rv, "loss": np.nan if nan else lh - delta})
    return pd.DataFrame(rx), pd.DataFrame(rh)


def in_window(w: str, d: pd.Timestamp, tp: pd.Timestamp, rv: float, repl: bool) -> bool:
    """Независимое определение окна (цикл по строкам)."""
    if not (2017 <= d.year <= 2025 and tp <= CUT_FULL and rv > 0):
        return False
    return {"full": True, "dev": d.year <= 2021 and tp <= CUT_DEV, "2019": d.year == 2019, "full_bez2022": d.year != 2022, "full_bez_zamen": not repl}[w]


def reference(x: pd.DataFrame, hj: pd.DataFrame, w: str, h: int) -> dict:
    """М17 обеих, число бумаг «x лучше», ряд d_t и DM (лаг max(5, h − 1), ядро Бартлетта) — циклами, без pandas-агрегаций."""
    hrows = {(r.ticker, r.date): r for r in hj.itertuples()}
    qx, qh, per_date, n = defaultdict(list), defaultdict(list), defaultdict(list), 0
    for r in x.itertuples():
        b = hrows[(r.ticker, r.date)]
        if not in_window(w, r.date, b.tp, b.rv, b.repl):
            continue
        qx[r.ticker].append(r.loss)
        qh[r.ticker].append(b.loss)
        per_date[r.date].append(r.loss - b.loss)
        n += 1
    mx = {t: math.fsum(v) / len(v) for t, v in qx.items()}
    mh = {t: math.fsum(v) / len(v) for t, v in qh.items()}
    d = [math.fsum(per_date[k]) / len(per_date[k]) for k in sorted(per_date)]
    T, lag = len(d), max(5, h - 1)
    mean = math.fsum(d) / T
    c = [v - mean for v in d]
    lrv = math.fsum(v * v for v in c) / T
    for k in range(1, min(lag, T - 1) + 1):
        lrv += 2 * (1 - k / (lag + 1)) * math.fsum(c[t] * c[t - k] for t in range(k, T)) / T
    z = mean / math.sqrt(lrv / T)
    return {"n": n, "m17_x": math.fsum(mx.values()) / len(mx), "m17_h": math.fsum(mh.values()) / len(mh), "n_better": sum(mx[t] < mh[t] for t in mx), "dm": z,
            "p_two": math.erfc(abs(z) / math.sqrt(2)), "T": T, "n_tickers": len(mx)}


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


def props(core) -> dict:
    """Свойства модуля `core` на синтетике: True — верно. Упавшая функция — False у всех свойств."""
    x, hj = scenario()
    out = {}

    def ok(name, fn):
        try:
            out[name] = bool(fn())
        except Exception:  # noqa: BLE001 — мутант может ломать что угодно: свойство не выполнено
            out[name] = False
    M = core.merge_pair(x, hj)
    ok("merge_po_date_prognoza", lambda: len(M) == len(x) == len(hj))
    for w in core.WINDOWS:
        ref = reference(x, hj, w, 1)
        try:
            r = core.evaluate_window(M, w, 1)
        except Exception:  # noqa: BLE001
            r = None
        ok(f"stroki_{w}", lambda: r["n_rows"] == ref["n"])
        ok(f"m17_{w}", lambda: abs(r["m17_x"] - ref["m17_x"]) < 1e-12 and abs(r["m17_h"] - ref["m17_h"]) < 1e-12)
        ok(f"znak_raznosti_{w}", lambda: abs(r["razn"] - (ref["m17_x"] - ref["m17_h"])) < 1e-12)
        ok(f"luchshe_{w}", lambda: r["n_luchshe"] == ref["n_better"])
        ok(f"dm_{w}", lambda: abs(r["dm"] - ref["dm"]) < 1e-9 * max(1.0, abs(ref["dm"])))
        ok(f"p_dvuhstor_{w}", lambda: abs(r["p_two"] - ref["p_two"]) < 1e-12)
    ref22 = reference(x, hj, "full", 22)
    ok("lag_gorizonta", lambda: abs(core.evaluate_window(M, "full", 22)["dm"] - ref22["dm"]) < 1e-9 * abs(ref22["dm"]))
    d = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    z0 = 3.0 / math.sqrt(2.0 / 5.0)
    ok("dm_ruchnoj_lag0", lambda: abs(core.dm_hac(d, 0)["dm"] - z0) < 1e-12 and abs(core.dm_hac(d, 0)["p_two"] - math.erfc(z0 / math.sqrt(2))) < 1e-15)
    ok("dm_ruchnoj_lag2", lambda: abs(core.nw_lrv(d, 2) - (2 + 2 * (2 / 3) * 0.8 + 2 * (1 / 3) * (-0.2))) < 1e-12)
    ok("p_dvuhstor_otricat_z", lambda: abs(core.dm_hac(-d, 0)["p_two"] - math.erfc(z0 / math.sqrt(2))) < 1e-15)
    ok("m17_ne_po_strokam", lambda: abs(core.m17(core.per_ticker(M[core.mask(M, "full")])["lx"]) - reference(x, hj, "full", 1)["m17_x"]) < 1e-12)
    return out
