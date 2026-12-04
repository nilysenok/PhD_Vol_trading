"""Оценка ячеек: `python3 -m models_v2.gl3v.xgbtik.ocenka --okno dev` (full — только по команде владельца).

Формы прогноза: exp(ŷ); Т2а = exp(ŷ + s²-обуч/2); Т2б = exp(ŷ + s²-вал/2); Т2п = exp(ŷ + s²-обуч/4). М17, D1, по бумагам, по годам — функциями проекта
(`common/m17.py`, `common/evalq.py`). Окно dev: даты прогноза 2017–2021 и цель t⁺ ≤ 31.12.2021; файлы якорей ≥ 2022 не открываются,
строки с t⁺ > 2021 не читаются (фильтр parquet). Годовая строка 2019 в окне dev не выдаётся (2019 — тестовый год, по команде).
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, evalq, m17

from . import store
from .consts import CELLS, DOC, EPS, HORIZONS, STAGES

DEV = {"years": tuple(range(2017, 2022)), "tmax": pd.Timestamp("2021-12-31"), "hide": (2019,)}
FULL = {"years": tuple(range(2017, 2026)), "tmax": None, "hide": ()}
FORMS = ("exp", "T2a", "T2b")  # формы по умолчанию; четвёртая (T2p) включается `st3_forms.enable()` в процессе единых команд листа 3
TICKERS = data.TICKERS


def read_stage(stage: str, h: int, years, tmax, root=CELLS) -> pd.DataFrame | None:
    """Строки прогноза ступени и h за годы якорей `years` (None — окно неполно). tmax — отсечка по дате цели при чтении."""
    names = ["ALL"] if STAGES[stage][1] else list(TICKERS)
    flt = [("tdate", "<=", tmax)] if tmax is not None else None
    parts = []
    for y in years:
        for t in names:
            pq, js = store.paths(stage, t, h, y, root)
            if not (pq.exists() and js.exists()):
                return None
            parts.append(pd.read_parquet(pq, filters=flt))
    return pd.concat(parts, ignore_index=True)


def form_frames(rows: pd.DataFrame) -> dict:
    """Формы прогноза из `FORMS` в формате evalq: (date, ticker, rv, f). Т2п (карточка, Т8): exp(ŷ + s²-обуч/4), без переобучения."""
    out = {}
    for name, add in (("exp", 0.0), ("T2a", rows["s2_tr"] / 2), ("T2b", rows["s2_val"] / 2), ("T2p", rows["s2_tr"] / 4)):
        if name not in FORMS:
            continue
        f = np.clip(np.exp(rows["yhat"] + add), EPS, None)
        out[name] = pd.DataFrame({"date": rows["date"], "ticker": rows["ticker"], "rv": rows["rv"], "f": f})
    return out


def metrics(rows: pd.DataFrame, win: dict) -> list:
    """Строки (форма, метрика, значение) для одной ступени и h: М17, М16 без IRAO, D1, по бумагам, по годам."""
    L = evalq.align(form_frames(rows))
    names, years = list(FORMS), list(win["years"])
    T = m17.per_ticker(L, names, years)
    out = [(f, "M17", float(v)) for f, v in m17.m17(T).items()]
    out += [(f, "M16_bez_IRAO", float(T.drop(index="IRAO")[f].mean())) for f in names if "IRAO" in T.index]
    out += [(f, "D1", float(v)) for f, v in evalq.d1(L, names, years).items()]
    out += [(f, f"bumaga_{t}", float(T.loc[t, f])) for t in T.index for f in names]
    if 2019 in years and 2019 not in win["hide"]:
        out += [(f, "M17_2019", float(v)) for f, v in m17.m17(m17.per_ticker(L, names, [2019])).items()]
    yr, _ = m17.m17_by_year(L, names, years)
    out += [(f, f"god_{y}", float(yr.loc[y, f])) for y in yr.index if y not in win["hide"] for f in names]
    return out


def evaluate(win: dict, stages: list, root=CELLS) -> list:
    res = []
    for st in stages:
        for h in HORIZONS:
            rows = read_stage(st, h, win["years"], win["tmax"], root)
            if rows is None:
                print(f"{st} h{h}: ячейки не готовы, пропуск")
                continue
            res += [(st, h) + r for r in metrics(rows, win)]
    return res


def register_full(stages: list) -> None:
    """POPYTKI.csv (только дополняется): ступень, впервые оценённая на full, — новая попытка (карточка п. 0.10)."""
    path = DOC / "POPYTKI.csv"
    old = list(csv.reader(open(path))) if path.exists() else []
    seen = {r[1] for r in old[1:]}
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if not old:
            w.writerow(["popytka", "stupen", "data_vremya", "chto_otkryto"])
        for st in [s for s in stages if s not in seen]:
            w.writerow([len(seen) + 1, st, f"{datetime.now():%d.%m.%Y %H:%M:%S}", "full 2017-2025 и 2019"])
            seen.add(st)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--okno", required=True, choices=["dev", "full"])
    ap.add_argument("--stupen", default=",".join(STAGES))
    a = ap.parse_args(argv)
    win = DEV if a.okno == "dev" else FULL
    if a.okno == "full":
        register_full(a.stupen.split(","))
    res = evaluate(win, a.stupen.split(","))
    path = DOC / f"OCENKA_{a.okno}.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stupen", "h", "forma", "metrika", "znachenie"])
        w.writerows(res)
    print(f"{datetime.now():%d.%m.%Y %H:%M:%S} окно {a.okno}: записано {len(res)} строк в {path}")
    for st, h, form, met, v in res:
        if met in ("M17", "D1", "M16_bez_IRAO"):
            print(f"{st:5s} h{h:<2d} {form:4s} {met:13s} {v:.4f}")


if __name__ == "__main__":
    main()
