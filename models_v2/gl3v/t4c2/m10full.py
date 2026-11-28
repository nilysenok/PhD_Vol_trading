"""Склад состояний M10 для full 2017–2025 (Р4-H1, Ж-314 п. 5, толкование (41)): бары ≤ 2025-12-31, 17 бумаг, только для gl3v главы 3.

  python3 -W ignore -m models_v2.gl3v.t4c2.m10full --write   строит `C1_m10_tables.full.parquet` (только новый файл; прежний склад r2 не трогается)
  python3 -W ignore -m models_v2.gl3v.t4c2.m10full --check   сверка: даты ≤ 2025-12-31, 17 бумаг, часть ≤ 2021 побитно равна складу r2, sha кода

Столбцы — как `c1_m10.day_table` (rvc, lg, e, z2, z3, xD, xDr); состояния фильтра W1-A (xW, xWs, xWp) здесь НЕ считаются (NaN): цепочка D1 их не читает
(↺ 1 листа Р4-H1: ступени W на full не строятся; откат — `c1_m10.filter_states` с годами до 2025). Чтение баров — `c1_m10.load_main` (фильтр `begin < 2026-01-01`
при чтении, страховка `ScopeError`).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.t4 import c1_m10 as M

OUT = M.ROOT / "data/regen/gl3v/T4/C1_m10_tables.full.parquet"
OLD = M.ROOT / "data/regen/gl3v/T4/C1_m10_tables.r2.parquet"
SAME = ["K", "rvc", "lg", "e", "z2", "z3", "xD", "xDr"]
STATES_OFF = ["xW", "xWs", "xWp"]


def build_table() -> pd.DataFrame:
    parts = []
    for k, t in enumerate(data.TICKERS):
        tab, _ = M.day_table(t, k)
        parts.append(tab.assign(**{c: np.nan for c in STATES_OFF}))
        print("m10 full", t, len(tab), str(tab["date"].max().date()), flush=True)
    return pd.concat(parts, ignore_index=True)


def write() -> None:
    if OUT.exists():
        raise FileExistsError(f"{OUT.name} уже есть: перезапись отказана")
    df = build_table()
    if df["date"].max() > M.END:
        raise data.ScopeError(f"склад full: дата {df['date'].max().date()} > {M.END.date()}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    OUT.with_suffix(".json").write_text(json.dumps({"code_sha256": M.code_sha(), "max_date": str(df["date"].max().date()), "rows": len(df),
                                                    "tickers": int(df["ticker"].nunique()), "states_w_off": STATES_OFF}))


def load() -> pd.DataFrame:
    """Склад full (читает файл); отказ, если есть дата > 2025-12-31."""
    df = pd.read_parquet(OUT)
    if df["date"].max() > M.END:
        raise data.ScopeError("склад full содержит даты > 2025-12-31")
    return df


def check() -> list:
    """Список замечаний (пусто — ок). Ничего не пишет."""
    bad = []
    if not OUT.exists():
        return [f"нет {OUT.name}"]
    df, old = load(), pd.read_parquet(OLD)
    meta = json.loads(OUT.with_suffix(".json").read_text())
    if df["ticker"].nunique() != 17 or set(df["ticker"]) != set(data.TICKERS):
        bad.append("состав бумаг ≠ 17 бумаг gl3v")
    if meta["max_date"] != str(df["date"].max().date()) or meta["rows"] != len(df) or meta["code_sha256"] != M.code_sha():
        bad.append("json склада не сходится с файлом или кодом")
    if df.duplicated(["date", "ticker"]).any():
        bad.append("дубли ключей")
    j = old.merge(df, on=["date", "ticker"], how="left", suffixes=("", "_new"))
    if j["rvc_new"].isna().any():
        bad.append("часть дат склада r2 отсутствует в складе full")
    else:
        bad += [f"{c}: часть ≤ 2021 не равна складу r2" for c in SAME if not np.array_equal(j[c].to_numpy(float), j[c + "_new"].to_numpy(float), equal_nan=True)]
    if not ((df["date"] > pd.Timestamp("2021-12-31")) & (df["date"].dt.year <= 2025)).any():
        bad.append("нет сессий 2022–2025")
    return bad


if __name__ == "__main__":
    if sys.argv[1:] == ["--write"]:
        write()
        print("записано")
    elif sys.argv[1:] == ["--check"]:
        b = check()
        if b:
            raise SystemExit("замечания: " + "; ".join(b))
        print("ok")
    else:
        raise SystemExit(__doc__)
