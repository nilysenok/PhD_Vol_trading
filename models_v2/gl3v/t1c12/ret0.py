"""Р7-MR22, диагностика D0: коэффициент возврата к уровню (определение — `T4/C11/V1/diag/v2_term.py`, разд. 2).

Коэффициент возврата — наклон МНК внутри бумаги (ln F − ln RV^y) на (ln RV^m − ln RV^y), где RV^m — среднее RV за 22 сессии, RV^y — за 250 сессий (≥ 120), оба по строкам бумаги, кончающимся днём d.
У факта тот же наклон считается для ln y22. Малый коэффициент — прогноз быстро возвращается к долгому уровню; факт на dev — 0,479 (архитектор В1, потолок / просмотр).
Только dev (t⁺ ≤ 31.12.2021): кадры с t⁺ позже — отказ. Диагностика не выбирает и не принимает; правило ступени (б) HAR-J (карточка `T1/C12/CARD.md`) читает эту таблицу.

python3 -W ignore -m models_v2.gl3v.t1c12.ret0 --write | --check        (неизвестный флаг — rc 2 без записи; --check ничего не пишет)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.kal import render

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "docs/otchety/gl3v/T1/C12"
OUT = DOC / "D0_RETURN.csv"
T1, T3, KAL = ROOT / "data/regen/gl3v/T1", ROOT / "data/regen/gl3v/T3", ROOT / "data/regen/gl3v/KAL"
DEV_END = pd.Timestamp("2021-12-31")
KEY = ("date", "ticker")
BASE_SERIES = ("HAR-J FINAL КЛ0", "HAR-J FINAL КЛ1", "HAR-J J1b КЛ0", "LightGBM NOES s42", "LightGBM F3 (геом. 3 зёрен)")


def _read(path: Path) -> pd.DataFrame:
    d = pd.read_parquet(path)
    d["date"] = pd.to_datetime(d["date"])
    return d


def load_base() -> dict:
    """{имя: ln F} по ключу J1b dev (21 097 строк) и общий кадр ключа: date, ticker, rv, tp."""
    key = _read(T1 / "T1c10.J1b.KL0.dev.h22.parquet")
    kal = _read(KAL / "KAL.HARJ.KL1.dev.h22.parquet")
    at = lambda d, c: key[list(KEY)].merge(d[list(KEY) + [c]], on=list(KEY), how="left", validate="one_to_one")[c].to_numpy(float)  # noqa: E731
    f = {"HAR-J FINAL КЛ0": at(kal.assign(r=kal["f_s0"] / kal["c_s0"]), "r"), "HAR-J FINAL КЛ1": at(kal, "f_s0"), "HAR-J J1b КЛ0": key["f"].to_numpy(float),
         "LightGBM NOES s42": at(_read(T3 / "T3c3.NOES.h22.s42.parquet"), "f"), "LightGBM F3 (геом. 3 зёрен)": at(_read(T3 / "T3c3.F3.h22.s0.parquet"), "f")}
    return {k: np.log(v) for k, v in f.items()}, key[["date", "ticker", "rv", "tp"]]


def level_features(key: pd.DataFrame) -> pd.DataFrame:
    """ln RV^m (22) и ln RV^y (250, ≥ 120) по строкам бумаги dev-панели, кончающимся днём d. Плохой RV (≤ 0) — последнее положительное значение бумаги (Д4, как у архитектора)."""
    p = data.load("dev")[["date", "ticker", "rv"]].sort_values(["ticker", "date"]).reset_index(drop=True)
    p["rvx"] = p["rv"].where(p["rv"] > 0).groupby(p["ticker"]).ffill()
    g = p.groupby("ticker", sort=False)["rvx"]
    p["lrvm"] = np.log(g.transform(lambda s: s.rolling(22).mean()))
    p["lrvy"] = np.log(g.transform(lambda s: s.rolling(250, min_periods=120).mean()))
    return key[list(KEY)].merge(p[["date", "ticker", "lrvm", "lrvy"]], on=list(KEY), how="left", validate="one_to_one")


def within_slope(a: np.ndarray, b: np.ndarray, tickers: np.ndarray) -> float:
    """Наклон МНК a на b внутри бумаги (оба центрированы по бумаге)."""
    ca = pd.Series(a).groupby(tickers).transform(lambda s: s - s.mean()).to_numpy()
    cb = pd.Series(b).groupby(tickers).transform(lambda s: s - s.mean()).to_numpy()
    return float((ca * cb).sum() / (cb * cb).sum())


def return_coef(lnf: np.ndarray, lf: pd.DataFrame, tickers: np.ndarray) -> float:
    """Коэффициент возврата ряда ln F: наклон (ln F − lrvy) на (lrvm − lrvy) внутри бумаги."""
    return within_slope(lnf - lf["lrvy"].to_numpy(), lf["lrvm"].to_numpy() - lf["lrvy"].to_numpy(), tickers)


def rows_for(series: dict, key: pd.DataFrame) -> list:
    """Строки таблицы: факт и ряды. Кадр ключа обязан быть dev (t⁺ ≤ 31.12.2021); строки с NaN в ряду или признаках уровня — отказ."""
    if key["tp"].max() > DEV_END:
        raise ValueError("диагностика D0 — только dev: в кадре t⁺ позже 31.12.2021")
    lf, tk = level_features(key), key["ticker"].to_numpy()
    ly = np.log(key["rv"].to_numpy(float))
    need = np.column_stack([lf["lrvm"], lf["lrvy"], ly] + [np.asarray(v) for v in series.values()])
    if not np.isfinite(need).all():
        raise ValueError("в D0 есть нефинитные значения (ряд, ln y или признаки уровня)")
    fact = return_coef(ly, lf, tk)
    rows = [{"series": "факт ln y22", "n_rows": len(key), "return_coef": fact, "fact_coef": fact, "gap_to_fact": 0.0, "mean_ln_y_over_f": float("nan")}]
    for name, v in series.items():
        c = return_coef(np.asarray(v), lf, tk)
        rows.append({"series": name, "n_rows": len(key), "return_coef": c, "fact_coef": fact, "gap_to_fact": c - fact, "mean_ln_y_over_f": float(np.mean(ly - np.asarray(v)))})
    return rows


def build() -> pd.DataFrame:
    series, key = load_base()
    return pd.DataFrame(rows_for(series, key)).round(6)


def main(argv: list) -> int:
    if argv not in (["--write"], ["--check"]):
        print("флаги: --write | --check")
        return 2
    text = render.csv_text(build())
    if argv == ["--write"]:
        if OUT.exists():
            print("D0_RETURN.csv уже записан; перезапись запрещена")
            return 1
        OUT.write_text(text, encoding="utf-8")
        print(text)
        return 0
    ok = OUT.exists() and OUT.read_text(encoding="utf-8") == text
    print("D0: совпал с пересборкой" if ok else "D0: РАСХОЖДЕНИЕ с пересборкой")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
