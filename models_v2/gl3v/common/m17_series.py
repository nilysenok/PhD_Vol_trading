"""Перечень рядов сводки М17 (Ж-312, лист L0-M17 и Р2-B): описание `Ser`, загрузчики сохранённых файлов и список `series()`.

Выделено из `m17_table.py` (там остаётся счёт и вывод). Только чтение файлов: `data/regen/gl3v/*`, `moex_volatility/*`.
Ключ ряда = id из отчёта, где ряд назван (`T1U.K6x0`, `T3c3.F3`, `M7-GJRZ` → `gjrz`); `hs` — горизонты, на которых ряд существует.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import evalq
from .data import ROOT

R = ROOT / "data/regen/gl3v"
WF = ROOT / "moex_volatility/results/final/data/predictions_walkforward"
T19 = ROOT / "moex_volatility/data/predictions/test_2019"
V2B = ROOT / "moex_volatility/results/garch_10min_v2b"
HS = (1, 5, 22)
SEEDS = (42, 43, 44)


class NoSeries(Exception):
    """Ряда нет: сообщение — путь или причина."""


@dataclass(frozen=True)
class Ser:
    key: str
    label: str
    fam: str  # HAR / XGB / LGB / HYB / GJR / LSTM / GRU — для целей Ж-312 и подписей
    wins: tuple
    load: object  # h -> (list[DataFrame(date, ticker, rv, f)], list[Path])
    own: str | None = None  # ключ печатного ряда своей модели
    own_wins: tuple = ()  # окна, где сравнение с печатным рядом осмысленно
    hs: tuple = HS  # горизонты, на которых ряд существует (остальные в сводку не входят)


def _norm(df: pd.DataFrame, rv: str = "rv", f: str = "f") -> pd.DataFrame:
    d = df.rename(columns={rv: "rv", f: "f"})[["date", "ticker", "rv", "f"]].copy()
    d["date"] = pd.to_datetime(d["date"])
    return d[d["date"].dt.year >= 2017].reset_index(drop=True)  # 2016 — прогрев (T1), в D1/М17 не входит


def _read(p: Path) -> pd.DataFrame:
    if not p.exists():
        raise NoSeries(f"нет файла {p.relative_to(ROOT)}")
    return pd.read_parquet(p)


def _saved(key: str):
    return lambda h: ([_norm(evalq.from_saved(_read(WF / f"{key}_h{h}_annual.parquet")))], [WF / f"{key}_h{h}_annual.parquet"])


def _t19(path: Path, name: str):
    return lambda h: ([_norm(evalq.from_saved(_read(path / name.format(h=h))))], [path / name.format(h=h)])


def _plain(path: str, rv: str, f: str, seeds: bool = False):
    def load(h):
        ps = [R / path.format(h=h, s=s) for s in (SEEDS if seeds else (0,))]
        return [_norm(_read(p), rv, f) for p in ps], ps
    return load


def _t2(h):
    pre = "T2-FULL.r2" if h == 5 else "T2-FULL"  # h = 5 — спецификация r2 (T2/C1/C1_FULL.md, «## h = 5 (T2-FULL.r2)»)
    return _plain(f"T2/{pre}_h{{h}}_s{{s}}.parquet", "y", "F", True)(h)


def _gjrnow(h):
    (g,), pg = _plain("M7/M7-GJR-full_h{h}.parquet", "y", "f")(h)
    pn = R / "M7/M7-GJRNOW-full.parquet"
    now = _read(pn).rename(columns={"f": "f_now"})
    now["date"] = pd.to_datetime(now["date"])
    d = g[["date", "ticker", "rv"]].merge(now[["date", "ticker", "f_now"]], on=["date", "ticker"], how="left").rename(columns={"f_now": "f"})
    return [d], pg + [pn]


def _t4(h):
    return _plain("T4/T4.F.h{h}.parquet", "rv", "f")(h)


def _m7(k: str):
    return _plain(f"M7/M7-{k.upper()}-full_h{{h}}.parquet", "y", "f")


def _u(prefix: str, seeds: bool):
    """Ряды упрощения (цикл U, scope full): `U/<id>_h<h>[_s<s>].parquet`, цель y, прогноз f (T1U) или F (T2U)."""
    name = f"U/{prefix}_h{{h}}_s{{s}}.parquet" if seeds else f"U/{prefix}_h{{h}}.parquet"
    return _plain(name, "y", "F" if seeds else "f", seeds)


def series() -> list:
    wf = ("full", "dev", "y2019", "y2026")
    allw = wf
    s = [Ser("har_pr", "HAR-J печатный (диссертация)", "HAR", wf, _saved("har")),
         Ser("xgb_pr", "XGBoost печатный (диссертация)", "XGB", wf, _saved("xgboost")),
         Ser("lgb_pr", "LightGBM печатный (диссертация)", "LGB", wf, _saved("lightgbm")),
         Ser("hyb_pr", "Гибрид V1 печатный (диссертация)", "HYB", wf, _saved("hybrid_adaptive")),
         Ser("t1_k0", "HAR-J К0 (T1, воспроизведение)", "HAR", wf, _plain("T1/T1-FULL-K0_h{h}.parquet", "y", "f"), "har_pr", allw),
         Ser("t1_final", "HAR-J FINAL (T1)", "HAR", wf, _plain("T1/T1-FULL-FINAL_h{h}.parquet", "y", "f"), "har_pr", allw),
         Ser("t1_k3c", "HAR-J К3c (T1, диагностика)", "HAR", wf, _plain("T1/T1-FULL-K3c_h{h}.parquet", "y", "f"), "har_pr", allw),
         Ser("t2", "XGBoost T2 FULL (3 зерна)", "XGB", wf, _t2, "xgb_pr", allw),
         Ser("t3", "LightGBM T3 FULL (3 зерна)", "LGB", wf, _plain("T3/T3-FULL.h{h}.s{s}.parquet", "rv", "f", True), "lgb_pr", allw),
         Ser("t4_f", "Гибрид T4 C1 F (dev, шкала О)", "HYB", ("full", "dev", "y2019", "y2026"), _t4, "hyb_pr", ("dev", "y2019")),
         Ser("gjr", "GJR-GARCH многошаговый (M7, отвергнутая постановка)", "GJR", wf, _m7("gjr"), "gjr_t19", ("y2019",)),
         Ser("gjr_now", "GJR σ² дня t (M7, к1)", "GJR", wf, _gjrnow, "gjr_t19", ("y2019",)),
         Ser("lstm", "LSTM (M7)", "LSTM", wf, _m7("lstm"), "lstm_t19", ("y2019",)),
         Ser("gru", "GRU (M7)", "GRU", wf, _m7("gru"), "gru_t19", ("y2019",))]
    t = ("test2019",)
    s += [Ser("har_t19", "HAR-J печатный, тест 2019", "HAR", t, _t19(T19, "har_h{h}.parquet")),
          Ser("xgb_t19", "XGBoost печатный, тест 2019", "XGB", t, _t19(T19, "xgboost_h{h}.parquet")),
          Ser("lgb_t19", "LightGBM печатный, тест 2019", "LGB", t, _t19(T19, "lightgbm_h{h}.parquet")),
          Ser("hyb_t19", "Гибрид печатный, тест 2019", "HYB", t, _t19(T19, "hybrid_h{h}.parquet")),
          Ser("gjr_t19", "GJR v2b печатный, тест 2019", "GJR", t, _t19(V2B, "garch_10min_v2b_h{h}.parquet")),
          Ser("lstm_t19", "LSTM печатный, тест 2019", "LSTM", t, _t19(T19, "lstm_h{h}.parquet")),
          Ser("gru_t19", "GRU печатный, тест 2019", "GRU", t, _t19(T19, "gru_h{h}.parquet"))]
    # Р2-B: основной и дневной GJR, простые версии (цикл U), LightGBM цикла 3 (h = 22); пути и id — из отчётов GJR_REPORT.md, GJR_DAILY.md, U_REPORT.md, C3_FULL.md
    s += [Ser("gjrz", "GJR-GARCH основной (M7-GJRZ: 10-минутные бары, сезонность)", "GJR", wf, _m7("gjrz"), "gjr_t19", ("y2019",)),
          Ser("gjrd", "GJR-GARCH дневной (M7-GJRD: проверка улучшения)", "GJR", wf, _m7("gjrd"), "gjr_t19", ("y2019",)),
          Ser("T1U.K6x0", "HAR-J простая версия T1U.K6x0 (h = 1, 20 параметров)", "HAR", wf, _u("T1U.K6x0", False), "har_pr", allw, (1,)),
          Ser("T2U.Kv.r2", "XGBoost простая версия T2U.Kv.r2 (h = 5, 8 входов, 3 зерна)", "XGB", wf, _u("T2U.Kv.r2", True), "xgb_pr", allw, (5,)),
          Ser("T2U.Kv", "XGBoost простая версия T2U.Kv (h = 22, 8 входов, 3 зерна)", "XGB", wf, _u("T2U.Kv", True), "xgb_pr", allw, (22,)),
          Ser("T3c3.F3", "LightGBM T3c3 F3 (цикл 3, h = 22, без ранней остановки, геом. среднее зёрен)", "LGB", wf,
              _plain("T3/T3c3.F3.full.h{h}.s0.parquet", "rv", "f"), "lgb_pr", allw, (22,)),
          Ser("T3c3.F2base", "LightGBM T3c3 F2base (итог цикла 2 на full, h = 22, 3 зерна)", "LGB", wf,
              _plain("T3/T3c3.F2base.full.h{h}.s{s}.parquet", "rv", "f", True), "lgb_pr", allw, (22,))]
    # Р2-B2: ряды циклов 3 T1 и T2 (id и файлы — из `T1/C3/C3_FULL.md`, `T2/C3/C3_FULL.md`); full — просмотр (потолок), dev — ряд ступени (scope dev)
    s += [Ser("T1-C3-HARC-F", "HAR-C T1-C3 (цикл 3, h = 5, full; контроль C-HARC-sh — толкование (22))", "HAR", wf,
              _plain("T1/T1-C3-HARC-F_h{h}.parquet", "y", "f"), "har_pr", allw, (5,)),
          Ser("T1-C3-HARC", "HAR-C T1-C3 (цикл 3, h = 5, dev)", "HAR", ("dev",), _plain("T1/T1-C3-HARC_h{h}.parquet", "y", "f"), "har_pr", ("dev",), (5,)),
          Ser("T2-C3-ENS.full", "XGBoost T2-C3 ансамбль зёрен (цикл 3, h = 1, full, геом. среднее 3 зёрен)", "XGB", wf,
              _plain("T2/T2-C3-ENS.full_h{h}_s0.parquet", "y", "F"), "xgb_pr", allw, (1,)),
          Ser("T2-C3-ENS", "XGBoost T2-C3 ансамбль зёрен (цикл 3, h = 1, dev)", "XGB", ("dev",), _plain("T2/T2-C3-ENS_h{h}_s0.parquet", "y", "F"),
              "xgb_pr", ("dev",), (1,))]
    return s
