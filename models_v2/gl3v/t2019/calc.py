"""Тест 2019: ряд версии → строки 2019 → две агрегации (пул строк и М17). Читает сохранённые ряды; сеть и обучение не запускает."""
from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

from ..common import evalq, m17, m17_series
from ..kal import calc as kcalc, spec as kspec
from . import spec

TOL_FIX = 1.5e-4  # число манифеста (4 знака) против пересчёта М17 full


def _read(p: Path) -> pd.DataFrame:
    if not Path(p).exists():
        raise FileNotFoundError(f"нет файла ряда {p}")
    return pd.read_parquet(p)


def resolve_full(p: Path) -> Path:
    """Манифест LightGBM h = 22 указывает файл dev (`T3c3.F3.h22.s0`, 21 097 строк); ряд full лежит рядом (`T3c3.F3.full.h22.s0`).
    Если у файла нет «full» в имени, а брат с `.full.` есть — берётся он (расхождение манифеста с числом M17 full ловит `check_manifest`)."""
    p = Path(p)
    if "full" in p.name.lower():
        return p
    q = p.with_name(p.name.replace(".h", ".full.h", 1))
    return q if q != p and q.exists() else p


def _frames_of(d: pd.DataFrame) -> list:
    """Кадры файла: по столбцам f_s* (зёрна калиброванного ряда) или один (f | F; цель rv | y)."""
    seeds = [c for c in d.columns if c.startswith("f_s")]
    d = d.rename(columns={"y": "rv"})
    if seeds:
        return [d[["date", "ticker", "rv", c]].rename(columns={c: "f"}) for c in seeds]
    if "f" not in d.columns:  # T2: прогноз — столбец F (у T1 столбец F — множитель К3, прогноз — f)
        d = d.rename(columns={"F": "f"})
    return [d[["date", "ticker", "rv", "f"]]]


def calibrate_raw(frames: list, h: int, kl: str) -> list:
    """Исходные ряды версии без калиброванного файла (US.L4 + КЛ1): множитель по закрытым парам (`kal.pit`), t⁺ — из панели full (как `us/sel.py`)."""
    P = kcalc._tp_table()[["date", "ticker", f"tp{h}"]]
    cell = kspec.Cell("BASE", "BASE", h, "BASE", False, kspec.NO5, ())
    out = []
    for f in frames:
        m = f.merge(P, on=["date", "ticker"], how="left").rename(columns={f"tp{h}": "tp"})
        if m["tp"].isna().any():
            raise ValueError(f"h={h}: t⁺ не найдено для калибровки {kl}")
        out.append(kcalc.calibrate(m, kl, cell)[["date", "ticker", "rv", "f"]])
    return out


def fix_frames(series: list, kl: str | None = None, h: int | None = None, fbw: dict | None = None) -> list:
    """Кадры (date, ticker, rv, f) по зёрнам. Есть файл с `.full.` в имени (калиброванный ряд; при нескольких — с `.<КЛ>.`) — берётся он,
    иначе все исходные файлы манифеста (зёрна `_s*`), кроме файлов dev; для КЛ ≠ КЛ0 без калиброванного файла поправка применяется здесь.
    `fbw` — `files_by_window` манифеста (Р5-FIXV2): окно full — на каждое зерно список файлов, склеиваемых по строкам; тогда `series` не читается."""
    if fbw:
        out = [pd.concat([_frames_of(_read(spec.ROOT / p))[0] for p in grp], ignore_index=True) for grp in fbw["full"]]
        return out if kl in (None, "KL0") else calibrate_raw(out, int(h), kl)
    paths = [resolve_full(spec.ROOT / p) for p in series]
    full = [p for p in paths if ".full." in p.name]
    if full and kl and any(f".{kl}." in p.name for p in full):
        full = [p for p in full if f".{kl}." in p.name]
    files = full or [p for p in paths if ".dev." not in p.name]
    out = [f for p in files for f in _frames_of(_read(p))]
    if not out:
        raise FileNotFoundError(f"нет рядов full в манифесте: {series}")
    if not full and kl not in (None, "KL0"):
        out = calibrate_raw(out, int(h), kl)
    return out


def m7_frames(key: str, h: int) -> list:
    ser = {s.key: s for s in m17_series.series()}[key]
    return ser.load(h)[0]


def losses(frames: list, year: int | None = None) -> pd.DataFrame:
    """Таблица потерь: date, ticker, rv, year, a (среднее потерь по зёрнам). `year` — оставить строки года (оценка только на нём)."""
    L = evalq.align({f"s{i}": f for i, f in enumerate(frames)})
    L["a"] = L[[f"s{i}" for i in range(len(frames))]].mean(axis=1)
    L = L[["date", "ticker", "rv", "year", "a"]]
    return L if year is None else L[L["year"] == year].reset_index(drop=True)


def aggregate(L: pd.DataFrame, year: int = spec.YEAR) -> dict:
    """Исходная (пул строк года) и М17 (17 бумаг); n, число бумаг. Оценка — строго на строках года `year`."""
    if len(L) == 0 or not (L["year"] == year).all():
        raise ValueError(f"оценка не на {year}: в таблице годы {sorted(set(L['year']))}")
    T = m17.per_ticker(L, ["a"], [year])
    return {"n": int(len(L)), "n_tickers": int(len(T)), "pool": float(evalq.d1(L, ["a"], (year,))["a"]), "m17": float(m17.m17(T)["a"])}


def check_manifest(v: dict) -> float:
    """М17 full пересчёта против числа манифеста; ошибка при расхождении больше TOL_FIX."""
    full = losses(fix_frames(v["series"], v["kl"], v["h"], v.get("files_by_window")))
    got = float(m17.m17(m17.per_ticker(full, ["a"], evalq.YEARS_D1))["a"])
    if v["m17_full"] is None or abs(got - float(v["m17_full"])) > TOL_FIX:
        raise ValueError(f"{v['id']} h={v['h']}: М17 full ряда {got:.6f} ≠ манифест {v['m17_full']}")
    return got


def unit_frames(u: dict) -> list:
    return fix_frames(u["series"], u["kl"], u["h"], u.get("files_by_window")) if u["src"] == "fix" else m7_frames(u["key"], u["h"])


def row_of(u: dict, fr: list) -> dict:
    """Строка таблицы единицы по её кадрам (оценка только на 2019)."""
    return {"id": u["id"], "model": u["model"], "tag": u["tag"], "h": u["h"], "kl": u["kl"], "series_id": u["series_id"],
            "n_inputs": u["n_inputs"], "seeds": len(fr)} | aggregate(losses(fr, spec.YEAR))


def unit_row(u: dict) -> tuple:
    """(строка таблицы, кадры 2019): без выбора по 2019 — версия задана манифестом."""
    fr = unit_frames(u)
    if u["src"] == "fix":
        check_manifest(u)
    return row_of(u, fr), fr


def printed_row(model: str, h: int) -> dict:
    """Печатный ряд теста 2019 (har/xgboost/lightgbm_h*) — пересчёт для сверки с диссертацией."""
    key = {"HAR-J": "har_t19", "XGBoost": "xgb_t19", "LightGBM": "lgb_t19", "LSTM": "lstm_t19", "GRU": "gru_t19", "GJR-GARCH": "gjr_t19"}[model]
    return aggregate(losses(m7_frames(key, h), spec.YEAR))


def dissertation() -> dict:
    """Числа табл. 3.5 диссертации (docx 3.6) из `DISS/ISHODNYE.csv`: {(модель, h): значение}."""
    names = {"Гибридная": "Гибрид"}
    out = {}
    for r in csv.DictReader(open(spec.ROOT / "docs/otchety/gl3v/DISS/ISHODNYE.csv", encoding="utf-8")):
        if r["таблица"] == "Таблица 3.6" and r["столбец"].startswith("H = "):
            model = r["строка"].split(": ", 1)[1]
            out[(names.get(model, model), int(r["столбец"][4:]))] = float(r["значение"].replace(",", "."))
    return out
