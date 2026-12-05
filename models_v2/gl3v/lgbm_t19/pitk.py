"""В13-T19K: тест 2019 для версий h22 с календарём «как известно на день d» (`kalendar_pit.csv`, лист В10-KALK). Модули `lgbm_h22m` — только импорт, не правка; `lgbm_t19` — без правки.

Протокол прежний (`RAZVEDKA.md`): обучения нет — ряды F3 и MON шага 2019 уже обучены (`h22.fresh`); слои и 8 коэффициентов календаря заморожены на 2018-12-31 (`h22.Env` с `calib`).
Меняется одно: дни торгов — версии PIT (date, known_from, known_to) вместо «видим с 1 января года». Предикат даты — ПРИ чтении: строка календаря с датой ≥ 2019-12-31 в память не попадает
(как у старого календаря); sha256 файла сверяется по байтам до разбора строк (в память идёт только хэш).
`days_exp("old")` — прежний календарь тем же кодом: известный ответ (прежние 0,4116 / 0,3928 побитно).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from models_v2.gl3v.lgbm_h22g import frame as Fr
from models_v2.gl3v.lgbm_h22k import layer
from models_v2.gl3v.lgbm_h22m import window as WM
from models_v2.gl3v.lgbm_t19 import cut, h22, k1

PIT = WM.CAL_PIT
H22M = WM.REPO / "data/regen/gl3v_lgbm/h22m"
FULL = {"H22-11.ENS": "H22-11.ENS.K", "H22-18.ENSK1": "H22-18.ENSK1.K"}  # версия T19 -> версия `.K`
Y0, Y1 = pd.Timestamp("2019-01-01"), pd.Timestamp("2020-01-01")


def known_from_of(d: pd.DataFrame) -> pd.Series:
    """Дата известности версии дня — из файла. Точка подмены для мутанта «календарь знает расписание, объявленное после d»."""
    return d["known_from"]


def read_days_pit(path: Path = PIT, log: list | None = None, sha: str | None = WM.CAL_PIT_SHA) -> pd.DataFrame:
    """Торговые версии дней (date, known_from, known_to): trading = 1, строки `date < 2019-12-31` (предикат при чтении). sha=None — только тесты на синтетике."""
    p = Path(path)
    if sha is not None and (got := hashlib.sha256(p.read_bytes()).hexdigest()) != sha:
        raise SystemExit(f"отказ: sha256 {p.name} {got} ≠ записанному {sha}; строки не читались")
    d = Fr._read_csv_until(p, cut.LIMIT, True, parse_dates=["date", "known_from", "known_to"])
    cut.check_max(d, ("date",), p.name)
    d["known_from"], d["known_to"] = pd.to_datetime(known_from_of(d)), pd.to_datetime(d["known_to"])
    if log is not None:
        log.append({"file": p.name, "until": str(cut.LIMIT.date()), "rows": len(d), "max_date": str(d["date"].max().date()) if len(d) else None})
    d = d[d["trading"] == 1][["date", "known_from", "known_to"]]
    return d.sort_values(["date", "known_from"], kind="stable").reset_index(drop=True)


def days_exp(cal: str, ext: Path, log: list | None = None, pit_path: Path = PIT, sha: str | None = WM.CAL_PIT_SHA) -> tuple:
    """(дни торгов, экспирации): экспирации и старый календарь — `h22.calendar`; cal = «pit» заменяет только дни."""
    if cal not in ("old", "pit"):
        raise SystemExit(f"отказ: календарь {cal!r}")
    days, exp = h22.calendar(ext, log)
    return (read_days_pit(pit_path, log, sha) if cal == "pit" else days), exp


def run_cal(D: pd.DataFrame, P: pd.DataFrame, days, exp, ext: Path, log: list | None = None) -> dict:
    """Ряды обеих версий на кадре D: {ENS, ENSK1: {замороженный, размороженный}}, g2, дата цели и категория по календарю на d, коэффициент календаря (замороженный). Обучений нет."""
    runs = {fz: h22.ens(D, P, days, exp, fz) for fz in (True, False)}
    e = runs[True][0]
    g2 = k1.g2(ext, e, P, log)
    ens = {fz: r[1] for fz, r in runs.items()}
    return {"ENS": ens, "ENSK1": {fz: layer.apply(f, g2) for fz, f in ens.items()}, "g2": g2, "tcal": layer.target_rows(e.days, e.dates_u, e.codes), "tcat": e.tcat[e.codes], "coef": e.coef}


def flags(old: dict, new: dict, D: pd.DataFrame, key: str) -> pd.DataFrame:
    """Что изменил календарь, по годам даты d (кадр D) и «2019»: получили / потеряли / сменили дату цели, сменили категорию, получили / потеряли / изменили календарную поправку, прогноз изменён, K1."""
    to, tn, co, cn = old["tcal"], new["tcal"], old["tcat"], new["tcat"]
    no, nn, fo, fn = np.isnat(to), np.isnat(tn), old[key][True], new[key][True]
    k1_ = key == "ENSK1"
    fl = {"получили_дату_цели": no & ~nn, "потеряли_дату_цели": ~no & nn, "сменили_дату_цели": ~no & ~nn & (to != tn), "сменили_категорию": (co >= 0) & (cn >= 0) & (co != cn),
          "получили_поправку": (old["coef"] == 0) & (new["coef"] != 0), "потеряли_поправку": (old["coef"] != 0) & (new["coef"] == 0),
          "изменили_поправку": (old["coef"] != 0) & (new["coef"] != 0) & (old["coef"] != new["coef"]), "прогноз_изменён": fo != fn}
    if k1_:
        fl |= {"получили_K1": (old["g2"] == 0) & (new["g2"] > 0), "потеряли_K1": (old["g2"] > 0) & (new["g2"] == 0)}
    yr = D["date"].dt.year.to_numpy()
    return pd.DataFrame([{"версия": key, "год_даты_d": y, "строк": int((yr == y).sum())} | {k: int((v & (yr == y)).sum()) for k, v in fl.items()} for y in sorted(set(yr))])


def read_open_2019(version: str, log: list | None = None, root: Path = H22M) -> pd.DataFrame:
    """Строки d в 2019 году открытого full-ряда версии `.K` (date, ticker, rv, f): фильтр даты ПРИ чтении; строки позже 2019 в память не попадают."""
    p = root / f"{FULL[version]}.full.h22.parquet"
    f = (ds.field("date") >= Y0.to_pydatetime()) & (ds.field("date") < Y1.to_pydatetime())
    t = ds.dataset(p).to_table(columns=["date", "ticker", "rv", "f"], filter=f).to_pandas()
    t["date"] = pd.to_datetime(t["date"])
    if len(t) and (t["date"].min() < Y0 or t["date"].max() >= Y1):
        raise cut.CutError(f"{p.name}: строка вне 2019 года прочитана")
    if log is not None:
        log.append({"file": p.name, "filter": "date in 2019", "rows": len(t), "max_date": str(t["date"].max().date()) if len(t) else None})
    return t.sort_values(["date", "ticker"]).reset_index(drop=True)
