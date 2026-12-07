"""Чтение входов сравнения (только чтение): прогнозы XGBoost по тикерам (версия: h1 — svodka/VYBOR.csv, картина А; h5 и h22 — krug_7/VYBOR.csv), ряды HAR-J `K11.Jl15`, ряды общей модели.

XGBoost — как собирает ряд формы сводка: `otchet_metrika.read_rows` (ячейки ступени, строки с целью ≤ 31.12.2025) и `ocenka.form_frames` (форма из VYBOR.csv).
Пара (ступень, форма) обязана быть открыта на full и 2019 в POPYTKI.csv; иначе отказ (новых пар не открываем). HAR-J — файлы `data/regen/gl3v/XGBTIK/harj/`
(копии из ветки gl3-v-harj, `git show`), sha256 сверяется с README ряда. Общая модель — `xgbfix.spec_series.current` (среднее потерь зёрен, как в спецификации).
"""
from __future__ import annotations

import csv
import hashlib

import numpy as np
import pandas as pd

from . import sravn_core as C
from .consts import CELLS, DOC, DIR

HARJ_DIR = DIR / "harj"
VYBOR = DOC / "svodka/VYBOR.csv"
VYBOR7 = DOC / "krug_7/VYBOR.csv"  # h5 и h22 (итог круга 7); h1 остаётся картиной А из VYBOR
KRUG7_H = (5, 22)
POPYTKI = DOC / "POPYTKI.csv"
HARJ_SHA = {1: "44f79a9669a7e6905780a5e31299e17a326eb08827eb8305324896b1599c153b",
            5: "0eeddbad2152550688a68ace3d9f1d83628d42ea6cf3f3fdff09062882e31388",
            22: "8584c5d62bf00c899e212d6ccd5550200165295470174ff25cd2fa19801945eb"}
T2019_FILE = "ITOG2_T2019.csv"  # сводный csv отдельного прогона теста 2019 HAR-J (ветка gl3-v-harj, docs/plany/harj/ITOG2/T2019.csv); ряда по дням в ветке нет
T2019_SHA = "31506439e73722f87b9bf073e8aabe0af84ee40196d38999c42fb28f73e7027f"
T2019_COL = "QLIKE_2019_отдельный_прогон"
KARTINA = "A"


def _table(path, delim=";") -> list:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=delim))


def version_row(h: int) -> dict:
    """Строка выбранной версии горизонта: h1 — `svodka/VYBOR.csv`, картина А; h5 и h22 — `krug_7/VYBOR.csv` (status = vybrana). Иное число строк — отказ."""
    if h in KRUG7_H:
        got = [r for r in _table(VYBOR7) if int(r["h"]) == h and r["status"] == "vybrana"]
        src = "krug_7/VYBOR.csv"
    else:
        got = [r for r in _table(VYBOR) if r["kartina"] == KARTINA and int(r["h"]) == h]
        src = f"svodka/VYBOR.csv, картина {KARTINA}"
    if len(got) != 1:
        raise C.Refusal(f"{src}, h{h}: строк {len(got)}")
    return got[0]


def version(h: int) -> tuple:
    """(ступень, форма) версии горизонта h (источник — `version_row`)."""
    r = version_row(h)
    return r["stupen"], r["forma"]


def check_opened(stupen: str, forma: str) -> None:
    """Пара открыта на full и 2019 (POPYTKI.csv); иначе — отказ."""
    ok = [r for r in _table(POPYTKI) if r["stupen"] == stupen and r["forma"] == forma and "full" in r["okna_otkryty"] and "2019" in r["okna_otkryty"]]
    if not ok:
        raise C.Refusal(f"пара {stupen} · {forma} не открыта на full и 2019 в POPYTKI.csv: не читается")


def _loss(rv, f) -> np.ndarray:
    """QLIKE строки; rv ≤ 0 или f ≤ 0 — nan (строки вне окон)."""
    rv, f = np.asarray(rv, dtype=float), np.asarray(f, dtype=float)
    ok = (rv > 0) & (f > 0)
    out = np.full(len(rv), np.nan)
    out[ok] = C.qlike(rv[ok], f[ok])
    return out


def register_all() -> None:
    """Реестры ТЕКУЩЕГО процесса: ступени и формы всех кругов (st13 — сверка IRAO, st14 — круг 6 и одиннадцать форм), как в единой команде `st14_otchet`.
    Версия из VYBOR.csv не зашита: любая ступень и форма, записанные в POPYTKI.csv, читаются (раньше стояла регистрация круга 5 — круг 6 падал KeyError)."""
    from . import st22_otchet
    st22_otchet.st22_register_all()
    from . import st33_g0
    st33_g0.enable()  # форма G0 круга 9 (пары q в POPYTKI.csv); st22_stages.register_all её не включает: страж st22 ждёт ровно одиннадцать форм


def load_xgb(h: int, root=CELLS) -> pd.DataFrame:
    """Ряд XGBoost по тикерам версии картины А: ticker, date, tp, rv, f, loss."""
    from . import ocenka, otchet_metrika as M
    stupen, forma = version(h)
    check_opened(stupen, forma)
    register_all()
    rows = M.read_rows(stupen, h, root)
    if rows is None:
        raise C.Refusal(f"{stupen} h{h}: ячейки не готовы")
    fr = ocenka.form_frames(rows)[forma]
    out = fr[["ticker", "date", "rv", "f"]].copy()
    out["date"] = pd.to_datetime(out["date"])
    out["tp"] = pd.to_datetime(rows["tdate"]).to_numpy()
    out["loss"] = _loss(out["rv"], out["f"])
    return out.reset_index(drop=True)


def sha_file(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_harj(h: int) -> pd.DataFrame:
    """Ряд HAR-J K11.Jl15: ticker, date, tp, f, rv, step, repl, loss; sha256 файла сверяется (иное — отказ)."""
    p = HARJ_DIR / f"HARJ_K11.Jl15_h{h}.parquet"
    if sha_file(p) != HARJ_SHA[h]:
        raise C.Refusal(f"{p.name}: sha256 не совпал с README ряда")
    d = pd.read_parquet(p)
    d["date"], d["tp"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tp"])
    d["loss"] = _loss(d["rv"], d["f"])
    return d.reset_index(drop=True)


def load_t2019(path=None) -> dict:
    """Сводный csv теста 2019 HAR-J отдельным прогоном: {h: {тикер: QLIKE 2019}}; sha256 сверяется, 17 бумаг на горизонт, М17 строки csv = среднее 17 (иное — отказ)."""
    p = path or HARJ_DIR / T2019_FILE
    if not p.exists() or (path is None and sha_file(p) != T2019_SHA):
        raise C.Refusal(f"{T2019_FILE}: нет файла или sha256 не совпал")
    out, m17 = {}, {}
    lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if not ln.startswith("#")]  # первая строка файла — «# статус: …»
    for r in csv.DictReader(lines):
        h = int(r["h"])
        if r["бумага"] == "М17":  # кириллическая «М»
            m17[h] = float(r[T2019_COL])
        else:
            out.setdefault(h, {})[r["бумага"]] = float(r[T2019_COL])
    for h in (1, 5, 22):
        if len(out.get(h, {})) != 17 or h not in m17 or abs(sum(out[h].values()) / 17 - m17[h]) > 1e-12:
            raise C.Refusal(f"{T2019_FILE}: h{h}: не 17 бумаг или М17 строки не равно среднему")
    return out


def load_obshchaya(h: int, hj: pd.DataFrame) -> pd.DataFrame:
    """Общая модель (I120 / XL6·К1 / L6): среднее потерь зёрен по строкам; tp берётся из ряда HAR-J по ключу (бумага, дата прогноза)."""
    from models_v2.gl3v.xgbfix import spec_calc, spec_series
    L = spec_calc.own_L(spec_series.current(h)).rename(columns={"a": "loss"})
    L["date"] = pd.to_datetime(L["date"])
    out = L[["ticker", "date", "rv", "loss"]].merge(hj[["ticker", "date", "tp"]], on=["ticker", "date"], how="left")
    return out.reset_index(drop=True)
