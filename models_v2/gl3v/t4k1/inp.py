"""Р8-K1: входы ступени S-K1 — ряды базы гибрида (PIN sha256), календари сессий панели, закрытия основной сессии, ряды самостоятельных моделей (для справочных строк «модель + K1»). Ничего не пишет.

База (карточка `K1_CARD.md`, разд. 1; задание Р8-K1-код, выпуск R11 по `FIX/FIX_R11_PLAN.md`): h1 — HGT цикла 12 (`T4C12H1.F`); h5 — канал F5c цикла 9 (`T4C9H5.F`) и простая F5s цикла 12 (`T4C12H5.F5s`);
h22 — канал HS22 цикла 9 (`T4C9H22.F`) и простая HS22ss цикла 12 (`T4C12H22.HS22ss`). Ряд базы — столбец `lnf` файла (прогнозы без обучения: слой над выпущенным F). Ряды читаются целиком и сразу режутся окном:
dev — t⁺ <= 2021-12-31 (даты и t⁺ позже не входят в расчёт dev), full — как в файле (даты 2017–2025). Данные >= 2026-03-02 не читаются. Самостоятельные модели — только версии роли «точная» манифеста FIX (`stat.final_rows.base_frames`)."""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data as D, evalq, m17 as M17, reestr
from models_v2.gl3v.stat import final_rows as FR
from models_v2.gl3v.t4 import c1_data as D1
from models_v2.gl3v.t4c5 import px

ROOT = reestr.ROOT
T4 = ROOT / "data/regen/gl3v/T4"
HS = (1, 5, 22)
DEV_END = pd.Timestamp("2021-12-31")
MODEL_NAMES = {"HARJ": "HAR-J", "HARC": "HAR-C", "XGB": "XGBoost", "LGBM": "LightGBM"}
MODELS_OF = {1: ("HARJ", "XGB", "LGBM"), 5: ("HARJ", "HARC", "XGB", "LGBM"), 22: ("HARJ", "XGB", "LGBM")}
BASES = {  # h -> ((id базы, файл ряда, роль), …); main — кандидат, simple — простая версия гибрида (справочно, без R1)
    1: (("HGT", "T4C12H1.F.full_h1.parquet", "main"),),
    5: (("F5c", "T4C9H5.F.full_h5.parquet", "main"), ("F5s", "T4C12H5.F5s.full_h5.parquet", "simple")),
    22: (("HS22", "T4C9H22.F.full_h22.parquet", "main"), ("HS22ss", "T4C12H22.HS22ss.full_h22.parquet", "simple")),
}
PIN = {
    "T4C12H1.F.full_h1.parquet": "79e6148ed9d7ef0a5f0a0e1d65560a7528101c02d8ab506030e2f5473a1d3522",
    "T4C9H5.F.full_h5.parquet": "f62377f3d9fa550e84ada6a9bd5c6326fc9abc89dcbca6baecbd3130ad654419",
    "T4C12H5.F5s.full_h5.parquet": "9a2281aaf8ee9bcbf20866bd877758c2fe3bf00fe6fe9aa4ed1a272173665a1a",
    "T4C9H22.F.full_h22.parquet": "02d5d0d6d0682428a5480d9d375f16e8bfb3d0089cd5098de7474eba81b35864",
    "T4C12H22.HS22ss.full_h22.parquet": "a7e9421a52624ea101af99c78b24a11ca83ef913762a90a69ceb21797fcce3a7",
}
EXPECT_M17_DEV = {(1, "HGT"): 0.2602, (5, "F5c"): 0.36094, (5, "F5s"): 0.36114, (22, "HS22"): 0.49577, (22, "HS22ss"): 0.49574}   # знаки до 4–5 цифр, сверка при загрузке


class NotFrozen(Exception):
    """sha256 файла базы не совпал с PIN."""


class SpecMismatch(Exception):
    """Ключи, цель, окно или число бумаг не сошлись."""


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pin_check(files: tuple = tuple(PIN)) -> None:
    for n in files:
        got = sha_file(T4 / n)
        if got != PIN[n]:
            raise NotFrozen(f"{n}: sha256 {got} не совпал с PIN {PIN[n]}: файл подменён или пересчитан; счёт отказан")


def base_ids(h: int, role: str | None = None) -> list:
    return [b for b, _, r in BASES[h] if role is None or r == role]


def base_file(h: int, base: str) -> Path:
    return T4 / next(f for b, f, _ in BASES[h] if b == base)


def window(d: pd.DataFrame, scope: str) -> pd.DataFrame:
    """Окно scope: dev — t⁺ <= 2021-12-31 и дата <= 2021-12-31; full — ключ файла. Строки с y <= 0 исключены."""
    if scope not in ("dev", "full"):
        raise ValueError(f"scope {scope!r}: dev или full")
    d = d[d["y"] > 0]
    if scope == "dev":
        d = d[(d["tp"] <= DEV_END) & (d["date"] <= DEV_END)]
    return d.reset_index(drop=True)


def base_key(h: int, base: str, scope: str) -> pd.DataFrame:
    """Ряд базы: date, ticker, tp, y, lb0 (ln F⁰ = столбец `lnf` файла); sha файла сверяется с PIN."""
    pin_check((base_file(h, base).name,))
    d = pd.read_parquet(base_file(h, base), columns=["date", "ticker", "tp", "y", "lnf"])
    d["date"], d["tp"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tp"])
    d = window(d.rename(columns={"lnf": "lb0"}), scope)
    if not np.isfinite(d["lb0"].to_numpy(float)).all() or d["ticker"].nunique() != M17.N_TICKERS:
        raise SpecMismatch(f"h{h} {base}: прогноз не конечен или бумаг не 17")
    return d


def m17_of(key: pd.DataFrame, lnf, years=D1.DEV_YEARS) -> float:
    L = evalq.align({"s": D1.series(key, lnf)})
    return float(M17.m17(M17.per_ticker(L, ["s"], years))["s"])


def check_expected(h: int, base: str, key: pd.DataFrame) -> None:
    """М17 dev базы совпадает с объявленным (знаки до 4–5 цифр)."""
    got = m17_of(key[key["tp"] <= DEV_END], key[key["tp"] <= DEV_END]["lb0"].to_numpy(float))
    if abs(got - EXPECT_M17_DEV[(h, base)]) > 6e-5:
        raise SpecMismatch(f"h{h} {base}: М17 dev {got:.5f} ≠ ожидаемого {EXPECT_M17_DEV[(h, base)]}")


@lru_cache(maxsize=2)
def panel(scope: str) -> pd.DataFrame:
    return D.load(scope)


def calendar(scope: str) -> np.ndarray:
    """Сессии панели scope (объединение дат и t⁺ пар h = 1), как для `gap_date`."""
    p = D.pairs(panel(scope), 1)
    return np.unique(np.concatenate([p["date"].to_numpy("datetime64[ns]"), p["tp"].to_numpy("datetime64[ns]")]))


def cal_by_ticker(scope: str) -> dict:
    return {t: np.sort(g["date"].to_numpy("datetime64[ns]")) for t, g in panel(scope).groupby("ticker")}


@lru_cache(maxsize=2)
def closes(scope: str) -> pd.DataFrame:
    """Закрытие основной сессии (последний бар 10:00…18:40) по (бумага, дата); dev читает бары < 2022-01-01, full — до 2025-12-31 (`t4c5.px`)."""
    return px.closes(scope, list(D.TICKERS))


def model_frames(h: int, name: str, key: pd.DataFrame, scope: str) -> tuple:
    """(список рядов f по зёрнам, подпись версии): точная версия модели манифеста FIX, выровнена на ключ `key` (все строки ключа обязаны быть, цель = y)."""
    frames, bid = FR.base_frames(h, MODEL_NAMES[name], scope, "exact")
    out = []
    for f in frames:
        f = f.copy()
        f["date"] = pd.to_datetime(f["date"])
        m = key[["date", "ticker", "y"]].merge(f[["date", "ticker", "rv", "f"]], on=["date", "ticker"], how="left", validate="one_to_one")
        if m["f"].isna().any():
            raise SpecMismatch(f"h{h} {name}: у {int(m['f'].isna().sum())} строк ключа нет прогноза модели")
        if not np.allclose(m["rv"].to_numpy(float), m["y"].to_numpy(float), rtol=1e-9, atol=0):
            raise SpecMismatch(f"h{h} {name}: цель модели ≠ цели ключа")
        out.append(m["f"].to_numpy(float))
    return out, bid


def seed_m17(key: pd.DataFrame, fs: list, add=0.0) -> float:
    """М17 dev ряда зёрен: потери усредняются по зёрнам (№ 221), затем М17 (годы 2017–2021 по дате строки)."""
    y = key["y"].to_numpy(float)
    q = np.mean([evalq.qlike(y, f + add) for f in fs], axis=0)
    s = pd.Series(q).groupby(key["ticker"].to_numpy()).mean()
    return float(s.mean())
