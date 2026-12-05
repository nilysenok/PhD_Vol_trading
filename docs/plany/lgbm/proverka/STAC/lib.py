"""В21-RAZB: общая библиотека проверяющего. Только dev (t⁺ ≤ 2021-12-31): отказ в коде при чтении и при построении пар. Ничего не пишет в проверяемое.

Загрузка панели — `lgbm_h22n.panel.build_panel` (проверена прежним проверяющим побайтно, VERIFY_PRIZN п. 1; фильтр date ≤ 2021-12-31 при чтении). Преобразования — СВОИ (без импорта `lgbm_h22s.define` / `matrix`):
правило классификации по имени, окна считаются явным циклом numpy (не pandas.rolling), чтобы не повторить возможную ошибку проверяемого кода.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[5]
R = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")
OUT = REPO / "data/regen/gl3v_lgbm/prov_stac"
DOC = REPO / "docs/plany/lgbm/proverka/STAC"
H22S = REPO / "data/regen/gl3v_lgbm/h22s"
CUT = pd.Timestamp("2021-12-31")
HARD_STOP = pd.Timestamp("2026-03-02")
YEARS = (2018, 2019, 2021)  # 2019 и 2021 — по заданию; 2018 — добавлен после просмотра (отступление, 12 моделей): шаг с наибольшей потерей H22-61
SEED = 42
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

LEVEL_LN = ("close_MOEXMM", "close_IMOEX", "close_MOEXTL", "close_MOEXEU", "close_CNYRUB_TOM", "close_MOEXCH", "close_MOEXFN", "close_MOEXCN", "close_RGBI", "close_MOEXOG",
            "brent", "sp500", "gold", "dxy", "eem", "cpi_ru", "cpi_us", "m2_ru", "si_fut")  # 19: цены, индексы, курсы — ln
LEVEL_LIN = ("wti", "tbill_3m", "treasury_10y", "treasury_5y", "unemp_us", "pmi_ru", "key_rate_cbr", "fed_rate")  # 8: ставки / может быть ≤ 0 — как есть
LEVELS = LEVEL_LN + LEVEL_LIN
DERIV_SUF = ("lag1", "ma5", "ma22", "vol22")
WINDOWS = (5, 22, 66)
DEV_W, DEV_MIN = 252, 22


def guard_dates(df: pd.DataFrame, col: str, what: str) -> None:
    mx = pd.to_datetime(df[col]).max()
    if mx > CUT or mx >= HARD_STOP:
        raise SystemExit(f"отказ ({what}): дата {mx.date()} позже {CUT.date()} — только dev")


def own_cols() -> list:
    from models_v2.gl3v.common import data
    return [c for c in data.feature_cols() if c in data.OWN_FEATURES]


def ext_cols() -> list:
    from models_v2.gl3v.common import data
    return [c for c in data.feature_cols() if c not in data.OWN_FEATURES]


def my_class(c: str) -> str:
    """Своё правило (по имени): 'lvl' — базовый уровень (27), 'der' — производная уровня (44), 'sta' — остальное (140)."""
    if c in LEVELS:
        return "lvl"
    for b in ("brent", "sp500", "gold", "dxy", "eem", "wti", "tbill_3m", "treasury_10y", "treasury_5y"):
        if c.startswith(f"yahoo_{b}_") and c.split("_")[-1] in DERIV_SUF:
            return "der"
    for m in ("cpi_ru", "cpi_us", "m2_ru", "si_fut", "unemp_us", "pmi_ru", "key_rate_cbr", "fed_rate"):
        if c == f"{m}_lag1":
            return "der"
    return "sta"


def load_panel() -> pd.DataFrame:
    """Панель dev (≤ 2021-12-31) с целями y22 / tp22; отказ при дате позже границы."""
    from models_v2.gl3v.lgbm_h22n import panel as P
    pn = P.build_panel(R)
    guard_dates(pn, "date", "панель")
    return pn


def date_series(panel: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Ряд на дату (первое значение даты; различие у бумаг одной даты — отказ), индекс — отсортированные даты."""
    g = panel.groupby("date")[cols]
    nu = g.nunique(dropna=False)
    bad = [c for c in cols if (nu[c] > 1).any()]
    if bad:
        raise SystemExit(f"отказ: у столбцов {bad[:3]} разные значения у бумаг одной даты")
    return g.first().sort_index()


def u_of(x: np.ndarray, col: str) -> np.ndarray:
    """ln для L-уровней, как есть для R; неположительное под ln → NaN."""
    x = np.asarray(x, float)
    if col in LEVEL_LN:
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(x > 0, np.log(np.where(x > 0, x, 1.0)), np.nan)
    return x


def feature_at(u: np.ndarray, i: int, feat: str) -> float:
    """Значение признака на позиции i по ряду u (позиции 0…i; ничего после i не читается): d5 / d22 / d66 = u[i] − u[i−k]; dev252 = u[i] − mean(u[i−251…i]) при ≥ 22 наблюдений."""
    if feat == "dev252":
        w = u[max(0, i - DEV_W + 1): i + 1]
        w = w[~np.isnan(w)]
        return float(u[i] - w.mean()) if len(w) >= DEV_MIN else np.nan
    k = int(feat[1:])
    return float(u[i] - u[i - k]) if i >= k else np.nan


def series_feature(u: np.ndarray, feat: str) -> np.ndarray:
    return np.array([feature_at(u[: i + 1], i, feat) for i in range(len(u))])


def transform61(panel: pd.DataFrame) -> tuple:
    """(панель с добавленными преобразованными столбцами ДО заполнения пустых, список столбцов H22-61 в порядке матрицы). Порядок как у проверяемого:
    исходный порядок `config.json`, уровень заменён 4 столбцами на месте, производные уровней отброшены."""
    from models_v2.gl3v.common import data
    cols_all = data.feature_cols()
    base_lvl = [c for c in cols_all if my_class(c) == "lvl"]
    ds = date_series(panel, base_lvl)
    newcols = {}
    for c in base_lvl:
        u = u_of(ds[c].to_numpy(), c)
        for f in ("d5", "d22", "d66", "dev252"):
            newcols[f"{c}__{f}"] = pd.Series(series_feature(u, f), index=ds.index)
    pn = panel.join(pd.DataFrame(newcols), on="date")
    out = []
    for c in cols_all:
        if c in data.OWN_FEATURES or my_class(c) == "sta":
            out.append(c)
        elif my_class(c) == "lvl":
            out += [f"{c}__{f}" for f in ("d5", "d22", "d66", "dev252")]
    return pn, out


def fill_median(pn: pd.DataFrame, cols: list) -> None:
    """Пустые → медиана обучающей части (≤ 2017-12-31) столбца, нет медианы → 0 (на месте)."""
    train = pn[pn["date"] <= pd.Timestamp("2017-12-31")]
    for c in cols:
        m = train[c].median()
        pn[c] = pn[c].fillna(float(m) if pd.notna(m) else 0.0)


def own_matrix61(panel: pd.DataFrame) -> tuple:
    """Моя сборка матрицы H22-61: (pr, X, y, cols). Пустые → медиана обучающей части (≤ 2017-12-31), inf → 0; пары h22: строки с целью."""
    pn, out = transform61(panel)
    fill_median(pn, out)
    pr = pn[pn["y22"].notna()].copy()
    pr["y"], pr["tp"] = pr["y22"], pr["tp22"]
    pr = pr.reset_index(drop=True)
    if pr["tp"].max() > CUT or pr["date"].max() > CUT:
        raise SystemExit("отказ: пары позже 2021-12-31")
    X = np.nan_to_num(pr[out].to_numpy(float), nan=0.0, posinf=0.0, neginf=0.0)
    return pr, X, np.log(pr["y"].to_numpy(float) + 1e-10), out
