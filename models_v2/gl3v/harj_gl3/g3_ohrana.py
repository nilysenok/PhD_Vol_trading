"""HARJ-GLAVA3: охрана отложенной выборки и входы. Любая дата (прогноза или цели) позже 03.02.2026 — `HeldOutError`, без исключений. Панель читается ТОЛЬКО основная (`common.data.FEATURES_DISS`,
та же, что у движка), с фильтром по дате на чтении: строки позже LIMIT в память не попадают; проверка повторяется после чтения (защита, если фильтр не сработал). `data/fwd*`, `OTL`, `test_locked/`, `.env` не открываются."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.t1 import feat

from . import g3_konst as K


class HeldOutError(Exception):
    """Дата позже последней разрешённой (03.02.2026): отложенная выборка не читается."""


def assert_limit(dates, what: str, limit: pd.Timestamp = None) -> None:
    """Все даты `dates` (Series, Index, массив; NaT пропускаются) не позже `limit` (по умолчанию K.LIMIT); иначе HeldOutError."""
    lim = K.LIMIT if limit is None else limit
    s = pd.to_datetime(pd.Series(dates)).dropna()
    if len(s) and s.max() > lim:
        raise HeldOutError(f"{what}: дата {s.max().date()} позже {lim.date()} — отложенная выборка не читается")


def read_panel(limit: pd.Timestamp = None) -> pd.DataFrame:
    """Панель движка до `limit` включительно с целями y/yc/tp (цели считаются после отсечки, как `common.data.load`): date, ticker, rv, close, скачки, y{h}, yc{h}, tp{h}; сортировка (бумага, дата)."""
    lim = K.LIMIT if limit is None else limit
    cols = ["date", "ticker", "rv", "close", *feat.JB]
    df = pd.read_parquet(data.FEATURES_DISS, columns=cols, filters=[("date", "<=", lim.date())])
    df["date"] = pd.to_datetime(df["date"])
    assert_limit(df["date"], "панель", lim)
    df = df[df["ticker"].isin(data.TICKERS)].sort_values(["ticker", "date"]).reset_index(drop=True)
    df = data._add_targets(df)  # noqa: SLF001 — тот же код целей, что у движка
    for h in K.HORIZONS:
        assert_limit(df[f"tp{h}"], f"дата цели h{h}", lim)
    return df


def sha_file(path) -> str:
    hh = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            hh.update(blk)
    return hh.hexdigest()


def input_files() -> dict:
    """{имя: путь} входных рядов и панели: ряды full ITOG2 (parquet), ряды теста 2019, годовые числа ITOG2, панель движка."""
    f = {f"ryady/HARJ_{K.SEL_ID}_h{h}.parquet": K.RYADY / f"HARJ_{K.SEL_ID}_h{h}.parquet" for h in K.HORIZONS}
    f |= {f"T2019/{K.SEL_ID}.T2019_h{h}.parquet": K.T2019_DIR / f"{K.SEL_ID}.T2019_h{h}.parquet" for h in K.HORIZONS}
    f["ITOG2/GODA.csv"] = K.GODA_ITOG2
    f["TAB/TAB3_SNAPSHOT.json"] = K.TAB3 / "TAB3_SNAPSHOT.json"  # общие ключи семи моделей (таблица 3.8)
    f["TAB/TAB_ITOG_3.2.csv"] = K.TAB3 / "TAB_ITOG_3.2.csv"  # предыдущая версия HAR-J (таблица 3.2)
    f[K.PANEL_NAME] = data.FEATURES_DISS
    return f


def input_shas() -> dict:
    return {n: sha_file(Path(p)) for n, p in input_files().items()}


def code_sha() -> str:
    """sha256 файлов `g3_*.py` пакета (имя и содержимое, порядок K.CODE_FILES)."""
    hh = hashlib.sha256()
    for n in K.CODE_FILES:
        p = Path(__file__).parent / f"{n}.py"
        hh.update(n.encode() + b":" + p.read_bytes())
    return hh.hexdigest()
