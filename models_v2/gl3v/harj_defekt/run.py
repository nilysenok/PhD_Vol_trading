"""Сборка выходов `docs/plany/harj/DEFEKT/`: PARY.csv, SKAN_17.csv, PRAVILO.md. `build()` считает всё в памяти; `write()` пишет; `check()` пересобирает и сверяет с файлами, ничего не пишет."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.harj_k2 import defect as K2

from . import rule, skan, text

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs/plany/harj/DEFEKT"
HS = (1, 5, 22)
K2_SKAN = ROOT / "docs/plany/harj/K2/SKAN.csv"


def load_panel() -> pd.DataFrame:
    """Четыре столбца панели из `features_all` (только чтение), 17 бумаг; позже 31.12.2025 строки отбрасываются сразу."""
    df = pd.read_parquet(data.FEATURES_DISS, columns=["date", "ticker", "rv", "close"])
    df["date"] = pd.to_datetime(df["date"])
    return rule.sort_panel(df[df["ticker"].isin(data.TICKERS)])


def k2_match(p: pd.DataFrame, pairs: pd.DataFrame, days: pd.DataFrame) -> dict:
    """Сверка списка пар с `harj_k2.defect.bad_pairs` для h = 1, 5: равенство множеств ключей (бумага, дата t) и число ключей."""
    res = {}
    for h in (1, 5):
        mine = rule.keys(pairs, h)
        old = K2.bad_pairs(p, K2.scan(p), h)
        res[h] = {"равны": bool(set(mine) == set(old)), "n": len(mine), "n_k2": len(old)}
    return res


def build(p: pd.DataFrame | None = None) -> dict:
    p = load_panel() if p is None else rule.sort_panel(p)
    days = rule.defect_days(p)
    pairs = rule.all_pairs(p, days)
    sc = skan.scan(p)
    r = {"p": p, "days": days, "pairs": pairs, "skan": sc, "k2": k2_match(p, pairs, days)}
    r["pravilo"] = text.pravilo(r)
    return r


def _csv(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, lineterminator="\n", float_format="%.6g")


def files(r: dict) -> dict:
    return {"PARY.csv": _csv(r["pairs"]), "SKAN_17.csv": _csv(r["skan"]), "PRAVILO.md": r["pravilo"]}


def write(out: Path = OUT) -> dict:
    r = build()
    out.mkdir(parents=True, exist_ok=True)
    for name, s in files(r).items():
        (out / name).write_text(s, encoding="utf-8")
    return r


def check(out: Path = OUT) -> list:
    """Пересборка и сверка; ничего не пишет. Возвращает список расхождений (пустой — `ok`)."""
    r, bad = build(), []
    for name, s in files(r).items():
        f = out / name
        if not f.exists() or f.read_text(encoding="utf-8") != s:
            bad.append(name)
    return bad
