"""Источники таблиц главы 2: пути, sha, чтение ISHODNYE.csv, литералы кода через ast (без импорта тяжёлых модулей)."""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
G = ROOT / "docs/otchety/gl3v"
OUT = G / "TAB/CH2"
ISHODNYE = G / "DISS/ISHODNYE.csv"
SOSTAV_MD = G / "DATA/SOSTAV_17.md"
SLOZHNOST = G / "STAT/SLOZHNOST.csv"
FIX = {h: G / f"FIX/FIX_h{h}.json" for h in (1, 5, 22)}
CONFIG = ROOT / "moex_volatility/data/prepared/config.json"
FEATURES = ROOT / "moex_volatility/data/features/features_all.parquet"
TICKER_NAMES = ROOT / "moex_discovery/data/raw/tickers_list.csv"
GL = ROOT / "models_v2/gl3v"
HORIZONS = (1, 5, 22)


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(p: Path) -> str:
    return str(Path(os.path.abspath(p)).relative_to(ROOT))


def literal(path: Path, name: str):
    """Значение присваивания верхнего уровня `name = <литерал>` из исходника (ast.literal_eval); иначе ValueError."""
    tree = ast.parse(Path(path).read_text())
    for node in tree.body:
        tgt = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        if any(isinstance(t, ast.Name) and t.id == name for t in tgt):
            return ast.literal_eval(node.value)
    raise ValueError(f"{rel(path)}: нет литерала {name}")


def ishodnye(table: str, path: Path = ISHODNYE) -> list:
    """Строки docx-таблицы `table` («Таблица 2.1»): [(метка строки, {столбец: значение})] в порядке файла."""
    out: dict = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["таблица"] == table:
                out.setdefault(r["строка"], {})[r["столбец"]] = r["значение"]
    return list(out.items())


def config() -> dict:
    return json.loads(CONFIG.read_text())


def groups(cols: list) -> dict:
    """Разбиение 234 признаков по блокам диссертации: индексы MOEX | глобальные | макро | собственные (по именам столбцов)."""
    idx_assets = sorted({c.split("_", 1)[1] for c in cols if c.startswith("close_")})
    g = {"idx": [], "glob": [], "macro": [], "own": []}
    macro = {c[: -len("_diff22")] for c in cols if c.endswith("_diff22")}
    glob = {c[len("yahoo_"): -len("_lag1")] for c in cols if c.startswith("yahoo_") and c.endswith("_lag1")}
    for c in cols:
        if c.startswith("idx_") or any(c in (f"rv_{a}", f"close_{a}") for a in idx_assets):
            g["idx"].append(c)
        elif c.startswith("yahoo_") or c in glob:
            g["glob"].append(c)
        elif c in macro or any(c.startswith(m + "_") and c.rsplit("_", 1)[1] in ("lag1", "diff1", "diff22") for m in macro):
            g["macro"].append(c)
        else:
            g["own"].append(c)
    return {"idx_assets": idx_assets, "glob_assets": sorted(glob), "macro_assets": sorted(macro), **g}
