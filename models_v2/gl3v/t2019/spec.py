"""Тест 2019 (лист Р4-T2019): выбор версий из манифестов FIX, идентификаторы, хэши. Только чтение; параметры моделей не подбираются."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "docs/otchety/gl3v/TAB/T2019"
SPEC_MD = DOC / "T2019_SPEC.md"
FIX_DIR = ROOT / "docs/otchety/gl3v/FIX"
OUT_DATA = ROOT / "data/regen/gl3v/T2019"
YEAR = 2019
TRAIN_END = pd.Timestamp("2018-12-31")  # последняя дата цели t⁺ в обучении шага 2019
HS = (1, 5, 22)
CODE = {"HAR-J": "HARJ", "HAR-C": "HARC", "XGBoost": "XGB", "LightGBM": "LGB"}  # HAR-C — отдельная точная версия h = 5 в манифесте FIX
M7_ROWS = (("GJR-GARCH", "GJR", "gjrz"), ("LSTM", "LSTM", "lstm"), ("GRU", "GRU", "gru"))  # (подпись, код, ключ ряда в m17_series)
ORDER = ("Гибрид", "LightGBM", "XGBoost", "HAR-J", "HAR-C", "LSTM", "GRU", "GJR-GARCH")  # порядок строк как в табл. 3.5 диссертации
TEAM, CYCLE = "T2019", "T2019"


def fix_manifest(h: int, fix_dir: Path = FIX_DIR) -> dict:
    return json.loads((Path(fix_dir) / f"FIX_h{h}.json").read_text(encoding="utf-8"))


def _tag(exact: bool, rec: bool) -> str:
    return "both" if exact and rec else ("exact" if exact else "rec")


def fix_versions(h: int, fix_dir: Path = FIX_DIR) -> list:
    """Версии h: роль `exact` и `recommended`; один и тот же ряд (файлы + КЛ) — одна запись с тегом both.
    Запись: id, model, tag, kl, series_id, series (список путей манифеста), n_inputs, m17_full (число манифеста)."""
    got: dict = {}
    for v in fix_manifest(h, fix_dir)["versions"]:
        if v["model"] not in CODE or not (v["role"] == "exact" or v.get("recommended")):
            continue
        key = (v["model"], tuple(v["series"]), v["kl"])
        e = got.setdefault(key, {"v": v, "exact": False, "rec": False})
        e["exact"] |= v["role"] == "exact"
        e["rec"] |= bool(v.get("recommended"))
    out = []
    for (model, _, _), e in got.items():
        v = e["v"]
        tag = _tag(e["exact"], e["rec"])
        out.append({"id": f"T2019.{CODE[model]}.{tag}", "model": model, "tag": tag, "kl": v["kl"], "series_id": v["series_id"],
                    "series": list(v["series"]), "n_inputs": v["n_inputs"], "m17_full": v["numbers"]["m17_full"], "h": h})
    return sorted(out, key=lambda r: (ORDER.index(r["model"]), r["tag"]))


def all_units(fix_dir: Path = FIX_DIR) -> list:
    """Все единицы расчёта: версии FIX и три ряда M7; запись: id, model, tag, h, src ('fix' | 'm7'), ..."""
    units = [{**v, "src": "fix"} for h in HS for v in fix_versions(h, fix_dir)]
    for name, code, key in M7_ROWS:
        units += [{"id": f"T2019.{code}", "model": name, "tag": "m7", "h": h, "src": "m7", "key": key, "kl": "KL0",
                   "series_id": f"M7-{code}", "series": [], "n_inputs": None, "m17_full": None} for h in HS]
    return units


def _sha(*parts: bytes) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p)
    return h.hexdigest()


def params_sha(fix_dir: Path = FIX_DIR) -> str:
    """sha256 спецификации и манифестов FIX (меняется, если манифесты переизданы)."""
    return _sha(SPEC_MD.read_bytes(), *(Path(fix_dir, f"FIX_h{h}.json").read_bytes() for h in HS))


def code_sha() -> str:
    d = Path(__file__).parent
    return _sha(*(f"{p.name}:".encode() + p.read_bytes() for p in sorted(d.glob("*.py"))))
