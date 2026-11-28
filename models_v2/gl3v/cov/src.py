"""Входы матрицы готовности и главной таблицы (Р4-COV): чтение файлов с диска, sha закрытых входов.

Живые файлы (реестр, журнал запусков, M17_ALL.csv) не читаются и не печатаются; новые файлы параллельных листов — тоже (класс № 178/215).
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OT = "docs/otchety/gl3v"
HS = (1, 5, 22)
MODELS = ("HAR-J", "XGBoost", "LightGBM", "Гибрид")
FINISHED = ("горизонт завершён", "модель завершена")
HARC_ID = "T1-C3B-HARC-F"
CLOSED = (  # закрытые входы: их sha печатается и сверяется
    f"{OT}/FIX/FIX_h1.json", f"{OT}/FIX/FIX_h5.json", f"{OT}/FIX/FIX_h22.json",
    f"{OT}/STAT/NI_FIX.csv", f"{OT}/STAT/DM_TEKUSHCHIE.csv", f"{OT}/DISS/ISHODNYE.csv", f"{OT}/DATA/SOSTAV_17.md",
    f"{OT}/TAB/TAB_REGISTRY.csv", f"{OT}/TAB/TAB_CELLS.csv", f"{OT}/T4/C2/C2_FULL.csv", f"{OT}/T4/C2/C2H22_FULL.csv",
    f"{OT}/T4/C2/C2H1_FULL.md", f"{OT}/T4/C2/C2_R1.csv", f"{OT}/T4/C2/C2H22_R1.csv", f"{OT}/T4/C2/C2H1_R1.csv",
)
LIVE = (f"{OT}/SVOD/TSELI.csv", f"{OT}/SVOD/STATUSY.csv")  # правит дирижёр; значения берутся, sha не печатается


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def rows(root: Path, rel: str) -> list:
    p = root / rel
    if not p.is_file():
        raise SystemExit(f"ОТКАЗ: нет входа {rel}")
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def text(root: Path, rel: str) -> str:
    p = root / rel
    if not p.is_file():
        raise SystemExit(f"ОТКАЗ: нет входа {rel}")
    return p.read_text(encoding="utf-8")


def manifests(root: Path) -> dict:
    """h -> список версий манифеста FIX_h<h>.json."""
    out = {}
    for h in HS:
        d = json.loads(text(root, f"{OT}/FIX/FIX_h{h}.json"))
        out[h] = d["versions"]
    return out


def ni_fix(root: Path) -> dict:
    """(h, модель) -> строка NI_FIX.csv; модель — первое слово (HAR-J, HAR-C, XGBoost, LightGBM)."""
    out = {}
    for r in rows(root, f"{OT}/STAT/NI_FIX.csv"):
        out[(int(r["h"]), r["model"].split(" ")[0])] = r
    return out


def f4(x) -> str:
    return "—" if x is None else f"{x:.4f}".replace(".", ",")


def inputs_table(root: Path) -> list:
    """Печатаемые входы: (путь, sha12) закрытых файлов; нет файла — отказ."""
    out = []
    for rel in CLOSED:
        if not (root / rel).is_file():
            raise SystemExit(f"ОТКАЗ: нет входа {rel}")
        out.append((rel, sha(root / rel)))
    return out
