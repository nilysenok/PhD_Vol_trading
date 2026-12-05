"""Определения листа В9-SRAV: пути, окна, допуски, чтение входных списков (версии LightGBM, источник HAR-J)."""
from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
SRAV_DIR = REPO / "docs/plany/lgbm/srav"
VERSII = SRAV_DIR / "VERSII_SRAV.csv"
HARJ_SRC = SRAV_DIR / "HARJ_SRC.csv"
SUMMARY = REPO / "docs/plany/lgbm/itog/ITOG_SUMMARY.csv"
FIX_DIR = REPO / "docs/otchety/gl3v/FIX"
OUT_MD, OUT_CSV, OUT_SVERKA = SRAV_DIR / "SRAV_HARJ.md", SRAV_DIR / "SRAV_HARJ.csv", SRAV_DIR / "SRAV_SVERKA.csv"
GL3V_ROOT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")  # ряды h5 по манифесту FIX
HARJ_ROOT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj")  # ряды HAR-J: только чтение

FORBIDDEN_FROM = pd.Timestamp("2026-03-02")  # отложенная выборка: строки с датой не раньше — не читаются
FIRST_YEAR, LAST_YEAR = 2017, 2025
WINDOWS = {"full": tuple(range(2017, 2026)), "2022–2025": (2022, 2023, 2024, 2025), "2019": (2019,)}
# В14-ITOG: подпериод 2017–2021 и каждый год даты прогноза (2019 уже есть выше); прежние три окна и их строки не меняются
YEAR_WINDOWS = {str(y): (y,) for y in range(2017, 2026) if y != 2019}
ALL_WINDOWS = WINDOWS | {"2017–2021": tuple(range(2017, 2022))} | YEAR_WINDOWS
YEARS = tuple(range(2017, 2026))
FINAL_IDS = ("H1-5.OBA", "H5-7.SREZ", "H22-11.ENS.K", "H22-18.ENSK1.K")  # итоговые версии после ворот № 5–8 (VERSII_SRAV.csv — после прежних четырёх строк)
SESSION_SRC = ("session", "session_seeds")  # session_seeds: прогноз по зёрнам в столбцах G_s42…G_s44 (H5-7.SREZ), потеря строки — среднее по зёрнам
SEEDS, SEED_PREFIX = (42, 43, 44), "G_s"
TOL_FACT = 1e-9  # допуск факта RV между рядами (относительный и абсолютный)
TOL_KNOWN_LGBM, TOL_KNOWN_HARJ = 1e-8, 1e-6  # ITOG_SUMMARY даёт 9 знаков, README HAR-J — 6


class SravError(Exception):
    """Сравнение остановлено: sha, дата отложенной выборки, ключи или факт RV не сошлись."""


def read_rows(p: Path) -> list[dict]:
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def versions(p: Path = VERSII) -> list[dict]:
    """Строки VERSII_SRAV.csv (id, h, kl, src, series_id, path); h — число."""
    rows = read_rows(p)
    for r in rows:
        r["h"] = int(r["h"])
        if r["src"] not in (*SESSION_SRC, "fix"):
            raise SravError(f"{r['id']}: src {r['src']!r} не session, не session_seeds и не fix")
    return rows


def harj_src(p: Path = HARJ_SRC) -> dict[int, dict]:
    """Источник HAR-J по горизонту: файл, sha256 из README, М17 full из README, ветка и коммит."""
    return {int(r["h"]): r for r in read_rows(p)}


def known_lgbm(vid: str, p: Path = SUMMARY) -> float:
    """М17 full версии из ITOG_SUMMARY.csv."""
    got = [r for r in read_rows(p) if r["id"] == vid]
    if len(got) != 1:
        raise SravError(f"ITOG_SUMMARY.csv: строк {vid} — {len(got)}, нужна одна")
    return float(got[0]["m17_full"])
