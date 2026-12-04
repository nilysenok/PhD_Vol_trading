"""Результат ворот: М17 full ряда, цель (≤), пройдены / не пройдены, М17 dev, строки и даты, sha ряда и кода. Только существующие функции:
`t2019.calc.losses` (таблица потерь, среднее по зёрнам; здесь ряд один), `lgbm_itog.calc.m17_period` (М17: QLIKE бумаги за период, среднее по 17).

Окно full = даты 2017–2025 (шаги ряда). Dev-часть — строки с t⁺ ≤ 31.12.2021 и RV > 0 (то же окно, что `common.m17_extra.strict_keys`).
Ворота пройдены, если М17 full ≤ цели (нестрого; без округления).
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_h1f import spec
from models_v2.gl3v.lgbm_itog import calc
from models_v2.gl3v.t2019 import calc as t19

COLS = ["candidate", "goal", "m17_full", "passed", "base_m17_full", "m17_dev", "m17_dev_expected", "n_rows", "n_dates", "n_tickers",
        "date_min", "date_max", "series_sha256", "code_sha256", "wall_s"]
KEYS = ["date", "ticker", "rv", "f"]


def build_L(frame: pd.DataFrame) -> pd.DataFrame:
    return t19.losses([frame[KEYS].copy()])


def m17_full(L: pd.DataFrame) -> float:
    return calc.m17_period(L, calc.YEARS)


def dev_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Строки ряда с t⁺ ≤ 31.12.2021 (столбец `tp` обязателен) и RV > 0."""
    return frame[(frame["tp"] <= spec.DEV_CUT) & (frame["rv"] > 0)]


def m17_dev(frame: pd.DataFrame) -> float:
    return calc.m17_period(build_L(dev_rows(frame)), range(2017, 2022))


def passed(m17: float, goal: float) -> bool:
    return bool(m17 <= goal)


def series_sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_base(base: pd.DataFrame) -> float:
    """Сверка базы до расчёта кандидата: М17 full сохранённого ряда F2f своим чтением = известному (`spec.BASE_M17_FULL`, допуск 5e-7)."""
    mb = m17_full(build_L(base))
    if abs(mb - spec.BASE_M17_FULL) > spec.BASE_TOL:
        raise ValueError(f"база F2f full: М17 {mb:.7f} ≠ известный {spec.BASE_M17_FULL}")
    return mb


def evaluate(c: spec.Cand, frame: pd.DataFrame, base: pd.DataFrame, sha_series: str, sha_code: str, wall: float) -> dict:
    """Строка результата. `frame` — геометрическое среднее зёрен с `tp`; `base` — ряд F2f full (date, ticker, rv, f)."""
    L, Lb = build_L(frame), build_L(base)
    if set(zip(L["date"], L["ticker"])) != set(zip(Lb["date"], Lb["ticker"])):
        raise ValueError("наборы строк кандидата и базы F2f full различаются — М17 несравнимы")
    mb = check_base(base)
    m = m17_full(L)
    return {"candidate": c.name, "goal": c.goal, "m17_full": m, "passed": "да" if passed(m, c.goal) else "нет", "base_m17_full": mb,
            "m17_dev": m17_dev(frame), "m17_dev_expected": c.m17_dev, "n_rows": int(len(L)), "n_dates": int(L["date"].nunique()),
            "n_tickers": int(L["ticker"].nunique()), "date_min": str(L["date"].min().date()), "date_max": str(L["date"].max().date()),
            "series_sha256": sha_series, "code_sha256": sha_code, "wall_s": float(wall)}


def to_csv(res: dict) -> str:
    buf = io.StringIO()
    buf.write(",".join(COLS) + "\n" + ",".join(repr(res[k]) if isinstance(res[k], float) else str(res[k]) for k in COLS) + "\n")
    return buf.getvalue()


def from_csv(text: str) -> dict:
    df = pd.read_csv(io.StringIO(text), dtype=str)
    r = df.iloc[0].to_dict()
    for k in ("goal", "m17_full", "base_m17_full", "m17_dev", "m17_dev_expected", "wall_s"):
        r[k] = float(r[k])
    for k in ("n_rows", "n_dates", "n_tickers"):
        r[k] = int(r[k])
    return r


def to_md(r: dict) -> str:
    verdict = "ПРОЙДЕНЫ" if r["passed"] == "да" else "НЕ ПРОЙДЕНЫ"
    return (f"# Ворота full {r['candidate']} (h = 1): {verdict}\n\n"
            f"Цель: М17 full ≤ {r['goal']:.3f}. Результат: **М17 full = {r['m17_full']:.6f}** ({'≤' if r['passed'] == 'да' else '>'} цели). "
            f"Ряд — геометрическое среднее трёх зёрен ансамбля ½ + ½ (цепочка и её TR, K1p), шаги 2017–2025. Это одно открытие; кандидаты между собой по full не сравниваются.\n\n"
            f"| показатель | значение |\n|---|---|\n"
            f"| М17 full | {r['m17_full']:.6f} |\n| база F2f full (известно {spec.BASE_M17_FULL}) | {r['base_m17_full']:.6f} |\n"
            f"| М17 dev (t⁺ ≤ 31.12.2021) | {r['m17_dev']:.6f} (записано при отборе {r['m17_dev_expected']:.6f}) |\n"
            f"| строк / дат / бумаг | {r['n_rows']} / {r['n_dates']} / {r['n_tickers']} |\n| первая / последняя дата | {r['date_min']} / {r['date_max']} |\n"
            f"| sha256 ряда | `{r['series_sha256']}` |\n| sha256 кода | `{r['code_sha256']}` |\n| время, с | {r['wall_s']:.1f} |\n\n"
            f"Таблицы по годам и бумагам делает `lgbm_itog` после решения дирижёра.\n")
