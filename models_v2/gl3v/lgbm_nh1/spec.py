"""В26-H1: константы, пути, имена кандидатов. Вид `N` — только для гейта известного ответа (без опоры); числа видов — P, O, PO."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_h1f import spec as S

ROOT, EXT, VOROTA = S.ROOT, S.EXT, S.VOROTA
OUT = ROOT / "data/regen/gl3v_lgbm/nh/h1"
DOCS = ROOT / "docs/plany/lgbm/nh/h1"
OPORA = ROOT / "data/regen/gl3v_lgbm/nh/opora"
SEEDS, STEPS_DEV, STEPS_FULL = S.SEEDS, S.STEPS_DEV, S.STEPS_FULL
VIDS, GATE_VID = ("P", "O", "PO"), "N"
LIMIT = pd.Timestamp("2026-02-03")  # предел дат блока: строка и цель не позже
GOAL_FULL, GOAL_T19, YEARS_T19 = 0.370, 0.284, (2018, 2019)
M17_ACTING, TOL = 0.267819, 5e-7
BASE = S.CANDS["H1-5.OBA"]  # действующая версия: 238 входов, ряды dev листов H1A / H1B
EXTRA = ("lnf", "v_den", "v_nedelya", "v_mesyac", "v_skachok", "repl", "rannij")  # 7 столбцов вида P / PO
SUP_COLS = ["ticker", "date", "tp", "rv", "f", "v_den", "v_nedelya", "v_mesyac", "v_skachok", "repl", "rannij", "t_max", "tp_max"]


def name(vid: str, t19: bool = False) -> str:
    """Имя кандидата в `VOROTA.csv`: `H1-N.OBA.<вид>` (full) или `H1-N.OBA.<вид>.T19` (тест 2019)."""
    if vid not in VIDS:
        raise SystemExit(f"ОТКАЗ: неизвестный вид {vid!r}; допустимы {VIDS}")
    return f"H1-N.OBA.{vid}" + (".T19" if t19 else "")


def cand(vid: str, goal: float = GOAL_FULL, m17_dev: float = M17_ACTING) -> S.Cand:
    """Кандидат для `lgbm_h1f.score`: имя, цель и записанный М17 dev (для вида — из строки таблицы `VIDY.csv`)."""
    return replace(BASE, name=name(vid), goal=goal, m17_dev=m17_dev)


def paths(vid: str, out: Path = OUT, docs: Path = DOCS, t19: bool = False) -> dict:
    n = name(vid, t19)
    return {"lock": out / f"{n}.GATE_LOCK", "abort": out / f"{n}.GATE_ABORT.txt", "series": out / f"{n}.series.parquet", "meta": out / f"{n}.json",
            "res_md": docs / n / "VOROTA_REZULTAT.md", "res_csv": docs / n / "VOROTA_REZULTAT.csv", "mark": out / f"{GATE_VID}.DEV_EQUAL.json",
            "dev": out / f"H1N.{vid}.dev.parquet", "dev_meta": out / f"H1N.{vid}.dev.json"}
