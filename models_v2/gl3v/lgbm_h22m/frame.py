"""Кадр окна со своим календарём: панель, F3, MON, экспирации и среда слоёв — функции `lgbm_h22f` / `lgbm_h22g` без правки; меняется только объект дней торгов `days`.

cal = "old" — прежний календарь (`torgovye_dni_moex.csv`, видим с 1 января года): вложение, код даёт прежние dev-ряды побитно. cal = "pit" — файл `kalendar_pit.csv`:
версии дня с known_from / known_to (`lgbm_h22c.cal.visible` их уже понимает). Предикат даты — при чтении (`lgbm_h22g.frame._read_csv_until`): строка за границей окна в таблицу не попадает.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_h22f import frame as F
from models_v2.gl3v.lgbm_h22g import frame as Fr
from models_v2.gl3v.lgbm_h22m import window as W


def check_cal_sha(path: Path) -> str:
    """sha256 файла календаря по байтам обязан совпасть с записанным в `window.py` — до чтения строк."""
    got = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if W.CAL_PIT_SHA != got:
        raise SystemExit(f"отказ: sha256 {Path(path).name} {got} ≠ записанному {W.CAL_PIT_SHA}; строки не читались")
    return got


def read_pit(path: Path, win, log: list | None = None) -> pd.DataFrame:
    """Торговые версии календаря (date, known_from, known_to) окна: trading = 1, отсортированы по (date, known_from). Граница даты — окна (dev ≤ 31.12.2021; full < 2026-03-02)."""
    if not Path(path).exists():
        raise SystemExit(f"нет календаря {path}")
    check_cal_sha(path)
    lim, strict = Fr.date_limit(win)
    d = Fr._read_csv_until(Path(path), lim, strict, parse_dates=["date", "known_from", "known_to"])
    if log is not None:
        log.append({"file": Path(path).name, "размер": Path(path).stat().st_size, "строк": len(d)})
    d = d[d["trading"] == 1][["date", "known_from", "known_to"]]
    return d.sort_values(["date", "known_from"], kind="stable").reset_index(drop=True)


def build(root, win, cand: W.Cand, cal: str, log: list | None = None, P=None, F3=None, cal_file: Path = W.CAL_PIT) -> Fr.FullEnv:
    """Кадр окна (панель, F3, MON), экспирации и дни торгов выбранного календаря, среда слоёв. Порядок: sha файлов MON → чтение."""
    if cal not in ("old", "pit"):
        raise SystemExit(f"отказ: календарь {cal!r}")
    if cand.needs_mon:
        Fr.check_mon_sha(root, win)
    P = F.read_panel(root, win, log) if P is None else P
    D = F.build(root, win, log, P, F.read_f3(root, win, log) if F3 is None else F3)
    if cand.needs_mon:
        D = Fr.add_mon(D, root, win, log)
    days, exp = Fr.read_calendar(root, win, log)
    if cal == "pit":
        days = read_pit(cal_file, win, log)
    return Fr.FullEnv(D, P, days, exp)
