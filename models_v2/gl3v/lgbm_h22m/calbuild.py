"""`--build-calendar`: строит `kalendar_pit.csv` из файла проекта, фактов и дат панели; сверка «календарь на конец периода» ↔ даты панели по годам 2014–2025.

Читает: `data/calendar/torgovye_dni_moex.csv` и только СПИСОК ДАТ панели (< 2026-03-02, предикат при чтении) из data-root; `docs/plany/lgbm/kalendar/kalendar_fakty.csv` из этой копии.
Пишет в `data/regen/gl3v_lgbm/kalendar/`: `kalendar_pit.csv`, `SVERKA_PANEL.csv` (по годам), `RASHOZHDENIYA.csv` (каждое расхождение с причиной и применённым умолчанием).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_h22m import pitcal as P
from models_v2.gl3v.lgbm_h22m import window as W

YEARS = range(2014, 2026)


def mismatches(cal: set, pan: set, lo: pd.Timestamp, hi: pd.Timestamp) -> tuple:
    """(в календаре, нет в панели; в панели, нет в календаре) в окне [lo; hi]."""
    c, p = {d for d in cal if lo <= d <= hi}, {d for d in pan if lo <= d <= hi}
    return sorted(c - p), sorted(p - c)


def trading_set(v: pd.DataFrame) -> set:
    fin = P.final_state(v).astype(bool)
    return set(fin.index[fin])


def sverka_table(v_pre: pd.DataFrame, v: pd.DataFrame, pan: pd.DatetimeIndex, fd: pd.DatetimeIndex) -> pd.DataFrame:
    """Строка на год: даты панели и календаря, расхождения старого файла и календаря до / после умолчаний, что исправили факты."""
    lo, hi, pset = v["date"].min(), min(pan.max(), W.CAL_END), set(pan)
    old_c, old_p = mismatches(set(fd), pset, lo, fd.max())
    pre_c, pre_p = mismatches(trading_set(v_pre), pset, lo, hi)
    fin_c, fin_p = mismatches(trading_set(v), pset, lo, hi)
    cal = trading_set(v)
    rows = []
    for y in YEARS:
        n = lambda xs: sum(d.year == y for d in xs)  # noqa: E731
        rows.append({"год": y, "дат_панели": n(pset), "из_них_до_начала_календаря": n([d for d in pset if d < lo]), "дней_календаря_итог": n(cal),
                     "старый_файл_без_панели": n(old_c), "панель_без_старого_файла": n(old_p), "календарь_с_фактами_без_панели": n(pre_c), "панель_без_календаря_с_фактами": n(pre_p),
                     "исправлено_фактами": n(old_c) + n(old_p) - n([d for d in pre_c + pre_p if d <= fd.max()]), "умолчание_как_в_панели": n(pre_c) + n(pre_p),
                     "расхождений_после_умолчания": n(fin_c) + n(fin_p)})
    return pd.DataFrame(rows)


def mismatch_rows(only_cal: list, only_pan: list, facts: pd.DataFrame) -> pd.DataFrame:
    out = []
    for kind, ds_ in (("календарь без панели", only_cal), ("панель без календаря", only_pan)):
        for d in ds_:
            f = facts[facts["date"] == d]
            why = str(f["note"].iloc[-1])[:140] if len(f) else "в фактах нет"
            out.append({"дата": d.date(), "вид": kind, "что_в_фактах": ("да" if bool(f["trading"].iloc[-1]) else "нет") if len(f) else "—", "причина_из_фактов": why,
                        "умолчание": "❓ как в панели, known_from = сама дата"})
    return pd.DataFrame(out, columns=["дата", "вид", "что_в_фактах", "причина_из_фактов", "умолчание"])


def main(root, out_dir: Path | None = None) -> int:
    out_dir = W.CAL_PIT.parent if out_dir is None else Path(out_dir)
    facts, fd, pan = P.read_facts(), P.read_file_days(root), P.read_panel_dates(root)
    v_pre, _, _ = P.build(fd, facts, None)
    v, only_cal, only_pan = P.default_as_panel(v_pre, pan)
    P.write(v, out_dir / W.CAL_PIT.name)
    t = sverka_table(v_pre, v, pan, fd)
    t.to_csv(out_dir / "SVERKA_PANEL.csv", index=False)
    mismatch_rows(only_cal, only_pan, facts).to_csv(out_dir / "RASHOZHDENIYA.csv", index=False)
    print(t.to_string(index=False))
    print(f"версий {len(v)}, дней {v['date'].nunique()}, панель: {len(pan)} дат {pan.min().date()} … {pan.max().date()}; умолчаний ❓: {len(only_cal) + len(only_pan)} "
          f"({[str(d.date()) for d in only_cal + only_pan]})")
    return 0
