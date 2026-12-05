"""Сколько строк ограничение v0 задело (карточка, запись «до счёта круга 6 (Т18)»): число СТРОК, а не метрика; QLIKE не считается и не печатается.

  python3 -m models_v2.gl3v.xgbtik.st14_zadeto [--stupen T18g_0] [--write]

Читает только мету готовых ячеек ступени (по умолчанию справка T18g_0, все 459 ячеек): `n_test` — строк прогнозного года (даты прогноза якоря), `n_clip_test` — из них с v0 вне
[min, max] v0 обучающих строк итоговой модели; `n_val` / `n_clip_val` — то же для года валидации и модели настройки. Таблица по годам якорей 2017–2025 (сумма по 17 бумагам и
по h1, h5, h22; отдельно по h); `--write` — `data/regen/gl3v/XGBTIK/ZADETO_<ступень>.csv`. Ячеек не хватает — отказ (неполную сумму не выдаём).
"""
from __future__ import annotations

import argparse
import csv
import json

from models_v2.gl3v.common import data

from . import store
from .consts import ANCHORS, CELLS, DIR, HORIZONS

KEYS = ("n_test", "n_clip_test", "n_val", "n_clip_val")


def collect(stage: str, root=CELLS) -> list:
    """[(якорь, h, n_test, n_clip_test, n_val, n_clip_val)] — суммы по бумагам; нет ячейки или поля меты — FileNotFoundError / KeyError."""
    out = []
    for y in ANCHORS:
        for h in HORIZONS:
            tot = dict.fromkeys(KEYS, 0)
            for t in data.TICKERS:
                js = store.paths(stage, t, h, y, root)[1]
                if not js.exists():
                    raise FileNotFoundError(f"нет ячейки {stage} {t} h{h} Y{y}")
                meta = json.loads(js.read_text())
                for k in KEYS:
                    tot[k] += int(meta[k])
            out.append((y, h) + tuple(tot[k] for k in KEYS))
    return out


def by_year(rows: list) -> list:
    """[(год, n_test, n_clip_test, n_val, n_clip_val)] — сумма по h."""
    return [(y,) + tuple(sum(r[2 + i] for r in rows if r[0] == y) for i in range(4)) for y in ANCHORS]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stupen", default="T18g_0")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    rows = collect(a.stupen)
    print(f"{a.stupen}: строки прогнозного года (якорь Y) вне границ v0 итоговой модели; строки валидации (год Y−1) вне границ модели настройки")
    print("год  h1: задето/всего   h5: задето/всего   h22: задето/всего   всего задето/строк   валидация задето/строк")
    for y, n, c, nv, cv in by_year(rows):
        per = {r[1]: r for r in rows if r[0] == y}
        print(f"{y}  " + "   ".join(f"{per[h][3]:6d}/{per[h][2]:<6d}" for h in HORIZONS) + f"   {c:6d}/{n:<7d}   {cv:6d}/{nv}")
    if a.write:
        path = DIR / f"ZADETO_{a.stupen}.csv"
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(("anchor", "h") + KEYS)
            w.writerows(rows)
        print(f"записано {path}")


if __name__ == "__main__":
    main()
