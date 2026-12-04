"""Общие средства тестов tabl (проект таблицы гиперпараметров): синтетические ячейки-json с известным ответом, сетка, VYBOR.csv, таблица общей модели.

Мир: ступень (по умолчанию T12_15) × 17 бумаг × 9 якорей × h1, h5, h22; точка сетки общая для бумаг, план точек — `PLAN` (точка сетки, n_estimators по якорям).
Известный ответ (max_depth по точкам сетки: 4, 3, 6, 8): h1 — 3,3,3,4,4,4,4,6,8 (самое частое 4, четыре якоря из девяти); h5 — 3 (9 из 9); h22 — 6,6,6,6,4,4,4,4,8
(ничья 4 против 4 — меньшее). Опора: коэффициент бумаги i = база + 0,01·i + 0,001·(год − первый якорь), то есть среднее по 17 бумагам = база + 0,08 + сдвиг года,
sd (ddof = 1) = 0,01·sqrt(25,5). Прогнозы (parquet) не создаются: генератор их не читает.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import consts, tabl_run

TICKERS, YEARS, HS = data.TICKERS, consts.ANCHORS, consts.HORIZONS
GRID_HEAD = ("point", "max_depth", "learning_rate", "subsample", "colsample_bytree", "min_child_weight", "reg_alpha", "reg_lambda")
GRID = [(4, 0.05, 0.8, 0.6, 20.0, 0.5, 2.0), (3, 0.01, 0.7, 0.5, 50.0, 1.0, 5.0), (6, 0.08, 0.9, 0.8, 5.0, 0.0, 0.0), (8, 0.1, 0.85, 0.7, 10.0, 0.2, 1.0)]
PLAN = {1: [(1, 500), (1, 500), (1, 750), (0, 500), (0, 1000), (0, 1000), (0, 1000), (2, 2000), (3, 500)],
        5: [(1, 500)] * 9,
        22: [(2, 500)] * 4 + [(0, 500)] * 4 + [(3, 500)]}
FORMS = {"exp": (0.0, None), "T2p": (0.25, "s2_tr"), "T2b": (0.5, "s2_val")}
BASE = (-2.0, 0.3, 0.2, 0.1)
SD_STEP = 0.01 * math.sqrt(25.5)  # sd (ddof = 1) ряда 0,01·i, i = 0…16
SHOW = ("max_depth", "n_estimators", "число входов", "число деревьев (факт по якорям)", "зёрна")


def params_of(point: int) -> dict:
    return dict(zip(GRID_HEAD[1:], GRID[point]))


def meta(stage: str, i: int, t: str, h: int, y: int, plan=PLAN) -> dict:
    pt, n = plan[h][YEARS.index(y)]
    d = 0.01 * i + 0.001 * (y - YEARS[0])
    return {"stage": stage, "ticker": t, "h": h, "year": y, "common": True, "point": pt, "n_estimators": n, "params": params_of(pt), "n_features": 25,
            "n_train_final": 1000 + 10 * i + 100 * (y - YEARS[0]), "har_final": [b + d for b in BASE], "anchors": list(range(YEARS[0], y + 1)),
            "key": f"{stage}{t}{h}{y}"}


def write_cells(root: Path, stage: str = "T12_15", plan=PLAN, edit=None) -> None:
    """Ячейки-json всего мира; edit(meta) — правка меты (подмена значений)."""
    d = root / stage
    d.mkdir(parents=True, exist_ok=True)
    for h in HS:
        for y in YEARS:
            for i, t in enumerate(TICKERS):
                m = meta(stage, i, t, h, y, plan)
                if edit:
                    edit(m)
                (d / f"{t}_h{h}_{y}.json").write_text(json.dumps(m))


def write_grid(path: Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(GRID_HEAD)
        for i, p in enumerate(GRID):
            w.writerow((i,) + p)


def write_general(path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("h", "параметр", "итоговая версия", "итоговая: значение"))
        for name in SHOW:
            for h in HS:
                w.writerow((h, name, f"V{h}", f"{name}-{h}"))
        w.writerow((1, "gamma", "V1", "не нужна"))


def write_vybor(path: Path, a=("T12_15", "T2p"), b=("T7_6", "T2a")) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(("kartina", "h", "stupen", "forma", "M17_dev"))
        for h in HS:
            w.writerow(("A", h) + a + ("0,3",))
            w.writerow(("B", h) + b + ("0,4",))


@pytest.fixture
def world(tmp_path):
    """Синтетический мир: kwargs для `tabl_run.build` (пути — во временном каталоге, формы подставлены, зонд не запускается)."""
    root = tmp_path / "cells"
    write_cells(root)
    write_grid(tmp_path / "setka.csv")
    write_general(tmp_path / "general.csv")
    write_vybor(tmp_path / "VYBOR.csv")
    return {"root": root, "vybor": tmp_path / "VYBOR.csv", "general": tmp_path / "general.csv", "grids": {"K8": tmp_path / "setka.csv"}, "forms": FORMS,
            "out": tmp_path / "out", "tmp": tmp_path}


def build(w: dict, mod=tabl_run, stage="T12_15", forma="T2p", explicit=True, **over) -> dict:
    """{имя файла: текст} (`mod` — tabl_run реального пакета или копии-мутанта)."""
    kw = {k: w[k] for k in ("root", "vybor", "general", "grids", "forms", "out")}
    kw.update(over)
    return {p.name: t for p, t in mod.build(stage, forma, explicit, **kw).items()}


def rows_of(text: str) -> list:
    import io
    return list(csv.DictReader(io.StringIO(text)))


def pick(text: str, param: str, h: str) -> dict:
    """Строка csv таблицы гиперпараметров по (параметр, h)."""
    return next(r for r in rows_of(text) if r["параметр"] == param and r["h"] == h)


def killed(scenario, *args) -> bool:
    """Мутант пойман: сценарий (утверждения на синтетике) падает или выбрасывает исключение."""
    try:
        scenario(*args)
    except Exception:  # noqa: BLE001 — любое падение сценария = мутант пойман
        return True
    return False
