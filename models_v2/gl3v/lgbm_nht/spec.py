"""Сетка H5-T1 (записана в карточке до счёта), окна и правило выбора. Выбор принимает ТОЛЬКО оценки валидации 2018 (число точек ≤ 27)."""
from __future__ import annotations

import itertools
from typing import NamedTuple

import pandas as pd

TRAIN_END = pd.Timestamp("2017-12-31")  # обучение: пары с t⁺ не позже
VAL_YEAR, TEST_YEAR = 2018, 2019
D_STAR = pd.Timestamp("2018-12-31")  # конец валидации: КЛ1 и вес среза заморожены на нём
GOAL_H5 = 0.372
TIE = 5e-7  # разность М17 валидации меньше — равенство (выбирается проще)
LEAVES, LR, TREES = (4, 8, 16), (0.0138489, 0.0276977, 0.0553954), (100, 175, 300)
BASE_KEY = (8, 0.0276977, 175)  # действующие параметры GF175


class Point(NamedTuple):
    name: str
    leaves: int
    lr: float
    trees: int

    @property
    def key(self) -> tuple:
        return (self.leaves, self.lr, self.trees)


def grid() -> list:
    """P01…P27: листья → шаг → деревья."""
    return [Point(f"P{i + 1:02d}", *k) for i, k in enumerate(itertools.product(LEAVES, LR, TREES))]


def base_point() -> Point:
    return next(p for p in grid() if p.key == BASE_KEY)


def lr_of(p: Point) -> float:
    """Шаг точки: у действующей — точное значение GF175 (0,02769771973560242), у прочих — значение сетки (0,5× и 2× от него)."""
    exact = 0.02769771973560242
    return {0.0276977: exact, 0.0138489: exact / 2, 0.0553954: exact * 2}.get(p.lr, p.lr)


def select(scores: dict, points: list | None = None) -> Point:
    """Точка с наименьшей М17 валидации 2018; равенство (< TIE) — проще: меньше листьев, затем деревьев, затем шаг. `scores` — {имя точки: М17 валидации}; ничего другого функция не видит."""
    pts = {p.name: p for p in (points or grid())}
    if set(scores) != set(pts):
        raise ValueError("оценки валидации должны быть по всем точкам сетки")
    best = min(scores.values())
    ties = [pts[n] for n, v in scores.items() if v - best < TIE]
    return min(ties, key=lambda p: (p.leaves, p.trees, p.lr))
