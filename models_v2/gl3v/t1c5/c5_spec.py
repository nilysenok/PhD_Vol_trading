"""T1, цикл 5 (h = 22): перечень гипотез и контролей (карточка C5_CARD, лист Р3-T1H2). Закрытый перечень, расширение — только строкой ↺."""
from __future__ import annotations

PFX = "T1-C5-"
CYCLE = "5"
H = 22
SEEDS = {"S1": 20261129, "S2": 20261130}  # seed лагов контролей-сдвигов (объявлены в карточке до счёта)
K_DRAWS = 20
MARGIN = 252  # лаг из [MARGIN; n − MARGIN], n — число уникальных дат ряда
CTRL_SHARE = 0.5
MIN_POOL = 2000  # закрытых пар всего: меньше — множитель тождественный
MIN_G = 60  # закрытых пар у группы (бумаги)
B_LO, B_HI = 0.25, 1.0
# вид: (группа свободного члена, наклон оценивается)
KINDS = {"H1": ("pool", True), "H2": ("ticker", True), "L1": ("pool", False), "L2": ("ticker", False), "S1": ("pool", True), "S2": ("ticker", True)}
HYP = {"H1": "сжатие наклона к общему уровню (общий a, наклон b ∈ [0,25; 1])",
       "H2": "сжатие наклона к среднему бумаги (a_i, общий наклон b ∈ [0,25; 1])"}
CTRL = {"H1": ("L1", "S1"), "H2": ("L2", "S2")}  # гипотеза -> контроли (уровень, сдвиг)
ITEMS = {"H1": "select", "H2": "select", "L1": "control", "L2": "control", "S1": "control", "S2": "control"}
SHIFTED = ("S1", "S2")
FULL_ID = "F"
REF = "T1-C2-B0"
FULL_REF = "T1-FULL-FINAL"
SIMPLE = ("H1", "H2")


def draws_of(sfx: str) -> list:
    """Номера реализаций ряда: у контролей-сдвигов — 0…19, иначе [None]."""
    return list(range(K_DRAWS)) if sfx in SHIFTED else [None]
