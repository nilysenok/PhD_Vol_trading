"""T1, цикл 4 (h = 22): перечень гипотез и контролей (карточка C4_CARD, лист Р3-T1H). Закрытый перечень, расширение — только строкой ↺."""
from __future__ import annotations

from models_v2.gl3v.t1c2 import c2_spec

PFX = "T1-C4-"
CYCLE = "4"
H = 22
SEED = 20261128  # seed лагов контролей C1, C3 (объявлен в карточке до счёта)
K_DRAWS = 20
MARGIN = 252  # лаг из [MARGIN; n − MARGIN], n — число пригодных строк бумаги
CTRL_SHARE = 0.5  # порог доли эффекта, объяснённой контролем: из карточек циклов 3 и 3B
B0 = {**c2_spec.B0}  # FINAL (HAR-J): d0, свободные члены бумаг
HYP = {"H1": "рыночный фактор (ln среднего RV по бумагам: день, 5, 22)",
       "H2": "цель обучения — ln среднего RV за [t+1, t+22] вместо ln RV дня t+22",
       "H3": "квартальное окно ln RV_q (66 строк бумаги)"}
CTRL = {"H1": "C1", "H2": "C2", "H3": "C3"}  # гипотеза -> контроль
ITEMS = {"H1": "select", "H2": "select", "H3": "select", "C1": "control", "C2": "control", "C3": "control"}
SHIFTED = ("C1", "C3")  # контроли с 20 реализациями (сдвиг только добавленного блока)
FULL_ID = "F"  # T1-C4-F<номер гипотезы> — full принятой
REF = "T1-C2-B0"  # ряд FINAL на dev (чтение)
FULL_REF = "T1-FULL-FINAL"
WIN_Q = 66


def draws_of(sfx: str) -> list:
    """Номера реализаций ряда: у контролей со сдвигом — 0…19, иначе [None]."""
    return list(range(K_DRAWS)) if sfx in SHIFTED else [None]
