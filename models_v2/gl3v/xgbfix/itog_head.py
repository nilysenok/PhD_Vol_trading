"""Раздел 0: результат первыми строками. По каждому горизонту — версия, факт М17, цель, отклонение, D1 того же ряда; вердикт устойчивости h22 и «на чём держится»;
исходная против текущей при одинаковой калибровке (с названием семейства сравнения для p Холма); исходный ряд (заглядывание вперёд); состояние h5; цель теста 2019. Числа — из csv листов, слова по числам — из itog_text."""
from __future__ import annotations

from . import itog_s0 as S0
from . import itog_s2b as S2B
from . import itog_s3b as S3B
from . import itog_s4b as S4B
from .itog_base import Data


def result_lines(D: Data) -> list[str]:
    lines = [S0.horizon_line(D, S0.row_of(D, "cur", h)) for h in S0.HS]
    lines += [S0.verdict_line(D), S3B.holds_line(D), S2B.equal_line(D), S4B.orig_lookahead_line(D), S0.h5_state_line(D), S0.goal2019_line(D)]
    return ["- " + t for t in lines]
