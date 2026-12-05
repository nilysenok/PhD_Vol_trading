"""Настройки проекта таблицы гиперпараметров (представление, не результаты): пути входов и выходов, якоря таблицы коэффициентов опоры.

Числа результатов (значения параметров, счётчики, число бумаг, якорей, точек сетки) сюда и в другие `tabl_*.py` не вписываются: они берутся из ячеек,
`consts` и файлов сетки; сканер исходников (`tests/test_gl3v_xgbtik_tabl_skaner.py`) разрешает в `tabl_*.py` только технические числа, а в этом файле — годы ниже.
"""
from __future__ import annotations

from pathlib import Path

from .consts import DOC, ROOT, SETKA
from .st2_stages import SETKA_T5

OUT = DOC / "tabl"
VYBOR = DOC / "svodka" / "VYBOR.csv"
VYBOR_K7 = DOC / "krug_7" / "VYBOR.csv"  # версии h5 и h22 после круга 7 (h1 — картина А из VYBOR)
STUPENI_K7 = DOC / "krug_7" / "STUPENI.csv"  # dev и full пар (ступень, форма): для строки о справке без деревьев в описании
OPIS = DOC / "gl3" / "OPISANIE_2_2_3.md"
BLOCK = "X-021"  # блок владельца, по которому выбраны версии круга 7 и записана фраза о вечерней сессии
H1 = 1  # горизонт, для которого версия берётся из картины А (svodka/VYBOR.csv)
SPRAVKA = "T18gp_0"  # справка: опора без деревьев (st15_stages.ZERO)
GENERAL = ROOT / "docs/plany/xgb/tabl28/TABL_2_8_PROEKT.csv"
GRIDS = {"K8": SETKA, "K34": SETKA_T5}  # файлы сеток ступеней (как `st2_stages.GRID_FILE`)
TOL_REL, TOL_ABS = 1e-9, 1e-12  # допуск сравнения чисел параметров (значения читаются из csv/json с шестью знаками, равенство точное)
PREC = 12  # значащих цифр числа в таблице (без потерь для значений с шестью знаками после запятой)
ROUND_C = 9  # знаков округления доли c в зонде форм
ERR_TAIL = 2000  # символов хвоста stderr зонда в сообщении об ошибке
KARTINA = "A"
VECHER = "RV и объём дня t с 22.06.2020 включают вечернюю сессию"  # X-021 п. 1: строка «срез времени признаков» в блоке «Состав модели» (текст владельца, дата — не результат)
COEF_YEARS = (2019, 2025)  # якоря, для которых в md выводится таблица коэффициентов опоры (csv — по всем якорям)
NAMES = {"csv": "TABL_GIPERPARAMETRY_TIK", "md": "TABL_GIPERPARAMETRY_TIK", "koef": "KOEF_OPORY_TIK", "sravn": "TABL_SRAVNENIE_TIK",
         "otbor": "OTBOR_PRIZNAKOV_TIK"}


def suffix(stupen: str, forma: str, explicit: bool) -> str:
    """Суффикс имён файлов: версия из VYBOR.csv — без суффикса, заданная явно — `__<ступень>_<форма>` (чтобы не затирать основной проект)."""
    return f"__{stupen}_{forma}" if explicit else ""


def path_of(kind: str, ext: str, sfx: str, out: Path = OUT) -> Path:
    return out / f"{NAMES[kind]}{sfx}.{ext}"
