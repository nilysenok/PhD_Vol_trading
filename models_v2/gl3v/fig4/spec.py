"""Р4-FIG: спецификация рисунков 3.1–3.9 (имена, подписи, соответствие таблицам). Чисел результатов здесь нет."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DOCS = ROOT / "docs/otchety/gl3v"
TAB = DOCS / "TAB"
OUT = DOCS / "FIG"
HS = (1, 5, 22)
YEARS = tuple(range(2017, 2026))
PAIR = ("HAR-J", "GJR-GARCH")
FOUR = ("HAR-J", "XGBoost", "LightGBM", "Гибрид")
SEVEN = ("HAR-J", "XGBoost", "LightGBM", "Гибрид", "GJR-GARCH", "LSTM", "GRU")
CATS = (("Гибридная", ("Гибрид",)), ("Бустинг", ("XGBoost", "LightGBM")), ("RNN", ("LSTM", "GRU")),
        ("Классическая", ("HAR-J", "GJR-GARCH")))
# имена в исходных скриптах диссертации -> имена проекта
RENAME = {"GARCH-GJR": "GJR-GARCH", "Гибридная": "Гибрид"}
PRINT_KEY = {"HAR-J": "har_pr", "XGBoost": "xgb_pr", "LightGBM": "lgb_pr", "Гибрид": "hyb_pr"}
P_TEST = "тест 2019 (обучение ≤ 2018, оценка 2019), М17 — среднее по 17 бумагам"
P_YEARS = "по годам 2017–2025, М17 — среднее по 17 бумагам; год — по датам прогноза"
AGG_YEARS = ("общие ключи семи рядов (как табл. 3.2); 2017 — свои ключи модели: на общих ключах год не определён "
             "(у GJR-GARCH M7 нет MTLR в 2017)")
SNAPSHOT = TAB / "TAB3_SNAPSHOT.json"
ISHODNYE = DOCS / "DISS/ISHODNYE.csv"
M17_YEAR = DOCS / "M17/M17_YEAR.csv"
SCRIPT = "models_v2/gl3v/fig4/build.py"


@dataclass(frozen=True)
class Fig:
    num: str
    kind: str  # pair_h | pair_all | cat | seven | year
    h: int | None
    table: str  # номер TAB_ITOG_*, из которого берутся числа (для year — 3.2 и 3.6)
    title: str
    models: tuple
    period: str
    agg: str

    @property
    def stem(self) -> str:
        return "FIG_ITOG_" + self.num


_T = "тест 2019, одна и та же выборка 17 бумаг; QLIKE по столбцу «итоговый» TAB_ITOG_"


def _year(num, h):
    return Fig(num, "year", h, "3.2", f"QLIKE по годам, скользящая валидация, горизонт H={h}", FOUR, P_YEARS, AGG_YEARS)


FIGS = (
    Fig("3.1", "pair_h", 1, "3.1", "HAR-J и GJR-GARCH, QLIKE, горизонт H=1", PAIR, P_TEST, _T + "3.1"),
    Fig("3.2", "pair_h", 5, "3.1", "HAR-J и GJR-GARCH, QLIKE, горизонт H=5", PAIR, P_TEST, _T + "3.1"),
    Fig("3.3", "pair_h", 22, "3.1", "HAR-J и GJR-GARCH, QLIKE, горизонт H=22", PAIR, P_TEST, _T + "3.1"),
    Fig("3.4", "pair_all", None, "3.1", "Сравнение QLIKE по горизонтам: HAR-J и GJR-GARCH", PAIR, P_TEST, _T + "3.1"),
    Fig("3.5", "cat", None, "3.5", "Средний QLIKE по классам моделей и горизонтам", (), P_TEST,
        "среднее итоговых значений моделей класса (TAB_ITOG_3.5); класс без одной из моделей не считается"),
    Fig("3.6", "seven", None, "3.5", "Все семь моделей по трём горизонтам", SEVEN, P_TEST, _T + "3.5"),
    _year("3.7", 1), _year("3.8", 5), _year("3.9", 22),
)
