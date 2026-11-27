"""Спецификация рисунков главы 3 (Р2-FIG): какие ряды из сводок М17 на каком рисунке. Чисел результатов здесь нет —
только имена рядов, горизонты, годы и подписи. Значения читаются из `docs/otchety/gl3v/M17/*.csv` при запуске.

Нумерация — как в подписях docx диссертации (`docs/otchety/gl3v/TAB/TAB_REGISTRY.csv`): 3.1–3.3 столбцы HAR-J и GJR по h,
3.4 то же в 3D, 3.5 категории, 3.6 семь моделей, 3.7–3.9 ряды по годам. Старые скрипты нумеровали PNG иначе (см. поле `old`).
"""
from __future__ import annotations

from dataclasses import dataclass

HS = (1, 5, 22)
YEARS = tuple(range(2017, 2026))  # период оценки диссертации; 2026 — отдельный срез, на рисунки не входит
# окно рисунков 3.1–3.6 («тест 2019, как в первоначальной постановке», толкование (4)): в M17_ALL.csv у текущих рядов это
# окно y2019 (год 2019 внутри dev), у печатных рядов диссертации — test2019
WINDOW = "y2019"
WINDOW_PRINT = "test2019"
WINDOW_LABEL = "тест 2019"
SERIES_ORDER = ("HAR-J", "XGBoost", "LightGBM", "Гибрид", "GJR-GARCH", "LSTM", "GRU")
# «текущий результат» модели: ключи рядов в M17 по порядку предпочтения (первый имеющийся и годный). Для GJR основной ряд —
# `gjrz`; пока его нет в сводке, берётся `gjr` с пометкой. Согласовано с `svod.data.CURRENT` (кроме GJR, которому правит И2).
NOW = {"HAR-J": ("t1_final",), "XGBoost": ("t2",), "LightGBM": ("t3",), "Гибрид": ("t4_f",),
       "GJR-GARCH": ("gjrz", "gjr"), "LSTM": ("lstm",), "GRU": ("gru",)}
# печатный ряд диссертации (пересчёт сохранённых прогнозов): тест 2019 и по годам
PRINT_T19 = {"HAR-J": "har_t19", "XGBoost": "xgb_t19", "LightGBM": "lgb_t19", "Гибрид": "hyb_t19",
             "GJR-GARCH": "gjr_t19", "LSTM": "lstm_t19", "GRU": "gru_t19"}
PRINT_YEAR = {"HAR-J": "har_pr", "XGBoost": "xgb_pr", "LightGBM": "lgb_pr", "Гибрид": "hyb_pr"}
NOTE = {
    "gjr": "ряд gjr (M7, многошаговый без поправки на сезонность — отвергнутый вариант); основного ряда gjrz в сводке М17 ещё нет",
    "t4_f": "ряд t4_f (T4, цикл 1, шкала О): только dev; правка кода T4 идёт (Р2-T4F2)",
}
CATEGORIES = (("Гибридная", ("Гибрид",)), ("Бустинг", ("XGBoost", "LightGBM")),
              ("RNN", ("LSTM", "GRU")), ("Классическая", ("HAR-J", "GJR-GARCH")))
SRC_ALL = "docs/otchety/gl3v/M17/M17_ALL.csv"
SRC_YEAR = "docs/otchety/gl3v/M17/M17_YEAR.csv"
OLD1 = "moex_volatility/dissertation_materials/chapter_3_1/plot_section_3_1_final.py"
OLD2 = "moex_volatility/dissertation_materials/chapter_3_2/"


@dataclass(frozen=True)
class Fig:
    num: str
    kind: str  # bar | bar3d | lines
    models: tuple  # имена из SERIES_ORDER; для категорий — пусто
    h: int | None
    title: str
    diss: str  # что на рисунке в диссертации (без чисел результатов: они — в столбцах *_print CSV)
    now: str  # что теперь
    old: str  # старый скрипт
    categories: bool = False
    sort: bool = False  # порядок рядов по среднему QLIKE по возрастанию, как в старых скриптах

    @property
    def stem(self) -> str:
        return "fig_" + self.num.replace(".", "_")


PAIR_MODELS = ("HAR-J", "GJR-GARCH")
_BAR_DISS = "Столбцы двух моделей, HAR-J и GJR-GARCH, тест 2019; числа вписаны в скрипт константами."
_BAR_NOW = "Те же две модели, текущие ряды: М17 по 17 бумагам на тесте 2019; D1 — отдельным столбцом CSV."
_LINE_DISS = ("Линии по годам 2017–2025: HAR-J, XGBoost, LightGBM, гибрид; 36 чисел вписаны в скрипт; гибрид рисунка — "
              "стратегии V2/V6/V7 из strategies_v3.csv, сохранённых прогнозов нет; LightGBM h=5 — gbdt.")
_LINE_NOW = ("Те же четыре модели, текущие ряды (HAR-J FINAL T1, XGBoost T2, LightGBM T3, гибрид T4): М17 по годам; "
             "D1 года — отдельным столбцом CSV. Гибрид — только dev 2017–2021.")


def _bar(num, h, tail):
    return Fig(num, "bar", PAIR_MODELS, h, f"Сравнение QLIKE моделей:\nгоризонт H={h} ({tail})", _BAR_DISS, _BAR_NOW,
               OLD1 + " (fig_3_1" + {1: "a_h1", 5: "b_h5", 22: "c_h22"}[h] + ".png)")


def _line(num, h, old_png):
    return Fig(num, "lines", ("HAR-J", "XGBoost", "LightGBM", "Гибрид"), h, f"QLIKE по годам, горизонт H={h}",
               _LINE_DISS, _LINE_NOW, OLD2 + "plot_qlike_by_year.py (" + old_png + ")")


FIGS = (
    _bar("3.1", 1, "1 день"), _bar("3.2", 5, "5 дней"), _bar("3.3", 22, "22 дня"),
    Fig("3.4", "bar3d", PAIR_MODELS, None, "Сравнение QLIKE моделей HAR-J и GJR-GARCH\nпо горизонтам прогнозирования",
        "3D-столбцы двух моделей по трём горизонтам, тест 2019 (подпись в docx говорит «всех моделей»).", _BAR_NOW,
        OLD1 + " (fig_3_1d_3d.png)"),
    Fig("3.5", "bar3d", (), None, "Средний QLIKE по категориям моделей\nи горизонтам прогнозирования",
        "3D-столбцы четырёх категорий (гибридная, бустинг, RNN, классическая) = средние по моделям категории, тест 2019; "
        "в тексте диссертации назван «Рисунок 3.8».",
        "Те же категории, средние по текущим рядам М17 на тесте 2019 (среднее по моделям категории; D1 — так же).",
        OLD2 + "plot_fig_3_8.py (fig_3_8_categories_3d.png)", categories=True, sort=True),
    Fig("3.6", "bar3d", SERIES_ORDER, None, "Сравнение QLIKE моделей\nпо горизонтам прогнозирования",
        "3D-столбцы семи моделей по трём горизонтам, тест 2019, порядок по среднему QLIKE; в тексте — «Рисунок 3.5».",
        "Те же семь моделей, текущие ряды: М17 по 17 бумагам на тесте 2019 (у каждой модели свои ключи, как в сводке М17).",
        OLD2 + "plot_fig_3_5.py (fig_3_5_all_models_3d.png)", sort=True),
    _line("3.7", 1, "fig_3_5_qlike_by_year_h1.png"), _line("3.8", 5, "fig_3_6_qlike_by_year_h5.png"),
    _line("3.9", 22, "fig_3_7_qlike_by_year_h22.png"),
)
