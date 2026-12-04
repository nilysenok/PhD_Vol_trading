"""Сборка итогового отчёта: первые строки — результат, затем разделы 1–10; ничего, кроме csv/json листов и TSELI.csv."""
from __future__ import annotations

from . import itog_head, itog_s0, itog_s2, itog_s3, itog_s4, itog_s5, itog_s6, itog_s7, itog_s9
from .itog_base import ROOT, Data

REPORT = ROOT / "docs/plany/xgb/OTCHET_XGB.md"
TITLE = "# Итоговый отчёт: XGBoost на трёх горизонтах"
NOTE = ("Отчёт собран кодом `models_v2/gl3v/xgbfix/itog_*.py` из csv и json листов h5, h22, spec, razl, tabl28 и проверок; цели — из `docs/plany/xgb/itog/TSELI.csv` "
        "(в каждой строке путь:строка источника). Проценты — не bps; числа с запятой; разница и отклонение: отрицательные — ниже цели или лучше базы. "
        "Проверка: `python3 -W ignore -m models_v2.gl3v.xgbfix.itog_run --check`.")


def build(D: Data | None = None) -> str:
    D = D or Data()
    head = itog_head.result_lines(D)
    body = [TITLE, "", NOTE, "", f"Результат (раздел 0) — первые {len(head)} строк файла."]
    for sec in (itog_s0.section1, itog_s2.section2, itog_s3.section3, itog_s4.section4, itog_s5.section5, itog_s6.section6,
                itog_s7.section7, itog_s7.section8, itog_s9.section9):
        body += ["", *sec(D)]
    body += ["", *itog_s7.section10(D)]
    return "\n".join(head + [""] + body) + "\n"
