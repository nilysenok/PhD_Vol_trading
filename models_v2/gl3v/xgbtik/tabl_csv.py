"""Строки csv проекта: таблица гиперпараметров (длинный формат: параметр × h), коэффициенты опоры, сравнение с общей моделью."""
from __future__ import annotations

import csv
import io

from .consts import FIXED, RANGES
from .tabl_gp import PARAMS
from .tabl_fmt import num, span

HEAD = ("параметр", "диапазон поиска (таблица 2.6)", "h", "единица счёта", "значения: мин", "значения: макс", "самое частое значение",
        "с ним единиц", "всего единиц", "на границе диапазона (единиц)", "внутри диапазона (единиц)", "все внутри диапазона", "как получено")
KOEF_HEAD = ("h", "якорь", "коэффициент", "бумаг", "среднее", "sd (ddof 1)", "мин", "макс")
SRAVN_HEAD = ("показатель", "h", "версия общей модели", "общая модель", "по тикерам")
DASH = "—"


def unit_name(gp: dict) -> str:
    return "якорь" if gp["common"] else "ячейка (бумага × якорь)"


def yes(ok: bool) -> str:
    return "да" if ok else "нет"


def grid_rows(gp: dict, how, horizons) -> list:
    """how — одна строка на все горизонты или {h: строка} (версии по горизонтам разные)."""
    out = []
    for name in PARAMS:
        lo, hi = RANGES[name]
        for h in horizons:
            s = gp["params"][name][h]
            out.append((name, span(lo, hi), f"h{h}", unit_name(gp), num(s["min"]), num(s["max"]), num(s["mode"]), s["mode_n"], s["n"], s["edge"],
                        s["inside"], yes(s["inside"] == s["n"]), how[h] if isinstance(how, dict) else how))
    return out


def fixed_rows(fx: dict) -> list:
    card = "задано карточкой (п. 0.5), не настраивается"
    out = [(k, DASH, "все", DASH, str(v), str(v), str(v), DASH, DASH, DASH, DASH, DASH, card) for k, v in FIXED.items() if k != "seed"]
    seeds = ", ".join(str(x) for x in fx["seeds"])
    out.append(("зёрна (random_state)", DASH, "все", DASH, seeds, seeds, seeds, DASH, DASH, DASH, DASH, DASH, card))
    return out


def model_rows(fx: dict, horizons) -> list:
    out = []
    regs = fx["regs"]
    base = ("линейная HAR своей бумаги: МНК ln RV_{t+h} на константу и " + ", ".join(r[0] for r in regs)) if regs else "нет"
    how = "МНК на обучающих строках якоря, отдельно для каждой бумаги; не настраивается" if regs else "карточка ступени"
    out.append(("начальное приближение бустинга", DASH, "все", DASH, base, base, base, DASH, DASH, DASH, DASH, DASH, how))
    out.append(("число входов деревьев", DASH, "все", DASH, fx["inputs"][1], fx["inputs"][1], fx["inputs"][1], DASH, DASH, DASH, DASH, DASH, "карточка ступени"))
    for h in horizons:
        t = f"{fx['trees'][h]:.1f}"
        out.append(("число деревьев на модель (среднее)", DASH, f"h{h}", "модель", t, t, t, DASH, fx["n_models"][h], DASH, DASH, DASH, "= n_estimators выбранной точки"))
        out.append(("число листьев на модель", DASH, f"h{h}", "модель", "не сохранено", "не сохранено", "не сохранено", DASH, fx["n_models"][h], DASH, DASH, DASH,
                    "бустеры не сохраняются: в мете ячеек только параметры и n_estimators"))
    return out


def summary_row(gp: dict) -> tuple:
    n_in, n_all, _ = gp["pairs"]
    return ("все параметры, все пары (h, якорь)", DASH, "все", "пара (h, якорь)", DASH, DASH, DASH, DASH, n_all, DASH, n_in, yes(n_in == n_all), "проверка кодом по каждой паре")


def main_csv(gp: dict, fx: dict, how: str, horizons) -> str:
    rows = grid_rows(gp, how, horizons) + fixed_rows(fx) +model_rows(fx, horizons) + [summary_row(gp)]
    return dump(HEAD, rows)


def koef_csv(rows: list) -> str:
    def cell(v):
        return DASH if v is None else (f"{v:.6f}" if isinstance(v, float) else v)
    return dump(KOEF_HEAD, [(r["h"], r["year"], r["coef"], r["n"], cell(r["mean"]), cell(r["sd"]), cell(r["min"]), cell(r["max"])) for r in rows])


def sravn_csv(rows: list) -> str:
    return dump(SRAVN_HEAD, [tuple(r[k] for k in SRAVN_HEAD) for r in rows])


def dump(head: tuple, rows: list) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(head)
    w.writerows(rows)
    return buf.getvalue()
