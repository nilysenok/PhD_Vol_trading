"""Текст проекта (md): таблица гиперпараметров, сноски, состав модели, коэффициенты опоры, сравнение с общей моделью. Числа — только из `ctx`."""
from __future__ import annotations

from .consts import FIXED, RANGES
from .tabl_cfg import VECHER
from .tabl_fmt import md_table, num, span
from .tabl_gp import PARAMS, corner

RUN = "python3 -m models_v2.gl3v.xgbtik.tabl_run"


def table(c: dict) -> str:
    gp, hs, unit = c["gp"], c["horizons"], c["unit_gen"]
    rows = []
    for n in PARAMS:
        cells = []
        for h in hs:
            s = gp["params"][n][h]
            cells.append(f"{span(s['min'], s['max'])}; чаще всего {num(s['mode'])} ({s['mode_n']} из {s['n']} {unit})")
        bad = sum(gp["params"][n][h]["n"] - gp["params"][n][h]["inside"] for h in hs)
        mark = "¹²" if n == "n_estimators" else "¹"
        rows.append([n, span(*RANGES[n])] + cells + ["да" if not bad else f"нет ({bad})", f"выбор на валидации по QLIKE{mark}"])
    return md_table(["параметр", "диапазон поиска (таблица 2.6)"] + [f"h{h}" for h in hs] + ["все внутри диапазона", "как получено"], rows)


def verdict(c: dict) -> str:
    n_in, n_all, bad = c["gp"]["pairs"]
    if not bad:
        return f"**Все значения внутри диапазонов таблицы 2.6: да** ({n_in} из {n_all} пар (h, якорь); проверено кодом по каждой паре, все восемь параметров)."
    return f"**Все значения внутри диапазонов таблицы 2.6: нет** ({n_in} из {n_all} пар); вне: " + ", ".join(f"h{h} {y}" for h, y in bad) + "."


def notes(c: dict) -> str:
    gp, hs, unit = c["gp"], c["horizons"], c["unit_gen"]
    g, tot, ch = gp["grid"], gp["corner_all"], gp["corner_h"]
    cr = ", ".join(f"{n} {num(v)}" for n, v in corner().items())
    if g is None:
        where = "сетка не определена"
    else:
        where = f"точка {g['corner_index']} файла `{g['file'].name}`" if g["corner_index"] is not None else "в файле сетки такой точки нет"
    per = ", ".join(f"h{h}: {ch[h]['corner']} из {ch[h]['units']}" for h in hs)
    lo = RANGES["n_estimators"][0]
    own = ("точка и n_estimators общие для бумаг и свои на каждую пару (h, якорь): у всех бумаг значения в каждой паре совпали; единица счёта — якорь"
           if gp["common"] else "точка и n_estimators свои у каждой бумаги и якоря; единица счёта — ячейка (бумага × якорь)")
    pair = "пар (h, якорь)" if gp["common"] else "ячеек (h, бумага, якорь)"
    return "\n".join([
        f"¹ Как получено: {c['how']}; {own}.",
        f"  В ячейках таблицы: min–max значений, затем самое частое значение (при равенстве — меньшее); в скобках — сколько {unit} из всех имеют это значение.",
        f"² Границы диапазонов. Точка «самая регуляризованная» ({cr}; {where}) выбрана в {tot['corner']} из {tot['units']} {pair} ({per}); "
        f"n_estimators = {num(lo)} (нижняя граница) — в {tot['n_lo']} из {tot['units']}; обе вместе — {tot['both']}.",
    ])


def base_text(fx: dict) -> str:
    regs = fx["regs"]
    if not regs:
        return "нет (base_margin не задаётся)"
    s = ("линейная HAR своей бумаги: МНК ln RV_{t+h} на константу и " + ", ".join(f"{a} ({b})" for a, b in regs)
         + "; оценка на обучающих строках якоря; деревья учат остаток (base_margin = прогноз опоры)")
    return s + "".join("; " + x for x in fx["notes"])


def sostav(c: dict) -> str:
    fx, f, hs = c["fx"], c["form"], c["horizons"]
    names, text = fx["inputs"]
    y0, y1 = fx["years"]
    per = ", ".join(f"h{h}: {fx['trees'][h]:.1f}" for h in hs)
    seeds = ", ".join(str(x) for x in fx["seeds"])
    rows = [
        ["постановка", f"{c['n_tick']} моделей на каждый горизонт ({', '.join(f'h{h}' for h in hs)}); модель бумаги обучается на данных только своей бумаги"],
        ["цель, потеря", f"{fx['target']}, прямой прогноз на каждый горизонт; потеря MSE (`{FIXED['objective']}`)"],
        ["начальное приближение бустинга", base_text(fx)],
        ["входы деревьев", text + (": " + ", ".join(f"`{x}`" for x in names) if names else "")],
        ["срез времени признаков", VECHER],
        ["переобучение", f"ежегодное, расширяющееся окно (строки с датой цели раньше первого дня прогнозного года); якоря {y0}–{y1}"],
        ["зёрна", f"{len(fx['seeds'])} (random_state {seeds})"],
        ["обратное преобразование", f"форма `{c['forma']}`: {f['formula']}; {f['s2_text']}"],
        ["калибровка", "нет"],
        ["число моделей", f"{c['n_tick']} × {c['n_anchor']} = {c['n_tick'] * c['n_anchor']} на горизонт; за {y0}–{y1} по {len(hs)} горизонтам — {sum(fx['n_models'].values())}"],
        ["число деревьев на модель (среднее)", f"{per} (= n_estimators выбранной точки)"],
        ["число листьев на модель", "не сохранено (бустеры в ячейках не сохраняются: в мете только параметры, n_estimators и коэффициенты опоры)"],
        ["не настраивается", ", ".join(f"{k} = {v}" for k, v in FIXED.items() if k != "seed")],
    ]
    return md_table(["элемент", "значение"], rows)


def koef(c: dict) -> str:
    regs = c["fx"]["regs"]
    if not regs:
        return "Опоры нет — коэффициентов нет."
    labs = ["const"] + [r[0] for r in regs]
    rows = []
    for h in c["horizons"]:
        for y in c["coef_years"]:
            by = {r["coef"]: r for r in c["koef_rows"] if r["h"] == h and r["year"] == y}
            cells = [f"{by[x]['mean']:.3f} ({by[x]['sd']:.3f})" if by[x]["sd"] is not None else "—" for x in labs]
            rows.append([f"h{h}", str(y), str(by[labs[0]]["n"]), f"{by['n_train']['mean']:.0f}"] + cells)
    t = md_table(["h", "якорь", "бумаг", "строк обучения (среднее)"] + labs, rows)
    return t + "\n\nВ ячейках — среднее по бумагам и в скобках стандартное отклонение по бумагам (ddof = 1); csv — `" + c["koef_name"] + "` (все якоря)."


def sravn(c: dict) -> str:
    hs, rows = c["horizons"], c["sravn_rows"]
    ver = {r["h"]: r["версия общей модели"] for r in rows}
    head = ["показатель"] + [x for h in hs for x in (f"h{h}: общая {ver[h]}", f"h{h}: по тикерам")]
    out = []
    for name in dict.fromkeys(r["показатель"] for r in rows):
        by = {r["h"]: r for r in rows if r["показатель"] == name}
        out.append([name] + [x for h in hs for x in (by[h]["общая модель"], by[h]["по тикерам"])])
    return md_table(head, out)
