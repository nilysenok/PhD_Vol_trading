"""Тексты проекта для версий по горизонтам (md и csv): версии, таблица гиперпараметров, сноски, проверка по парам, «Состав модели». Числа — только из `m` (`tabl_k7.merge`)."""
from __future__ import annotations

from pathlib import Path

from . import tabl_csv, tabl_md, tabl_otbor
from .consts import FIXED, NS, RANGES, ROOT
from .tabl_cfg import H1, VECHER
from .tabl_fmt import md_table, num, span
from .tabl_gp import PARAMS, corner

RUN = tabl_md.RUN
KIND = {"own": "деревья своей бумаги, выбор по сетке", "group": "деревья общие для бумаг, одна модель на якорь", "shrink": "усадка поправки деревьев (деревья своей бумаги)"}


def rel(p) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def how_of(p: dict) -> str:
    """Как получено значение гиперпараметров на горизонте: по виду версии."""
    c = p["c"]
    if p["kind"] == "group":
        g = c["gp"]["grid"]
        where = f"точка {p['point']} файла `{g['file'].name}`" if g else "точка сетки"
        return (f"точка сетки не выбирается, она задана заранее ({where}); на валидации по QLIKE выбрано только число деревьев из {', '.join(str(n) for n in NS)}, "
                f"общее для бумаг, по всем прошлым валидационным годам (якоря до прогнозного)")
    if p["kind"] == "shrink":
        return f"{c['how']}; значения — у деревьев источника `{p['src']}`, прогноз усаженный: опора + {p['w']:g}·(деревья − опора)"
    return c["how"]


def per_h(m: dict, f) -> str:
    """Одинаковый для всех горизонтов текст — один раз, разный — «h1: …; h5: …»."""
    t = {h: f(m["parts"][h]) for h in m["horizons"]}
    return next(iter(t.values())) if len(set(t.values())) == 1 else "; ".join(f"h{h}: {t[h]}" for h in m["horizons"])


def head(m: dict) -> str:
    rows = [[f"h{h}", f"`{p['stupen']}`", f"`{p['forma']}`", KIND[p["kind"]], f"картина А в `{rel(m['vybor_files'][0][0])}`" if h == H1
            else f"выбранная пара в `{rel(m['vybor_files'][1][0])}`"] for h, p in m["parts"].items()]
    t = md_table(["горизонт", "ступень", "форма прогноза", "вид", "источник выбора"], rows)
    ins = [(rel(f), s) for f, s in m["vybor_files"]] + [(rel(f), s) for f, s in m["inputs"]] + [("ячейки версий (сводка ключей)", m["digest"])]
    s = "| вход | sha256 |\n|---|---|\n" + "\n".join(f"| `{a}` | {b} |" for a, b in ins)
    return (f"# Проект таблицы гиперпараметров и описание модели: XGBoost по каждому тикеру (версии по горизонтам)\n\nПроект: текст диссертации и таблицы не правились. Собрано `{RUN} --write` "
            f"(сверка — `--check`); читается только мета ячеек, прогнозы и метрики не читаются. Связное описание для раздела 2.2.3 — `{rel(m['opis'])}`.\n\n"
            f"## Версии по горизонтам\n\n{t}\n\n{tabl_md.verdict(m)}\n\n{s}")


def table(m: dict) -> str:
    gp, hs, unit = m["gp"], m["horizons"], m["unit_gen"]
    rows = []
    for n in PARAMS:
        st = {h: gp["params"][n][h] for h in hs}
        cells = [f"{span(st[h]['min'], st[h]['max'])}; чаще всего {num(st[h]['mode'])} ({st[h]['mode_n']} из {st[h]['n']} {unit})" for h in hs]
        bad = sum(st[h]["n"] - st[h]["inside"] for h in hs)
        rows.append([n, span(*RANGES[n])] + cells + ["да" if not bad else f"нет ({bad})", "по валидации (сноска ¹)" + ("²" if n == "n_estimators" else "")])
    return md_table(["параметр", "диапазон поиска (таблица 2.6)"] + [f"h{h}" for h in hs] + ["все внутри диапазона", "как получено"], rows)


def notes(m: dict) -> str:
    gp, hs, unit = m["gp"], m["horizons"], m["unit_gen"]
    g, tot, ch = gp["grid"], gp["corner_all"], gp["corner_h"]
    cr = ", ".join(f"{n} {num(v)}" for n, v in corner().items())
    where = (f"точка {g['corner_index']} файла `{g['file'].name}`" if g["corner_index"] is not None else "в файле сетки такой точки нет") if g else "сетка не определена"
    per = ", ".join(f"h{h}: {ch[h]['corner']} из {ch[h]['units']}" for h in hs)
    lo = RANGES["n_estimators"][0]
    how = "; ".join(f"h{h}: {m['how'][h]}" for h in hs)
    return "\n".join([
        f"¹ Как получено, по горизонтам — {how}. Единица счёта — якорь: точка и число деревьев общие для бумаг (у всех бумаг в каждой паре (h, якорь) значения совпали).",
        f"  В ячейках таблицы: min–max значений, затем самое частое значение (при равенстве — меньшее); в скобках — сколько {unit} из всех имеют это значение.",
        f"² Границы диапазонов. Точка «самая регуляризованная» ({cr}; {where}) стоит в {tot['corner']} из {tot['units']} пар (h, якорь) ({per}); "
        f"n_estimators = {num(lo)} (нижняя граница) — в {tot['n_lo']} из {tot['units']}; обе вместе — {tot['both']}."])


def pair_matrix(m: dict) -> str:
    """Проверка «внутри диапазонов таблицы 2.6» по каждой паре (h, якорь): все восемь параметров у всех бумаг."""
    bad = set(m["gp"]["pairs"][2])
    years = sorted({y for p in m["parts"].values() for (_, y) in p["c"]["cells"]})
    rows = [[f"h{h}"] + ["нет" if (h, y) in bad else "да" for y in years] for h in m["horizons"]]
    return md_table(["h \\ якорь"] + [str(y) for y in years], rows)


def form_text(m: dict, p: dict) -> str:
    f = m["forms"][p["h"]]
    return f"форма `{p['forma']}`: {f['formula']}; {f['s2_text']}" + (" (ŷ — уже усаженный прогноз)" if p["kind"] == "shrink" else "")


def setting_text(m: dict, p: dict) -> str:
    n = m["n_tick"]
    if p["kind"] == "group":
        return f"одна модель деревьев на якорь на все {n} бумаг; начальное приближение строки — опора её бумаги"
    base = f"{n} моделей на якорь, каждая учится только на своей бумаге"
    return base + (f"; прогноз — опора + {p['w']:g}·(деревья − опора)" if p["kind"] == "shrink" else "")


def count_text(m: dict, p: dict) -> str:
    a = m["n_anchor"]
    if p["kind"] == "group":
        return f"{a} итоговых (по одной на якорь) и столько же моделей без валидационного года (для s²-вал.)"
    return f"{m['n_tick']} × {a} = {m['n_tick'] * a}"


def sostav(m: dict) -> str:
    fx, hs = m["fx"], m["horizons"]
    names, text = fx["inputs"]
    y0, y1 = fx["years"]
    rows = [
        ["версии по горизонтам", "; ".join(f"h{h}: `{p['stupen']}` · `{p['forma']}`" for h, p in m["parts"].items())],
        ["постановка", per_h(m, lambda p: setting_text(m, p))],
        ["цель, потеря", f"{fx['target']}, прямой прогноз на каждый горизонт; потеря MSE (`{FIXED['objective']}`)"],
        ["начальное приближение бустинга", tabl_md.base_text(fx)],
        ["входы деревьев", text + (": " + ", ".join(f"`{x}`" for x in names) if names else "")],
        ["срез времени признаков", VECHER],
        ["переобучение", f"ежегодное, расширяющееся окно (строки с датой цели раньше первого дня прогнозного года); якоря {y0}–{y1}"],
        ["зёрна", f"{len(fx['seeds'])} (random_state {', '.join(str(x) for x in fx['seeds'])})"],
        ["обратное преобразование", per_h(m, lambda p: form_text(m, p))],
        ["калибровка", "нет"],
        ["число моделей деревьев на горизонт", per_h(m, lambda p: count_text(m, p))],
        ["число деревьев на модель (среднее)", ", ".join(f"h{h}: {fx['trees'][h]:.1f}" for h in hs) + " (= n_estimators выбранной точки)"],
        ["число листьев на модель", "не сохранено (бустеры в ячейках не сохраняются: в мете только параметры, n_estimators и коэффициенты опоры)"],
        ["не настраивается", ", ".join(f"{k} = {v}" for k, v in FIXED.items() if k != "seed")]]
    return md_table(["элемент", "значение"], rows)


def md(m: dict, otbor_csv: str | None) -> str:
    o = m["fx"]["otbor"]
    sel = [f"## {tabl_otbor.SECTION}\n\n" + tabl_otbor.md(o, otbor_csv)] if o else []
    return "\n\n".join([
        head(m), "## Таблица гиперпараметров\n\n" + table(m), notes(m), "## Проверка «внутри диапазонов таблицы 2.6» по каждой паре (h, якорь)\n\n" + pair_matrix(m),
        "## Состав модели\n\n" + sostav(m)] + sel + [
        "## Коэффициенты опоры по бумагам\n\n" + tabl_md.koef(m), "## Сравнение с общей моделью по сложности\n\nЗначения общей модели — из `" + rel(m["general"])
        + "` как есть, не пересчитаны.\n\n" + tabl_md.sravn(m), f"Пересборка: `{RUN} --write`; сверка: `{RUN} --check`."]) + "\n"


def csv_rows(m: dict) -> list:
    hs, dash = m["horizons"], tabl_csv.DASH
    ver, shrink, pairs = [], [], []
    for h, p in m["parts"].items():
        name = f"{p['stupen']} · {p['forma']}"
        ver.append(("версия: ступень · форма", dash, f"h{h}", dash, name, name, name, dash, dash, dash, dash, dash, KIND[p["kind"]]))
        if p["w"] is not None:
            shrink.append(("доля поправки деревьев w", dash, f"h{h}", dash, f"{p['w']:g}", f"{p['w']:g}", f"{p['w']:g}", dash, dash, dash, dash, dash, "задана ступенью, не подбирается"))
        n_in, n_all, _ = p["c"]["gp"]["pairs"]
        pairs.append(("все параметры, пары (h, якорь)", dash, f"h{h}", "пара (h, якорь)", dash, dash, dash, dash, n_all, dash, n_in, tabl_csv.yes(n_in == n_all), "проверка кодом по каждой паре"))
    return tabl_csv.grid_rows(m["gp"], m["how"], hs) + tabl_csv.fixed_rows(m["fx"]) + ver + shrink + tabl_csv.model_rows(m["fx"], hs) + pairs + [tabl_csv.summary_row(m["gp"])]
