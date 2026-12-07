"""Лист ИТ-Л4: форматирование таблиц (моноширинные блоки не шире 60 знаков, десятичная запятая) и файлы `GIPERPARAMETRY.{md,csv}` по мете ячеек версии.

Числа сюда не вписаны: значения параметров, диапазоны (`consts.RANGES`), число пар и точка сетки берутся из меты ячеек, констант кода и файла сетки (`st40_src.hyper`)."""
from __future__ import annotations

import io

from .consts import ANCHORS, HORIZONS, RANGES
from .st40_src import PARAMS, Src, hyper, source_shas, version

WIDTH = 60


def ru(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def sg(x: float, nd: int = 1) -> str:
    """Процент со знаком: +0,6 / −47,8 (минус — обычный дефис, чтобы блоки были моноширинными)."""
    return f"{x:+.{nd}f}".replace(".", ",")


def pv(p: float) -> str:
    return "<0,0001" if p < 1e-4 else ru(p, 4)


def g(v) -> str:
    return f"{v:g}".replace(".", ",")


def years(ys: list) -> str:
    """Годы подряд — диапазоном: 2017–2020, 2022."""
    out, i = [], 0
    while i < len(ys):
        j = i
        while j + 1 < len(ys) and ys[j + 1] == ys[j] + 1:
            j += 1
        out.append(str(ys[i]) if i == j else f"{ys[i]}–{ys[j]}")
        i = j + 1
    return ", ".join(out)


def block(head: list, rows: list, left: int = 1) -> str:
    """Выровненная таблица в блоке ``` : первые `left` столбцов — по левому краю, остальные — по правому."""
    allr = [head] + rows
    w = [max(len(str(r[i])) for r in allr) for i in range(len(head))]
    fmt = lambda r: "  ".join((str(c).ljust(w[i]) if i < left else str(c).rjust(w[i])) for i, c in enumerate(r)).rstrip()  # noqa: E731
    return "```\n" + "\n".join(fmt(r) for r in allr) + "\n```"


def too_wide(text: str) -> list:
    """Строки внутри блоков ``` и строки таблиц `|` шире WIDTH знаков."""
    out, inside = [], False
    for ln in text.splitlines():
        if ln.startswith("```"):
            inside = not inside
            continue
        if (inside or ln.startswith("|")) and len(ln) > WIDTH:
            out.append(ln)
    return out


def groups(rows: list) -> list:
    """[(строки, ...)]: якоря горизонта с одинаковыми значениями параметров, доли и входов — вместе (порядок по первому году)."""
    out = {}
    for r in rows:
        out.setdefault((tuple(r["params"].values()), r["w"], r["setka_point"]), []).append(r)
    return list(out.values())


def side(v, name: str) -> str:
    lo, hi = RANGES[name]
    return "нижняя" if v == lo else ("верхняя" if v == hi else "—")


def param_block(r: dict) -> str:
    rows = [[n, f"{g(RANGES[n][0])}–{g(RANGES[n][1])}", g(r["params"][n]), side(r["params"][n], n)] for n in PARAMS]
    return block(["параметр", "диапазон 2.6", "значение", "граница"], rows)


def matrix(hy: list) -> str:
    ys = list(ANCHORS)
    rows = [[f"h{h}"] + ["да" if next(r for r in hy if r["h"] == h and r["year"] == y)["inside"] else "нет" for y in ys] for h in HORIZONS]
    return block(["h"] + [str(y) for y in ys], rows)


def inputs_text(rs: list) -> str:
    ns = sorted({len(r["cols"]) for r in rs})
    return "; ".join(f"{years([r['year'] for r in rs if len(r['cols']) == n])} — {n}" for n in ns)


def md(src: Src, ver: dict, hy: list) -> str:
    n_in = sum(r["inside"] for r in hy)
    out = ["# Гиперпараметры итоговой модели по горизонтам и якорям (лист ИТ-Л4)", "",
           "Собрано кодом `python3 -m models_v2.gl3v.xgbtik.st40_run --write` из меты ячеек (json) ступеней версии, файла сетки и констант кода; числа не вписаны руками. "
           "Версия по горизонтам — из `krug_11/VYBOR_K11.csv`. Таблица читается по якорям: якорь Y — модель, обученная к началу года Y и прогнозирующая весь год Y.", ""]
    for h in HORIZONS:
        rs = [r for r in hy if r["h"] == h]
        out += [f"## h{h} (ступень `{ver[h]['stupen']}`, форма `{ver[h]['forma']}`)", ""]
        for gr in groups(rs):
            r = gr[0]
            out += [f"{'Якорь' if len(gr) == 1 else 'Якоря'} {years([x['year'] for x in gr])} ({len(gr)} из {len(rs)}): точка сетки {r['setka_point']}, доля поправки деревьев {g(r['w'])}, входов деревьев по якорям: {inputs_text(gr)}.", "",
                    param_block(r), ""]
    out += [f"## Пары (h, якорь) внутри диапазонов таблицы 2.6: {n_in} из {len(hy)}", "", "Строки — горизонты, столбцы — якоря.", "", matrix(hy), "",
            "Источник ячеек: каталог `data/regen/gl3v/XGBTIK/cells/<ступень>/`, поля `params`, `n_estimators`, `w`, `cols`; точка сравнивается со строкой файла сетки `SETKA_T5.csv`.", ""]
    return "\n".join(out)


def csv_text(src: Src, ver: dict, hy: list) -> str:
    head = ["# GIPERPARAMETRY.csv: гиперпараметры итоговой модели по (h, якорь) из меты ячеек; vhody — входы деревьев через пробел",
            "# Версия по горизонтам (из `krug_11/VYBOR_K11.csv`): " + "; ".join(f"h{h} `{ver[h]['stupen']} · {ver[h]['forma']}`" for h in HORIZONS)]
    buf = io.StringIO()
    buf.write("\n".join(head) + "\n")
    cols = ["h", "yakor", "stupen", "forma", "tochka_setki", "dolya_popravki"] + list(PARAMS) + ["vnutri_diapazona", "znachenij_na_granice", "bumag", "bumag_bez_derevev", "vhody"]
    buf.write(";".join(cols) + "\n")
    for r in hy:
        vals = [r["h"], r["year"], r["stage"], ver[r["h"]]["forma"], r["setka_point"], r["w"]] + [r["params"][n] for n in PARAMS]
        vals += ["da" if r["inside"] else "net", r["edge"], r["n_tickers"], r["no_train"], " ".join(r["cols"])]
        buf.write(";".join(str(v) for v in vals) + "\n")
    return buf.getvalue()


def files(src: Src) -> dict:
    ver = version(src)
    hy = hyper(src, ver)
    return {"GIPERPARAMETRY.md": md(src, ver, hy), "GIPERPARAMETRY.csv": csv_text(src, ver, hy)}


def shas_text(src: Src) -> str:
    return "\n".join(f"- {k}: {s}" for k, s in source_shas(src).items())
