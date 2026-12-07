"""Решение владельца о версии горизонта круга 7 (блок X-025) и строка «без 2022 года» отчёта круга (лист Л13).

Файл `krug_N/RESHENIE_VLADELTSA.csv` (`;`, столбцы h;stupen;forma;blok): горизонт из (5, 22) не более одного раза; пара — только открытая на full и 2019 в POPYTKI.csv, допущенная
правилом круга 7 (`st22_pravilo`) и не справочная; иначе отказ ДО записи файлов круга. Версия в код не вписана. Правило не меняется: пара, выбранная `st22_pravilo.choose`, остаётся
строкой сравнения (`po_pravilu`). Файла нет — вызывающий код работает как прежде (этот модуль не вызывается).
Окно «без 2022 года» — `full_bez2022` из `sravn_core.compare` (тот же тест, что в первой таблице отчёта); читатели ряда подаются снаружи (чистые функции).
"""
from __future__ import annotations

import csv

from . import sravn_core as C
from .otchet_tablicy import num
from .sravn_md import fp
from .st22_pravilo import HS

FILE = "RESHENIE_VLADELTSA.csv"
HEAD = ["h", "stupen", "forma", "blok"]
OSNOVANIE_HEAD = "osnovanie"
WIN = "full_bez2022"  # окно «без 2022 года»
RULE_WORD = "правило X-021"


def refusal(msg: str):
    from .otchet_run import Refusal
    return Refusal(msg)


def read(path) -> dict | None:
    """{h: {stupen, forma, blok}} из файла решения; нет файла — None; иной заголовок, пустой файл, повтор или чужой горизонт — отказ."""
    if not path.exists():
        return None
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f, delimiter=";")
        if rd.fieldnames != HEAD:
            raise refusal(f"{path.name}: заголовок {rd.fieldnames}, нужен {HEAD}")
        rows = list(rd)
    if not rows:
        raise refusal(f"{path.name}: нет строк решения")
    out: dict = {}
    for r in rows:
        if any(r[k] in (None, "") for k in HEAD):
            raise refusal(f"{path.name}: пустое поле в строке {r}")
        h = int(r["h"]) if r["h"].isdigit() else None
        if h not in HS:
            raise refusal(f"{path.name}: горизонт {r['h']!r} не из {HS}")
        if h in out:
            raise refusal(f"{path.name}: горизонт {h} повторён")
        out[h] = {"stupen": r["stupen"], "forma": r["forma"], "blok": r["blok"]}
    return out


def opened(pop: list, stupen: str, forma: str) -> bool:
    """Пара открыта на full и 2019 в строках POPYTKI.csv (круг ≤ N)."""
    return any(r["stupen"] == stupen and r["forma"] == forma and "full" in r["okna_otkryty"] and "2019" in r["okna_otkryty"] for r in pop)


def need_opened(decision: dict, pop: list) -> None:
    """Отказ, если пара решения не открыта на full и 2019 (новых пар не открываем)."""
    for h, d in decision.items():
        if not opened(pop, d["stupen"], d["forma"]):
            raise refusal(f"решение владельца: пара {d['stupen']} · {d['forma']} h{h} не открыта на full и 2019 в POPYTKI.csv; новых пар не открываем")


def precheck(path, pop: list) -> None:
    """Дешёвая проверка ДО записи любых реестров (PROSMOTRY.csv): формат файла решения и открытость пары."""
    decision = read(path)
    if decision:
        need_opened(decision, pop)


def apply(decision: dict, rows: list, chosen: dict, pop: list) -> tuple:
    """(chosen с парами решения, {h: строка правила | None}); отказ при пара не открыта / не посчитана / справочная / не допущена."""
    need_opened(decision, pop)
    out, rule = dict(chosen), {}
    for h, d in decision.items():
        pair = f"{d['stupen']} · {d['forma']} h{h}"
        got = [r for r in rows if r["h"] == h and (r["stupen"], r["forma"]) == (d["stupen"], d["forma"])]
        if not got:
            raise refusal(f"решение владельца: пара {pair} не посчитана в круге (нет ячеек горизонта)")
        r = got[0]
        if r["spravka"]:
            raise refusal(f"решение владельца: пара {pair} справочная, в выбор не входит")
        if not r["dopusk"]:
            raise refusal(f"решение владельца: пара {pair} не допущена правилом ({r['why']})")
        c = chosen[h]
        rule[h] = c if c is not None and (c["stupen"], c["forma"]) != (r["stupen"], r["forma"]) else None
        out[h] = r
    return out, rule


def osnovanie(decision: dict, h: int, rule_row: bool = False) -> str:
    return RULE_WORD if rule_row or h not in decision else f"решение владельца {decision[h]['blok']}"


def vybor_rows(base_of, chosen: dict, rule: dict, decision: dict) -> list:
    """Строки VYBOR.csv: vybrana (пара решения или правила) и после неё po_pravilu; последний столбец — основание. `base_of(h)` — три первых столбца горизонта."""
    out = []
    for h in HS:
        c = chosen[h]
        row = lambda st, r, why: base_of(h) + [st, r["stupen"], r["forma"], num(r["dev"]), num(r["full"]), num(r["t19"]), num(r["otn"], 2), r["planka"], why]  # noqa: E731
        out.append(row("vybrana", c, osnovanie(decision, h)) if c else base_of(h) + ["net_dopushchennyh", "", "", "", "", "", "", "", ""])
        if rule.get(h):
            out.append(row("po_pravilu", rule[h], RULE_WORD))
    return out


def phrase(decision: dict, rule: dict) -> str:
    """Одна фраза об основании версии (по каждому горизонту решения)."""
    parts = [f"версия h{h} взята решением владельца {d['blok']} после просмотра full" + (f", по правилу X-021 была бы `{rule[h]['stupen']} · {rule[h]['forma']}`" if rule.get(h) else ", она же — по правилу X-021")
             for h, d in decision.items()]
    s = "; ".join(parts)
    return s[0].upper() + s[1:] + "."


def compare_final(final: dict, series_of, harj_of) -> dict:
    """{h: окна compare | None}: `final` {h: (ступень, форма) | None}; тот же `sravn_core.compare`, что у первой таблицы. None — пары нет."""
    return {h: (C.compare(series_of(*pair, h), harj_of(h), h)["windows"] if pair else None) for h, pair in final.items()}


def bez2022_md(wins: dict, versions: dict) -> str:
    """Таблица «Без 2022 года»: по каждому h две строки (full и без 2022) на общих строках с HAR-J; разница = М17(XGBoost)/М17(HAR-J) − 1, в процентах."""
    t = ["| h | окно | XGBoost | HAR-J | разница, % | p |", "|---|---|---|---|---|---|"]
    for h, w in wins.items():
        if w is None:
            t.append(f"| {h} | нет в POPYTKI.csv | | | | |")
            continue
        for name, key in (("full", "full"), ("без 2022", WIN)):
            e = w[key]
            t.append(f"| {h} | {name} | {num(e['m17_x'])} | {num(e['m17_h'])} | {num(e['otnoshenie_pct'] - 100.0, 2)} | {fp(e['p_two'])} |")
    ver = "\n".join(f"- h{h}: {versions[h][0]} · {versions[h][1]}" if versions[h] else f"- h{h}: нет" for h in wins)
    return ("### Без 2022 года\n\nОкно `full_bez2022` (`sravn_core`): full без строк с годом даты прогноза 2022; оба числа М17 — на общих строках с рядом HAR-J K11.Jl15, p — тот же тест "
            "Диболда–Мариано, что в первой таблице. Строки «full» — то же окно full на общих строках (для сопоставления). Итоговая версия XGBoost:\n\n" + ver + "\n\n" + "\n".join(t))
