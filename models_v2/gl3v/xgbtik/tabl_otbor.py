"""Отбор собственных признаков деревьев у ступеней g12 / gp12 (круг 6): какие признаки взяты на каждом якоре и горизонте.

Источник — поле `cols` меты ячеек (входы деревьев, как они были при обучении); правило и константы (K_SEL, TREE_EXTRA, первый якорь, источник total_gain) — из реестра
`st14_stages` и `st6_stages`, в генератор не вписаны. Мета сверяется с правилом: у якоря после первого — ровно K_SEL собственных признаков, у первого — все; добавка
TREE_EXTRA — в конце; у всех бумаг набор один. Расхождение — ValueError. Прогнозы и метрики не читаются.
"""
from __future__ import annotations

from .consts import OWN_NAMES
from .st6_stages import GAIN_SRC
from .st14_stages import FIRST, K_SEL, ST14, TREE_EXTRA
from .tabl_baza import base_of
from .tabl_fmt import md_table

HEAD_CSV = ("h", "якорь", "признак", "отобран (1 — да)")
SECTION = "Какие признаки деревьев отобраны по якорям"  # заголовок раздела md (его же ставит `tabl_run`)


def applies(stage: str) -> bool:
    """Ступень с отбором признаков деревьев (g12 / gp12)."""
    stage = base_of(stage)
    return stage in ST14 and ST14[stage]["sel"]


def selected(stage: str, cells: dict, horizons, anchors) -> dict:
    """{(h, якорь): [собственные признаки]}: набор у всех бумаг одинаков, длина и состав — по правилу ступени."""
    out, extra = {}, list(TREE_EXTRA)
    for h in horizons:
        for y in anchors:
            sets = {tuple(m["cols"]) for m in cells[(h, y)].values()}
            if len(sets) != 1:
                raise ValueError(f"{stage} h{h} {y}: у бумаг {len(sets)} разных наборов входов деревьев")
            cols = list(sets.pop())
            own, tail = cols[:-len(extra)], cols[-len(extra):]
            if tail != extra:
                raise ValueError(f"{stage} h{h} {y}: добавка деревьев {tail}, в реестре {extra}")
            if not set(own) <= set(OWN_NAMES) or len(set(own)) != len(own):
                raise ValueError(f"{stage} h{h} {y}: среди собственных входов есть чужие или повторы: {own}")
            want = len(OWN_NAMES) if y == FIRST else K_SEL
            if len(own) != want:
                raise ValueError(f"{stage} h{h} {y}: собственных входов {len(own)}, по правилу {want}")
            if any(m["n_features"] != len(cols) for m in cells[(h, y)].values()):
                raise ValueError(f"{stage} h{h} {y}: n_features в мете не равен числу входов")
            out[(h, y)] = own
    return out


def counts(sel: dict, horizons, anchors) -> list:
    """[(признак, {h: якорей с этим признаком}, всего)] по убыванию «всего», при равенстве — в порядке OWN_NAMES; считаются все якоря (на первом выбраны все)."""
    rows = []
    for i, name in enumerate(OWN_NAMES):
        by_h = {h: sum(name in sel[(h, y)] for y in anchors) for h in horizons}
        rows.append((sum(by_h.values()), -i, name, by_h))
    return [(name, by_h, tot) for tot, _, name, by_h in sorted(rows, reverse=True)]


def inputs_text() -> str:
    """Строка «входы деревьев» для md и csv: сколько входов и откуда."""
    n_own, extra = len(OWN_NAMES), " + ".join(TREE_EXTRA)
    return (f"{K_SEL + len(TREE_EXTRA)}: {K_SEL} собственных признаков из {n_own}, отобранных по якорю и горизонту (раздел «{SECTION}») + {extra}; "
            f"у якоря {FIRST} — все {n_own} + {extra} ({n_own + len(TREE_EXTRA)})")


def collect(stage: str, cells: dict, horizons, anchors) -> dict:
    sel = selected(stage, cells, horizons, anchors)
    return {"sel": sel, "counts": counts(sel, horizons, anchors), "text": inputs_text(), "anchors": tuple(anchors), "horizons": tuple(horizons)}


def rule_text() -> str:
    return (f"Правило отбора (Т11, `st6_pick.select_features`): для якоря Y и горизонта h берутся {K_SEL} из {len(OWN_NAMES)} собственных признаков с наибольшим средним по бумагам "
            f"суммарным приростом (total_gain) моделей `{GAIN_SRC}` якоря Y−1 того же горизонта; ничья — раньше в списке признаков; для якоря {FIRST} прироста до него нет — "
            f"берутся все {len(OWN_NAMES)}. К отобранным добавлены {' и '.join(TREE_EXTRA)} (производные). Набор у всех бумаг одинаков (прирост усредняется по бумагам).")


def md(o: dict, csv_name: str) -> str:
    """Раздел md: правило и таблица «в скольких якорях из N отобран каждый признак» по h и всего."""
    hs, anchors = o["horizons"], o["anchors"]
    n = len(anchors)
    head = ["признак"] + [f"h{h} (из {n})" for h in hs] + [f"всего (из {n * len(hs)})"]
    rows = [[f"`{name}`"] + [str(by_h[h]) for h in hs] + [str(tot)] for name, by_h, tot in o["counts"]]
    note = (f"На якоре {FIRST} отобраны все признаки, поэтому в каждом столбце не меньше 1. Какие именно признаки на каждом якоре и горизонте — `{csv_name}` "
            f"(по строке на признак, h и якорь).")
    return "\n\n".join([rule_text(), md_table(head, rows), note])


def csv_rows(o: dict) -> list:
    return [(h, y, name, int(name in o["sel"][(h, y)])) for h in o["horizons"] for y in o["anchors"] for name in OWN_NAMES]
