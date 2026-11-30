"""Одна клетка — одно число на слайдах (Р7-SVOD10): текущая / лучшая / печать, версия и выпуск — из снимка манифестов FIX (`TAB/TAB3_SNAPSHOT.json`), значимость — против точной версии.

Манифест FIX не читается: слайды берут версии из закрытого снимка таблиц главы 3 (класс № 178/215), номер выпуска — `release` в нём.
"""
from __future__ import annotations

import json

from ..cov import cur as K
from . import win as W
from .slide import hyb
from .src import GL, BuildError, Src, cm, q4

SNAP = f"{GL}/TAB/TAB3_SNAPSHOT.json"
ZH1 = f"{GL}/STAT/FINAL_ZH1.csv"
HS = (1, 5, 22)


def snapshot(src: Src) -> dict:
    return json.loads(src.text(SNAP))


def release(src: Src) -> str:
    """«R<n>» — номер выпуска FIX из снимка; нет номера или он не один — отказ (нужен tab3 --write)."""
    rel = {snapshot(src)["fix"][str(h)].get("release") for h in HS}
    if len(rel) != 1 or not isinstance(next(iter(rel)), int):
        raise BuildError(f"{SNAP}: номер выпуска FIX не записан или не один ({sorted(map(str, rel))}): нужен `tab3 --write`")
    return f"R{rel.pop()}"


def ones(src: Src) -> dict:
    """(модель, h) -> One (текущая = рекомендованная, лучшая = точная, сильнейшая по dev) по версиям снимка."""
    s = snapshot(src)
    rel = int(release(src)[1:])
    try:
        return {(m, h): K.pick(s["fix"][str(h)]["versions"], m, h, rel) for h in HS for m in K.MODELS3}
    except SystemExit as e:
        raise BuildError(str(e)) from e


def main_dm(src: Src) -> list:
    return [r for r in src.rows(ZH1) if r["family"] == "main" and r["window"] == "full"]


def cell_rows(src: Src, tab_rows: list) -> list:
    """Строки таблицы слайда 7 из `TAB_ITOG_3.6_CELL.csv`: модель, h, текущая, версия, лучшая, версия, цель, достигнута, печать, выпуск; гибрид — с каналом блока `hybrid`."""
    out = []
    for r in tab_rows:
        h = int(r["h"])
        who = hyb(src, h) if r["модель"] == "Гибрид" else f"{r['модель']} h{h}"
        out.append([who, q4(r["текущая М17 full (рекомендованная)"]), f"`{r['версия текущей']}`", q4(r["лучшая М17 full (точная)"]), f"`{r['версия лучшей']}`", q4(r["цель"]),
                    r["достигнута (текущая ≤ цели)"], cm(r["печать диссертации (табл. 3.7, full D1; не М17)"]), r["выпуск FIX"]])
    return out


CELL_HEAD = ["модель, h", "текущая М17 full (рекомендованная)", "версия текущей", "лучшая М17 full (точная)", "версия лучшей", "цель", "достигнута (текущая ≤ цели)",
             "печать диссертации (full D1; не М17)", "выпуск FIX"]


def significance_rows(src: Src) -> tuple[list, list]:
    """(строки таблицы значимости, замечания): против какой версии посчитана значимость гибрида и совпадает ли она с точной и сильнейшей."""
    by, dm = ones(src), main_dm(src)
    rows, notes = [], []
    for h in HS:
        for m in K.MODELS3:
            o = by[(m, h)]
            sel = [r for r in dm if int(r["h"]) == h and r["base"].startswith(m + ":")]
            if len(sel) != 1:
                raise BuildError(f"{ZH1}: {m} h{h}: строк основной статистики {len(sel)}")
            z = sel[0]
            base = (z["base_id"], z["base_kl"])
            w = W.oos_row(src, z["hyp"] + ":", h)  # окно 2022–2025 рядом с full (Ж-324 п. 8); статус — по обоим окнам
            st = W.combine(z["status"], w)
            if base == o.best.key and o.best_is_strongest:
                verdict = "против точной и сильнейшей версии: " + st
            elif base == o.best.key:
                verdict = f"против точной версии (не сильнейшей по dev); против сильнейшей (`{o.strongest.label}`) значимость не посчитана: " + st
            else:
                verdict = "против иной версии, чем точная: значимость против точной не посчитана"
            rows.append([hyb(src, h, f"Гибрид против {m}"), q4(z["p_holm"]), q4(w["p Холма, 2022–2025"]) if w else "нет",
                         f"`{z['base_id']}, {K.kl_ru(z['base_kl'])}`", f"`{o.best.label}`", f"`{o.strongest.label}`", verdict])
            if base != o.best.key or not o.best_is_strongest:
                notes.append(f"{m} h{h}: " + verdict)
    return rows, notes


SIG_HEAD = ["сравнение", "p Холма (full)", "p Холма (2022–2025)", "база сравнения (версия)", "точная версия манифеста", "сильнейшая по М17 dev", "вывод"]
