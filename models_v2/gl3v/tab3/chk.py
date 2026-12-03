"""Охранные проверки генератора: числа не вписаны в код (мутант «число вписано в генератор»)."""
from __future__ import annotations

import ast
import re
from pathlib import Path

from . import simple, spec

PKG = Path(__file__).resolve().parent
EXEMPT = {"spec.py"}  # цели п. 11.6 и масштаб — объявленные константы с источником
SMALL = re.compile(r"\d[.,]\d{3,}")


def scan_source(src: str, name: str = "<src>") -> list:
    """Сообщения о числовых константах с тремя и более знаками после запятой (float-литералы и числа в строках) — признак вписанных результатов."""
    bad = []
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Constant):
            if isinstance(n.value, float) and SMALL.search(repr(n.value)) and "e" not in repr(n.value):
                bad.append(f"{name}:{n.lineno}: число {n.value!r} вписано в код")
            elif isinstance(n.value, str) and SMALL.search(n.value):
                bad.append(f"{name}:{n.lineno}: число в строке {n.value[:40]!r} вписано в код")
    return bad


def beside_exact_35(rows: list, inp) -> list:
    """R14 (Ж-332): в таблице 3.5 гибрид стоит рядом с HAR-J — строка «HAR-J» обязана нести точную (сильнейшую) версию из T2019.csv, простая — отдельной строкой «HAR-J (простая)»."""
    from .readers import num  # noqa: PLC0415
    bad = []
    for h in spec.HS:
        ex = inp.t2019("HAR-J", h, ("exact", "both"))
        r = [x for x in rows if x["строка"] == "HAR-J" and x["столбец"] == f"H = {h}"]
        if len(r) != 1 or ex is None or r[0]["итоговый"] is None or abs(float(r[0]["итоговый"]) - num(ex["qlike_m17"])) > 1e-9:
            bad.append(f"3.5 h={h}: рядом с гибридом строка HAR-J — не точная версия")
        sim = [x for x in rows if x["строка"] == spec.HJS and x["столбец"] == f"H = {h}"]
        if not simple.manifest_has(h):  # (144) а: роли simple в манифесте нет (h22) — строки простой нет
            if sim:
                bad.append(f"3.5 h={h}: строка простой HAR-J там, где в манифесте нет роли simple")
            continue
        rc = inp.t2019("HAR-J", h, ("rec",))  # число — строка T2019.csv версии рекомендованной (роль simple), не путь построения таблицы
        if len(sim) != 1:
            bad.append(f"3.5 h={h}: нет отдельной строки простой HAR-J")
        elif rc is None or sim[0]["итоговый"] is None or abs(float(sim[0]["итоговый"]) - num(rc["qlike_m17"])) > 1e-9:
            bad.append(f"3.5 h={h}: число простой HAR-J не совпадает с рядом рекомендованной версии (T2019)")
    return bad


def beside_exact_38(rows: list, res: dict) -> list:
    """(142): в таблице 3.8 основная строка HAR-J — точная версия (число из `hjx`), рекомендованная — отдельной строкой «HAR-J (простая)», если версии различаются."""
    bad = []
    for lab in ("QLIKE", "RMSE (×10⁴)", "MAE (×10⁴)"):
        key = {"QLIKE": "qlike_m17", "RMSE (×10⁴)": "rmse_e4", "MAE (×10⁴)": "mae_e4"}[lab]
        for h in spec.HS:
            col = f"h = {h} день"
            main = [x for x in rows if x["строка"] == f"{lab} HAR-J" and x["столбец"] == col]
            simple = [x for x in rows if x["строка"] == f"{lab} {spec.HJS}" and x["столбец"] == col]
            differs = res[h]["hjx"]["meta"]["series_id"] != res[h]["meta"]["HAR-J"]["series_id"]
            if len(main) != 1 or main[0]["итоговый"] is None or abs(float(main[0]["итоговый"]) - res[h]["hjx"]["row"][key]) > 1e-12:
                bad.append(f"3.8 {lab} h={h}: основная строка HAR-J рядом с гибридом — не точная версия")
            if differs and (len(simple) != 1 or simple[0]["итоговый"] is None or abs(float(simple[0]["итоговый"]) - res[h]["rows"]["HAR-J"][key]) > 1e-12):
                bad.append(f"3.8 {lab} h={h}: нет отдельной строки простой HAR-J")
            if not differs and simple:
                bad.append(f"3.8 {lab} h={h}: лишняя строка простой при совпадении версий")
    return bad


def beside_exact_36(rows: list, res: dict) -> list:
    """(142): в таблице 3.6 основная строка HAR-J — точная версия, «HAR-J (простая)» — отдельной строкой со статусом цели, если версии различаются."""
    bad = []
    for h in spec.HS:
        col = f"H = {h}"
        main = [x for x in rows if x["строка"] == "HAR-J" and x["столбец"] == col]
        simple = [x for x in rows if x["строка"] == spec.HJS and x["столбец"] == col]
        differs = res[h]["hjx"]["meta"]["series_id"] != res[h]["meta"]["HAR-J"]["series_id"]
        if len(main) != 1 or main[0]["итоговый"] is None or abs(float(main[0]["итоговый"]) - res[h]["hjx"]["row"]["qlike_m17"]) > 1e-12:
            bad.append(f"3.6 h={h}: основная строка HAR-J рядом с гибридом — не точная версия")
        if differs and (len(simple) != 1 or "цель" not in str(simple[0]["объяснение"]) or abs(float(simple[0]["итоговый"]) - res[h]["rows"]["HAR-J"]["qlike_m17"]) > 1e-12):
            bad.append(f"3.6 h={h}: нет отдельной строки простой HAR-J со статусом цели")
        if not differs and simple:
            bad.append(f"3.6 h={h}: лишняя строка простой при совпадении версий")
    return bad


def scan_package() -> list:
    out = []
    for p in sorted(PKG.glob("*.py")):
        if p.name not in EXEMPT:
            out += scan_source(p.read_text(encoding="utf-8"), p.name)
    return out
