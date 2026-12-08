"""Лист ЗК-Л1: три строки сравнения блока X-032 (п. «Что делать» 1) — выбор и счёт взятых целей. Все числа — из файлов УЖЕ открытых пар; новых пар не открывается, ячейки не пересчитываются.

(а) опора только из частей K14 (`l0c62g`, свои у бумаги коэффициенты, без своих регрессоров): пары, которые правило карточки круга 11 (`st36_pravilo.by_opora`, п. 3–4: h5 и h22 — общие деревья, h1 — общие и своей бумаги,
лучшая по dev допущенная пара, допущенных нет — лучшая по dev) выбирает ВНУТРИ этой опоры; (б) то же для опоры по каждой бумаге отдельно (`lpc62g`); (в) прежняя версия X-025 на честной опоре `st`: конструкции
прежней версии (деревья своей бумаги на h1 — `T12_27st12`, общие деревья на h5 и h22 — `T12_27stv100`, круг 10), форма — прежней версии (`st37_data.OLD`); рядом — она же «как была» (`STARAYA_OPORA_DVA_CHTENIYA.csv`).
Выбор везде — только по dev (`st30_pravilo.dev_of`) или условием листа (форма прежней версии); по full и 2019 не выбирается ничего. Цели — `krug_11/CELI_K11.csv`, чтение А (`st30_pravilo.checks`).
"""
from __future__ import annotations

import csv
from pathlib import Path

from models_v2.gl3v.xgbtik import st30_kandidaty as K, st30_pravilo as R, st36_pravilo as Q, st37_data as DT
from models_v2.gl3v.xgbtik.consts import DOC

STUPENI_K11, STUPENI_K10 = DOC / "krug_11/STUPENI_K11.csv", DOC / "krug_10/STUPENI_K10.csv"
CELI = DOC / "krug_11/CELI_K11.csv"
STARAYA = DOC / "krug_8/STARAYA_OPORA_DVA_CHTENIYA.csv"
VKLAD = DOC / "itog_x026/VKLAD.csv"
GROUPS = (("a", "l0c62g", "опора только из частей K14"), ("b", "lpc62g", "опора по каждой бумаге отдельно"))
HONEST = {1: "T12_27st12", 5: "T12_27stv100", 22: "T12_27stv100"}  # аналоги конструкций версии X-025 на опоре `st` (круг 10, без запрета по выходным)
HONEST_BAN = {1: "T28stb100", 5: "T28stv100", 22: "T28stv100"}  # то же в круге 11 (с запретом по выходным)
HS = DT.HS


def num(s: str) -> float:
    return float(s.replace(",", "."))


def read_rows(path: Path) -> list:
    """Строки `STUPENI_K<N>.csv` как у `st30_pravilo`: stupen, forma, h, rol, gruppa, konstr, dev, full_a, full_b, t19."""
    with open(path, newline="", encoding="utf-8") as f:
        return [{"stupen": r["stupen"], "forma": r["forma"], "h": int(r["h"]), "rol": r["rol"], "gruppa": r["gruppa"], "konstr": r["konstr"], "dev": num(r["M17_dev"]), "full_a": num(r["M17_full_A"]),
                 "full_b": num(r["M17_full_B"]), "t19": num(r["M17_2019"])} for r in csv.DictReader(f, delimiter=";")]


def goals_status(r: dict, goals: dict) -> dict:
    """Цели горизонта пары по чтению А: {n: взято, total: всего (2 на h1, 3 на h5 и h22), failed: названия не взятых}."""
    chk = R.checks(r["h"], goals)
    bad = [name for name, field, bound in chk if not R.le(R.full_of(r) if field == "full" else r["t19"], bound)]
    return {"n": len(chk) - len(bad), "total": len(chk), "failed": bad}


def rec(label: str, how: str, r: dict, goals: dict) -> dict:
    """Запись строки таблицы: пара, числа (full А, full Б, 2019, dev), цели, чем выбрана."""
    return {"stroka": label, "h": r["h"], "stupen": r["stupen"], "forma": r["forma"], "full_a": r["full_a"], "full_b": r["full_b"], "t19": r["t19"], "dev": r["dev"], "how": how, **goals_status(r, goals)}


def best_form(rows: list, stupen: str, h: int) -> dict:
    """Лучшая по dev (не по full) форма ступени на горизонте."""
    return R.best([r for r in rows if r["stupen"] == stupen and r["h"] == h])


def group_rows(rows: list, o: str, goals: dict) -> list:
    """Пары правила круга 11 внутри опоры `o` и опора без деревьев (лучшая по dev форма): записи по h 1, 5, 22."""
    by = Q.by_opora(R.mark([r for r in rows if r["rol"] == "vybor" and r["gruppa"] == o], goals), goals)[o]
    how = "dev, правило карточки круга 11"
    out = [rec("выбор", how if by[h]["adm"] else how + " (допущенных нет — лучшая по dev)", by[h]["row"], goals) for h in HS]
    return out + [rec("опора без дер.", "лучшая по dev форма", best_form(rows, f"T28{o}_0", h), goals) for h in HS]


def pair(rows: list, stupen: str, forma: str, h: int) -> tuple:
    """(строка, пояснение): пара прежней конструкции в форме прежней версии; не открыта — лучшая по dev форма ступени, с пояснением."""
    for r in rows:
        if r["stupen"] == stupen and r["forma"] == forma and r["h"] == h:
            return r, f"форма прежней версии ({forma})"
    return best_form(rows, stupen, h), f"форма {forma} не открыта — лучшая по dev"


def old_dev() -> dict:
    """{h: dev прежней версии X-025} из `VKLAD.csv` (строки uroven, ряд X-025, окно dev)."""
    with open(VKLAD, newline="", encoding="utf-8") as f:
        rd = csv.DictReader((ln for ln in f if not ln.startswith("#")), delimiter=";")
        return {int(r["h"]): float(r["m17"]) for r in rd if r["tip"] == "uroven" and r["ryad"] == "X-025" and r["okno"] == "dev"}


def as_was(goals: dict) -> list:
    """Прежняя версия как была (нечестная опора): П1–П3 из `STARAYA_OPORA_DVA_CHTENIYA.csv`, dev — из `VKLAD.csv`."""
    dev, out = old_dev(), {}
    with open(STARAYA, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["kod"] in ("П1", "П2", "П3"):
                x = out.setdefault(int(r["h"]), {"stupen": r["stupen"], "forma": r["forma"], "h": int(r["h"]), "dev": dev[int(r["h"])]})
                key = "t19" if r["okno"] == "2019" else "full_a" if r["okno"] == "full" else None
                if key:
                    x[key], x["full_b" if key == "full_a" else "b19"] = float(r["A"]), float(r["B"])
    return [rec("как была", "прежняя версия X-025 (нечестная опора)", out[h], goals) for h in HS]


def old_blocks(r10: list, r11: list, goals: dict) -> list:
    """Строка (в): честная опора `st` (круг 10 и круг 11 с запретом), как была, `st` без деревьев."""
    forms = {h: DT.OLD[h][1] for h in HS}
    out = []
    for label, names, rows in (("честно, круг 10", HONEST, r10), ("честно + запрет вых.", HONEST_BAN, r11)):
        for h in HS:
            r, how = pair(rows, names[h], forms[h], h)
            out.append(rec(label, how, r, goals))
    return out + as_was(goals) + [rec("st без дер.", "лучшая по dev форма", best_form(r11, "T28st_0", h), goals) for h in HS]


def version_rows(goals: dict) -> list:
    v, rows = DT.vybor(), read_rows(STUPENI_K11)
    out = []
    for h in HS:
        r = next(x for x in rows if x["stupen"] == v[h]["stupen"] and x["forma"] == v[h]["forma"] and x["h"] == h)
        out.append(rec("версия", "VYBOR_K11.csv", r, goals))
    return out


def totals(recs: list, label: str) -> dict:
    """Итог группы строк `label`: взято из восьми и названия не взятых («h1 full»)."""
    g = [x for x in recs if x["stroka"] == label]
    return {"n": sum(x["n"] for x in g), "total": sum(x["total"] for x in g), "failed": [f"h{x['h']} {w}" for x in g for w in x["failed"]]}


def compute() -> dict:
    goals, r11, r10 = K.read_goals(CELI), read_rows(STUPENI_K11), read_rows(STUPENI_K10)
    blocks = [("0", "принятая версия (круг 11)", version_rows(goals))]
    blocks += [(k, f"{name} (`{o}`)", group_rows(r11, o, goals)) for k, o, name in GROUPS]
    blocks.append(("v", "прежняя версия на честной опоре `st`", old_blocks(r10, r11, goals)))
    for _, _, recs in blocks:
        for x in recs:
            DT.check_opened(x["stupen"], x["forma"])
    return {"blocks": blocks, "goals": goals, "version": DT.vybor(), "shas": {f"krug_11/{STUPENI_K11.name}": DT.sha_of(STUPENI_K11), f"krug_10/{STUPENI_K10.name}": DT.sha_of(STUPENI_K10),
            f"krug_11/{CELI.name}": DT.sha_of(CELI), "krug_8/STARAYA_OPORA_DVA_CHTENIYA.csv": DT.sha_of(STARAYA), "itog_x026/VKLAD.csv": DT.sha_of(VKLAD), "krug_11/VYBOR_K11.csv": DT.sha_of(DT.VYBOR),
            "POPYTKI.csv": DT.sha_of(DT.POPYTKI)}}
