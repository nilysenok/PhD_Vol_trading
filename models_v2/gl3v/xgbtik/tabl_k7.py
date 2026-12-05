"""Проект по версиям горизонтов (круг 7, лист Л11): таблица гиперпараметров, «Состав модели» и описание модели для раздела 2.2.3 при РАЗНЫХ версиях на горизонтах.

Версии: h1 — картина А из `svodka/VYBOR.csv`, h5 и h22 — выбранные пары `krug_7/VYBOR.csv` (`tabl_vybor.read_by_horizon`); в код не вписаны. Каждый горизонт собирается прежним `tabl_run.collect`
по ячейкам своей версии; три вида версий:
  own    — деревья своей бумаги, выбор точки и числа деревьев по сетке (ступень `st14_stages.ST14`, вид multi);
  group  — деревья общие для бумаг (ступень `st20_stages.ST20`, ω = 1): одна итоговая модель на якорь, точка сетки задана заранее;
  shrink — усадка поправки деревьев (`st15_stages.ST15`, вид u): гиперпараметры, опора и входы — из ячеек источника `st15_stages.SOURCE`, мета ячеек усадки сверяется с ячейкой источника.
Другая ступень — ValueError (описание не написано). Читает только мету ячеек, VYBOR, STUPENI и код; прогнозы не читаются.
"""
from __future__ import annotations

import hashlib

from . import store, tabl_cells, tabl_csv, tabl_k7_md, tabl_otbor, tabl_run
from .consts import ANCHORS, CELLS, HORIZONS
from .st14_stages import ST14
from .st15_stages import ST15, SOURCE
from .st20_stages import ST20
from .tabl_cfg import GENERAL, OUT, STUPENI_K7, OPIS, VYBOR, VYBOR_K7, path_of
from .tabl_gp import PARAMS
from .tabl_vybor import read_by_horizon

SAME = ("regs", "notes", "inputs", "seeds", "target", "years")  # факты состава, которые у горизонтов обязаны совпасть (иначе описание «общей части» неверно)


def kind_of(stupen: str) -> str:
    if stupen in ST15 and ST15[stupen]["kind"] == "u":
        return "shrink"
    if stupen in ST20 and ST20[stupen]["omega"] == 1.0:
        return "group"
    if stupen in ST14 and ST14[stupen]["kind"] == "multi":
        return "own"
    raise ValueError(f"ступень {stupen}: описание модели для неё не написано (есть: общий выбор ступеней круга 6, ступени T20v с ω = 1, усадка T19u)")


def check_shrink(stupen: str, h: int, root, tickers, anchors) -> None:
    """Мета ячеек усадки совпадает с ячейкой источника: точка, число деревьев, параметры, ключ источника, ступень-источник, доля w."""
    mine = tabl_cells.load(stupen, root, tickers, anchors, (h,))
    src = tabl_cells.load(SOURCE, root, tickers, anchors, (h,))
    for (hh, y), row in mine.items():
        for t, m in row.items():
            s = src[(hh, y)][t]
            same = [m.get(k) == s.get(k) for k in ("point", "n_estimators", "params")] + [m.get("source") == SOURCE, m.get("source_key") == s.get("key"), m.get("w") == ST15[stupen]["w"]]
            if not all(same):
                raise ValueError(f"{stupen} {t} h{hh} {y}: мета усадки не совпадает с ячейкой источника {SOURCE} (точка, n, параметры, ключ, w): {same}")


def check_group(stupen: str, c: dict) -> int:
    """Группа: у всех ячеек ω, число бумаг пула и точка сетки одни; возвращает номер точки сетки файла сетки."""
    metas = list(tabl_cells.all_meta(c["cells"]))
    pts = {m["setka_point"] for m in metas}
    if len(pts) != 1 or {m["omega"] for m in metas} != {ST20[stupen]["omega"]} or {m["n_pool_tickers"] for m in metas} != {c["n_tick"]}:
        raise ValueError(f"{stupen}: у ячеек разные ω, точка сетки или число бумаг пула")
    return pts.pop()


def part(h: int, stupen: str, forma: str, **kw) -> dict:
    """Один горизонт: прежний `collect` по ячейкам версии (у усадки — по ячейкам источника после сверки) и признаки вида."""
    kind = kind_of(stupen)
    src = SOURCE if kind == "shrink" else stupen
    root, tickers, anchors = kw.get("root", CELLS), kw.get("tickers"), kw.get("anchors", ANCHORS)
    if kind == "shrink":
        check_shrink(stupen, h, root, tickers, anchors)
    c = tabl_run.collect(src, forma, True, horizons=(h,), **kw)
    p = {"h": h, "stupen": stupen, "src": src, "forma": forma, "kind": kind, "w": ST15[stupen]["w"] if kind == "shrink" else None, "c": c, "point": None}
    if kind == "group":
        p["point"], p["omega"] = check_group(stupen, c), ST20[stupen]["omega"]
        c["fx"]["n_models"] = {h: len(anchors)}  # одна итоговая модель на якорь для всех бумаг (`st20_cell.boosters`, ω = 1)
    p["digest"] = hashlib.sha256((c["digest"] + (tabl_cells.keys_digest(tabl_cells.load(stupen, root, tickers, anchors, (h,))) if kind == "shrink" else "")).encode()).hexdigest()
    return p


def merge(parts: dict, horizons=HORIZONS) -> dict:
    """Единый контекст для писателей md / csv: статистики по h из частей, общие факты сверены (расхождение — ValueError)."""
    cs = {h: parts[h]["c"] for h in horizons}
    first = cs[horizons[0]]
    for k in SAME:
        for h in horizons:
            if cs[h]["fx"][k] != first["fx"][k]:
                raise ValueError(f"состав модели «{k}» у h{h} и h{horizons[0]} разный: общая часть описания неверна")
    files = {str(c["gp"]["grid"]["file"]) for c in cs.values() if c["gp"]["grid"]}
    if len(files) > 1:
        raise ValueError(f"файлы сетки у горизонтов разные: {sorted(files)}")
    grid = first["gp"]["grid"] if all(c["gp"]["grid"] for c in cs.values()) else None  # у одного горизонта значения не из сетки — сетка не определена (как в прежнем проекте)
    gps = [cs[h]["gp"] for h in horizons]
    pairs = (sum(g["pairs"][0] for g in gps), sum(g["pairs"][1] for g in gps), sorted(b for g in gps for b in g["pairs"][2]))
    corner_h = {h: cs[h]["gp"]["corner_h"][h] for h in horizons}
    tot = {k: sum(corner_h[h][k] for h in horizons) for k in corner_h[horizons[0]]}
    gp = {"grid": grid, "common": all(g["common"] for g in gps), "pairs": pairs, "corner_h": corner_h, "corner_all": tot,
          "params": {n: {h: cs[h]["gp"]["params"][n][h] for h in horizons} for n in PARAMS}}
    fx = {**first["fx"], "trees": {h: cs[h]["fx"]["trees"][h] for h in horizons}, "n_models": {h: cs[h]["fx"]["n_models"][h] for h in horizons}}
    otbor = [cs[h]["fx"]["otbor"] for h in horizons]
    if all(otbor):
        sel = {k: v for o in otbor for k, v in o["sel"].items()}
        fx["otbor"] = {**otbor[0], "sel": sel, "horizons": tuple(horizons), "counts": tabl_otbor.counts(sel, tuple(horizons), otbor[0]["anchors"])}
    inputs = {p: s for h in horizons for p, s in cs[h]["inputs"]}
    return {"horizons": tuple(horizons), "parts": parts, "gp": gp, "fx": fx, "unit_gen": first["unit_gen"], "n_tick": first["n_tick"], "n_anchor": first["n_anchor"],
            "coef_years": first["coef_years"], "koef_rows": [r for h in horizons for r in cs[h]["koef_rows"]], "sravn_rows": [r for h in horizons for r in cs[h]["sravn_rows"]],
            "inputs": sorted(inputs.items(), key=lambda kv: str(kv[0])), "digest": hashlib.sha256("".join(parts[h]["digest"] for h in horizons).encode()).hexdigest(),
            "forms": {h: cs[h]["form"] for h in horizons}, "how": {h: tabl_k7_md.how_of(parts[h]) for h in horizons}}


def collect(versions: dict, **kw) -> dict:
    kw.setdefault("general", GENERAL)
    hs = tuple(sorted(versions))
    return merge({h: part(h, *versions[h], **kw) for h in hs}, hs)


def build(versions: dict, out=OUT, opis=OPIS, vybor_files=(VYBOR, VYBOR_K7), stupeni=STUPENI_K7, refs=None, **kw) -> dict:
    """{путь файла: текст}: md и csv таблицы, коэффициенты опоры, сравнение с общей моделью, отбор признаков, описание модели (ничего не пишет)."""
    from . import tabl_opis
    m = collect(versions, **kw)
    m["opis"], m["general"] = opis, kw.get("general", GENERAL)
    m["vybor_files"] = [(f, store.sha_file(f)) for f in vybor_files]
    m["koef_name"] = path_of("koef", "csv", "", out).name
    o = m["fx"]["otbor"]
    files = {path_of("md", "md", "", out): tabl_k7_md.md(m, path_of("otbor", "csv", "", out).name if o else None),
             path_of("csv", "csv", "", out): tabl_csv.dump(tabl_csv.HEAD, tabl_k7_md.csv_rows(m)),
             path_of("koef", "csv", "", out): tabl_csv.koef_csv(m["koef_rows"]), path_of("sravn", "csv", "", out): tabl_csv.sravn_csv(m["sravn_rows"]),
             opis: tabl_opis.text(m, stupeni, refs)}
    if o:
        files[path_of("otbor", "csv", "", out)] = tabl_csv.dump(tabl_otbor.HEAD_CSV, tabl_otbor.csv_rows(o))
    return files


def versions_from_files(path_a=VYBOR, path_k7=VYBOR_K7) -> dict:
    return read_by_horizon(path_a, path_k7)
