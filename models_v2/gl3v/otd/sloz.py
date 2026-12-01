"""Р7-OTD10: таблица сложности (б) отчёта владельцу — одно определение признаков и параметров на весь отчёт (как `STAT/SLOZHNOST_V2.csv`), гибрид — строками канала, Парето пересчитана.

Признаков — число входных величин модели (без свободного члена и слоя КЛ); параметров — число обучаемых коэффициентов без слоя КЛ.
Приоритет источников: строка `SLOZHNOST_V2.csv` (h, модель, версия, КЛ) → для HAR-J решения листов (как в таблице (д)) → прежнее число `SLOZHNOST.csv`, только если оно числовое.
"""
from __future__ import annotations

from . import harj
from .render import Section
from .src import DASH, P, OtdError, Src, fmt, num
from .t1 import HS

SLOZ, SLOZ2 = P + "STAT/SLOZHNOST.csv", P + "STAT/SLOZHNOST_V2.csv"
COLS = ["Модель", "h", "Версия", "Роль", "КЛ", "QLIKE (М17 dev)", "Признаков", "Параметров", "Компонентов", "Деревьев (среднее)", "Время обучения, с", "Время прогноза, мс",
        "Условия измерения времени", "Рекомендована", "Парето по параметрам", "Парето по признакам"]
NOT_MEASURED = "не измерено"


def _int(x):
    v = num(x)
    return None if v is None else int(round(v))


def _role(role: str) -> str:
    return role[6:] if role.startswith("extra:") else {"exact": "точная", "simple": "простая"}.get(role, role)


NIN: dict = {}  # R13: (h, версия) -> входы манифеста FIX; заполняется в build


def _fp(r: dict, o, v2: list, dec: tuple) -> tuple:
    """(признаков, параметров): V2 главнее; HAR-J вне V2 — решения листов; иначе числовое прежнее значение."""
    if o is not None:
        return _int(o["features"]), _int(o["params"])
    if r["model"] == "HAR-J":
        try:
            f, p, _ = harj._fp(r["version"], int(r["h"]), v2, dec, NIN.get((r["h"], r["version"])))
            return _int(f), _int(p)
        except OtdError:
            return None, None
    return _int(r["features"]), _int(r["params"])


def pareto(items: list) -> None:
    """Версия не доминируется другой версией той же модели и горизонта по паре (QLIKE, число): меньше или равно по обоим и строго меньше по одному. Записывает `par` и `fea`; контроль HAR-RV (`ctl`) вне границы."""
    for key, label in (("params", "par"), ("feat", "fea")):
        for it in items:
            grp = [x for x in items if x["h"] == it["h"] and x["model"] == it["model"] and not x["ctl"] and x[key] is not None and x["q"] is not None]
            if it["ctl"]:
                it[label] = "контроль HAR-RV: вне границы (101)"
            elif it[key] is None or it["q"] is None:
                it[label] = "нет числа " + ("параметров" if key == "params" else "признаков")
            else:
                dom = any(x["q"] <= it["q"] and x[key] <= it[key] and (x["q"] < it["q"] or x[key] < it[key]) for x in grp)
                it[label] = "нет" if dom else "да"


def build(src: Src, rel: int) -> Section:
    v1, v2 = src.csv(SLOZ), src.csv(SLOZ2)
    two = {(r["h"], r["model"], r["version"], r["kl"]): r for r in v2}
    dec = (src.json(harj.S5_DEC), src.json(harj.S7_DEC), src.json(harj.C10_DEC), int(src.csv(harj.C10_INP)[0]["n_tickers"]))
    harrv = harj.harrv_ids(src.text(harj.SPEC))
    items = []
    upr = lambda: harj.upr8_steps(src)  # noqa: E731  R12: версии UPR8 читаются из решений клеток (`UPR8/decisions_<клетка>.json`) лениво
    dec = dec + (upr, src.json(harj.S4_DEC))
    NIN.clear()
    NIN.update({(str(h), v["series_id"]): v.get("n_inputs") for h in (1, 5, 22) for v in src.json(P + f"FIX/FIX_h{h}.json")["versions"] if v["model"] == "HAR-J" and v.get("n_inputs") is not None})
    for r in v1:
        o = two.get((r["h"], r["model"], r["version"], r["kl"]))
        f, p = _fp(r, o, v2, dec)
        cx = (upr().get(r["version"]) or {}).get("cx") or {} if o is None and r["version"].startswith("UPR8.") else {}
        if cx.get("features") is not None:
            f = _int(cx["features"])
            p = _int(cx["params"]) if cx.get("params") is not None else p
        items.append({"r": r, "o": o, "cx": cx, "h": r["h"], "model": r["model"], "ctl": "контроль HAR-RV" in r["role"] or r["version"] in harrv,
                      "feat": f, "params": p, "q": num(r["m17_dev"])})
    pareto(items)
    rows = []
    for it in items:
        r, o, cx = it["r"], it["o"], it["cx"]
        t_fit, t_pred = (num(o["fit_s"]), num(o["pred_ms"])) if o else (None, None)
        if cx:  # версия UPR8: время — из решения клетки (медиана по моделям, прогноз — SBER на год; у HAR-J — время шага `wall_sec`)
            t_fit = cx.get("fit_sec", cx.get("wall_sec"))
            t_pred = cx["pred_sec"] * 1000 if cx.get("pred_sec") is not None else None
        rows.append([r["model"], r["h"], r["version"], _role(r["role"]), r["kl"], fmt(it["q"]), DASH if it["feat"] is None else str(it["feat"]), DASH if it["params"] is None else str(it["params"]),
                     (o or {}).get("components") or DASH, fmt(num(r["trees_mean"]), 0) if num(r["trees_mean"]) is not None else DASH,
                     fmt(t_fit, 4) if t_fit is not None else NOT_MEASURED, fmt(t_pred, 3) if t_pred is not None else NOT_MEASURED,
                     (o or {}).get("time_note") or (f"UPR8: ход dev, медиана по моделям, прогноз — SBER на год ({harj.UPR8_DIR.format(cell=r['version'].split('.')[1])}, `cx`)" if cx else f"{NOT_MEASURED}: версии нет в {SLOZ2}"), r["recommended"], it["par"], it["fea"]])
    if not rows:
        raise OtdError("SLOZHNOST.csv пуст")
    rows += _hybrid(src, v2)
    note = ("QLIKE — М17 dev (окно 2017–2021, шкала О). Одно определение на весь отчёт: признаков — число входных величин (без свободного члена и слоя КЛ), параметров — число обучаемых коэффициентов без слоя КЛ; "
            "у HAR-J и HAR-C — как в таблице (д) и `STAT/SLOZHNOST_V2.csv`; «—» — числа по этому определению в источниках нет (файла модели нет). "
            "Парето пересчитана по этим числам: версия не доминируется другой версией того же горизонта и модели по паре (QLIKE, параметры) либо (QLIKE, признаки); версии HAR-RV — контроль, вне границы (101); гибрид собирается из рядов каналов и в границу не входит. "
            "Время — как записано в источнике: одно обучение шага на одной бумаге либо медиана шагов по бумагам, годам и зёрнам; условия — в отдельном столбце, строки с разными условиями между собой не сравниваются; «не измерено» — измерения нет (не оценка). "
            f"Рисунки `STAT/PARETO_h{{1,5,22}}.png` строит `stat.slozhnost` по прежней таблице `SLOZHNOST.csv`, а не этот генератор: граница на них может отличаться от границы таблицы (выпуск R{rel}).")
    return Section("(б) Сложность моделей: QLIKE, признаки, параметры, компоненты, время; граница Парето «точность — сложность»", COLS, rows, key=3, tag="(б)", note=note)


def _hybrid(src: Src, v2: list) -> list:
    """Гибрид — строка канала блока `hybrid` манифеста FIX на каждом горизонте; признаков и параметров по определению (б) источника нет."""
    cond = next((r["time_note"] for r in v2 if r["model"].startswith("Гибрид")), f"{NOT_MEASURED}: гибрид собирается из рядов каналов")
    out = []
    for h in HS:
        hy = src.json(P + f"FIX/FIX_h{h}.json").get("hybrid")
        if hy is None:
            raise OtdError(f"гибрид h={h}: в манифесте FIX нет блока hybrid")
        out.append(["Гибрид", str(h), hy["id"], f"канал гибрида ({hy['stage']})", hy["kl"], fmt(hy["numbers"]["m17_dev"]), DASH, DASH, DASH, DASH, NOT_MEASURED, NOT_MEASURED, cond,
                    "да (канал выпуска)", "нет числа параметров", "нет числа признаков"])
    return out
