"""Проект таблицы 2.8 (гиперпараметры XGBoost, docx 2.6) по трём горизонтам: исходная спецификация диссертации и итоговые версии h1 `UPR8.XG1.I120`, h5 `LAD.XG5.XL6.К1`, h22 `UPR8.XG22.L6`.

У каждой ячейки — путь источника (`путь#место`); значения — из params_h*.json, служебных json рядов, манифестов и ISHODNYE.csv. Ячейка без источника — «не найдено», не оценка.
Только проект: файлы TAB/** и текст диссертации не правятся, ничего не обучается.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd

from . import razl_data as D, tabl28_how as HOW

ROOT = D.ROOT
NF = "не найдено"
FINAL = {1: ("I120", "UPR8.XG1.I120", "UPR8/UPR8.XG1.I120_dev_s42.json"), 5: ("XL6", "LAD.XG5.XL6.К1", "LEST/XG5/LEST.XG5.XL6_dev_s42.json"),
         22: ("L6", "UPR8.XG22.L6", "UPR8/UPR8.XG22.L6_dev_s42.json")}
ISH = "docs/otchety/gl3v/DISS/ISHODNYE.csv"
C1 = "docs/otchety/gl3v/T2/C1_CARD.md"
G28 = "docs/otchety/gl3v/TAB/CH2/2_8_gbm.csv"
SRC_ORIG = "источник значения исходной спецификации"
COLS = ["h", "параметр", "диапазон поиска в диссертации (docx 2.6)", "диапазон: источник", "исходная: значение", "исходная: источник", SRC_ORIG, "итоговая версия", "итоговая: значение", "итоговая: источник",
        "исходная в диапазоне docx", "итоговая в диапазоне docx", "как получено итоговое значение", "как получено: карточка (путь)"]  # две последние — дополнение 04.12 (круг 2)
WF = "moex_volatility/results/final/code/walk_forward_full.py"  # прогон печатного ряда: открывает models/xgboost/params_h{h}.json в цикле по h
WF_MARK = "models/xgboost/params_h{h}.json"
BEST_COLS = ["упоминание best_params.json", "режим", "поиск"]
DOCX = {"max_depth": "max_depth", "n_estimators": "n_estimators", "learning_rate": "learning_rate", "subsample": "subsample", "colsample_bytree": "colsample_bytree",
        "min_child_weight": "min_child_weight", "reg_alpha": "reg_alpha", "reg_lambda": "reg_lambda", "Целевая функция": "objective", "Метрика отбора": "select"}


def docx_ranges() -> dict:
    """Строки XGBoost таблицы docx 2.6 из ISHODNYE.csv: {ключ: (значение, строка файла)}; строка файла — для пути источника."""
    out = {}
    with open(ROOT / ISH, encoding="utf-8") as f:
        for n, r in enumerate(csv.DictReader(f), 2):
            if r["таблица"] == "Таблица 2.6" and r["столбец"] == "XGBoost":
                name = r["строка"].split(": ", 1)[1].split(" / ")[0].split(" (")[0]
                out[DOCX.get(name, name)] = (r["значение"], n)
    return out


def in_range(x, rng: str) -> str:
    """«да» — значение внутри диапазона «a-b» (включительно), «нет» — вне; не число — «—»."""
    try:
        lo, hi = (float(t) for t in rng.split("-"))
        return "нет" if not lo <= float(x) <= hi else "да"
    except (ValueError, TypeError):
        return "—"


def g(v) -> str:
    return f"{v:.6g}" if isinstance(v, float) else str(v)


def reader_line() -> int:
    """Номер строки в `walk_forward_full.py`, где прогон печатного ряда открывает `models/xgboost/params_h{h}.json` (первая строка с литералом; цикл по h = 1, 5, 22)."""
    for n, s in enumerate((ROOT / WF).read_text(encoding="utf-8").splitlines(), 1):
        if WF_MARK in s:
            return n
    raise LookupError(f"в {WF} нет строки с {WF_MARK}")


def orig_reader(h: int, osrc: str) -> str:
    """Источник значения исходной спецификации: у ячейки из `params_h{h}.json` — прогон, который файл читает (путь#строка); у остальных — «—» (источник — в графе «исходная: источник»)."""
    return f"{WF}#строка {reader_line()} (открывает {WF_MARK.format(h=h)}: {osrc.split('#')[0]})" if osrc.startswith(f"moex_volatility/models/xgboost/params_h{h}.json") else "—"


def best_params_table() -> pd.DataFrame:
    """Упоминания второго файла гиперпараметров `h*/best_params.json` в скриптах репозитория (поиск листа С, `spec_orig.best_params_refs`): запись или чтение. Чтений нет — файл не используется ни одним скриптом."""
    from . import spec_orig  # noqa: PLC0415 — тяжёлый импорт только для таблицы
    wr, rd = spec_orig.best_params_refs()
    find = "поиск `best_params.json` в .py/.sh/.ipynb под moex_volatility, models_v2 (кроме xgbfix), scripts — `models_v2/gl3v/xgbfix/spec_orig.py` (best_params_refs)"
    return pd.DataFrame([{BEST_COLS[0]: x, BEST_COLS[1]: "запись (open … 'w')", BEST_COLS[2]: find} for x in wr] + [{BEST_COLS[0]: x, BEST_COLS[1]: "чтение", BEST_COLS[2]: find} for x in rd], columns=BEST_COLS)


def final_row_sources(h: int) -> tuple:
    key, vid, jpath = FINAL[h]
    return key, vid, f"data/regen/gl3v/{jpath}"


def kl_final(h: int) -> tuple:
    """(КЛ, путь источника) итоговой версии: h1, h22 — манифест FIX; h5 — XL6.К1 не выпущена, КЛ задана `lest_xg5/spec.py` (KL_OF)."""
    if h == 5:
        return "KL1 (К1 → KL1; К0 → KL0)", "models_v2/gl3v/lest_xg5/spec.py#KL_OF"
    vid = FINAL[h][1]
    v = json.loads((ROOT / f"docs/otchety/gl3v/FIX/FIX_h{h}.json").read_text(encoding="utf-8"))["versions"]
    kl = next(x["kl"] for x in v if x["series_id"] == vid)
    return kl, f"docs/otchety/gl3v/FIX/FIX_h{h}.json#{vid}.kl"


def rows_h(h: int) -> list:
    key, vid, jp = final_row_sources(h)
    m, oj = D.meta(key), json.loads((ROOT / f"moex_volatility/models/xgboost/params_h{h}.json").read_text(encoding="utf-8"))
    opath, rng = f"moex_volatility/models/xgboost/params_h{h}.json", docx_ranges()
    hp, cfg, rows = m["hp"], m["cfg"], []
    from models_v2.gl3v.t2.spec import H0  # noqa: PLC0415

    def add(par, rkey, ov, osrc, fv, fsrc, onum=None, fnum=None):
        r = rng.get(rkey)
        rs = r[0] if r else "—"
        how, hsrc = HOW.how_of(h, par, m, oj, H0, jp)
        rows.append({"h": h, "параметр": par, "диапазон поиска в диссертации (docx 2.6)": rs, "диапазон: источник": f"{ISH}#строка {r[1]}" if r else "нет в таблице docx 2.6 (параметр не входит в сетку диссертации)",
                     "исходная: значение": ov, "исходная: источник": osrc, SRC_ORIG: orig_reader(h, osrc), "итоговая версия": vid, "итоговая: значение": fv,
                     "итоговая: источник": fsrc, "исходная в диапазоне docx": in_range(onum, rs) if onum is not None else "—", "итоговая в диапазоне docx": in_range(fnum, rs) if fnum is not None else "—",
                     COLS[12]: how, COLS[13]: hsrc})

    for p in ("max_depth", "learning_rate", "subsample", "colsample_bytree", "min_child_weight", "reg_alpha", "reg_lambda"):
        add(p, p, g(oj[p]), f"{opath}#{p}", g(hp[p]), f"{jp}#hp.{p}", oj[p], hp[p])
    fixed = cfg["fixed"]
    add("n_estimators", "n_estimators", f"{oj['n_estimators']} (потолок; ES patience {oj['early_stopping_rounds']})", f"{opath}#n_estimators", f"{fixed} (фиксировано, без ES)" if fixed else f"{cfg['cap']} (потолок ES)",
        f"{jp}#cfg.{'fixed' if fixed else 'cap'}", oj["n_estimators"], fixed or cfg["cap"])
    add("объективная функция", "objective", "reg:squarederror по ln(RV + 1e-10), L2 на ln", f"{C1}#§1.1", "reg:squarederror по ln(RV + 1e-10)", f"{G28}#целевая функция", None, None)
    es = "не применяется: ранней остановки нет, число деревьев фиксировано" if fixed else "RMSE на ln-шкале, блок ES — год A−1 (t⁺ ≤ 31.12.(A−1)), patience 50"
    add("метрика отбора", "select", "RMSE на ln-шкале, ES по году Y−1, patience 50", f"{C1}#§1.1", es, f"{G28}#метрика отбора", None, None)
    add("colsample_bylevel", "—", g(oj["colsample_bylevel"]), f"{opath}#colsample_bylevel", g(hp["colsample_bylevel"]) if "colsample_bylevel" in hp else "не задан в hp ряда", f"{jp}#hp")
    add("gamma", "—", g(oj["gamma"]), f"{opath}#gamma", g(hp["gamma"]), f"{jp}#hp.gamma")
    add("grow_policy / max_leaves", "—", "не задан в params json", f"{opath}", f"{hp['grow_policy']}, max_leaves {hp['max_leaves']}" if "grow_policy" in hp else "не задан в hp ряда", f"{jp}#hp")
    return rows


def rows_inputs(h: int) -> list:
    key, vid, jp = final_row_sources(h)
    m = D.meta(key)
    n234 = len(json.loads((ROOT / "data/regen/gl3v/UPR8/UPR8.XG1.I120_dev_s42.json").read_text(encoding="utf-8"))["features_all"])
    cfg, cj = m["cfg"], "data/regen/gl3v/UPR8/UPR8.XG1.I120_dev_s42.json#features_all"
    if h == 1:
        fin_n, fin_l = f"{m['n_inputs_models'][0]}", f"{cfg['topk']} из {n234}: верхние по total_gain модели якоря (по обучению якоря); общих для всех якорей {m['n_common']}, вместе по якорям {m['n_union']}"
        src_l = f"docs/otchety/gl3v/UPR8/UPR8.md#строка UPR8.XG1.I120; {jp}#models[].cols"
    else:
        fin_n, fin_l = f"{m['n_inputs_models'][0]}", D.inputs_text(m)
        src_l = f"{jp}#{'features' if 'XL6' in jp else 'features_all'}"
    o234 = (f"{n234}", f"{cj}; {C1}#§1.1")
    rows = [("число входов", o234[0], o234[1], fin_n, f"{jp}#models[].n_inputs"),
            ("перечень / правило отбора входов", "все 234 (23 собственных + 99 индексов + 80 мировых + 32 макро)", C1 + "#§1.1", fin_l, src_l)]
    nm = "число деревьев (факт по якорям)"
    rows.append((nm, NF + " (логов best_iteration исходных прогонов нет)", C1 + "#§1.6 п. 1", D.trees_text(m), f"{jp}#models[].trees; {m['files'][-1]}#models[].trees"))
    kl, ksrc = kl_final(h)
    rows += [("калибровка (КЛ)", "нет", C1 + "#§1.1", kl, ksrc),
             ("частота переоценки", "каждый год (расширяющееся окно; годы < Y−1; ES по году Y−1)", C1 + "#§1.1", f"раз в {cfg['refit']} {'год' if cfg['refit'] == 1 else 'года'}", f"{jp}#cfg.refit"),
             ("зёрна", "1 (random_state 42)", f"moex_volatility/models/xgboost/params_h{h}.json#random_state", f"{len(m['seeds'])} ({', '.join(map(str, m['seeds']))})", f"{jp}#seed; {m['files'][-1]}#seed")]
    return [{"h": h, "параметр": p, "диапазон поиска в диссертации (docx 2.6)": "—", "диапазон: источник": "нет в таблице docx 2.6 (не гиперпараметр сетки)", "исходная: значение": ov, "исходная: источник": osrc, SRC_ORIG: orig_reader(h, osrc),
             "итоговая версия": FINAL[h][1], "итоговая: значение": fv, "итоговая: источник": fsrc, "исходная в диапазоне docx": "—", "итоговая в диапазоне docx": "—",
             COLS[12]: HOW.how_of(h, p, m, {}, {}, jp)[0], COLS[13]: HOW.how_of(h, p, m, {}, {}, jp)[1]} for p, ov, osrc, fv, fsrc in rows]


SPEC1 = "docs/plany/xgb/spec/S1_GIPERPARAMETRY.csv"  # сверка листа С: params_h*.json против диапазонов docx 2.6 и пространства поиска кода
NUM8 = ("max_depth", "n_estimators", "learning_rate", "subsample", "colsample_bytree", "min_child_weight", "reg_alpha", "reg_lambda")
SVERKA_COLS = ["h", "параметр", "значение params_h*.json", "диапазон docx 2.6", "в диапазоне docx", "в пространстве поиска кода", "значение best_params.json (не используется)", "совпадает с best_params.json",
               "источник значения", "источник сверки"]


def sverka() -> pd.DataFrame:
    """Числовые ячейки params_h*.json (8 параметров × 3 горизонта) со сверкой листа С: строки берутся из csv листа С, ничего не вписано руками."""
    rows = []
    with open(ROOT / SPEC1, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["parameter"] in NUM8 and r["in_docx"] in ("да", "нет"):
                rows.append({"h": r["h"], "параметр": r["parameter"], "значение params_h*.json": r["value"], "диапазон docx 2.6": r["docx_range"], "в диапазоне docx": r["in_docx"],
                             "в пространстве поиска кода": r["in_optuna"], "значение best_params.json (не используется)": r["best_params_value"], "совпадает с best_params.json": r["same_as_best"],
                             "источник значения": r["source_value"], "источник сверки": SPEC1})
    return pd.DataFrame(rows, columns=SVERKA_COLS)


def sverka_missing(S: pd.DataFrame) -> list:
    return [f"сверка, строка {i}: путь {p} не найден" for i, r in S.iterrows() for p in (r["источник значения"], r["источник сверки"]) if not (ROOT / p).exists()]


def build() -> pd.DataFrame:
    rows = []
    for h in (1, 5, 22):
        rows += rows_h(h) + rows_inputs(h)
    return pd.DataFrame(rows, columns=COLS)


def source_paths(src: str) -> list:
    """Пути из ячейки источника: части через «; », путь — до «#». Пусто — нет источника."""
    return [p.split("#")[0].strip() for p in src.split("; ") if p.strip()] if isinstance(src, str) else []


def missing_sources(T: pd.DataFrame) -> list:
    """Ячейки без существующего пути источника (G5): у значения, в том числе «не найдено», путь указан обязательно. Ячейка диапазона без строки docx — явная пометка «нет в таблице docx 2.6»."""
    bad = []
    for i, r in T.iterrows():
        for v, s in (("исходная: значение", "исходная: источник"), ("итоговая: значение", "итоговая: источник")):
            ps = source_paths(r[s])
            if not ps or not all(Path(ROOT / p).exists() for p in ps):
                bad.append(f"строка {i}: {r['h']} {r['параметр']} — {v}: источник «{r[s]}» не найден")
        hw = [p for p in source_paths(r[COLS[13]]) if "/" in p]  # путь карточки «как получено» (у «не задан» — «—»)
        if r[COLS[12]] != HOW.NOSET and (not hw or not all(Path(ROOT / p).exists() for p in hw)):
            bad.append(f"строка {i}: {r['h']} {r['параметр']} — «как получено»: карточка «{r[COLS[13]]}» не найдена")
        if r[SRC_ORIG] != "—" and not all(Path(ROOT / p).exists() for p in source_paths(r[SRC_ORIG])):
            bad.append(f"строка {i}: {r['h']} {r['параметр']} — {SRC_ORIG}: путь «{r[SRC_ORIG]}» не найден")
        if r["диапазон поиска в диссертации (docx 2.6)"] != "—" and not (Path(ROOT / source_paths(r["диапазон: источник"])[0]).exists() if source_paths(r["диапазон: источник"]) else False):
            bad.append(f"строка {i}: {r['h']} {r['параметр']} — диапазон без источника")
    return bad
