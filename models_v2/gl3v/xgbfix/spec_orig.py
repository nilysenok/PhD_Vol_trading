"""Лист С, С1: происхождение печатного ряда `xgboost_h{1,5,22}_annual.parquet` — сверка по ячейкам и проверки происхождения. Только чтение.
Каждая ячейка и каждая проверка несут путь источника (файл:строка). Расхождение называется расхождением, догадок нет."""
from __future__ import annotations

import csv
import json
import re

import numpy as np
import pandas as pd

from models_v2.gl3v.common.data import ROOT
from . import spec_calc as C, spec_series as SS

M = ROOT / "moex_volatility"
REL = lambda p: str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)  # noqa: E731
PARAMS, BEST = M / "models/xgboost/params_h{h}.json", M / "models/xgboost/h{h}/best_params.json"
TRAIN, WFC, UPD = M / "results/final/code/train_xgboost.py", M / "results/final/code/walk_forward_full.py", M / "scripts/update_final.py"
BOOST_LOG, CONFIG = M / "results/train_boosting.log", M / "data/prepared/config.json"
ISH, G28 = ROOT / "docs/otchety/gl3v/DISS/ISHODNYE.csv", ROOT / "docs/otchety/gl3v/TAB/CH2/2_8_gbm.csv"
M0DOC, X0DOC = ROOT / "docs/otchety/2026-10-25_vneshnie_dannye.md", ROOT / "docs/otchety/gl3v/T2/C1/C1_DEV.md"
SRC_PRED = M / "data/predictions/walk_forward"
NUM = ("max_depth", "n_estimators", "learning_rate", "subsample", "colsample_bytree", "min_child_weight", "reg_alpha", "reg_lambda")
EXTRA = ("colsample_bylevel", "gamma", "early_stopping_rounds")  # в таблице 2.6 строк нет
TOL_PRINT = 0.001
VERDICT_DOC = "не пересчитано, источник — документ"  # число строк сверено, утверждение документа — нет


def lines(path) -> list:
    return path.read_text(encoding="utf-8").splitlines()


def find_line(path, rx: str) -> int | None:
    """Номер (с 1) первой строки файла, где есть регулярное выражение; нет — None."""
    for i, s in enumerate(lines(path), 1):
        if re.search(rx, s):
            return i
    return None


def src(path, rx: str) -> str:
    """Источник «путь:строка»; нет строки — «путь:не найдено»."""
    n = find_line(path, rx)
    return f"{REL(path)}:{n}" if n else f"{REL(path)}:не найдено"


def rng(s: str):
    m = re.fullmatch(r"([\d.]+)-([\d.]+)", s.strip())
    return (float(m.group(1)), float(m.group(2))) if m else None


def docx_ranges() -> dict:
    """XGBoost-столбец таблицы 2.6 (docx) из ISHODNYE.csv: имя -> текст диапазона; сверка с `original_range` 2_8_gbm.csv (расхождение — ошибка)."""
    out = {}
    for r in csv.DictReader(open(ISH, encoding="utf-8")):
        if r["таблица"] == "Таблица 2.6" and r["столбец"] == "XGBoost":
            out[re.sub(r"^строка \d+: ", "", r["строка"]).split(" / ")[0].split(" (")[0]] = r["значение"]
    g = pd.read_csv(G28)
    g = g[g["model"] == "XGBoost"].drop_duplicates("parameter").set_index("parameter")["original_range"]
    for k in NUM:
        if str(g.get(k)) != out.get(k):
            raise ValueError(f"2_8_gbm.csv и ISHODNYE.csv расходятся по {k}: {g.get(k)} / {out.get(k)}")
    return out


def optuna_ranges() -> dict:
    """Пространство поиска `train_xgboost.py`: имя -> (нижняя, верхняя, log)."""
    rx = re.compile(r"suggest_(?:int|float)\('(\w+)',\s*([\d.e-]+),\s*([\d.e-]+)(,\s*log=True)?\)")
    return {m.group(1): (float(m.group(2)), float(m.group(3)), bool(m.group(4))) for s in lines(TRAIN) if (m := rx.search(s))}


def _yn(v, r):
    return "—" if r is None else ("да" if r[0] <= v <= r[1] else "нет")


def hyper_cells() -> pd.DataFrame:
    """Ячейки (горизонт × параметр): значение `params_h*.json`, диапазон таблицы 2.6, вхождение; пространство Optuna; `best_params.json`."""
    dx, op, rows = docx_ranges(), optuna_ranges(), []
    s_dx, s_op = f"{REL(ISH)} (Таблица 2.6, столбец XGBoost); {REL(G28)}", REL(TRAIN)
    for h in (1, 5, 22):
        p, b = json.load(open(str(PARAMS).format(h=h))), json.load(open(str(BEST).format(h=h)))
        for k in NUM + EXTRA:
            r, o = rng(dx[k]) if k in dx else None, op.get(k)
            rows.append({"h": h, "parameter": k, "value": p[k], "docx_range": dx.get(k, "—"), "in_docx": _yn(p[k], r),
                         "optuna_range": f"{o[0]:g}–{o[1]:g}" + (" (log)" if o[2] else "") if o else "—", "in_optuna": _yn(p[k], o and (o[0], o[1])),
                         "best_params_value": b.get(k, np.nan), "same_as_best": "да" if b.get(k) == p[k] else "нет", "best_in_docx": _yn(b[k], r) if k in b else "нет значения",
                         "source_value": REL(M / f"models/xgboost/params_h{h}.json"), "source_docx": s_dx if k in dx else "в таблице 2.6 строки нет",
                         "source_optuna": s_op})
        obj = "objective" not in p and find_line(WFC, r"y_tp_log = np\.log\(tp\[target\]") is not None
        rows.append({"h": h, "parameter": "Целевая функция", "value": "reg:squarederror по ln(RV + 1e-10)" if obj else "не найдено", "docx_range": dx["Целевая функция"],
                     "in_docx": "да" if obj else "нет", "optuna_range": "—", "in_optuna": "—", "best_params_value": np.nan, "same_as_best": "—", "best_in_docx": "—",
                     "source_value": src(WFC, r"y_tp_log = np\.log"), "source_docx": s_dx, "source_optuna": "objective в params_h*.json не задан"})
        q = find_line(TRAIN, r"return qlike\(y_val, pred\)") is not None
        rows.append({"h": h, "parameter": "Метрика отбора", "value": "подбор: QLIKE на val; ранняя остановка по умолчанию (rmse на ln RV), 50 раундов" if q else "не найдено",
                     "docx_range": dx["Метрика отбора"], "in_docx": "частично" if q else "нет", "optuna_range": "—", "in_optuna": "—", "best_params_value": np.nan,
                     "same_as_best": "—", "best_in_docx": "—", "source_value": f"{src(TRAIN, r'return qlike')}; {src(WFC, r'xgb_m.fit')}", "source_docx": s_dx, "source_optuna": REL(TRAIN)})
    return pd.DataFrame(rows)


def printed_info(fr: dict) -> pd.DataFrame:
    """Состав печатного ряда: число строк до 2025, строки с rv ≤ 0, бумаги, диапазон дат, дубли ключей."""
    out = []
    for h, f in fr.items():
        d = f[0]
        out.append({"h": h, "n_rows": len(d), "n_rv_nonpos": int((d["rv"] <= 0).sum()), "n_tickers": d["ticker"].nunique(), "tickers": " ".join(sorted(d["ticker"].unique())),
                    "date_min": str(d["date"].min().date()), "date_max": str(d["date"].max().date()), "n_dup_keys": int(d.duplicated(["date", "ticker"]).sum()),
                    "source": REL(SS.ms.WF / f"xgboost_h{h}_annual.parquet")})
    return pd.DataFrame(out)


BEST_RX = re.compile(r"(?<!\w)best_params\.json")  # не `<этап>_best_params.json` — другой файл
SCAN_ROOTS = (M, ROOT / "models_v2", ROOT / "scripts")
SCAN_SKIP = ("models_v2/gl3v/xgbfix", "/.venv/", "/site-packages/", "/__pycache__/")


def best_params_refs(roots=SCAN_ROOTS, skip=SCAN_SKIP) -> tuple:
    """Упоминания `best_params.json` в .py/.sh/.ipynb под `roots`: (записи, чтения) — списки «путь:строка». Запись — строка с режимом 'w'; остальные упоминания считаются чтением."""
    wr, rd = [], []
    for root in roots:
        for p in sorted(root.rglob("*")) if root.exists() else []:
            if p.suffix not in (".py", ".sh", ".ipynb") or any(s in str(p) for s in skip) or not p.is_file():
                continue
            for i, s in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                if BEST_RX.search(s):
                    (wr if re.search(r"""['"]w['"]""", s) else rd).append(f"{REL(p)}:{i}")
    return wr, rd


def print_values() -> dict:
    """Печатные числа из ISHODNYE.csv: (таблица, h) -> значение для XGBoost (3.7 — walk-forward 2017–2025, 3.4 — тест 2019)."""
    out = {}
    for r in csv.DictReader(open(ISH, encoding="utf-8")):
        m = re.fullmatch(r"H = (\d+)", r["столбец"])
        if r["таблица"] in ("Таблица 3.7", "Таблица 3.4") and r["строка"].endswith("XGBoost") and m:
            out[(r["таблица"], int(m.group(1)))] = float(r["значение"].replace(",", "."))
    return out


def d1_vs_print(fr: dict, t19: dict) -> pd.DataFrame:
    """D1 печатного ряда (2017–2025) против печати 3.7 и пул 2019 печатного «теста 2019» против печати 3.4; допуск 0,001."""
    pv, rows = print_values(), []
    for h in (1, 5, 22):
        for kind, tab, val in (("D1 walk-forward 2017–2025", "Таблица 3.7", C.totals(C.own_L(fr[h]))["D1"]),
                               ("QLIKE теста 2019 (печатный ряд test_2019)", "Таблица 3.4", C.totals(C.own_L(t19[h]), (2019,))["D1"])):
            d = abs(val - pv[(tab, h)])
            rows.append({"h": h, "kind": kind, "computed": val, "print": pv[(tab, h)], "abs_diff": d, "tol": TOL_PRINT, "ok": "да" if d <= TOL_PRINT else "нет",
                         "source_print": f"{REL(ISH)} ({tab}, XGBoost, H = {h})"})
    return pd.DataFrame(rows)


def _doc_nums(path, rx: str):
    m = re.search(rx, "\n".join(lines(path)))
    return [float(x.replace(",", ".")) for x in m.groups()] if m else None


def origin_checks(fr: dict, yr_tables: dict) -> pd.DataFrame:
    """Проверки происхождения: id, что проверяется, ожидание, наблюдение, вердикт («подтверждается» | «не подтверждается» | «не найдено»), источник."""
    R, hc = [], hyper_cells()
    num = hc[hc["parameter"].isin(NUM)]
    out_of = num[num["in_docx"] == "нет"]

    def add(i, what, exp, obs, ok, source):
        R.append({"id": i, "check": what, "expected": exp, "observed": obs, "verdict": ok if isinstance(ok, str) else ("подтверждается" if ok else "не подтверждается"), "source": source})
    cfg, imp = json.load(open(CONFIG)), [len(pd.read_csv(M / f"models/xgboost/importance_h{h}.csv")) for h in (1, 5, 22)]
    add("C01", "число входов", "234", f"config.json feature_cols {len(cfg['feature_cols'])}; importance_h1/5/22.csv строк {imp}", len(cfg["feature_cols"]) == 234 and imp == [234] * 3,
        f"{REL(CONFIG)}; {src(WFC, r'X_tp_ml = clean_features')}")
    add("C02", "гиперпараметры прогона = params_h*.json", "строка чтения params_h{h}.json", src(WFC, r"models/xgboost/params_h\{h\}\.json"),
        find_line(WFC, r"models/xgboost/params_h\{h\}\.json") is not None, src(WFC, r"models/xgboost/params_h"))
    add("C03", "params_h*.json записывает train_xgboost.py (Optuna, 100 испытаний)", "запись params_h{h}.json в train_xgboost.py", src(TRAIN, r"params_h\{h\}\.json"),
        find_line(TRAIN, r"params_h\{h\}\.json") is not None, src(TRAIN, r"n_trials=100"))
    add("C04", "ранняя остановка 50 по последнему году обучающей части", "early_stopping_rounds 50; val = последний год train", f"{src(WFC, r'early_stopping_rounds')}; {src(WFC, r'val_year = ')}",
        find_line(WFC, r"early_stopping_rounds'\] = 50") is not None and find_line(WFC, r"val_year = train_years_avail\[-1\]") is not None, REL(WFC))
    nocal = len(re.findall(r"calib|поправк|correction", WFC.read_text(encoding="utf-8"), flags=re.I))
    add("C05", "калибровки нет", "в коде прогона нет калибровки; прогноз = exp(predict) с клипом", f"упоминаний калибровки/поправки: {nocal}; {src(WFC, r'xgb_td = np.clip')}",
        nocal == 0 and find_line(WFC, r"xgb_td = np\.clip\(np\.exp") is not None, REL(WFC))
    q = {}
    for h in (1, 5, 22):
        a, b = fr[h][0], SS.S.read_frame(SS.ms.WF / f"xgboost_h{h}_quarterly.parquet")
        m = a.merge(b, on=["date", "ticker"], suffixes=("_a", "_q"))
        e = (m["f_a"] == m["f_q"]).groupby(m["date"].dt.quarter).mean()
        q[h] = (round(float(e.loc[1]), 4), round(float(e.loc[[2, 3, 4]].max()), 4))
    add("C06", "переобучение годовое", "train_mask = год < Y; на данных: Q1 годового и квартального рядов совпадают, Q2–Q4 различаются", f"доля совпавших прогнозов (Q1; макс. по Q2–Q4): {q}",
        all(v == (1.0, 0.0) for v in q.values()) and find_line(WFC, r"train_mask = all_data\['year'\] < test_year_p") is not None,
        f"{src(WFC, r'strategy == .annual.')}; {src(WFC, r'train_mask = all_data')}; xgboost_h*_quarterly.parquet")
    same = []
    for h in (1, 5, 22):
        a, b = fr[h][0], SS.S.read_frame(SRC_PRED / f"xgboost_h{h}_annual.parquet")
        same.append(bool(a.sort_values(["date", "ticker"]).reset_index(drop=True).equals(b.sort_values(["date", "ticker"]).reset_index(drop=True))))
    add("C07", "печатный ряд = копия выхода walk_forward_full.py", "update_final.py копирует data/predictions/walk_forward/*.parquet; строки до 2025 равны", f"копия == источник по h1/5/22: {same}", all(same),
        f"{src(UPD, r'shutil.copy2')}; {REL(SRC_PRED)}")
    inf = printed_info(fr)
    add("C08", "состав ряда", "17 бумаг, даты 2017–2025, дублей нет", f"бумаг {sorted(set(inf['n_tickers']))}, строк {sorted(set(inf['n_rows']))}, даты {inf['date_min'][0]}…{inf['date_max'][0]}, дублей {int(inf['n_dup_keys'].sum())}",
        set(inf["n_tickers"]) == {17} and inf["n_dup_keys"].sum() == 0, REL(SS.ms.WF))
    n25 = {h: int((fr[h][0]["date"].dt.year == 2025).sum()) for h in fr}
    nd = _doc_nums(M0DOC, r"за 2025 \((\d)\s(\d{3})\sстрок")
    c09 = bool(nd) and set(n25.values()) == {int(nd[0]) * 1000 + int(nd[1])} and "макс. отн. разница 0" in M0DOC.read_text(encoding="utf-8")
    add("C09", "воспроизведение M0 (шаг 2025, n_jobs = 2): совпадение прогнозов точное", "число строк 2025 в документе = числу строк ряда; «макс. отн. разница 0»",
        f"строк 2025 в ряду: {n25}; документ: {int(nd[0]) * 1000 + int(nd[1]) if nd else 'не найдено'} строк; утверждение «совпадение точное» взято из документа, не пересчитано (обучение вне задания листа)",
        VERDICT_DOC if c09 else "не подтверждается", src(M0DOC, r"Сверка с сохранёнными прогнозами"))
    x0 = _doc_nums(X0DOC, r"X0 ворота \(full-цели 2021, seed 42\) \| ([\d,]+) \| ([\d,]+) \| ([\d,]+) \|")
    d1dev = [float(yr_tables[h][yr_tables[h]["year"] <= 2021]["pool"].mean()) for h in (1, 5, 22)]
    dx = max(abs(a - b) for a, b in zip(d1dev, x0)) if x0 else float("nan")
    s_x0 = f"{src(X0DOC, 'X0 ворота')}; {src(X0DOC, r'D-2 ворота X0')}"
    add("C10", "воспроизведение X0 проекта (234 входа, params json, без КЛ): D1 dev", "ворота X0 D1 dev = D1 dev печатного ряда (до 1e-4)", f"печатный {[round(v, 4) for v in d1dev]}; X0 {x0}; max|Δ| {dx:.1e}",
        bool(x0) and dx < 1e-4, s_x0)
    bp = hc[hc["parameter"].isin(NUM)]
    d = bp["same_as_best"]
    add("C11", "один набор гиперпараметров в репозитории", "params_h*.json = h*/best_params.json", f"совпадает ячеек {int((d == 'да').sum())} из {len(bp)}; best_params.json — из 03_train_boosting.py (Optuna 30, лог {src(BOOST_LOG, r'Best XGBoost params')})",
        bool((d == "да").all()), f"{REL(M / 'models/xgboost/h5/best_params.json')}; {src(M / 'results/final/code/03_train_boosting.py', r'best_params.json')}")
    add("C12", "значения params_h*.json внутри диапазонов таблицы 2.6 (docx)", "все 24 числовые ячейки в диапазоне", f"вне диапазона {len(out_of)} из {len(num)}: " + "; ".join(f"h{int(r.h)} {r.parameter}={r.value:g} ∉ {r.docx_range}" for r in out_of.itertuples()),
        len(out_of) == 0, f"{REL(ISH)}; {REL(G28)}")
    o = num[num["in_optuna"] == "нет"]
    add("C13", "значения params_h*.json внутри пространства поиска train_xgboost.py", "все числовые ячейки в пространстве поиска кода", f"вне пространства {len(o)} из {len(num)}", len(o) == 0, REL(TRAIN))
    logs = [p for p in M.rglob("*.log") if "walk_forward" in p.name or "xgboost" in p.name.lower()]
    add("C14", "протокол запуска (лог) прогона walk_forward_full.py и поиска train_xgboost.py", "лог в репозитории", f"найдено файлов: {len(logs)}", "не найдено" if not logs else "подтверждается", f"поиск *.log в {REL(M)}")
    best_out = num[num["best_in_docx"] == "нет"]
    add("C15", "значения h*/best_params.json внутри диапазонов таблицы 2.6 (docx)", "все 24 числовые ячейки в диапазоне",
        f"вне диапазона {len(best_out)} из {len(num)}: " + "; ".join(f"h{int(r.h)} {r.parameter}={r.best_params_value:g} ∉ {r.docx_range}" for r in best_out.itertuples()),
        len(best_out) == 0, f"{REL(ISH)}; {REL(M / 'models/xgboost/h5/best_params.json')}")
    wr, rd = best_params_refs()
    add("C16", "какой набор читает прогон печатного ряда: best_params.json не читает ни один скрипт", f"чтений best_params.json в скриптах нет; прогон читает params_h{{h}}.json ({src(WFC, r'models/xgboost/params_h')})",
        f"упоминаний вне xgbfix: записей {len(wr)} ({'; '.join(wr)}), чтений {len(rd)}" + (f" ({'; '.join(rd)})" if rd else ""), len(rd) == 0 and len(wr) > 0,
        f"поиск best_params.json в .py/.sh/.ipynb под {', '.join(REL(r) for r in SCAN_ROOTS)}")
    return pd.DataFrame(R)
