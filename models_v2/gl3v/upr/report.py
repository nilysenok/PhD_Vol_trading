"""Р2-U: U_REPORT.md, U_TABLE.csv, U_META.json. `--write` — пересборка из рядов, N программы и сверка с M17_ALL.csv фиксируются при записи;
`--check` — пересборка и побайтная сверка с файлами, ничего не пишет (число N и сверка берутся из U_META.json, класс № 215)."""
from __future__ import annotations

import hashlib
import json

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.upr import nums, render, spec as S

MD, TAB, META = S.DOCS / "U_REPORT.md", S.DOCS / "U_TABLE.csv", S.DOCS / "U_META.json"
M17_ALL = S.ROOT / "docs/otchety/gl3v/M17/M17_ALL.csv"
MODEL = {"T1": "t1_final", "T2": "t2"}  # строка M17_ALL.csv точной модели ячейки
CSV_TOL = 5e-7  # M17_ALL.csv хранит шесть знаков


def _sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def inputs(cells=S.CELLS) -> dict:
    """sha256 всех рядов, из которых собран отчёт (по ячейкам)."""
    return {str(p.relative_to(S.ROOT)): _sha(p) for c in cells for i in (c.uid, c.precise_full, c.precise_dev, c.simple_dev, *c.lower_dev)
            for p in S.paths(i, c.h)}


def reg_rows() -> dict:
    return {(r["id"], r["h"]): r for r in reestr.read() if r["kind"] == "reg" and r["cycle"] == S.CYCLE}


def secs_of(id_: str, h: int) -> float | None:
    mp = S.meta_path(id_, h)
    if not mp.exists():
        return None
    s = json.loads(mp.read_text())["seeds" if not S.is_new(id_) else "secs"]
    v = [x["secs"] if isinstance(x, dict) else x for x in s.values()]
    return float(sum(v) / len(v))


def csv_check(res: list) -> dict:
    """Точная модель ячейки против M17_ALL.csv (окно full): М17 и D1, максимум расхождения."""
    t = pd.read_csv(M17_ALL)
    out = {}
    for r in res:
        row = t[(t["model"] == MODEL[r["cell"].team]) & (t["h"] == r["cell"].h) & (t["window"] == "full")].iloc[0]
        out[r["cell"].key] = {"m17": float(row["M17"]), "d1": float(row["D1"])}
    return out


def gates(res: list, csvv: dict) -> list:
    bad = []
    for r in res:
        k = r["cell"].key
        for w in ("eq_simple", "eq_precise"):
            if r[w]["n_missing"] or r[w]["max_rel"] != 0.0:
                bad.append(f"{k}: dev-часть ряда {w} не совпадает с записанным dev-рядом: {r[w]}")
        if abs(r["full"]["a"]["m17"] - csvv[k]["m17"]) > CSV_TOL or abs(r["full"]["d1"]["a"] - csvv[k]["d1"]) > CSV_TOL:
            bad.append(f"{k}: точная не воспроизводит M17_ALL.csv")
    return bad


def text(res: list, meta: dict) -> str:
    reg = reg_rows()
    sec = {r["cell"].key: {"simple": secs_of(r["cell"].uid, r["cell"].h), "precise": secs_of(r["cell"].precise_full, r["cell"].h)} for r in res}
    L = ["# U_REPORT — упрощение по правилу (10): HAR-J h = 1, XGBoost h = 5 и h = 22 на full", "",
         "Статус: **исследовательский результат**, full 2017–2025 (не подтверждение); кандидаты объявлены до счёта full по dev 2017–2021 "
         "(`docs/cikly/k2_n3.md`, разд. 1), регистрация — до расчёта (цикл `U`, scope full). М17 — основная агрегация (через `common/m17.py`), D1 — рядом, отдельным столбцом (Д7). "
         f"N программы при записи отчёта: **{meta['n_program']}**; sha входных рядов — `U_META.json`.", "",
         "Правило (10): «наиболее точная» — итог циклов; «наиболее простая, достигающая цели» — вариант с наименьшим числом оцениваемых параметров, у которого М17 full ≤ цели "
         "и который на dev не хуже точной по DM NW (одностороннее p ≥ 0.05); «рекомендованная» — простая, если её М17 full хуже точной не больше чем на 2 %, иначе точная. "
         "Число параметров: HAR-J — коэффициенты (столбцы признаков + 17 констант бумаг FE или одна константа пула); деревья — число входов при тех же гиперпараметрах (толкование (15)). "
         "Потеря строки у XGBoost — среднее потерь трёх зёрен (толкование (9)).", "", "## 1. Таблицы по горизонтам", ""]
    for r in res:
        L += render.table(r)
    L += ["## 2. Проверка правила (10)", ""] + render.rule_table(res) + ["## 3. Устойчивость (`common/m17.py`, `robust`)", ""] + render.robust_table(res)
    L += ["## 4. Обоснование", ""]
    for r in res:
        L += render.why(r, sec[r["cell"].key])
    L += ["## 5. Сверка и регистрация", "",
          "| ячейка | dev-часть новой простой = записанный dev-ряд | dev-часть точной full = записанный dev-ряд | М17 точной против M17_ALL.csv на момент записи | регистрация (время) → код |", "|---|---|---|---|---|"]
    for r in res:
        c, rg = r["cell"], reg[(r["cell"].uid, str(r["cell"].h))]
        e = lambda x: f"{x['n_dev']} строк, пропусков {x['n_missing']}, макс. относительное расхождение {x['max_rel']:.1e}"  # noqa: E731
        L.append(f"| {c.label} | {e(r['eq_simple'])} | {e(r['eq_precise'])} | {render.F(r['full']['a']['m17'], 6)} против {render.F(meta['csv'][c.key]['m17'], 6)} | "
                 f"{rg['time']} → `{rg['code_sha'][:12]}` |")
    L += ["", "## 6. Что не проверено", "",
          "- Только три ячейки листа Р2-U; HAR-J h = 5, 22, XGBoost h = 1 и LightGBM — вне листа.",
          "- Кандидат выбран по dev до счёта full; правило (10) применено один раз, без перебора других простых вариантов на full (честная половина — dev).",
          "- DM p1 dev ≥ 0.05 — отсутствие доказательства превосходства точной, а не тест эквивалентности; одна пара «точная — простая» на ячейку — не статистика.", ""]
    return "\n".join(L)


def build(csvv: dict | None = None) -> tuple:
    """Числа ячеек и сверка воротами; csvv — значения M17_ALL.csv на момент записи (при --check — из мета, не из живого файла)."""
    res = [nums.cell_stats(c) for c in S.CELLS]
    csvv = csvv or csv_check(res)
    bad = gates(res, csvv)
    if bad:
        raise SystemExit("; ".join(bad))
    return res, csvv


def write() -> int:
    res, csvv = build()
    meta = {"n_program": reestr.n_program(), "csv": csvv, "inputs": inputs()}
    S.DOCS.mkdir(parents=True, exist_ok=True)
    TAB.write_text(render.csv(res))
    META.write_text(json.dumps(meta, indent=1, sort_keys=True, ensure_ascii=False))
    MD.write_text(text(res, meta))
    print(f"записано: {MD.name}, {TAB.name}, {META.name}; N программы {meta['n_program']}")
    return 0


def check() -> int:
    if not (MD.exists() and TAB.exists() and META.exists()):
        print("ОТКАЗ: нет U_REPORT.md / U_TABLE.csv / U_META.json — сначала --write")
        return 1
    meta = json.loads(META.read_text())
    errs = [f"ряд изменился или исчез: {k}" for k, v in meta["inputs"].items() if not (S.ROOT / k).exists() or _sha(S.ROOT / k) != v]
    res, _ = build(meta["csv"])
    if text(res, meta) != MD.read_text():
        errs.append("U_REPORT.md расходится с пересборкой из рядов")
    if render.csv(res) != TAB.read_text():
        errs.append("U_TABLE.csv расходится с пересборкой из рядов")
    for e in errs:
        print("КРАСНОЕ:", e)
    print("U --check:", "ok" if not errs else f"{len(errs)} замечаний")
    return 1 if errs else 0
