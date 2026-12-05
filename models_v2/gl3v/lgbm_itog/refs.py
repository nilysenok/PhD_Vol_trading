"""Справочные числа для сверки (лист В1-ITOG): TSELI_12.csv, C3_FULL.md, цели теста 2019, сложность. Только чтение документов."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from .load import REPO

DOCS = REPO / "docs/otchety/gl3v"
TSELI = DOCS / "COVERAGE/TSELI_12.csv"
C3_FULL = DOCS / "T3/C3/C3_FULL.md"
TARGETS2019 = REPO / "docs/plany/Целевые_значения_глава3.md"
SLOZH_V2 = DOCS / "STAT/SLOZHNOST_V2.csv"
SLOZH_IN = REPO / "docs/plany/lgbm/itog/SLOZHNOST.csv"
T2019_CSV = DOCS / "TAB/T2019/T2019.csv"
PRINT_COL = "Печать диссертации (табл. 3.7, full D1; не М17)"


def num(s: str) -> float | None:
    """Первое число строки с запятой или точкой (`0,9331 (UPR10…)` → 0.9331); нет числа — None."""
    m = re.search(r"-?\d+(?:[.,]\d+)?", s or "")
    return float(m.group().replace(",", ".")) if m else None


def decimals(s: str) -> int:
    """Число знаков после запятой в записи числа (точность печати)."""
    m = re.search(r"\d+[.,](\d+)", s or "")
    return len(m.group(1)) if m else 0


def tseli(h: int, role: str) -> tuple[float | None, int]:
    """Число LightGBM h из TSELI_12: роль «точная» — «Лучшая QLIKE», «простая» — «Простая QLIKE»; (значение, знаков)."""
    col = "Лучшая QLIKE" if role.startswith("точная") else "Простая QLIKE"
    for r in csv.DictReader(open(TSELI, encoding="utf-8", newline="")):
        if r["Модель"] == "LightGBM" and r["h"] == f"h={h}":
            return num(r[col]), decimals(r[col])
    raise ValueError(f"нет строки LightGBM h={h} в TSELI_12.csv")


def tseli_print(h: int) -> tuple[float, int]:
    """Печать диссертации (табл. 3.7, full D1) для LightGBM h."""
    for r in csv.DictReader(open(TSELI, encoding="utf-8", newline="")):
        if r["Модель"] == "LightGBM" and r["h"] == f"h={h}":
            return num(r[PRINT_COL]), decimals(r[PRINT_COL])
    raise ValueError(f"нет строки LightGBM h={h}")


def tseli_target(h: int) -> float:
    """Цель М17 full для LightGBM h (столбец «Цель» TSELI_12)."""
    for r in csv.DictReader(open(TSELI, encoding="utf-8", newline="")):
        if r["Модель"] == "LightGBM" and r["h"] == f"h={h}":
            return num(r["Цель"])
    raise ValueError(f"нет строки LightGBM h={h}")


def c3_s0() -> dict:
    """Строка «S0 печатный» таблицы М17 / D1 / D2 в C3_FULL.md: {'m17','d1','d2'}."""
    for ln in C3_FULL.read_text(encoding="utf-8").splitlines():
        if ln.startswith("| S0 печатный") and "0." in ln:
            c = [x.strip() for x in ln.strip("|").split("|")]
            return {"m17": float(c[1]), "d1": float(c[2]), "d2": float(c[3]), "digits": decimals(c[1])}
    raise ValueError("нет строки S0 в C3_FULL.md")


def targets2019() -> dict:
    """Цели теста 2019 LightGBM (§3.1 «Целевые_значения_глава3.md», «итог» по h) и напечатанные: {h: (print, target)}."""
    inside = False
    for ln in TARGETS2019.read_text(encoding="utf-8").splitlines():
        inside = inside or ln.startswith("### 3.1.")
        if inside and ln.startswith("| LightGBM |"):
            v = [num(x) for x in ln.strip("|").split("|")[1:7]]
            if None not in v:
                return {1: (v[0], v[1]), 5: (v[2], v[3]), 22: (v[4], v[5])}
    raise ValueError("нет строки LightGBM таблицы 3.5 в Целевые_значения_глава3.md")


def t2019_row(series_id: str, h: int) -> dict | None:
    """Строка `T2019.csv` по id ряда и h (первая с КЛ из выпуска), None — нет."""
    for r in csv.DictReader(open(T2019_CSV, encoding="utf-8", newline="")):
        if r["series_id"] == series_id and r["h"] == str(h) and r["model"] == "LightGBM":
            return r
    return None


def features_v2(h: int, version: str) -> int | None:
    """Число входов версии в `STAT/SLOZHNOST_V2.csv` (поле features); None — версии нет."""
    for r in csv.DictReader(open(SLOZH_V2, encoding="utf-8", newline="")):
        if r["h"] == str(h) and r["model"] == "LightGBM" and r["version"] == version:
            return int(float(r["features"])) if r["features"] else None
    return None


VOROTA = REPO / "docs/plany/lgbm/vorota"
VOL_JSON = REPO / "data/regen/gl3v_lgbm/h1f/H1-5.VOL.full.json"


def vorota(cand: str) -> dict:
    """Результат ворот кандидата (`vorota/<cand>/VOROTA_REZULTAT.csv`): m17_full, m17_dev, base_m17_full, rows, dates, series_sha256 (имена столбцов листов сведены).

    У ворот h5 (`lgbm_h5a`, H5-7.SREZ) в результате нет М17 dev и числа дат: dev — известный ответ пакета (`lgbm_h5a.spec.REF_DEV`, шесть знаков, допуск 6e-7),
    дат нет (None — сверка дат пропускается). Ключ `dev_tol` — допуск сверки dev."""
    r = next(csv.DictReader(open(VOROTA / cand / "VOROTA_REZULTAT.csv", encoding="utf-8", newline="")))
    if r["candidate"] != cand:
        raise ValueError(f"VOROTA_REZULTAT.csv: кандидат {r['candidate']} ≠ {cand}")
    out = {"m17_full": float(r["m17_full"]), "base_m17_full": float(r["base_m17_full"]), "rows": int(r.get("n_rows") or r["rows"]), "series_sha256": r["series_sha256"]}
    if "m17_dev" in r:
        return out | {"m17_dev": float(r["m17_dev"]), "dates": int(r.get("n_dates") or r["dates"]), "dev_tol": 1e-9}
    from ..lgbm_h5a import spec as h5
    return out | {"m17_dev": h5.REF_DEV, "dates": None, "dev_tol": h5.M17_TOL}


def vorota_h5_year(year: int) -> float:
    """М17 года версии H5-7.SREZ из результата ворот (`by_year`, поле `cand`)."""
    r = next(csv.DictReader(open(VOROTA / "H5-7.SREZ" / "VOROTA_REZULTAT.csv", encoding="utf-8", newline="")))
    return float(json.loads(r["by_year"])[str(year)]["cand"])


def gate_no(cand: str) -> int:
    """Номер открытия full за сессию: «ворота № N» в примечании строки кандидата `docs/plany/lgbm/VOROTA.csv` (последняя строка кандидата)."""
    note = [r["note"] for r in csv.DictReader(open(REPO / "docs/plany/lgbm/VOROTA.csv", encoding="utf-8", newline="")) if r["candidate"].strip() == cand][-1]
    m = re.search(r"ворота № (\d+)", note)
    if not m:
        raise ValueError(f"VOROTA.csv: у {cand} в примечании нет «ворота № N»")
    return int(m.group(1))


def vol_trees() -> dict:
    """Деревья и листья H1-5.VOL из журнала обучения `H1-5.VOL.full.json` (3 зерна × 9 шагов × [цепочка, TR первая (ES), TR итоговая]).
    Листья записаны только у TR итоговой; у цепочки и первой TR — нет (None)."""
    st =json.loads(VOL_JSON.read_text(encoding="utf-8"))["steps"]
    chain = [r["n_trees"] for s in st.values() for r in s["chain"]]
    es = [r["n_trees_es"] for s in st.values() for r in s["tr"]]
    fin = [r["n_trees"] for s in st.values() for r in s["tr"]]
    leaves = [r["leaves"] for s in st.values() for r in s["tr"]]
    return {"models": len(chain + es + fin), "trees_mean": sum(chain + es + fin) / len(chain + es + fin), "chain": len(chain), "tr_es": len(es), "tr_final": len(fin),
            "leaves_tr_final_mean": sum(leaves) / len(leaves), "leaves_n": len(leaves)}


MON_JSON = "data/regen/gl3v/T4/T4K3.MON.full.h22.s{}.json"  # журнал обучения MON full (cfg M22); лежит в корне данных, не в этой копии
GATE_NO = {"H22-2.S3": 1, "H1-5.VOL": 2, "H22-11.ENS": 3, "H22-18.ENSK1": 4}  # номер открытия full за сессию: `vorota/*/VOROTA_REZULTAT.md` (заголовок), `OTCHET_V4_H1F.md` (VOL: «ворота № 2»)


def gate_status(cand: str) -> str:
    """«пройдены» / «не пройдены» из `VOROTA_REZULTAT.csv` (столбец `status`; у H1-5.VOL — `passed`: да / нет)."""
    r = next(csv.DictReader(open(VOROTA / cand / "VOROTA_REZULTAT.csv", encoding="utf-8", newline="")))
    return r["status"] if "status" in r else ("пройдены" if r["passed"] == "да" else "не пройдены")


def mon_trees(root) -> dict:
    """Деревья и листья MON full (3 зерна × шаги 2017–2025) из журналов обучения; шаги с годом > 2025 не берутся (только счётчики, строк данных нет)."""
    n, lv = [], []
    for s in (42, 43, 44):
        d = json.loads((Path(root) / MON_JSON.format(s)).read_text(encoding="utf-8"))
        st = [x for x in d["steps"] if x["year"] <= 2025]
        n += [x["n_trees"] for x in st]
        lv += [x["leaves"] for x in st]
    return {"models": len(n), "trees_mean": sum(n) / len(n), "leaves_mean": sum(lv) / len(lv)}


T19K_CSV = REPO / "docs/plany/lgbm/t19/T19K.csv"  # тест 2019 отдельным прогоном (лист В13-T19K: .K, VOL, OBA, GF175)
T19_CSV = REPO / "docs/plany/lgbm/t19/T19.csv"  # прежний выпуск В10-T19b (ENS, ENSK1 с прежним календарём)
LISTYA = REPO / "docs/plany/lgbm/vorota/{}/LISTYA.csv"  # деревья и листья каждой обученной модели: версия × зерно × шаг × вид (chain, tr_first, tr_final)


def t19_separate(version: str, variant_prefix: str) -> float:
    """Тест 2019 отдельным прогоном (обучение t⁺ ≤ 2017, валидация 2018, заморозка 2018-12-31): М17 из T19K.csv (`m17_t19k`), иначе из T19.csv (`m17_t19`).
    `variant_prefix` — начало столбца `variant` (у h1 — «а», финальная TR; у GF175 — «КЛ1»; у h22 — «слои»)."""
    for path, col in ((T19K_CSV, "m17_t19k"), (T19_CSV, "m17_t19")):
        got = [r for r in csv.DictReader(open(path, encoding="utf-8", newline="")) if r["version"] == version and r["variant"].startswith(variant_prefix)]
        if got:
            return float(got[0][col])
    raise ValueError(f"нет строки теста 2019 {version} / {variant_prefix!r} в T19K.csv и T19.csv")


def t19_h5a(root) -> dict:
    """Тест 2019 версии H5-7.SREZ и базы GF175 — функцией пакета `lgbm_h5a` (`dev.run`: dev и ряды теста 2019, замороженный протокол; только чтение, ничего не пишет)."""
    from ..lgbm_h5a import dev, spec
    r = dev.run(spec.Paths(root=Path(root)), [])
    return {"t19": float(r["t19"]), "t19_base": float(r["t19_base"]), "m17_dev": float(r["m17_dev"]), "m17_dev_base": float(r["m17_dev_base"])}


def listya_means(cand: str) -> dict:
    """Среднее число деревьев и листьев на модель по видам (`chain`, `tr_first`, `tr_final`) и число моделей — из `vorota/<cand>/LISTYA.csv`."""
    by: dict = {}
    for r in csv.DictReader(open(Path(str(LISTYA).format(cand)), encoding="utf-8", newline="")):
        if r["candidate"] != cand:
            raise ValueError(f"LISTYA.csv: кандидат {r['candidate']} ≠ {cand}")
        by.setdefault(r["kind"], []).append((int(r["trees"]), int(r["leaves"])))
    out = {k: {"n": len(v), "trees": sum(a for a, _ in v) / len(v), "leaves": sum(b for _, b in v) / len(v)} for k, v in by.items()}
    out["models"] = sum(v["n"] for v in out.values())
    return out


def inputs_h1(cand: str) -> int:
    """Число входов h1-версии: 234 + признаки поверх (`lgbm_h1f.spec.CANDS[...].names`)."""
    from ..lgbm_h1f import spec
    return 234 + len(spec.CANDS[cand].names)


def slozhnost() -> dict:
    """Сложность по id версии из входного файла `SLOZHNOST.csv`: {id: строка}."""
    return {r["id"]: r for r in csv.DictReader(open(SLOZH_IN, encoding="utf-8", newline=""))}
