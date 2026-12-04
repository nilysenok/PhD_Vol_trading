"""Лист Р, дополнение 04.12 (круг 2): sha256 входов разложения и проекта таблицы 2.8 — `VHODY_SHA.csv` в `razl/` и `tabl28/`; `--check` называет изменившийся вход.

Вход — файл, который читает генератор (манифесты, STUPENI, печатный ряд, params json, ISHODNYE, ряды узлов, служебные json, документы, на строки которых ссылается текст).
Класс № 178 / 215: законная правка входа не должна молча менять закрытый лист или давать безымянный красный — расхождение называется по имени входа.
"""
from __future__ import annotations

import glob
import hashlib
from pathlib import Path

import pandas as pd

from . import razl_data as D, razl_files as F, razl_src as S

ROOT = D.ROOT
COLS = ["вход", "группа", "путь", "sha256"]
PARAMS = "moex_volatility/models/xgboost/params_h{h}.json"
CODE_REFS = ("models_v2/gl3v/kal/pit.py", "models_v2/gl3v/kal/calc.py", "models_v2/gl3v/t2s4/sel.py", "moex_volatility/results/final/code/00_prepare_data.py",
             "moex_volatility/results/final/code/walk_forward_full.py", "docs/otchety/gl3v/T2/C1_CARD.md")  # файлы, на строки которых ссылается текст md (тесты сверяют строки)
CARDS = ("docs/otchety/gl3v/T2/C1_CARD.md", "models_v2/gl3v/t2/spec.py", "docs/otchety/gl3v/T2/S2/S2_CARD.md", "docs/otchety/gl3v/TAB/CH2/2_8_gbm.csv", "docs/otchety/gl3v/UPR8/UPR8.md","docs/otchety/gl3v/T2/S5/S5_CARD.md", "docs/otchety/gl3v/T2/S5/S5_DEV.md", "docs/otchety/gl3v/UPR8/UPR8.md", "docs/plany/lestnicy/XG5/LESTNICA.md",
         "models_v2/gl3v/lest_xg5/spec.py")


def sha_of(rel: str) -> str:
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def rel(p) -> str:
    """Путь относительно корня проекта; вход вне корня (копия манифеста во временном каталоге теста) — абсолютный путь."""
    p = Path(p)
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def globs(*keys: str) -> list:
    return sorted(rel(Path(f)) for k in keys for f in glob.glob(str(D.R / D.JSON_GLOB[k])))


def razl_inputs() -> list:
    """(вход, группа, путь) разложения: манифест, STUPENI, печатный ряд, params_h5, ряды узлов, служебные json, документы-источники чисел."""
    out = [("манифест FIX_h5.json", "манифест", rel(D.FIX5)), ("STUPENI.csv", "записанные числа", rel(D.STUPENI)), ("печатный ряд xgboost_h5_annual", "печатный ряд", rel(D.PRINT)),
           ("params_h5.json исходной", "params", PARAMS.format(h=5))]
    for k, grp in D.SERIES.items():
        if k != "PRINT":
            out += [(f"ряд {k}: {p.name}", f"ряды узла {k}", rel(p)) for g in grp for p in g]
    out += [(f"служебный json {k}", "служебные json", p) for k in ("K2", "I5", "XL6") for p in globs(k)]
    out += [(f"служебный json {v}", "служебные json", f"data/regen/gl3v/{v}") for v in list(F.SERVICE.values()) + list(F.META.values())]
    out += [(f"документ {p.rsplit('/', 1)[1]}", "документы-источники чисел", p) for p in (S.C1_DEV, S.DEC, S.DEC_X, S.M17_MD, S.S2_FULL, S.LEAK_DOC)]
    out += [(f"код или документ, на строки которого ссылается текст: {p.rsplit('/', 1)[1]}", "ссылки на строки", p) for p in CODE_REFS]
    return out


def tabl_inputs() -> list:
    """(вход, группа, путь) проекта таблицы 2.8: манифесты трёх горизонтов, params_h*.json, ISHODNYE.csv, сверка листа С, служебные json итоговых версий, карточки происхождения значений."""
    out = [(f"манифест FIX_h{h}.json", "манифесты", f"docs/otchety/gl3v/FIX/FIX_h{h}.json") for h in (1, 5, 22)]
    out += [(f"params_h{h}.json исходной", "params", PARAMS.format(h=h)) for h in (1, 5, 22)]
    out += [("ISHODNYE.csv", "диапазоны docx 2.6", "docs/otchety/gl3v/DISS/ISHODNYE.csv"), ("S1_GIPERPARAMETRY.csv", "сверка листа С", "docs/plany/xgb/spec/S1_GIPERPARAMETRY.csv"),
            ("walk_forward_full.py", "прогон печатного ряда", "moex_volatility/results/final/code/walk_forward_full.py")]
    out += [(f"служебный json {p.rsplit('/', 1)[1]}", "служебные json", p) for p in globs("I120", "XL6", "L6")]
    out += [(f"карточка {p.rsplit('/', 1)[1]}", "карточки", p) for p in CARDS]
    return out


def table(kind: str) -> pd.DataFrame:
    """Таблица входов с sha256: kind — «razl» или «tabl28». Нет файла — FileNotFoundError (вход обязан быть)."""
    items, seen = [], set()
    for n, g, p in (razl_inputs() if kind == "razl" else tabl_inputs()):
        if p not in seen:  # путь входит один раз (под первым именем)
            seen.add(p)
            items.append((n, g, p))
    return pd.DataFrame([{"вход": n, "группа": g, "путь": p, "sha256": sha_of(p)} for n, g, p in items], columns=COLS)


def group_sha(t: pd.DataFrame) -> pd.DataFrame:
    """Группы входов для шапки md: число файлов и общий sha256 группы (sha256 от отсортированных sha файлов группы)."""
    rows = []
    for g, s in t.groupby("группа", sort=False):
        rows.append({"группа": g, "файлов": len(s), "sha256 группы": hashlib.sha256("".join(sorted(s["sha256"])).encode()).hexdigest()})
    return pd.DataFrame(rows)


def changed(old: pd.DataFrame, new: pd.DataFrame) -> list:
    """Расхождения входов с записью: называется вход (имя, путь, sha до → после). Пусто — входы те же."""
    o, n, bad = old.set_index("путь"), new.set_index("путь"), []
    for p in n.index:
        if p not in o.index:
            bad.append(f"новый вход «{n.loc[p, 'вход']}» ({p}): нет в {'VHODY_SHA.csv'}")
        elif o.loc[p, "sha256"] != n.loc[p, "sha256"]:
            bad.append(f"изменился вход «{n.loc[p, 'вход']}» ({p}): sha256 {o.loc[p, 'sha256'][:12]}… → {n.loc[p, 'sha256'][:12]}…")
    bad += [f"вход «{o.loc[p, 'вход']}» ({p}) убран из списка входов" for p in o.index if p not in n.index]
    return bad
