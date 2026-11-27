"""Текст `M17_STEPS.md` (Р3-M17ALL): сводка по `res` из `m17_steps.build`; только из таблицы и счётчиков, чисел в тексте нет."""
from __future__ import annotations

import pandas as pd


def _reasons(df: pd.DataFrame) -> list:
    bad = df[df["status"] != "ок"]
    kind = bad["status"].str.replace(r"\d+", "N", regex=True).str.replace(r"годы N–N", "годы …", regex=True).str.slice(0, 110)
    g = bad.assign(k=kind).groupby("k").agg(строк=("id", "size"), пример=("id", "first")).reset_index().sort_values("строк", ascending=False)
    return ["| причина | строк | пример (id) |", "|---|---|---|"] + [f"| {r['k']} | {r['строк']} | {r['пример']} |" for _, r in g.iterrows()]


def _counts(df: pd.DataFrame) -> list:
    """Сколько рядов по команде и h посчитано в dev и full (выбора лучшего нет: сводка не для отбора)."""
    ok = df[df["status"] == "ок"]
    out = ["| команда | h | рядов всего | с М17 dev | с М17 full |", "|---|---|---|---|---|"]
    for (t, h), g in df.groupby(["team", "h"]):
        o = ok[(ok["team"] == t) & (ok["h"] == h)]
        out.append(f"| {t} | {h} | {g['id'].nunique()} | {o[o['window'] == 'dev']['id'].nunique()} | {o[o['window'] == 'full']['id'].nunique()} |")
    return out


def _warn(df: pd.DataFrame) -> list:
    w = df[df["note"].fillna("") != ""]
    return [f"- {r['id']}, h={r['h']}, {r['window']}: {r['note']}" for _, r in w.iterrows()] or ["- нет"]


def _accepted(df: pd.DataFrame, f) -> list:
    a = df[(df["accepted"] != "не определено машинно") & (df["status"] == "ок")]
    out = ["| id | h | окно | М17 | D1 | принято в цикле |", "|---|---|---|---|---|---|"]
    return out + [f"| {r['id']} | {r['h']} | {r['window']} | {f(r['M17'])} | {f(r['D1'])} | {r['accepted']} |" for _, r in a.iterrows()]


def document(res: dict, f) -> str:
    df = res["df"]
    n_ok = df[df["status"] == "ок"]
    L = ["# М17 по всем сохранённым рядам циклов 1–3 (Ж-313 п. 4, Р3-M17ALL)", "",
         f"Статус: **исследовательский результат**, без переобучения и без выбора. Входов {res['n_files']} файлов, sha {res['sha'][:12]}. "
         "Код: `m17_steps.py`, `m17_steps_src.py`, `m17_steps_md.py` (расчёт — `m17_table._own_L`, `m17.per_ticker`, `m17.m17`, `evalq.d1`).", "",
         "**Что считается.** Ряд = (id, h); зёрна (`_s42`, `.s43`) — один ряд, потери зёрен усредняются, как в `m17_table`. М17 — равное среднее QLIKE 17 бумаг. "
         "Окно dev — строго t⁺ ≤ 31.12.2021 (`m17_extra.strict`), full — 2017–2025. Окно считается, только если ряд покрывает все его годы. "
         "Столбец «принято в цикле» — только там, где итог читается из отчётов машинно (T1 `phaseB_chain.csv`, итоговые ряды цикла 3); остальное — «не определено машинно». "
         "Колонка `in_reestr` — как найден id в `REESTR.csv`. Шкала С гибрида T4 (`*.C.*`) — отдельные ряды (другая шкала цели), в сравнение с шкалой О не смешивать.", "",
         "## Счётчики", "",
         f"- Рядов (id, h): {len(res['specs'])}; строк таблицы: {len(df)}; строк с М17: {len(n_ok)} (dev {int((n_ok['window'] == 'dev').sum())}, "
         f"full {int((n_ok['window'] == 'full').sum())}).",
         f"- Пар (ряд, окно), пропущенных из-за неполного покрытия годов окна: {res['skipped']}.",
         f"- Строк без М17 (с причиной): {len(df) - len(n_ok)}.", "",
         "## Строки без М17: причины", ""] + _reasons(df) + ["", "## Ряды по командам и горизонтам", ""] + _counts(df) + [
         "", "## Предупреждения (М17 не результат прогноза)", ""] + _warn(df) + [
         "", "## Ряды, где «принято в цикле» определено", ""] + _accepted(df, f)
    return "\n".join(L) + "\n"
