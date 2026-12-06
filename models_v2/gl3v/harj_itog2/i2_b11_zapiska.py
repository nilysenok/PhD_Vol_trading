"""HARJ-ITOG2, блок 11: записка для чатов XGBoost, LightGBM и гибрида — `ITOG2/ZAPISKA_CHATAM.md` (сборкой, числа из таблиц и файлов; не длиннее 60 строк, таблицы не шире 60 знаков): имя версии и спецификация, абсолютные пути к рядам и потерям,
схема столбцов, каноническое чтение (по году даты прогноза) и чтение чата XGBoost, шесть чисел с целями и отклонениями в двух периодах, sha256 файлов."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import i2_md as MD, i2_ryady as X, i2_spec as S, i2_tekst5 as T5, i2_vers_info as VI, i2_vers_opis as VO

NAME = "ZAPISKA_CHATAM.md"
BASE, OLD = VI.BASE, VI.OLD_BASE
RY = S.ROOT / "docs/plany/harj/ITOG2/ryady"
RY26 = S.ROOT / "docs/plany/harj/ITOG2/ryady_2026"


def six(tabs: dict) -> str:
    c = tabs["PERIOD_CHISLA.csv"]
    v = pd.DataFrame({"число": [f"h{h} {k}".replace("тест 2019", "т2019") for h, k in zip(c["h"], c["число"])], "цель": [f"{x:.3f}" for x in c["цель"]], "до 2025": [f"{x:.6f}" for x in c["до_2025"]], "откл,%": [T5.pc(x) for x in c["откл_до_2025_%"]],
                      "до 03.02": [f"{x:.6f}" for x in c["до_03.02.2026"]], " откл,%": [T5.pc(x) for x in c["откл_до_03.02.2026_%"]]})
    return MD.md(v, 6, key=1)


def readings(tabs: dict) -> str:
    c = tabs["CHTENIE.csv"]
    f = c[c["число"].str.contains("full")]
    v = pd.DataFrame({"число": f["число"], "чтение А": f["чтение_А"], "чтение Б": f["чтение_Б"], "строк снято": f["строк_отброшено_Б"]})
    return MD.md(v, 6, key=1)


def sha_block(dest: Path) -> str:
    """sha256 файлов parquet из собираемого каталога `dest` (ряды full, тест 2019, потери, ряды 2026)."""
    pick = [f"HARJ_{BASE}_h{h}.parquet" for h in S.HORIZONS] + [f"HARJ_{BASE}_{s}_h{h}.parquet" for s in ("T2019", "POTERI_full", "POTERI_T2019") for h in S.HORIZONS]
    lines = [f"{n} — {X.sha(dest / 'ryady' / n)}" for n in pick] + [f"HARJ_{BASE}_Y2026_h{h}.parquet — {X.sha(dest / 'ryady_2026' / f'HARJ_{BASE}_Y2026_h{h}.parquet')}" for h in S.HORIZONS]
    return "```\n" + "\n".join(lines) + "\n```"


def zapiska(tabs: dict, Z: dict, dest: Path) -> str:
    p = VO.parse(BASE)
    sp = f"степень {VO.num(p['lam'])}; J_t и лаги {', '.join(map(str, p['lags']))}; окно {p['months']} мес.; порог фильтра {VO.num(p['k_up'])}; по бумагам, {p['params']} параметров на бумагу"
    return f"""# Записка для чатов XGBoost, LightGBM и гибрида: базовая HAR-J
Статус: {VI.BASE_STATUS}; разработка; отложенная выборка (с 02.03.2026) не открывалась.
**Версия:** `{BASE}` (кратко K14.W62): {sp}. Переоценка раз в год, обучение якоря года Y — до конца Y−2.
**Ряды (абсолютные пути рабочей копии `gl3-v-harj`):**
- full, даты прогноза 2017–2025: `{RY}/HARJ_{BASE}_h{{1,5,22}}.parquet` (и `.csv`)
- тест 2019 (отдельный прогон): `{RY}/HARJ_{BASE}_T2019_h{{1,5,22}}.parquet`
- дневные потери: `{RY}/HARJ_{BASE}_POTERI_{{full,T2019}}_h{{1,5,22}}.parquet`
- январь–февраль 2026: `{RY26}/HARJ_{BASE}_Y2026_h{{1,5,22}}.parquet`
Схема: `ticker, date, tp, f, rv, step, repl` (тест 2019 — плюс `rol`; потери — плюс `loss, god, v_m17, tp_le_2025`); `f` — прогноз RV дня `tp`.
**Каноническое чтение А:** по ГОДУ ДАТЫ прогноза 2017–2025, rv > 0 — строки `v_m17` в файлах потерь; М17 — среднее по 17 бумагам среднего QLIKE бумаги.
**Чтение чата XGBoost (Б):** отсечка по дате ЦЕЛИ (`tp` ≤ 31.12.2025) — снимает строки конца декабря 2025; у теста 2019 чтения равны. Число базовой в обоих чтениях, full:

{readings(tabs)}

**Шесть чисел** (цель / факт / отклонение), чтение А, два периода (тест 2019 от периода не зависит):

{six(tabs)}

Прежняя базовая K11.Jl15 осталась рядом как строка сравнения: `{RY}/HARJ_{OLD}_*` (24 файла, sha256 прежние). Подробности — `ITOG2/ITOG.md`, `ryady/README.md`. Спецификация и `sha256` рядов (parquet):

{sha_block(dest)}
"""
