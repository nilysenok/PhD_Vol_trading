"""Текст результата: SRAV_HARJ.csv, SRAV_SVERKA.csv, SRAV_HARJ.md (числа — только из расчёта `run.build`)."""
from __future__ import annotations

import inspect

import numpy as np

from ..common import stats
from ..stat import core as dmcore
from . import spec

CSV_COLS = ["id", "h", "window", "n_rows", "T", "lag", "m17_lgbm", "m17_harj", "diff_pct", "dm_hln", "p1", "p2",
            "years_better", "years_total", "tickers_better", "tickers_total"]
SV_COLS = ["id", "h", "rows_lgbm", "rows_lgbm_pos", "rows_harj", "rows_harj_pos", "rows_common", "max_abs_drv", "max_rel_drv",
           "m17_lgbm_own", "m17_lgbm_known", "m17_harj_own", "m17_harj_known", "ok"]
PCOLS = {"p1", "p2", "max_abs_drv", "max_rel_drv"}


def fmt(k: str, v) -> str:
    if isinstance(v, (bool, np.bool_)):
        return "ok" if v else "НЕ ok"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, str):
        return v
    return f"{v:.6g}" if k in PCOLS else f"{v:.9f}"


def csv_text(rows: list, cols: list) -> str:
    return "\n".join([",".join(cols)] + [",".join(fmt(c, r[c]) for c in cols) for r in rows]) + "\n"


def _cell(k: str, v) -> str:
    if k == "diff_pct":
        return f"{v:+.2f}"
    if k in ("p1", "p2"):
        return f"{v:.4f}" if v >= 1e-4 else f"{v:.1e}"
    if k in ("m17_lgbm", "m17_harj"):
        return f"{v:.4f}"
    return str(v)


def window_table(rows: list, window: str) -> str:
    head = "| h | версия LightGBM | М17 LightGBM | М17 HAR-J | разница, % | p DM (односторонний) | p DM (двусторонний) | лет лучше | бумаг лучше |\n|---|---|---|---|---|---|---|---|---|"
    body = [f"| {r['h']} | {r['id']} | {_cell('m17_lgbm', r['m17_lgbm'])} | {_cell('m17_harj', r['m17_harj'])} | {_cell('diff_pct', r['diff_pct'])} | "
            f"{_cell('p1', r['p1'])} | {_cell('p2', r['p2'])} | {r['years_better']} из {r['years_total']} | {r['tickers_better']} из {r['tickers_total']} |"
            for r in rows if r["window"] == window]
    return "\n".join([head] + body)


def sverka_table(sv: list) -> str:
    head = ("| версия | строк LightGBM (rv > 0) | строк HAR-J (rv > 0) | на пересечении | max abs ΔRV | max rel ΔRV | М17 LightGBM: свой / известный | "
            "М17 HAR-J: свой / README |\n|---|---|---|---|---|---|---|---|")
    body = [f"| {s['id']} | {s['rows_lgbm']} ({s['rows_lgbm_pos']}) | {s['rows_harj']} ({s['rows_harj_pos']}) | {s['rows_common']} | "
            f"{s['max_abs_drv']:.1e} | {s['max_rel_drv']:.1e} | {s['m17_lgbm_own']:.6f} / {s['m17_lgbm_known']:.6f} | "
            f"{s['m17_harj_own']:.6f} / {s['m17_harj_known']:.6f} |" for s in sv]
    return "\n".join([head] + body)


def where(fn) -> str:
    return f"{inspect.getsourcefile(fn).replace(str(spec.REPO) + '/', '')}:{inspect.getsourcelines(fn)[1]}"


def holm_note(rows: list, ids: tuple | None = None) -> str:
    """Поправка Холма на строки full: `ids` — подмножество (прежняя четвёрка, m = 4), None — все строки списка."""
    full = [r for r in rows if r["window"] == "full" and (ids is None or r["id"] in ids)]
    ph = stats.holm(np.array([r["p1"] for r in full]), len(full))
    return ", ".join(f"{r['id']} {r['p1']:.4f} → {p:.4f}" for r, p in zip(full, ph))


def year_matrix(rows: list, key: str) -> str:
    """Матрица «версия × год даты прогноза» по ключу строки окна (`diff_pct` — разница, %; `p1` — p DM односторонний)."""
    by = {(r["id"], r["window"]): r for r in rows}
    ids = list(dict.fromkeys(r["id"] for r in rows))
    head = "| h | версия LightGBM | " + " | ".join(str(y) for y in spec.YEARS) + " |\n|---|---|" + "---|" * len(spec.YEARS)
    body = [f"| {by[(i, 'full')]['h']} | {i} | " + " | ".join(_cell(key, by[(i, str(y))][key]) for y in spec.YEARS) + " |" for i in ids]
    return "\n".join([head] + body)


def keys_note(sv: list) -> str:
    """Текст о ключах — из чисел сверки, не из слов: совпали целиком или нет."""
    same = all(s["rows_common"] == s["rows_lgbm_pos"] == s["rows_harj_pos"] for s in sv)
    zero = all(s["max_abs_drv"] == 0.0 and s["max_rel_drv"] == 0.0 for s in sv)
    k = ("ключи (date, ticker) после исключения rv ≤ 0 совпадают целиком: на пересечении столько же строк, сколько у каждого ряда"
         if same else "ключи совпадают не целиком: сравнение — на пересечении (строк на пересечении меньше, чем у ряда с rv > 0)")
    return f"Строки rv ≤ 0 исключены у всех рядов одинаково (в скобках — строк с rv > 0); {k}; факт RV " + \
           ("совпадает побитно (Δ = 0)." if zero else f"расходится не больше допуска {spec.TOL_FACT:g}.")


def sign_note(rows: list) -> str:
    """Версии, у которых знак разницы окна 2022–2025 противоположен full (по числам таблицы)."""
    by = {(r["id"], r["window"]): r["diff_pct"] for r in rows}
    flip = [i for (i, w) in by if w == "full" and by[(i, w)] * by[(i, "2022–2025")] < 0]
    return ("Знак разницы в окне 2022–2025 противоположен full у: " + ", ".join(flip) + " (в этом окне HAR-J точнее там, где разница положительна).") \
        if flip else "Знак разницы в окне 2022–2025 такой же, как на full, у всех версий."


def md_text(res: dict) -> str:
    rows, src = res["rows"], res["src"]
    c = src[1]
    files = "\n".join(f"| {n} | `{s}` |" for n, s in res["files"])
    ids = list(dict.fromkeys(r["id"] for r in rows))
    old = tuple(i for i in ids if i not in spec.FINAL_IDS)
    n_other = sum(1 for r in rows if r["window"] != "full")
    return f"""# SRAV_HARJ — LightGBM против базовой HAR-J K11.Jl15 (лист В9-SRAV)

Статус: разработка, вывод из готовых рядов; обучений нет; строки с датой ≥ 2026-03-02 не читались (предикат при чтении и отказ в коде). Сборка: `python3 -m models_v2.gl3v.lgbm_srav --write`, проверка — `--check`.
Версии LightGBM — `docs/plany/lgbm/srav/VERSII_SRAV.csv`; HAR-J — `HARJ_SRC.csv` (ветка `{c['branch']}`, коммит `{c['commit']}`, ряды `docs/plany/harj/ITOG2/ryady/`, README той ветки).
Версии и варианты не перебирались: {len(ids)} строк списка — прежние {", ".join(old)} и итоговые версии после ворот № 5–8 {", ".join(spec.FINAL_IDS)} (В14-ITOG; прежние строки оставлены). Цифры на full — просмотр: версии между собой по ним не выбираются.

## Определения (одно на весь отчёт, Д7)
- Окна — по году ДАТЫ прогноза: full 2017–2025 (9 лет), 2022–2025 (4 года), 2019 (1 год); с В14-ITOG — подпериод 2017–2021 (5 лет) и каждый год 2017…2025 отдельно (DM на ряде дат года). «2019» здесь — строки 2019 года общего ряда full (определение А), а НЕ тест 2019 по определению диссертации (отдельный прогон — лист В9-T19; у HAR-J — `K11.Jl15.T2019_h*.parquet`).
- QLIKE шкалы О (`common/evalq.py`: r − ln r − 1, r = rv/f); М17 — среднее по 17 бумагам QLIKE бумаги за окно (`common/m17.py`). Сравнение — только на пересечении ключей (date, ticker) со строками rv > 0 у всех рядов; у ряда h5 потери трёх зёрен усредняются.
- Разница % = 100·(М17 LightGBM / М17 HAR-J − 1): **минус — LightGBM точнее**, плюс — HAR-J точнее.
- DM: `{where(dmcore.dm_m17)}` → `{where(dmcore.dm_from_d)}` (ряд D_t по М17 `{where(dmcore.d_series)}`, лаг Ньюи–Уэста `{where(dmcore.lag_of)}`: h − 1 + ⌈4·(T/100)^(2/9)⌉, ядро Бартлетта `{where(dmcore.nw_lrv)}`, поправка HLN `{where(dmcore.hln_factor)}`, t Стьюдента T − 1). Это расчёт STAT/R11_ZNACH (`stat/final_stat.py` → `core.dm_m17`). Другое определение — `common/stats.py:dm` (используется `t3/post.py`, лаг max(h − 1, 1), нормальное распределение) — здесь не применялось.
- p односторонний — «LightGBM лучше HAR-J»; p двусторонний = 2·sf(|DM_HLN|, T − 1). «Лет лучше» — лет, где М17 года LightGBM ниже; «бумаг лучше» — бумаг, где QLIKE бумаги за окно ниже.

## Входы (sha256 файлов, проверены до чтения)

| ряд | sha256 |
|---|---|
{files}

## Сверка ключей и факта (full, свои строки каждого ряда)

{sverka_table(res['sverka'])}

{keys_note(res['sverka'])}

## 1. full 2017–2025

{window_table(rows, 'full')}

Поправка Холма на прежние четыре строки full (справочно, m = {len(old)}; в семейства R11 эти сравнения не входят): p → p Холма — {holm_note(rows, old)}.
Поправка Холма на все {len(ids)} строк full (справочно, m = {len(ids)}; итоговые версии заменяют прежние, но прежние строки остаются): {holm_note(rows)}.

## 2. 2022–2025

{window_table(rows, '2022–2025')}

## 3. 2019 (строки года общего ряда full)

{window_table(rows, '2019')}

## 4. 2017–2021 (подпериод разработки)

{window_table(rows, '2017–2021')}

## 5. По годам даты прогноза: разница, % (минус — LightGBM точнее)

{year_matrix(rows, 'diff_pct')}

## 6. По годам даты прогноза: p DM (односторонний, «LightGBM лучше HAR-J»)

{year_matrix(rows, 'p1')}

М17 обоих рядов, p двусторонний, лет и бумаг лучше по каждому году — `SRAV_HARJ.csv` (окна `2017`…`2025`). У года DM считается по рядам дат этого года (T — число дат года; в 2022 году строк за остановку торгов 28.02–23.03.2022 в панели нет).

## Оговорки
- Одна пара на горизонт — не статистика: p DM — по одному ряду дат; при смене версии LightGBM строка пересчитывается, но не подбирается.
- {sign_note(rows)}
- p без поправки на число сравнений во всех окнах, кроме full ({n_other} строк); поправка Холма дана только для full.
- Итоговая версия h22 без сигнала (`H22-11.ENS.K`) на full не достигла цели 0,850 (см. `itog/ITOG.md`, раздел 11); сравнение с HAR-J — отдельный вопрос от цели.
"""
