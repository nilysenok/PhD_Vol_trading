"""Отчёт T3-FULL (C1_FULL.md) по сохранённым рядам: D1/D2 2017–2025, 2026 отдельно, годы, бумаги, сравнение с сохранённой LightGBM диссертации и DM против HAR-J FINAL.

CLI: python3 -m models_v2.gl3v.t3.full_report [--out путь]. Моделей не считает; читает ряды T3-FULL (3 зерна), сохранённый lightgbm_h*_annual (L0 from_saved)
и T1-FULL-FINAL_h*. Потеря ряда T3 в таблицах — среднее QLIKE по трём зёрнам (линейно согласовано со средними ключей L0 `FULL_h*.json`).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, stats
from models_v2.gl3v.common.data import ROOT
from models_v2.gl3v.t3 import eng, stage

OUT = ROOT / "docs/otchety/gl3v/T3/C1/C1_FULL.md"
SAVED = ROOT / "moex_volatility/results/final/data/predictions_walkforward"
HARJ = ROOT / "data/regen/gl3v/T1"
NAMES = ["T3", "LGB_diss", "HARJ"]


def frames(h: int) -> dict:
    t3 = [pd.read_parquet(eng.OUT / f"T3-FULL.h{h}.s{s}.parquet") for s in stage.SEEDS3]
    base = t3[0]
    sv = pd.read_parquet(SAVED / f"lightgbm_h{h}_annual.parquet")
    hj = pd.read_parquet(HARJ / f"T1-FULL-FINAL_h{h}.parquet")
    hj["date"] = pd.to_datetime(hj["date"])
    hj = base[["date", "ticker", "rv"]].merge(hj[["date", "ticker", "f"]], on=["date", "ticker"], how="left")
    return {"T3": base, "LGB_diss": evalq.from_saved(sv), "HARJ": hj}, t3


def build(h: int) -> tuple:
    """Таблица потерь (T3 — среднее по зёрнам), потери отдельных зёрен."""
    fr, t3 = frames(h)
    seeds = [evalq.align({"m": d}) for d in t3]
    L = evalq.align(fr)
    L["T3"] = np.mean([s["m"].to_numpy() for s in seeds], axis=0)
    return L, seeds


def fmt(x, n=5) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{n}f}"


def summary(L: pd.DataFrame, seeds: list) -> str:
    rows = ["| ряд | D1 2017–2025 | D2 2017–2025 | 2026 |", "|---|---|---|---|"]
    for n in NAMES:
        rows.append(f"| {n} | {fmt(evalq.d1(L, [n])[n])} | {fmt(evalq.d2(L, [n])[n])} | {fmt(evalq.y2026(L, [n])[n])} |")
    for i, s in enumerate(seeds):
        rows.append(f"| T3 зерно {stage.SEEDS3[i]} | {fmt(evalq.d1(s, ['m'])['m'])} | {fmt(evalq.d2(s, ['m'])['m'])} | {fmt(evalq.y2026(s, ['m'])['m'])} |")
    rel = lambda b: (1 - evalq.d1(L, ["T3"])["T3"] / evalq.d1(L, [b])[b]) * 100  # noqa: E731
    rows.append(f"\nПреимущество T3 по D1: против LGB_diss {rel('LGB_diss'):+.2f} %, против HARJ {rel('HARJ'):+.2f} % (знак «+» — T3 лучше).")
    return "\n".join(rows)


def table(df: pd.DataFrame, first: str) -> str:
    rows = [f"| {first} | " + " | ".join(df.columns) + " |", "|---|" + "---|" * len(df.columns)]
    for i, r in df.iterrows():
        rows.append(f"| {i} | " + " | ".join(fmt(float(v), 4) for v in r) + " |")
    return "\n".join(rows)


def dm_rows(L: pd.DataFrame, h: int) -> str:
    rows = ["| окно | база → альтернатива | n строк | T дней | Δ QLIKE (база − альт.) | t NW | p NW | t DK | p DK | t пул | p пул |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for win, sub in (("2017–2025", L[L["year"].isin(evalq.YEARS_D1)]), ("2026", L[L["year"] == 2026])):
        for base in ("HARJ", "LGB_diss"):
            r = stats.dm(sub.reset_index(drop=True), base, "T3", h)
            rows.append(f"| {win} | {base} → T3 | {r['n']} | {r['T']} | {r['mean_diff']:.5f} | {r['nw']['t']:.2f} | {r['nw']['p1'] if 'p1' in r['nw'] else r['nw'].get('p', float('nan')):.4g} "
                        f"| {r['dk']['t']:.2f} | {r['dk'].get('p1', r['dk'].get('p', float('nan'))):.4g} | {r['simple']['t']:.2f} | {r['simple'].get('p1', r['simple'].get('p', float('nan'))):.4g} |")
    return "\n".join(rows)


def section(h: int) -> str:
    L, seeds = build(h)
    years = evalq.by_year(L, NAMES)
    tick = evalq.by_ticker(L, NAMES)
    return "\n\n".join([f"## h = {h}", f"Строк (rv > 0, 2017–2026): {len(L)}; по 2017–2025: {int(L['year'].isin(evalq.YEARS_D1).sum())}; 2026: {int((L['year'] == 2026).sum())}.",
                        "### D1/D2 и 2026\n\n" + summary(L, seeds), "### По годам (средний QLIKE)\n\n" + table(years, "год"),
                        "### По бумагам (пул 2017–2025)\n\n" + table(tick, "бумага"), "### DM (Δ > 0 — альтернатива T3 лучше базы)\n\n" + dm_rows(L, h)])


HEAD = """# T3 C1_FULL — LightGBM (команда 3), scope full, 2017–2026 (26.11.2026)

Статус: **исследовательский результат, не подтверждение.** Спецификация F заморожена на dev (C1_DEV.md), на full ничего не подбиралось; независимая проверка не проводилась.

## Отступления и оговорки (до выводов)
1. **Признаки pit_v3 целиком, а не mix — отступление 8а** (tolkovaniya 26.11 21:5x п. 3).
2. HP шагов 2022…2026 при S4 — покомпонентная медиана выборов 2018–2021 (`--hp-ext median`, только dev).
3. `code_sha` реестра `6e75d841…` ≠ текущему: после записи рядов исправлена только запись итога (`full.py`: ключи JSON строками; режим `--finish`). Ряды получены кодом реестра (до правки sha совпадал, проверено), ключ спецификации и данных сверен в `--finish`.
4. **Сравнение с S0:** full-ряда S0 нет (`T3.S0.*` — только dev 2017–2021). Сравнение — с сохранённым рядом LightGBM диссертации (L0 `from_saved`, `lightgbm_h*_annual`), колонка LGB_diss; это не печатная S0 на full.
5. HAR-J FINAL — `T1-FULL-FINAL_h*`, строки сопоставлены по (date, ticker) с рядом T3. Потеря T3 в таблицах — среднее по трём зёрнам (42, 43, 44); D1/D2 «по зёрнам» — отдельными строками.
6. DM: `stats.dm` (простое по пулу строк, NW на дневном ряду, лаг max(h−1,1), Дрисколл–Край); поправки на множественность здесь нет (исследовательская таблица). p — односторонние (альтернатива лучше базы). Окно 2026 короткое (h = 22: 5 дней < лаг), NW/DK там nan или справочны.
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--check", action="store_true", help="пересобрать отчёт и сверить с файлом; ничего не пишет")
    a = ap.parse_args()
    text = HEAD + "\n" + "\n\n".join(section(h) for h in (1, 5, 22)) + "\n"
    if a.check:
        p = Path(a.out)
        same = p.exists() and p.read_text() == text
        print("check: OK" if same else f"check: РАСХОЖДЕНИЕ с {a.out}")
        return 0 if same else 1
    Path(a.out).write_text(text)
    print("записано", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
