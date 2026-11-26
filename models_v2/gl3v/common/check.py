"""CLI проверки L0: `python3 -m models_v2.gl3v.common.check --repro | --scope-guard`.

--repro: пересчитывает через модуль таблицу 1 (12 чисел, D1 и D2) и DM из сохранённых прогнозов диссертации (А1).
--scope-guard: показывает, что load('dev') не отдаёт ничего >= 2022 и что проверка отсечки срабатывает.
Код возврата 0 — все проверки пройдены.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from . import data, evalq, stats

WF = data.ROOT / "moex_volatility/results/final/data/predictions_walkforward"
MODELS = {"HAR-J": "har", "XGBoost": "xgboost", "LightGBM": "lightgbm", "Гибрид V1": "hybrid_adaptive"}
# Таблица 1 блока владельца (D1, 3 знака) в порядке MODELS × h = 1, 5, 22
OWNER = {"HAR-J": (0.524, 0.796, 0.961), "XGBoost": (0.400, 0.956, 1.127),
         "LightGBM": (0.378, 0.821, 0.870), "Гибрид V1": (0.376, 0.762, 0.888)}
# Причины расхождения по А1 §1.1–1.2 (числа, не воспроизводимые сохранёнными прогнозами)
KNOWN_BAD = {("LightGBM", 5): "A1 §1.1: 0,821 = столбец qlike_corrected (×0,504), прогнозов нет; файл даёт 1,6290",
             ("Гибрид V1", 5): "A1 §1.1: 0,762 = qlike_corrected (×0,955), прогнозов нет; файл даёт 0,7979",
             ("Гибрид V1", 1): "A1 §1.2: 0,376 ≈ V5_Combined; сохранённый V1 даёт 0,3796"}
# (простое t, NW) числа А1: печатные и точные (A1_dm_recompute.csv: 13.5527/4.1891, 0.1600/0.0546, 7.0338/1.9335)
DM_A1 = {1: (13.55, 4.19, 13.5527, 4.1891), 5: (0.16, 0.05, 0.1600, 0.0546), 22: (7.03, 1.93, 7.0338, 1.9335)}


def _load_saved(key: str, h: int) -> pd.DataFrame:
    """Сохранённый прогноз модели key на горизонте h в формате evalq."""
    return evalq.from_saved(pd.read_parquet(WF / f"{key}_h{h}_annual.parquet"))


def _expect(ok: bool, msg: str, fails: list) -> None:
    """Печатает строку проверки и копит провалы."""
    print(("OK   " if ok else "FAIL ") + msg)
    if not ok:
        fails.append(msg)


def repro_table1(fails: list) -> dict:
    """Пересчёт таблицы 1: D1/D2 для 4 моделей × 3 горизонта; 9 из 12 совпадают с печатью, 3 — с причиной А1."""
    L_by_h, matched = {}, 0
    for h in data.HORIZONS:
        L = evalq.align({m: _load_saved(k, h) for m, k in MODELS.items()})
        L_by_h[h] = L
        t = evalq.table(L, list(MODELS))
        for i, m in enumerate(MODELS):
            d1v, ref = t.loc[m, "D1"], OWNER[m][data.HORIZONS.index(h)]
            hit = abs(round(d1v, 3) - ref) < 1e-9
            matched += hit
            note = "" if hit else "  расхождение: " + KNOWN_BAD.get((m, h), "НЕИЗВЕСТНАЯ ПРИЧИНА")
            print(f"     {m:9s} h={h:2d} D1={d1v:.4f} D2={t.loc[m, 'D2']:.4f} 2026={t.loc[m, 'Y2026']:.4f} печать={ref:.3f}{note}")
            if not hit:
                _expect((m, h) in KNOWN_BAD, f"расхождение {m} h={h} объяснено А1", fails)
    _expect(matched == 9, f"совпало с печатью {matched} из 12 (ожидается 9)", fails)
    return L_by_h


def repro_dm(L_by_h: dict, fails: list) -> None:
    """DM гибрид против HAR-J: простое t и Ньюи–Уэст (лаг max(h−1,1), дневной ряд) как в А1."""
    for h, (p_simple, p_nw, t_simple, t_nw) in DM_A1.items():
        L = L_by_h[h]
        L = L[L["year"] <= 2025]
        r = stats.dm(L, "HAR-J", "Гибрид V1", h)
        print(f"     h={h:2d} n={r['n']} simple t={r['simple']['t']:.4f} NW(lag {r['nw']['lag']}) t={r['nw']['t']:.4f} "
              f"NW-auto(lag {r['nw_auto']['lag']}) t={r['nw_auto']['t']:.4f} DK t={r['dk']['t']:.4f}")
        ok = (abs(r["simple"]["t"] - t_simple) < 5e-4 and abs(r["nw"]["t"] - t_nw) < 5e-4
              and round(r["simple"]["t"], 2) == p_simple and round(r["nw"]["t"], 2) == p_nw)
        _expect(ok, f"DM h={h}: простое {p_simple} ({t_simple}), NW {p_nw} ({t_nw})", fails)
        _expect(r["n"] == 39488, f"DM h={h}: n = 39488", fails)


def repro_panel(fails: list) -> None:
    """Цель панели y{h} = rv_actual сохранённых прогнозов (A1 Q1) по всем строкам 2017–2025."""
    panel = data.load("full")
    for h in data.HORIZONS:
        pr = data.pairs(panel, h)[["date", "ticker", "y"]]
        sv = pd.read_parquet(WF / f"har_h{h}_annual.parquet")[["date", "ticker", "rv_actual"]]
        m = sv.merge(pr, on=["date", "ticker"], how="left")
        gap = float(np.abs(m["rv_actual"] - m["y"]).max())
        _expect(m["y"].notna().all() and gap == 0.0, f"цель панели = rv_actual, h={h}, строк {len(m)}, макс. расхождение {gap}", fails)


def scope_guard(fails: list) -> None:
    """load('dev') не содержит дат и дат целей >= 2022; проверка отсечки реально срабатывает на панели full."""
    dev = data.load("dev")
    tp_max = max(dev[f"tp{h}"].max() for h in data.HORIZONS)
    n22 = int((dev["date"] >= "2022-01-01").sum())
    print(f"     dev: строк {len(dev)}, дат {dev['date'].min().date()}…{dev['date'].max().date()}, макс. t⁺ {tp_max.date()}")
    _expect(n22 == 0 and dev["date"].max() <= data.CUT["dev"] and tp_max <= data.CUT["dev"], "dev: строк >= 2022 нет, t⁺ <= 2021-12-31", fails)
    try:
        data.assert_scope(data.load("full"), "dev")
        _expect(False, "assert_scope(full, 'dev') должен падать", fails)
    except data.ScopeError:
        _expect(True, "assert_scope(full, 'dev') поднимает ScopeError", fails)
    try:
        data.load("test")
        _expect(False, "load('test') должен падать", fails)
    except ValueError:
        _expect(True, "load с неизвестным scope поднимает ValueError", fails)


def main(argv=None) -> int:
    """Точка входа CLI; возвращает 0 при успехе."""
    ap = argparse.ArgumentParser(prog="models_v2.gl3v.common.check")
    ap.add_argument("--repro", action="store_true")
    ap.add_argument("--scope-guard", action="store_true")
    ap.add_argument("--diss-repro", action="store_true", help="v1.1: переобучение HAR-J в режиме diss")
    ap.add_argument("--wf-guard", action="store_true", help="v1.1: очистка purged, подшаги Q/M, diss, окно")
    ap.add_argument("--data-modes", action="store_true", help="v1.1: fill=median, features=mix, days_since")
    a = ap.parse_args(argv)
    if not (a.repro or a.scope_guard or a.diss_repro or a.wf_guard or a.data_modes):
        ap.error("нужен --repro, --scope-guard, --diss-repro, --wf-guard или --data-modes")
    fails: list = []
    if a.diss_repro or a.wf_guard or a.data_modes:
        from . import check11
        for flag, fn in ((a.diss_repro, lambda: check11.diss_repro(_expect, fails)),
                         (a.wf_guard, lambda: check11.wf_guard(_expect, fails)),
                         (a.data_modes, lambda: check11.data_modes(_expect, fails))):
            if flag:
                fn()
    if a.repro:
        L = repro_table1(fails)
        repro_dm(L, fails)
        repro_panel(fails)
    if a.scope_guard:
        scope_guard(fails)
    print("ИТОГ:", "ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ" if not fails else f"ПРОВАЛОВ {len(fails)}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
