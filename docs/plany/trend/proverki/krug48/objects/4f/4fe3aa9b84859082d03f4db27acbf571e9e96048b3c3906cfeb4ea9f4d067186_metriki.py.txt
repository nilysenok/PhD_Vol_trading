#!/usr/bin/env python3
"""Л2: метрики S3/S4 из сохранённых позиций диссертации, перебор определений, заготовка разбора C и D.

--write  пишет docs/plany/trend/METRIKI.md и docs/plany/trend/metriki/*.csv
--check  пересобирает всё в памяти, сравнивает с файлами, печатает OK (ничего не пишет)
Данные позже 27.02.2026 не читаются (фильтр при чтении parquet).
"""
from __future__ import annotations

import argparse
import datetime
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metriki_defs as MD  # noqa: E402
import metriki_effect as ME  # noqa: E402
import metriki_lib as L  # noqa: E402

OUT = L.ROOT / "docs/plany/trend"
CSV = OUT / "metriki"
PRINT = {  # напечатано в диссертации (ориентиры задания)
    "S3_Donchian": dict(A=dict(sharpe=0.62, ret=16.4, expo=50.7, tpy=4.0, dd=-34.9, win=51.6), B=0.65, C=1.36, D=1.81),
    "S4_Supertrend": dict(A=dict(sharpe=0.92, ret=14.8, expo=31.6, tpy=2.8, dd=-28.0, win=52.2), B=1.01, C=1.62, D=1.96),
}
PRINT_CORR = 0.86
SHARPE_NOTE = ("; напечатанный Шарп воспроизведён формулой `stage5c` (EW-портфель, избыточный над ставкой, выбор варианта по максимуму; "
               "потолок) в `SHARPE_PECH.md`, а не определениями этого листа")
IND = {"sharpe": ("SH", 0.005), "ret": ("RET", 0.05), "expo": ("EXP", 0.05), "tpy": ("TR", 0.05),
       "dd": ("DD", 0.05), "win": ("WR", 0.05)}
CANON = {"sharpe": "SH8", "ret": "RET1", "expo": "EXP1", "tpy": "TR1", "dd": "DD5", "win": "WR1"}
LABEL = {"sharpe": "Шарп", "ret": "доходность, %/год", "expo": "экспозиция, %", "tpy": "сделок в год",
         "dd": "просадка, %", "win": "доля прибыльных, %"}


def _ids(ind: str) -> list[str]:
    pre = IND[ind][0]
    return [k for k in MD.SRC if k.startswith(pre) and k[len(pre):].isdigit()]


def table_defs(pos, kr) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """defs_A (шесть показателей, A) и defs_BCD (Шарп B, C, D) по двум периодам."""
    vals = {}
    for pn, end in L.PERIODS.items():
        for st in L.STRATS:
            for app in L.APPS:
                d = MD.sharpe_defs(pos, st, app, end, kr)
                if app == "A":
                    d.update(MD.other_defs(pos, st, app, end))
                vals[(pn, st, app)] = d
    rows = []
    for ind, (pre, tol) in IND.items():
        for k in _ids(ind):
            for pn in L.PERIODS:
                r = dict(indicator=ind, id=k, period=pn, source=MD.SRC[k])
                for st in L.STRATS:
                    v = vals[(pn, st, "A")][k]
                    p = PRINT[st]["A"][ind]
                    r[st[:2]] = round(float(v), 4)
                    r[st[:2] + "_напечатано"] = p
                    r[st[:2] + "_совпало"] = "да" if abs(v - p) < tol else "нет"
                rows.append(r)
    da = pd.DataFrame(rows)
    rows = []
    for k in _ids("sharpe"):
        for pn in L.PERIODS:
            for st in L.STRATS:
                r = dict(id=k, period=pn, strategy=st[:2], source=MD.SRC[k])
                for app in "BCD":
                    v = vals[(pn, st, app)][k]
                    r[app] = round(float(v), 4)
                    r[app + "_напечатано"] = PRINT[st][app]
                    r[app + "_совпало"] = "да" if abs(v - PRINT[st][app]) < 0.005 else "нет"
                r["A"] = round(float(vals[(pn, st, "A")][k]), 4)
                rows.append(r)
    return da, pd.DataFrame(rows), vals


def table_corr(pos) -> pd.DataFrame:
    rows = []
    src = {"C1": "moex_volatility/scripts/v4_data_43.py:108-143 (EW net 0,05 %, объединение дат, пропуск=0, подход A)",
           "C2": "как C1, без комиссии (gross)", "C3_позиции": "корреляция EW-позиций (в коде диссертации нет)"}
    for pn, end in L.PERIODS.items():
        for k, v in MD.corr_defs(pos, end).items():
            rows.append(dict(id=k, period=pn, value=round(float(v), 4), напечатано=PRINT_CORR,
                             совпало="да" if abs(v - PRINT_CORR) < 0.005 else "нет", source=src[k]))
    return pd.DataFrame(rows)


def _sharpe_all_ids(da, db) -> list[str]:
    """Определения Шарпа, давшие все 8 напечатанных чисел (A, B, C, D у S3 и S4) в одном периоде."""
    ok = []
    for k in _ids("sharpe"):
        for pn in L.PERIODS:
            a = da[(da.id == k) & (da.period == pn)].iloc[0]
            b = db[(db.id == k) & (db.period == pn)]
            if a["S3_совпало"] == a["S4_совпало"] == "да" and all((b[x + "_совпало"] == "да").all() for x in "BCD"):
                ok.append(k)
    return ok


def table_final(da, db, tc) -> pd.DataFrame:
    """Итог: напечатано | воспроизведено | расхождение | причина (период 2022-2025 для воспроизведённого)."""
    rows = []
    for st in L.STRATS:
        s2 = st[:2]
        for ind in IND:
            p = PRINT[st]["A"][ind]
            g = da[(da.indicator == ind)]
            both = g[(g["S3_совпало"] == "да") & (g["S4_совпало"] == "да")]  # принято: совпало у S3 и S4 в одном периоде
            if ind == "sharpe":
                both = both[both.id.isin(_sharpe_all_ids(da, db))]
            hit = both
            c = g[(g.id == CANON[ind]) & (g.period == "2022-2025")].iloc[0]
            if len(hit):
                h = hit.iloc[0]
                v, why = h[s2], ("совпало с " + ", ".join(sorted(set(hit.id + " (" + hit.period + ")")))
                                 + f"; строка кода: {h.source}")
            else:
                near = g.iloc[(g[s2] - p).abs().argsort()[:1]].iloc[0]
                v = c[s2]
                why = (f"не воспроизведено: из {g.id.nunique()} определений ни одно не даёт {p}; показано a priori "
                       f"{CANON[ind]} (2022-2025); ближайшее {near.id} ({near.period}) = {near[s2]}, не принято")
                if ind == "sharpe":
                    why += SHARPE_NOTE
            if ind == "dd":
                d6 = g[(g.id == "DD6") & (g.period == "2022-2025")].iloc[0][s2]
                why += (f". Определение: максимальная просадка накопленной суммы дневных доходностей (cumsum), среднее по 17 бумагам; "
                        f"по составной кривой (cumprod, DD6) {d6}")
            rows.append(dict(strategy=st, approach="A", indicator=LABEL[ind], напечатано=p, воспроизведено=v,
                             расхождение=round(float(v) - p, 4), причина=why))
        for app in "BCD":
            g = db[(db.strategy == s2)]
            hit = g[g[app + "_совпало"] == "да"]
            p = PRINT[st][app]
            c = g[(g.id == CANON["sharpe"]) & (g.period == "2022-2025")].iloc[0]
            v = c[app]
            why = (f"не воспроизведено определениями этого листа: ни одно из {g.id.nunique()} не воспроизводит все восемь напечатанных Шарпов "
                   f"(A, B, C, D у S3 и S4); показано a priori SH8 (2022-2025)" + SHARPE_NOTE)
            if len(hit):
                why += (f". Случайные совпадения только этой ячейки (не приняты): "
                        f"{', '.join(sorted(set(hit.id + ' (' + hit.period + ')')))}; {hit.iloc[0].source}")
            rows.append(dict(strategy=st, approach=app, indicator="Шарп", напечатано=p, воспроизведено=v,
                             расхождение=round(float(v) - p, 4), причина=why))
    c1 = tc[(tc.id == "C1") & (tc.period == "2022-2025")].iloc[0]
    rows.append(dict(strategy="S3-S4", approach="A", indicator="корреляция", напечатано=PRINT_CORR,
                     воспроизведено=c1.value, расхождение=round(c1.value - PRINT_CORR, 4),
                     причина="совпало; " + c1.source + "; в обоих периодах 0,86"))
    return pd.DataFrame(rows)


def table_calendar() -> tuple[pd.DataFrame, list[str]]:
    main, pre, f26 = L.load_positions(), L.load_pre2026(), L.load_positions_2026()
    key = ["date", "strategy", "tf", "ticker", "approach"]
    notes = []
    m = main.merge(pd.concat([pre, f26]), on=key, how="outer", suffixes=("", "_y"), indicator=True)
    both = m[m._merge == "both"]
    notes.append(f"main строк {len(main)}, pre2026 {len(pre)}, 2026-файл {len(f26)} (дневной ТФ, S3/S4, до {L.CUT.date()})")
    notes.append(f"main = pre2026 ∪ файл 2026: только в main {int((m._merge == 'left_only').sum())}, только в pre+2026 "
                 f"{int((m._merge == 'right_only').sum())}, различий позиции {int((both.position != both.position_y).sum())}, "
                 f"доходности {int((both.daily_gross_return - both.daily_gross_return_y).abs().gt(1e-12).sum())}")
    notes.append(f"пересечение pre2026 и файла 2026 по ключу: {len(pre.merge(f26, on=key))}; дублей ключа в main: "
                 f"{int(main.duplicated(key).sum())}; test_year != год даты: {int((main.date.dt.year != main.test_year).sum())}")
    h = pd.read_parquet(L.WF / "daily_positions.parquet", filters=[("tf", "==", "hourly"), ("strategy", "==", "S3_Donchian"),
                        ("ticker", "==", "SBER"), ("approach", "==", "A"), ("date", "<=", L.CUT)])
    notes.append(f"метки времени: дневной ТФ — часы {sorted(main.date.dt.hour.unique().tolist())}; часовой ТФ (S3 SBER A, "
                 f"{len(h)} строк) — часы {sorted(h.date.dt.hour.unique().tolist())}; строк дневного ТФ на (ключ без времени): "
                 f"максимум {int(main.assign(d=main.date.dt.normalize()).groupby(['d','strategy','ticker','approach']).size().max())}")
    s = main[(main.strategy == "S3_Donchian") & (main.approach == "A") & (main.date >= L.START)]
    days = sorted(s.date.unique())
    notes.append(f"S3 A: торговых дней (объединение бумаг) 2022-01-03…{pd.Timestamp(days[-1]).date()}: {len(days)}; "
                 f"последняя сохранённая дата {main.date.max().date()}; до 27.02.2026 данных нет (срез не обрезает ничего)")
    g = main[main.date >= L.START].groupby(["approach", "test_year"]).agg(
        date_min=("date", "min"), date_max=("date", "max"), tickers=("ticker", "nunique"), rows=("date", "size")).reset_index()
    g["date_min"], g["date_max"] = g.date_min.dt.strftime("%Y-%m-%d"), g.date_max.dt.strftime("%Y-%m-%d")
    g["strategies"] = [main[(main.approach == a) & (main.test_year == y)].strategy.nunique() for a, y in zip(g.approach, g.test_year)]
    g["S3_A_days"] = [len(main[(main.strategy == 'S3_Donchian') & (main.approach == a) & (main.test_year == y)].date.unique()) for a, y in zip(g.approach, g.test_year)]
    return g, notes


NOTE = "уточнено 04.12.2026, Т-002"


def doc_final(fin: pd.DataFrame) -> pd.DataFrame:
    """Итоговая таблица для документа (CSV не меняется): у «сделок в год» и «доли прибыльных» A напечатанное воспроизводит
    `compute_per_ticker_stats` (`stage5_msp.py:104-170`; значения — `a_itog/main_table.csv`, `A_ITOG.md`), а определения этого листа
    (TR*, WR*) — альтернативные; прежняя причина сохраняется («было: …; стало: …»)."""
    f, src = fin.copy(), OUT / "a_itog/main_table.csv"
    if not src.exists():
        return f
    mt = pd.read_csv(src).set_index(["strategy", "indicator"])
    for i, r in f.iterrows():
        if r["approach"] == "A" and r["indicator"] in (LABEL["tpy"], LABEL["win"]):
            tpy = r["indicator"] == LABEL["tpy"]
            v = float(mt.loc[(r["strategy"][:2], "tpy" if tpy else "wr"), "repro"])
            what = "сделок в год" if tpy else "доля прибыльных дней в позиции, %"
            f.at[i, "причина"] = (f"({NOTE}) было: {r['причина']}; стало: напечатанное воспроизводит `compute_per_ticker_stats` "
                                  f"(`stage5_msp.py:104-170`): {what} = {v:.2f} (`A_ITOG.md`, разд. 1 и 3); показанное в столбце «воспроизведено» "
                                  f"{r['воспроизведено']} — альтернативное определение этого листа")
    return f


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.4f}".rstrip("0").rstrip(".") if isinstance(v, (float, np.floating)) else str(v)
                                      for v in r) + " |")
    return "\n".join(out)


def build(date: str):
    pos, kr = L.load_positions(), L.load_key_rate()
    da, db, _ = table_defs(pos, kr)
    tc = table_corr(pos)
    fin = table_final(da, db, tc)
    cal, notes = table_calendar()
    end = L.PERIODS["2022-2025"]
    T: dict[str, pd.DataFrame] = {"calendar": cal, "defs_A": da, "defs_BCD": db, "corr": tc, "final": fin}
    for nm, fn in (("by_ticker", lambda s: ME.by_ticker(pos, s, end, kr)), ("by_year", lambda s: ME.by_year(pos, s, L.CUT, kr))):
        T[nm] = pd.concat([fn(s) for s in L.STRATS], ignore_index=True)
    T["effect_trades"] = pd.concat([ME.effect_trades(pos, s, L.CUT) for s in L.STRATS], ignore_index=True)
    T["effect_returns"] = pd.concat([ME.effect_returns(pos, s, L.CUT) for s in L.STRATS], ignore_index=True)
    T["effect_months"] = pd.concat([ME.effect_months(pos, s, L.CUT) for s in L.STRATS], ignore_index=True)
    T["trade_log_check"] = ME.trade_log_check(pos, L.CUT)
    T = {k: v.round(4) for k, v in T.items()}
    shas = {p.name: L.sha(p) for p in (L.WF / "daily_positions.parquet", L.WF / "daily_positions_2026.parquet",
                                       L.WF / "daily_positions_pre2026.parquet", L.WF / "trade_log.parquet", L.KEY_RATE)}
    return render(date, shas, notes, T), T


def render(date, shas, notes, T) -> str:
    h = ["# METRIKI — S3/S4 из сохранённых позиций диссертации (Л2)", "",
         "Статус: воспроизведение, до проверки.", f"Дата: {date}", "Данные: только до 27.02.2026 (фильтр при чтении).",
         "sha256 входов (первые 16 знаков): " + "; ".join(f"{k} {v}" for k, v in shas.items()),
         "Код: `scripts/trend/metriki.py`, `metriki_lib.py`, `metriki_defs.py`, `metriki_effect.py`. "
         "Ставка ЦБ: `moex_discovery/.../key_rate_cbr.parquet` (путь из `calc_final_comparison.py:206`; "
         "файл Desktop из `unified_sharpe.py:40` в копии отсутствует — другая сборка ряда не исключена; уточнено 04.12.2026, Т-002: ряд диссертации восстановлен из сохранённых рядов и "
         "отличается от макро-ряда, `A_ITOG.md`, разд. 2).", "",
         "## 1. Календарь и состав позиций", ""] + [f"- {n}" for n in notes] + ["", md_table(T["calendar"]), "",
         "## 2. Итог: напечатано / воспроизведено (S3 и S4)", "",
         "«Воспроизведено» — значение определения из кода диссертации, совпавшего с напечатанным (период 2022–2025); "
         "если совпадения нет — a priori определение (SH8, TR1, WR1) за 2022–2025. Периоды, определения и строки кода — в разд. 3.", "",
         "Шарп: «не воспроизведено» относится к 16 определениям этого листа (по бумагам, без выбора варианта). Напечатанный Шарп "
         "воспроизведён формулой `stage5c` (портфель, избыточный над ставкой, выбор варианта) — `SHARPE_PECH.md`; он потолок по выбору варианта. "
         "Просадка — максимальная просадка накопленной суммы дневных доходностей (cumsum), среднее по 17 бумагам (DD3: −34,86 / −28,00 %); "
         "по составной кривой (cumprod, DD6, разд. 3) −30,93 / −25,03 %.", "",
         f"({NOTE}) Сделок в год и доля прибыльных: напечатанные 4,0 / 2,8 и 51,6 / 52,2 воспроизводит `compute_per_ticker_stats` "
         "(`moex_volatility/scripts/stage5_msp.py:104-170`; 3,97 / 2,77 и 51,57 / 52,24 — `A_ITOG.md`, разд. 1 и 3), генератор найден. "
         "Столбец «воспроизведено» в этих строках — определения этого листа (TR1, WR1: 4,31 / 3,10 и 50,2 / 52,6), они остаются как альтернативные; "
         "прежняя запись «ни одно определение не даёт» — в ячейке «причина» после «было:».", "",
         md_table(doc_final(T["final"])), "", "## 3. Все перебранные определения, подход A (S3 = S3, S4 = S4)", "",
         f"({NOTE}) В этом перечне нет определения `compute_per_ticker_stats` (напечатанные tpy и win): строки TR* и WR* ниже — альтернативные "
         "определения, не напечатанные; основное — в `A_ITOG.md`, разд. 3.", "",
         md_table(T["defs_A"]), "", "## 4. Шарп B, C, D по определениям", "", md_table(T["defs_BCD"]), "",
         "## 5. Корреляция S3–S4 (A)", "", md_table(T["corr"]), "",
         "## 6. Подход A по бумагам (2022–2025; вклад = (значение бумаги − напечатано)/число бумаг)", "", md_table(T["by_ticker"]), "",
         "## 7. Подход A по годам (2022–02.2026; 2026 — 27 торговых дней до 03.02)", "", md_table(T["by_year"]), "",
         "## 8. Заготовка разбора C и D (из позиций; `trade_log.parquet` не использован, причина — в разд. 8г: дубли и неполные C/D)", "",
         "### 8а. Сделки по сегментам позиции; сделки A, отсутствующие в C и D", "", md_table(T["effect_trades"]), "",
         "### 8б. Доходность и волатильность EW по годам; дни, выключенные фильтром (X = 0 при A ≠ 0)", "",
         md_table(T["effect_returns"]), "", "Позиции в сохранённом файле только −1, 0, +1: размер D (ужатие) в позициях не хранится; "
         "эффект D виден лишь как отключение дней.", "", "### 8в. Месяцы наибольшей разницы EW (сумма net за месяц, % пункты)", "",
         md_table(T["effect_months"]), "", "### 8г. Проверка `trade_log.parquet` (дневной ТФ, вход с 2022)", "", md_table(T["trade_log_check"]), ""]
    return "\n".join(h)


def csv_text(df: pd.DataFrame) -> str:
    b = io.StringIO()
    df.to_csv(b, index=False, lineterminator="\n")
    return b.getvalue()


def _strip_date(t: str) -> str:
    return "\n".join(x for x in t.splitlines() if not x.startswith("Дата:"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    date = datetime.date.today().isoformat()
    if a.check:
        old = OUT / "METRIKI.md"
        d = next((x[6:].strip() for x in old.read_text(encoding="utf-8").splitlines() if x.startswith("Дата:")), date) if old.exists() else date
        md, T = build(d)
        bad = []
        if not old.exists() or md != old.read_text(encoding="utf-8"):
            bad.append("METRIKI.md")
        for k, v in T.items():
            f = CSV / f"{k}.csv"
            if not f.exists() or csv_text(v) != f.read_text(encoding="utf-8"):
                bad.append(f"metriki/{k}.csv")
        if bad:
            print("РАСХОЖДЕНИЕ: " + ", ".join(bad))
            return 1
        print("OK")
        return 0
    md, T = build(date)
    CSV.mkdir(parents=True, exist_ok=True)
    (OUT / "METRIKI.md").write_text(md, encoding="utf-8")
    for k, v in T.items():
        (CSV / f"{k}.csv").write_text(csv_text(v), encoding="utf-8")
    print("записано: METRIKI.md и", len(T), "csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
