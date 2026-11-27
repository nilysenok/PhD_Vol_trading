"""T1 цикл 2: генератор отчёта C2_DEV.md из таблиц docs/otchety/gl3v/T1/C2/*.csv. Числа в тексте — только из таблиц.
python3 -m models_v2.gl3v.t1c2.c2_report --write | --check"""
from __future__ import annotations

import json
import sys

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t1 import engine
from models_v2.gl3v.t1c2 import c2_runner as R

DOCS = engine.ROOT / "docs/otchety/gl3v/T1/C2"
OUT = DOCS / "C2_DEV.md"
COND = {"c1_size": "1 размер", "c2_years": "2 годы", "c3_tickers": "3 бумаги", "c4_dm": "4 DM", "c5_plateau": "5 плато", "c6_control": "6 контроль"}
YEARS = ["2017", "2018", "2019", "2020", "2021"]


def rd(name: str) -> pd.DataFrame:
    return pd.read_csv(DOCS / f"{name}.csv")


def md(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    out = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("—" if pd.isna(v) else str(v) if isinstance(v, str) else str(fmt.get(c, lambda x: x)(v)) for c, v in r.items()) + " |")
    return "\n".join(out)


q4, d2, p4, i0, pc = (lambda x: f"{x:.4f}"), (lambda x: f"{x:+.2f}"), (lambda x: f"{x:.4f}"), (lambda x: f"{int(x)}"), (lambda x: f"{x:.3f}")


def fails(r) -> str:
    bad = [v for k, v in COND.items() if k in r.index and str(r[k]) == "False"]
    return "; ".join(bad) if bad else "—"


def stage_tables(tab: pd.DataFrame) -> str:
    parts = []
    for h in (1, 5, 22):
        t = tab[tab["h"] == h].copy()
        t["не выполнено условие"] = [("— (безусловно [В])" if r["stage"] == "K1" else fails(r)) for _, r in t.iterrows()]
        t["accepted"] = t["accepted"].map({True: "да", False: "нет", "True": "да", "False": "нет"})
        t = t[["stage", "variant", "base", "Qb", "Qa", "delta", "better_years", "worst_pct", "ticker_better", "p1", "p_holm", "accepted", "не выполнено условие"]]
        parts.append(f"### h = {h}\n\n" + md(t, {"Qb": q4, "Qa": q4, "delta": d2, "worst_pct": d2, "p1": p4, "p_holm": p4, "better_years": i0, "ticker_better": i0}))
    return "\n\n".join(parts)


def pivot_d1(tab: pd.DataFrame, years: pd.DataFrame) -> str:
    """D1 dev по ступеням и h: Q и Δ против базы ступени (положительное — лучше)."""
    base = years[years["series"].isin(["K0", "B0"])].pivot(index="series", columns="h", values="D1")
    rows = [{"ступень": "—", "ряд": s, **{f"Q h={h}": q4(base.loc[s, h]) for h in (1, 5, 22)}, **{f"Δ h={h}": "—" for h in (1, 5, 22)}, "база": "—"} for s in ("K0", "B0")]
    for _, g in tab.groupby(["stage", "variant"], sort=False):
        g = g.set_index("h")
        rows.append({"ступень": g["stage"].iloc[0], "ряд": g["variant"].iloc[0], **{f"Q h={h}": q4(g.loc[h, "Qa"]) for h in (1, 5, 22)},
                     **{f"Δ h={h}": d2(g.loc[h, "delta"]) for h in (1, 5, 22)}, "база": g["base"].iloc[0]})
    return md(pd.DataFrame(rows))


def years_tables(y: pd.DataFrame) -> str:
    return "\n\n".join(f"### h = {h}\n\n" + md(y[y["h"] == h].drop(columns="h"), {c: q4 for c in ["D1"] + YEARS}) for h in (1, 5, 22))


def tickers_tables(t: pd.DataFrame) -> str:
    parts = []
    for h in (1, 5, 22):
        x = t[t["h"] == h].drop(columns="h").copy()
        x["B0 против К0, %"] = (1 - x["B0"] / x["K0"]) * 100
        x["K7a против B0, %"] = (1 - x["K7a"] / x["B0"]) * 100
        parts.append(f"### h = {h}\n\n" + md(x, {"K0": q4, "B0": q4, "K7a": q4, "FINAL2": q4, "B0 против К0, %": d2, "K7a против B0, %": d2}))
    return "\n\n".join(parts)


def controls_table(c: pd.DataFrame) -> str:
    c = c.copy()
    c["доля эффекта, воспроизведённая контролем"] = [(f"{r['delta_ctrl'] / r['delta_effect'] * 100:.0f} %" if r["delta_effect"] > 0 else "эффект ≤ 0") for _, r in c.iterrows()]
    return md(c.rename(columns={"delta_ctrl": "Δ контроля против B0, %", "delta_effect": "Δ варианта против B0, %"}), {"Δ контроля против B0, %": d2, "Δ варианта против B0, %": d2})


def compact(df: pd.DataFrame) -> str:
    return md(df, {"Qa": q4, "Qb": q4, "delta": d2, "worst_pct": d2, "p1": p4, "better_years": i0, "ticker_better": i0, "h": i0})


def k7_summary(d: pd.DataFrame) -> str:
    g = d.groupby("h")
    s = pd.DataFrame({"сумма наклонов RV, МНК": g["sum_slopes_rv_ols"].mean(), "сумма наклонов RV, QLIKE": g["sum_slopes_rv_qlike"].mean(),
                      "QLIKE на обучении, МНК": g["qlike_train_ols"].mean(), "QLIKE на обучении, QLIKE-оценка": g["qlike_train_qlike"].mean(),
                      "QLIKE на тесте, МНК": g["qlike_test_ols"].mean(), "QLIKE на тесте, QLIKE-оценка": g["qlike_test_qlike"].mean(),
                      "шагов, где QLIKE-оценка лучше на тесте": g.apply(lambda x: int((x["qlike_test_qlike"] < x["qlike_test_ols"]).sum()))}).reset_index()
    return md(s, {c: (i0 if c.startswith("шагов") or c == "h" else pc) for c in s.columns})


def build() -> str:
    tab, chain, ctrl, k1, k3 = rd("phaseA_stages"), rd("phaseB_chain"), rd("controls"), rd("k1_rule"), rd("k3_diag")
    k6, k6d, k7, yrs, yf, tk = rd("k6diag"), rd("k6_data"), rd("k7_diag"), rd("years"), rd("years_final"), rd("tickers")
    run1 = rd("phaseA_stages_run1_ew_defect")
    ch = json.loads((DOCS / "phaseA_chosen.json").read_text())
    ew1 = run1[run1["variant"].isin(["K4-EW2", "K4-EW4"])]
    # закрытый dev цикла 2: строки full цикла 2 (следующая волна) в отчёт не входят (№ 178 / 215)
    rows = [r for r in reestr.read() if r["team"] == "T1" and r["cycle"] == R.CYCLE and r["kind"] == "reg" and r["scope"] == "dev"]
    fin = {h: chain[(chain["h"] == h) & (chain["stage"] == "FINAL2")]["variant"].iloc[0] for h in (1, 5, 22)}
    c3a = k3[(k3["base"] == "B0") & (k3["alt"] == "C-K3a-PIT")].set_index("h")["delta"]
    c3c = k3[(k3["base"] == "B0") & (k3["alt"] == "D-K3c-B0")].set_index("h")["delta"]
    x0 = k6[k6["alt"] == "K6x0"].set_index("h")["delta"]
    return f"""# C2_DEV — T1-C2, HAR-J, цикл 2, scope dev (2017–2021), шкала О

**Своя ошибка (первой строкой).** Первый расчёт K4-EW над К5a шёл без весов: `t1.fit.fit('fe')` веса игнорирует (веса есть только в пуловой ветке), поэтому ряды `T1-C2-K4-EW2`, `T1-C2-K4-EW4` совпали с B0 (Δ = {d2(ew1['delta'].abs().max())} у обоих при трёх h; таблица первого прогона сохранена — `phaseA_stages_run1_ew_defect.csv`). Найдено до выводов по тому, что Δ равна нулю ровно. Исправлено (`c2_fit.fit_fe_weighted`); ряды пересчитаны под новыми id `T1-C2-K4-EW2w`, `T1-C2-K4-EW4w` (6 новых пар реестра); дефектные ряды остаются на диске и в реестре как есть (не перезаписаны, в таблицы не входят). Остальные 25 id первого расчёта новым кодом воспроизводятся побайтно (G14). Решения по К4 приняты на исправленных рядах; число K4-EW ни на что другое не влияет.

Статус: **разработка, до теста и независимой проверки; scope dev; данные ≥ 2022 не читались.** Карточка `C2_CARD.md` sha256 {R.CARD_SHA[:8]}…{R.CARD_SHA[-4:]} (в `note` каждой строки реестра цикла 2). Все таблицы сгенерированы `python3 -m models_v2.gl3v.t1c2.c2_report` из CSV этого каталога. Δ = (1 − Q_A/Q_B)·100 %, положительное — лучше; колонка `worst_pct` — «положительное = хуже» (как в цикле 1; −3,94 означает «лучше во все годы»). База цикла B0 = FINAL цикла 1 = К1 + К5a. Правило выбора разд. 4 карточки цикла 1 — без изменений.

## 0. Итог

| h | К1r | К7 (QLIKE) | К4 (окна с К5a) | К6 (скачки) | FINAL2 |
|---|---|---|---|---|---|
""" + "\n".join(f"| {h} | {ch[str(h)]['K1']} (безусловно) | {ch[str(h)]['K7'] or 'не принята'} | {ch[str(h)]['K4'] or 'не принята'} | {ch[str(h)]['K6'] or 'не принята'} | {fin[h]} → B0 (пусто = без изменений) |" for h in (1, 5, 22)) + f"""

Ни одна ступень цикла 2 не прошла правило: **FINAL2 = B0 = К1 + К5a на всех h.** К3 в FINAL не входит (вопрос А1 владельцу); диагностика — разд. 7.

## 1. D1 dev по ступеням и h (Q и Δ против базы ступени)

{pivot_d1(tab, yrs[["series", "h", "D1"]])}

Базы: К1r — К0; К7a, К4, К6 — B0. K1m, B0m, K6x0, K3-диагностики — разд. 4, 6, 7.

## 2. Ступени подробно (условия 1–6 разд. 4 карточки цикла 1)

{stage_tables(tab)}

Ступень К1r — безусловно ([В]); К7 — один вариант, DM без Холма (p_holm = p1); К4, К6 — Холм по числу вариантов. Колонка «не выполнено условие»: 1 размер Δ ≥ 0,5; 2 годы; 3 бумаги ≥ 11 из 17; 4 DM p ≤ 0,10 (с Холмом); 5 плато (К4); 6 контроль не воспроизводит ≥ 50 % эффекта. Путь 2 условия 2 — в `phaseA_stages.csv` (`path`).

## 3. Цепочка (фаза Б)

{md(chain.rename(columns={"series": "ряд"}), {"delta_vs_prev": d2, "worst_pct": d2, "p1": p4, "better_years": i0, "ticker_better": i0})}

## 4. Ступень К1: единое правило неполных окон (замечание T1-V № 2)

Правило R-К1 (одно): строки бумаги с неполным окном (первые 4 и 21 строки, все в 2014) — не в обучении и не в тесте; подстановок нет. K1m — окна `min_periods = 1`, все строки в обучении (диагностика, в цепочку не входит). Δ против К0:

{compact(k1)}

## 5. По годам (средний QLIKE; D1 = среднее пяти лет)

{years_tables(yrs)}

FINAL2 (= B0, пересчёт через цепочку) по годам:

{years_tables(yf)}

## 6. По бумагам (QLIKE, пул 2017–2021)

{tickers_tables(tk)}

## 7. Контроли и диагностики

### 7.1 Контроли ступеней (Δ против B0; контроль К7 — PIT-константа F из пула 2016; К4 — «устаревшее окно»; К6 — сдвиг блока скачков на 22 строки)

{controls_table(ctrl)}

### 7.2 К3 над B0 — диагностика (вне цепочки, вопрос А1)

{compact(k3)}

PIT-константа F из пула 2016 воспроизводит {c3a[1] / c3c[1] * 100:.0f} % / {c3a[5] / c3c[5] * 100:.0f} % / {c3a[22] / c3c[22] * 100:.0f} % эффекта К3c над B0 при h = 1 / 5 / 22: поправка сверх сдвига уровня информации не несёт (как в цикле 1).

### 7.3 К7a (QLIKE-оценка): почему хуже МНК вне выборки

{k7_summary(k7)}

Полная таблица по шагам — `k7_diag.csv` (там же максимальный ln F теста). Факт: QLIKE на обучении у QLIKE-оценки ниже, суммы наклонов RV-блока у неё выше, на тесте она лучше МНК+exp только в указанном числе шагов из пяти. Возможное объяснение `[Н]` (отдельно не проверялось): оценка условного среднего с экспонентой в потере чувствительна к тяжёлым хвостам RV и переносит их в наклоны. Это результат расчёта; ступень не принята правилом.

### 7.4 К6: причина «без эффекта»

Доля строк с J > 0 и доля значимых по BNS дней (по годам, dev-панель после заполнения медианой):

{md(k6d, {"n": i0, "доля J>0": pc, "доля значимых дней BNS": pc, "средняя J/RV": pc, "corr ln(J+ε), ln RV_t": pc})}

Δ простого HAR без блока скачков (K6x0) против B0: {d2(x0[1])} / {d2(x0[5])} / {d2(x0[22])} % при h = 1 / 5 / 22; блоки K6a, K6e, K6c, K6d — против B0:

{compact(k6)}

Причина по данным: панельный `jump` ненулевой у {k6d['доля J>0'].min() * 100:.0f}–{k6d['доля J>0'].max() * 100:.0f} % строк (по периодам таблицы выше) — это шум оценки BV (J = max(RV − (π/2)·bv_raw, 0)), а не редкие скачки; значимых по BNS дней {k6d['доля значимых дней BNS'].min() * 100:.0f}–{k6d['доля значимых дней BNS'].max() * 100:.0f} %; блок скачков в B0 не добавляет информации к RV: простой HAR (K6x0) не хуже B0 при h = 1 (Δ {d2(x0[1])} %) и лучше при h = 5, 22. Единственный вариант с заметным Δ — K6d (HAR-CJ в долях): но контроль К6d сдвигает только доли S, оставляя C = RV − J в регрессорах, и воспроизводит почти весь эффект (разд. 7.1), то есть выигрыш K6d даёт замена ln RV на ln C (непрерывная компонента), а не информация о скачках; по правилу условие 6 не выполнено.

## 8. Реестр

Пар (id, h) цикла 2 в `REESTR.csv` (`team = T1`, `cycle = 2`, `kind = reg`): {len(rows)}; id: {len({r['id'] for r in rows})} (карточка: ≤ 32 id, ≤ 96 пар). N всей программы здесь не приводится: он растёт от записей других команд (`mutations.md` № 178, 212 б); его даёт `reestr.n_program()`.

## 9. Отступления, решения, что не сделано

- ↺ K7b (WLS 1/RQ) не считался: RQ из M10 не сопоставим с панелью (`K6c_gate.csv` цикла 1); оценка по QLIKE закрывает требование «QLIKE или WLS».
- ↺ К4-Q/M/RQ/RM не считались (задание: окна в сочетании с К5a).
- ↺ К6c: условие запуска цикла 1 заменено на «доли s применяются к панельному RV + известный ответ на синтетике» (G7).
- ↺ Контроль К7 — PIT-константа (замечание T1-V), а не F = 1,25.
- ↺ Критерий проверки BNS на синтетике и допуск градиента QLIKE-оценщика (1e-8) изменены до расчёта реальных рядов (карточка, разд. 9).
- Исправление дефекта EW (первая строка отчёта).
- К3 в FINAL не включён (вопрос А1 владельцу); K1m показывает чувствительность К1 к соглашению о неполных окнах (разд. 4); выбор правила R-К1 сделан до счёта.
- Не сделано: full 2017–2025, тест, независимая проверка (следующая волна); Шепли (цепочка пуста — разложение вырождено).

**Требует решения:** (1) К3 (поправка уровня) в FINAL — класс A, вопрос А1; (2) К6d: контроль сдвигает только доли S, оставляя C — предложение на цикл 3: разделить К6d на «C вместо RV» и «+ доли S» отдельными ступенями (в цикле 2 правило не менялось); (3) цикл 2 не дал принятой ступени сверх B0 — решение о продолжении цикла 3 за дирижёром.
"""


def main(argv: list) -> int:
    text = build()
    if "--write" in argv:
        OUT.write_text(text)
        print("report: записан", OUT)
        return 0
    if "--check" in argv:
        ok = OUT.exists() and OUT.read_text() == text
        print("report:", "ok (файл = генератор)" if ok else "FAIL")
        return 0 if ok else 1
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
