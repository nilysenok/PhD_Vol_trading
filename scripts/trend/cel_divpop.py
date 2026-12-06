"""Т-005, Л31а (П18, пп. 2, 3, 5): поправка единиц дивиденда VTBR и перекрытия окон runA на разработке (≤ 30.12.2021) — `docs/plany/trend/cel/div_vtbr_popravka.md`. Строки реестра НЕ меняются и НЕ дозаписываются:
точки CA, CB, CC (64) пересчитываются на барах разработки и сравниваются со значениями реестра; решение о пересчёте — за дирижёром. Запуск: `python3 scripts/trend/cel_divpop.py` (бары ≥ 2022 не читаются).
Три счёта: реестр (до правок); V0 — код после правки п. 3 без множителя единиц (`UNIT_FIX` пуст, проверка правдоподобия снята: иначе VTBR не загрузится); V1 — код после обеих правок. Для точек без runA V0 обязан
воспроизвести реестр (проверка детерминизма счёта); для runA V0 − реестр = эффект перекрытия окон, V1 − V0 = эффект единиц VTBR."""
from __future__ import annotations

import io
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_cmd7 as C7  # noqa: E402
import cel_div as DIV  # noqa: E402
import cel_grid9 as G9  # noqa: E402
import cel_kal as KAL  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_run9 as R9  # noqa: E402

DOC = R.CEL / "div_vtbr_popravka.md"
CAND = ["S3-H1-N50-MN-L-f0+dm63a63top3wNu+dv", "S4-H4-p40-m3-L-f0+dm63a63top3wNu+dv", "S3-H1-N50-MN-L-f0+dm63a63top3wNu+dvs", "S4-H4-p40-m3-L-f0+dm63a63top3wNu+dvs",
        "S3-H1-N50-MN-L-f0+lm63top3wNu+exd", "S4-H4-p40-m3-L-f0+lm63top3wNu+exd"]
METRICS = ["sharpe", "ret_k", "expo", "tpy_k", "dd", "wr_t", "mera_k", "K_k"]
SHOW = ["sharpe", "ret_k", "mera_k"]
TOL = 5e-10


@contextmanager
def old_units():
    """Код без множителя единиц и без проверки правдоподобия (для разбора эффекта; на запись не влияет)."""
    keep = DIV.UNIT_FIX, DIV.check_events
    DIV.UNIT_FIX, DIV.check_events = {}, lambda mk, ev: None
    try:
        yield
    finally:
        DIV.UNIT_FIX, DIV.check_events = keep


def points():
    return [p for p in G9.krug9() if p.fam in ("CA", "CB", "CC")]


def group(p):
    return p.fam if p.fam != "CC" else p.r9


def compute(bundle, kr, df, pts):
    """Таблица реестра `df` с заменой строк точек `pts` на новый счёт; затем столбцы календарной шкалы (`cel_kal.kal_values`). Возвращает {метрика: {имя: значение}}."""
    new = df.copy()
    for p in pts:
        wc, wn = R9.wides9(bundle, p)
        r = {**R6.eval6(wc, wn, kr, p.strat), "dd_port": R4.port_dd(wc)}
        i = new.index[new["name"] == p.name][0]
        for c, v in r.items():
            if c in new.columns:
                new.at[i, c] = v
    new = pd.read_csv(io.StringIO(new.to_csv(index=False, float_format="%.10g")), float_precision="round_trip")          # как в файле реестра: 10 значащих цифр (так считает `cel_run9.add_kal9`)
    vals = KAL.kal_values(new, KAL.dev_factor())
    return {**{m: dict(zip(new["name"], new[m])) for m in ("sharpe", "expo", "dd", "wr_t")}, **vals}


def reestr_values(df):
    return {m: dict(zip(df["name"], df[m])) for m in METRICS}


def delta(a, b, names):
    """{имя: {метрика: b − a}} по именам."""
    return {n: {m: float(b[m][n]) - float(a[m][n]) for m in METRICS} for n in names}


def changed(d):
    return [n for n, x in d.items() if any(abs(v) > TOL for v in x.values())]


def summarize(d, pts):
    """По группам точек (dv, dvs, exd, runA, runB): [группа, точек, изменилось, макс |Δ Шарп|, макс |Δ доходность|, макс |Δ mera_k|, макс |Δ K_k|]."""
    out = []
    for g in dict.fromkeys(group(p) for p in pts):
        names = [p.name for p in pts if group(p) == g]
        ch = [n for n in names if n in set(changed(d))]
        mx = {m: max((abs(d[n][m]) for n in names), default=0.0) for m in ("sharpe", "ret_k", "mera_k", "K_k")}
        out.append([g, len(names), len(ch), mx["sharpe"], mx["ret_k"], mx["mera_k"], mx["K_k"]])
    return out


def md_table(head, rows, fmt="{:.4f}"):
    f = lambda x: fmt.format(x) if isinstance(x, (float, np.floating)) else str(x)  # noqa: E731
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(f(x) for x in r) + " |" for r in rows]


def overlap_events(bundle):
    """Выплаты runA, у которых закрытие последнего дня с дивидендом захвачено окном другой выплаты той же бумаги (объявление раньше, отсечка позже): число по бумагам."""
    out = {}
    for t, e in bundle.ev.items():
        e = e[(e["godna"] == 1) & e["announce"].notna()].reset_index(drop=True)
        n = sum(1 for i in range(len(e)) for j in range(len(e)) if i != j and e["announce"][j] < e["cum"][i] <= e["cum"][j])
        if n:
            out[t] = n
    return out


# Пересборка `vorota_k.csv` командой `--kal-vorota` (п. 4): прежние и новые значения ячеек (открытие, период 2026, столбец, было → стало); других ячеек файл не менял (снято с вывода команды).
K_CHANGES = [(1, "S4_ntr", "0.823529411765", "0.941176470588"), (2, "S4_ntr", "0.823529411765", "0.941176470588"), (5, "S3_ntr", "1.5", "1.75"), (8, "S3_ntr", "1.66666666667", "2"),
             (10, "S3_ntr", "1.66666666667", "2"), (11, "S3_ntr", "1.66666666667", "2"), (12, "S3_ntr", "2", "2.33333333333"), (13, "S3_ntr", "1", "1.5"), (14, "S3_ntr", "1.5", "2"),
             (15, "S3_ntr", "1.33333333333", "1.66666666667"), (16, "S3_ntr", "1", "1.5"), (18, "S3_ntr", "1", "1.5"), (19, "S3_ntr", "1", "1.5"), (20, "S3_ntr", "0.666666666667", "1.33333333333"),
             (21, "S3_ntr", "1.66666666667", "2"), (22, "S3_ntr", "1.33333333333", "1.66666666667"), (25, "S3_ntr", "1", "1.5"), (25, "S4_ntr", "1.5", "2")]


def section4():
    rows = [[n, "2026", c, a, b] for n, c, a, b in K_CHANGES]
    return ["## 4. Сделки в строках периодов `vorota_k.csv` (п. 4)", "",
            "`cel_kal.stats_kal` брал входы окна как `E[1:]` — терялся вход в первый день окна. Теперь первый день не считается входом только если он первый день ряда бумаги (как в основном показателе: `cel_metr.ticker_rows`, "
            "`E[1:]`); у окна внутри ряда (2026) вход первого дня окна считается. Периоды 2022–2026 и 2022–2025 начинаются с первого дня ряда — не изменились; `tpy_k` 2026 пуст (не в год). "
            f"`cel.py --kal-vorota` пересобрал файл из сохранённых рядов: изменилось {len(K_CHANGES)} ячеек `ntr` в {len({n for n, *_ in K_CHANGES})} строках периода 2026 (других столбцов и строк нет):", ""] \
        + md_table(["открытие", "период", "столбец", "было", "стало"], rows) + [""]


def build(old, v0, v1, pts, cand_names, overlaps):
    """Текст документа по трём счётам (словари метрик по именам)."""
    names = [p.name for p in pts]
    run_a = [p.name for p in pts if group(p) == "runA"]
    d1, d_ov, d_un = delta(old, v1, names), delta(old, v0, run_a), delta(v0, v1, run_a)
    det = changed(delta(old, v0, [n for n in names if n not in run_a]))
    same = [n for n in names if n not in set(changed(d1))]
    lines = ["# Поправки П18 (Л31а): единицы дивиденда VTBR, перекрытие окон runA, граница T+1", "",
             "Разработка ≤ 30.12.2021 (бары и строки свода позже не читались). Строки `reestr.csv` НЕ менялись и НЕ дозаписывались — решение о пересчёте за дирижёром. Сравнение: значения реестра (до правок) и пересчёт кодом после правок "
             "(`python3 scripts/trend/cel_divpop.py`). Проверка множителя единиц и правдоподобия на строках свода после 30.12.2021 недоступна (данные ворот не читались) — только тестом на синтетике.", "",
             "## 1. VTBR: единицы дивиденда (п. 2)", "",
             "Свод даёт размер дивиденда VTBR в единицах до обратного сплита 5000:1 (15.07.2024, `data/corporate_actions.csv`, `provider_adjusted`), цены ряда — после (цены 2022 года ~100 руб.). До правки доходность выплаты "
             "0,0003 % вместо 1,3–6 %. Множитель 5000 — для выплат с датой реестра раньше 15.07.2024 (`cel_div.UNIT_FIX`); в разработке это шесть выплат VTBR 2015–2020. Проверка при загрузке: дивиденд / закрытие накануне "
             "0,05 % … 40 % (на разработке проходит).", "", "### Шесть точек-кандидатов: реестр → пересчёт", ""]
    rows = [[n, *[f"{float(old[m][n]):.4f} → {float(v1[m][n]):.4f}" for m in SHOW]] for n in cand_names]
    nch = len([n for n in cand_names if n in set(changed(d1))])
    lines += md_table(["точка", "Шарп", "доходность %/г (ret_k)", "мера mera_k"], rows) + ["", f"Изменилось числа у {nch} из {len(cand_names)} (сравниваются {len(METRICS)} показателей: " + ", ".join(METRICS)
                                                                                           + "; значения как в файле реестра, 10 значащих цифр).", "",
              "### Сколько из 64 точек CA, CB, CC меняется (реестр → после обеих правок)", ""]
    lines += md_table(["группа", "точек", "изменилось", "макс |Δ Шарп|", "макс |Δ ret_k| п.п.", "макс |Δ mera_k|", "макс |Δ K_k|"], summarize(d1, pts))
    lines += ["", f"Всего изменилось {len(changed(d1))} из {len(names)}. Столбцы: Шарп — `sharpe`, ret_k — доходность в год на календарной шкале, mera_k — мера на ней; Δ — пересчёт минус реестр. "
              f"Без изменений ({len(same)}): " + (", ".join(f"`{n}`" for n in same) or "—") + ".", "", "Детерминизм: точки без runA на коде без множителя воспроизводят реестр — " + ("да, все." if not det else f"НЕТ: {det[:3]}…"), "",
              "## 2. runA при перекрытии окон (п. 3)", "",
              "У `runA` окно выплаты — от первой сессии после объявления до закрытия последнего дня с дивидендом (выход по закрытию). Если объявление следующей выплаты раньше этого дня, окно соседней выплаты захватывало бар на закрытии "
              "и дивиденд зачислялся (пример проверяющего: 0,077 из 5,42). Теперь закрытие последнего дня с дивидендом каждой выплаты — вне позиции при любом числе окон (`cel_div.event_masks`). "
              "Затронуто выплат (бумага: число): " + (", ".join(f"{t}: {n}" for t, n in overlaps.items()) or "нет") + ".", ""]
    lines += md_table(["точка runA", "эффект перекрытия: Δ Шарп", "Δ ret_k", "Δ mera_k", "эффект единиц VTBR: Δ Шарп", "Δ ret_k", "Δ mera_k"],
                      [[n, d_ov[n]["sharpe"], d_ov[n]["ret_k"], d_ov[n]["mera_k"], d_un[n]["sharpe"], d_un[n]["ret_k"], d_un[n]["mera_k"]] for n in run_a], "{:+.4f}")
    lines += ["", f"Из {len(run_a)} точек runA меняются от перекрытия: {len(changed(d_ov))}.", "",
              "## 3. Граница T+1 (п. 5)", "",
              "`cel_div.last_cum`: реестр ровно 2023-07-31 получает лаг T+1 (`rec >= T1_FROM`), так же в правиле проекта (`fastbt/dividendy.py`: `rec >= T1_OT`). Не менялось; на разработке (≤ 2021) не действует.", ""]
    return "\n".join(lines + section4())


def main():
    mk, kr = C7.market7()
    df, pts = R.read_reestr(last_krug=9), points()
    with old_units():
        b0 = R9.Bundle(mk)
    b1 = R9.Bundle(mk)
    old = reestr_values(df)
    v0, v1 = compute(b0, kr, df, pts), compute(b1, kr, df, pts)
    DOC.write_text(build(old, v0, v1, pts, CAND, overlap_events(b1)), encoding="utf-8")
    print(f"{DOC.name}: {len(pts)} точек, изменилось {len(changed(delta(old, v1, [p.name for p in pts])))}")


if __name__ == "__main__":
    main()
