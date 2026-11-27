"""T1 упрощение h = 5 (U5): генератор отчёта U5_REPORT.md из таблиц. python3 -m models_v2.gl3v.t1c4.u5_report --write | --check
--check ничего не пишет: пересобирает таблицы из рядов и текст из таблиц, сверяет с файлами; сверка воспроизведения с KAL_FULL.csv (≤ 1e-9); реестр цикла U5 (карточка, порядок, 1 пара).
Все числа берутся из таблиц, в текст не вписаны."""
from __future__ import annotations

import hashlib
import json
import sys

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t1c4 import u5_engine as E, u5_run, u5_tables as T

D = T.DOCS
c = lambda x, d=2, s=False: (f"{x:+.{d}f}" if s else f"{x:.{d}f}").replace(".", ",")
md = lambda df: "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)] + ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)])
pv = lambda x: "—" if pd.isna(x) else c(x, 4)


def text() -> str:  # xtask: длинная — линейная сборка разделов отчёта из таблиц
    t = pd.read_csv(D / "u5_variants.csv").set_index("key")
    dec = json.loads((D / "u5_decision.json").read_text())
    rb, yr = pd.read_csv(D / "u5_robust.csv"), pd.read_csv(D / "u5_years.csv")
    pr, sm, rc = dec["precise"], dec["simple"], dec["recommended"]
    name = lambda k: t.loc[k, "label"]
    rows = pd.DataFrame([{"версия": lab, "вариант": name(k), "параметры": int(t.loc[k, "params"]), "М17 full": c(t.loc[k, "M17_full_KL1"], 4), "к точной, % (+ лучше)": c(t.loc[k, "vs_precise_full_pct"], 2, True),
                          "М17 dev": c(t.loc[k, "M17_dev_KL1"], 4)} for lab, k in (("наиболее точная", pr), ("наиболее простая, достигающая цели (правило (10))", sm), ("рекомендованная", rc))])
    full = pd.DataFrame([{"вариант": r.label, "ряд full": next(v.full for v in T.VARS if v.key == k), "параметры": int(r.params), "входные ряды": int(r.inputs), "М17 full без КЛ": c(r.M17_full_raw, 4),
                          "М17 full + КЛ1": c(r.M17_full_KL1, 4), "≤ цели": "да" if r.M17_full_KL1 <= T.GOAL else "нет", "D1 full + КЛ1": c(r.D1_full_KL1, 4), "М17 dev + КЛ1": c(r.M17_dev_KL1, 4),
                          "p DM dev (точная лучше)": pv(r.p1_dev_precise_better), "p DM full (точная лучше)": pv(r.p1_full_precise_better)} for k, r in t.iterrows()])
    chk = pd.DataFrame([{"кандидат": name(k), "М17 full ≤ цели": "да" if v["ok_goal"] else "нет", "dev: p ≥ 0,05": "да" if v["ok_dev"] else "нет"} for k, v in dec["checks"].items()])
    rbt = pd.DataFrame({"вариант": [name(k) for k in rb["key"]], "М17 full": rb["m17"].map(lambda v: c(v, 4)), "медиана бумаг": rb["median"].map(lambda v: c(v, 4)),
                        "худшая бумага": [f"{c(a, 4)} ({b})" for a, b in zip(rb["max"], rb["max_ticker"])], "LOTO, размах": rb["loto_range"].map(lambda v: c(v, 4)),
                        "без 2020": rb["crisis без 2020"].map(lambda v: c(v, 4)), "без 2022": rb["crisis без 2022"].map(lambda v: c(v, 4)), "только 2020": rb["crisis только 2020"].map(lambda v: c(v, 4)),
                        "только 2022": rb["crisis только 2022"].map(lambda v: c(v, 4)),
                        "бумаг: лучше / хуже / равно точной": [("—" if pd.isna(a) else f"{int(a)} / {int(b)} / {int(e)}") for a, b, e in zip(rb["n_impr"], rb["n_worse"], rb["n_eq"])]})
    o = ["# U5_REPORT — упрощение HAR-J h = 5 по правилу (10): FINAL, K6x0, HAR-C с калибровкой КЛ1", "",
         f"Статус: **исследовательский результат**, full 2017–2025 (не подтверждение); кандидаты и правило объявлены до счёта (`U5_CARD.md`, sha256 `{u5_run.R.card_sha(u5_run.CYC)[:8]}…` в `note` реестра); новый ряд `T1-U5-K6x0` — единственная регистрация (цикл `U5`). "
         "Калибровка — только КЛ1 через `kal.pit.factor` (толкование (30)); некалиброванные числа — отдельным столбцом. Независимая проверка не проводилась.", "",
         "## 1. Три версии h = 5 (М17 full с КЛ1, цель ≤ " + c(T.GOAL, 3) + ")", "", md(rows), "",
         f"Простая по правилу (10) — **{name(sm)}**: " + ("кандидатов проще точной, прошедших условия, нет." if sm == pr else "проходит условия.") +
         f" Рекомендованная — **{name(rc)}** (М17 простой / точной = {c(dec['ratio'], 4)}, граница {c(T.MAX_WORSE, 2)}).", "",
         "## 2. Все варианты и сверка с правилом", "", md(full), "",
         "Проверка кандидатов, строго проще точной по (число параметров, число входных рядов):", "", md(chk), "",
         "«HAR-J FINAL + КЛ1» — это сама HAR-J с калибровкой (толкование (30)): она достигает цели, и требование «не объявлять HAR-J достигшей цели результатом другой спецификации» выполнено (Ж-313 п. 3). "
         "HAR-C остаётся отдельной строкой «модификация HAR-J» (в проекте C = min(RV, BV) — HAR на BV без J-членов).", "",
         "## 3. Устойчивость full с КЛ1 (`m17.robust`)", "", md(rbt), "", "М17 по годам (с КЛ1):", "", md(yr.assign(**{k: yr[k].map(lambda v: c(v, 3)) for k in yr.columns if k != "year"})), "",
         "## 4. Сверки", "", f"- М17 full FINAL + КЛ1 и HAR-C + КЛ1 против `KAL/KAL_FULL.csv`: |разность| {dec['gate_kal_abs_diff']['FINAL']:.1e} и {dec['gate_kal_abs_diff']['HARC']:.1e} (допуск 1e-9).",
         "- Число параметров: столбцы признаков + 17 свободных членов бумаг (как `upr`).", "", "## 5. Что не сделано", "", "Независимая проверка; h = 1 и 22 (другие листы); правка рядов и кода циклов 1–3B."]
    return "\n".join(o) + "\n"


def check() -> list:
    bad = []
    for name, want in T.build().items():
        if (D / name).read_text() != want:
            bad.append(f"{name}: не совпадает с пересборкой из рядов")
    g = json.loads((D / "u5_decision.json").read_text())["gate_kal_abs_diff"]
    if max(g.values()) > 1e-9:
        bad.append("воспроизведение расходится с KAL_FULL.csv")
    rows = [r for r in reestr.read() if r["team"] == "T1" and r["cycle"] == E.CYCLE]
    card = hashlib.sha256(u5_run.CARD.read_bytes()).hexdigest()[:8]
    regs = [r for r in rows if r["kind"] == "reg"]
    if any(f"card={card}" not in r["note"] for r in regs) or len({(r["id"], r["h"]) for r in regs}) != 1:
        bad.append("реестр цикла U5: карточка в note или число пар (ожидалась 1)")
    order = {r["kind"] + r["id"] + r["h"]: i for i, r in enumerate(rows)}
    if any(order[f"reg{r['id']}{r['h']}"] > order[f"res{r['id']}{r['h']}"] for r in rows if r["kind"] == "res"):
        bad.append("результат записан раньше регистрации")
    if (D / "U5_REPORT.md").read_text() != text():
        bad.append("U5_REPORT.md не совпадает с текстом из таблиц")
    return bad


def main(argv: list) -> int:
    if argv not in (["--write"], ["--check"]):
        print("флаги: --write | --check")
        return 2
    if argv == ["--write"]:
        T.write()
        (D / "U5_REPORT.md").write_text(text())
        return 0
    bad = check()
    print("\n".join(bad) if bad else "U5 --check: ок")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
