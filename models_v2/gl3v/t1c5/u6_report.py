"""T1 упрощение h = 1 (U6): генератор отчёта U6_REPORT.md из таблиц. python3 -m models_v2.gl3v.t1c5.u6_report --write | --check
--check ничего не пишет: пересобирает таблицы из рядов и текст из таблиц, сверяет с файлами; сверка воспроизведения с KAL (≤ 1e-9); реестр: у кандидатов full регистрация раньше результата.
Все числа берутся из таблиц, в текст не вписаны."""
from __future__ import annotations

import hashlib
import json
import sys

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t1c5 import u6_tables as T

D = T.DOCS
CARD = D / "U6_CARD.md"
c = lambda x, d=2, s=False: (f"{x:+.{d}f}" if s else f"{x:.{d}f}").replace(".", ",")
md = lambda df: "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)] + ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)])
pv = lambda x: "—" if pd.isna(x) else c(x, 4)


def text() -> str:  # xtask: длинная — линейная сборка разделов отчёта из таблиц
    t = pd.read_csv(D / "u6_variants.csv").set_index("key")
    dec, rb = json.loads((D / "u6_decision.json").read_text()), pd.read_csv(D / "u6_robust.csv")
    pr, sm, rc = dec["precise"], dec["simple"], dec["recommended"]
    name = lambda k: t.loc[k, "label"] + " + " + dec["kl"]
    rows = pd.DataFrame([{"версия": lab, "вариант": name(k), "параметры": int(t.loc[k, "params"]), "М17 full": c(t.loc[k, "M17_full_KL"], 4), "к точной, % (+ лучше)": c(t.loc[k, "vs_precise_full_pct"], 2, True),
                          "М17 dev": c(t.loc[k, "M17_dev_KL"], 4)} for lab, k in (("наиболее точная", pr), ("наиболее простая, достигающая цели (правило (10))", sm), ("рекомендованная", rc))])
    full = pd.DataFrame([{"вариант": name(k), "параметры": int(r.params), "входные ряды": int(r.inputs), "М17 full без КЛ": c(r.M17_full_raw, 4), "М17 full + КЛ": c(r.M17_full_KL, 4),
                          "≤ цели": "да" if r.M17_full_KL <= T.GOAL else "нет", "D1 full + КЛ": c(r.D1_full_KL, 4), "М17 dev + КЛ": c(r.M17_dev_KL, 4),
                          "p DM dev (точная лучше)": pv(r.p1_dev_precise_better), "p DM full (точная лучше)": pv(r.p1_full_precise_better)} for k, r in t.iterrows()])
    chk = pd.DataFrame([{"кандидат": name(k), "М17 full ≤ цели": "да" if v["ok_goal"] else "нет", "dev: p ≥ 0,05": "да" if v["ok_dev"] else "нет"} for k, v in dec["checks"].items()])
    rbt = pd.DataFrame({"вариант": [name(k) for k in rb["key"]], "М17 full": rb["m17"].map(lambda v: c(v, 4)), "медиана бумаг": rb["median"].map(lambda v: c(v, 4)),
                        "худшая бумага": [f"{c(a, 4)} ({b})" for a, b in zip(rb["max"], rb["max_ticker"])], "LOTO, размах": rb["loto_range"].map(lambda v: c(v, 4)),
                        "без 2020": rb["crisis без 2020"].map(lambda v: c(v, 4)), "без 2022": rb["crisis без 2022"].map(lambda v: c(v, 4)), "только 2020": rb["crisis только 2020"].map(lambda v: c(v, 4)),
                        "только 2022": rb["crisis только 2022"].map(lambda v: c(v, 4)),
                        "бумаг: лучше / хуже / равно точной": [("—" if pd.isna(a) else f"{int(a)} / {int(b)} / {int(e)}") for a, b, e in zip(rb["n_impr"], rb["n_worse"], rb["n_eq"])]})
    o = [f"# U6_REPORT — упрощение HAR-J h = 1 по правилу (10): FINAL и K6x0 с калибровкой {dec['kl']}", "",
         f"Статус: **исследовательский результат**, full 2017–2025 (потолок, не подтверждение); кандидаты и правило объявлены в `U6_CARD.md` (sha256 `{hashlib.sha256(CARD.read_bytes()).hexdigest()[:8]}…`); новых рядов нет. "
         f"Калибровка — только `kal.pit.factor`, вариант {dec['kl']} (выбор dev, `KAL_OSN.csv`, толкование (30)); некалиброванные числа — отдельным столбцом. Независимая проверка не проводилась.", "",
         "## 1. Три версии h = 1 (М17 full с калибровкой, цель ≤ " + c(T.GOAL, 3) + ")", "", md(rows), "",
         f"Простая по правилу (10) — **{name(sm)}**: " + ("кандидатов проще точной, прошедших условия, нет." if sm == pr else "проходит цель и dev-условие.") +
         f" Рекомендованная — **{name(rc)}** (М17 простой / точной = {c(dec['ratio'], 4)}, граница {c(T.MAX_WORSE, 2)}).", "",
         "## 2. Все варианты и сверка с правилом", "", md(full), "", "Проверка кандидатов, строго проще точной по (число параметров, число входных рядов):", "", md(chk), "",
         "«HAR-J FINAL + КЛ» — это сама HAR-J с калибровкой (толкование (30)). HAR-C на h = 1 не считалась.", "",
         "## 3. Устойчивость full с калибровкой (`m17.robust`)", "", md(rbt), "",
         "## 4. Сверки", "", f"- М17 full FINAL + КЛ против `KAL_OSN.csv`: |разность| {dec['gate_kal_abs_diff']['FINAL']:.1e} (допуск 1e-9).",
         "- Число параметров: столбцы признаков + 17 свободных членов бумаг (как `upr`).", "", "## 5. Что не сделано", "", "Независимая проверка; правка рядов и кода прежних циклов; HAR-C на h = 1."]
    return "\n".join(o) + "\n"


def check() -> list:
    bad = []
    for name, want in T.build().items():
        if (D / name).read_text() != want:
            bad.append(f"{name}: не совпадает с пересборкой из рядов")
    if json.loads((D / "u6_decision.json").read_text())["gate_kal_abs_diff"]["FINAL"] > 1e-9:
        bad.append("воспроизведение расходится с KAL_OSN.csv")
    rows = [r for r in reestr.read() if r["team"] == "T1" and r["id"] in ("T1U.K6x0", "T1-FULL-FINAL") and r["h"] == str(T.H) and r["scope"] == "full"]
    pos = {(r["kind"], r["id"]): i for i, r in enumerate(rows)}
    if any(("res", i) in pos and pos[("reg", i)] > pos[("res", i)] for i in ("T1U.K6x0", "T1-FULL-FINAL") if ("reg", i) in pos) or not any(k == "reg" for k, _ in pos):
        bad.append("реестр: нет регистрации кандидатов full h = 1 или результат раньше регистрации")
    if (D / "U6_REPORT.md").read_text() != text():
        bad.append("U6_REPORT.md не совпадает с текстом из таблиц")
    return bad


def main(argv: list) -> int:
    if argv not in (["--write"], ["--check"]):
        print("флаги: --write | --check")
        return 2
    if argv == ["--write"]:
        T.write()
        (D / "U6_REPORT.md").write_text(text())
        return 0
    bad = check()
    print("\n".join(bad) if bad else "U6 --check: ок")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
