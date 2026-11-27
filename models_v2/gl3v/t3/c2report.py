"""T3, цикл 2: отчёт C2/C2_DEV.md из реестра, decisions_h*.jsonl, F2_h*_table.json и рядов (все числа — оттуда, не из текста).

Запуск: OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.t3.c2report [--write | --check]. Без флага печатает. `--check` ничего не пишет.
Ручной текст (CHECKPOINT, ↺, не сделано) — файл C2/C2_DEV_NOTES.md, вставляется в конец как есть.
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.t3 import c2dart, c2r6, eng, post

DOC, OUT, Y = c2dart.DOC, eng.OUT, list(post.YEARS)
MD = DOC / "C2_DEV.md"
NOTES = DOC / "C2_DEV_NOTES.md"
HS = (22, 5, 1)
NAMES = ("F2", "F1", "S1a", "S0", "C1c1", "C1c2", "C1b", "DB")


def md(df: pd.DataFrame, first: str = "") -> str:
    f = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)  # noqa: E731
    rows = ["| " + " | ".join([first] + [str(c) for c in df.columns]) + " |", "|" + "---|" * (len(df.columns) + 1)]
    return "\n".join(rows + ["| " + " | ".join([str(i)] + [f(v) for v in r]) + " |" for i, r in zip(df.index, df.to_numpy())])


def decisions(h) -> list:
    return [json.loads(s) for s in (DOC / f"decisions_h{h}.jsonl").read_text().splitlines()]


def stage_table(h) -> str:
    rows = [(x["stage"], x["cfg"], x["rule"], x["D1_base"], x["D1_cand"], round(x["gain_pct"], 2), x["years_better"], round(x["worst_year_pct"], 1),
             x["tickers_better"], round(x["dm_nw_p1"], 3), x["seeds_all_better"], x["verdict"]) for x in decisions(h) if "D1_base" in x]
    df = pd.DataFrame(rows, columns=["ступень", "кандидат", "правило", "D1 база", "D1 канд.", "эффект %", "лет лучше", "худший год %", "бумаг", "NW p1", "seeds", "решение"])
    return md(df.set_index("ступень"), "ступень")


def n_selected(h) -> str:
    out = []
    for cfg in ("B1", "B2"):
        for s in (42, 43, 44):
            p = OUT / f"T3c2.{cfg}.h{h}.s{s}.json"
            if p.exists():
                out.append(f"{cfg} s{s}: {json.loads(p.read_text())['n_selected']}")
    return "; ".join(out) or "нет"


def r6_rows(t: dict) -> str:
    r = t["R6"]
    ok = lambda b: "да" if b else "НЕТ"  # noqa: E731
    items = [("лучше S1a: лет ≥ 3 и бумаг ≥ 10", r["better_than_S1a_years"], r["better_than_S1a_tickers"], r["better_than_S1a_years"] >= 3 and r["better_than_S1a_tickers"] >= 10),
             ("лучше S0: лет ≥ 3 и бумаг ≥ 10", r["better_than_S0_years"], r["better_than_S0_tickers"], r["better_than_S0_years"] >= 3 and r["better_than_S0_tickers"] >= 10),
             ("D1 без 2020 не хуже S1a", round(r["D1_no2020_F2"], 4), round(r["D1_no2020_S1a"], 4), r["D1_no2020_F2"] <= r["D1_no2020_S1a"]),
             ("плато: худший сосед ≤ +1 %", round(r["plateau_worst_pct"], 2), r["plateau_n"], r["plateau_worst_pct"] <= 1.0),
             ("размах D1 по тройкам зёрен ≤ 1 %", round(r["seed_range_pct"], 2), len(r["seed_triples_D1"]), r["seed_range_pct"] <= 1.0),
             ("лучше к1 (C1.c2) на ≥ 20 %", round(r["C1c2_gain_pct"], 2), "", r["C1c2_gain_pct"] >= 20),
             ("к2: p ≤ 0,05", r["C2_p"], r["C2_n"], r["C2_p"] is not None and r["C2_p"] <= 0.05)]
    body = "\n".join(f"| {a} | {b} | {c} | {ok(d)} |" for a, b, c, d in items)
    allok = all(d for *_, d in items)
    return "| пункт R6 | значение | второе значение | выполнено |\n|---|---|---|---|\n" + body + f"\n\n**R6 по всем пунктам: {'ПРОЙДЕНА' if allok else 'НЕ пройдена'}.**"


def section(h) -> str:
    ch, _, L = c2r6.build(h)
    t = json.loads((DOC / f"F2_h{h}_table.json").read_text())
    names = [n for n in NAMES if n in L.columns]
    by = pd.DataFrame(t["by_year"]).T.round(4)
    by["D1"] = pd.Series(t["D1"])
    bt = evalq.by_ticker(L, names, Y)
    infl = L.groupby("date")["F2"].sum().nlargest(22).index
    d22 = evalq.d1(L[~L["date"].isin(infl)], ["F2", "F1", "S0", "S1a"], years=Y)
    ds = pd.DataFrame({"D1": pd.Series(t["D1"]), "D2": pd.Series(t["D2"])}).round(4)
    gain = {k: round(t[k], 2) for k in ("gain_vs_F1_pct", "gain_vs_S1a_pct", "gain_vs_S0_pct")}
    return "\n\n".join([
        f"## h = {h}\n\nЦепочка (M1, Y1, RG, B): {t['chain']}; ветка итога F2: {t['branch']}.",
        "### Ступени (решение — по цепочке против предыдущей принятой)", stage_table(h),
        f"Выбранное n у dart-ступеней: {n_selected(h)}.",
        "### D1/D2 итога F2 и контролей (общие ключи; < — лучше)", md(ds, "ряд"),
        f"Эффект F2 (%, + — F2 лучше): против F1 цикла 1 {gain['gain_vs_F1_pct']}, против S1a {gain['gain_vs_S1a_pct']}, против S0 {gain['gain_vs_S0_pct']}. "
        f"NW p1 (F2 против): {json.dumps({k: round(v, 3) for k, v in t['dm_nw_p1_vs'].items()})}.",
        "### По годам (QLIKE)", md(by, "ряд"),
        "### По бумагам (D1)", md(bt.round(4).sort_index(), "бумага"),
        f"R9: D1 без 22 самых дорогих для F2 дат — {json.dumps({k: round(float(v), 4) for k, v in d22.items()})}; "
        f"доля бумага-лет с медианой RV/F вне [0,5; 2] — {round(t['scale_share_outside_0.5_2'], 3)}.",
        "### R6 итога F2", r6_rows(t)])


def summary() -> str:
    rows = {}
    for h in HS:
        t = json.loads((DOC / f"F2_h{h}_table.json").read_text())
        rows[h] = {"F2 (цикл 2)": t["D1"]["F2"], "F1 (цикл 1)": t["D1"]["F1"], "S0": t["D1"]["S0"], "S1a": t["D1"]["S1a"], "C1": t["D1"]["C1c1"],
                   "F2 vs F1 %": round(t["gain_vs_F1_pct"], 2), "цепочка": ", ".join(str(c) for c in t["chain"] if c)}
    return md(pd.DataFrame(rows).T.rename_axis("h"), "h")


def registry() -> str:
    # закрытый dev цикла 2: full цикла 2 (`T3c2.FULL…`) и следующие циклы в отчёт не входят (№ 178 / 215)
    rows = [r for r in reestr.read() if r["id"].startswith("T3c2.") and r["team"] == "T3" and r["cycle"] == "2" and r["scope"] == "dev"]
    reg = [r for r in rows if r["kind"] == "reg"]
    done = {(r["id"], r["h"]) for r in rows if r["kind"] == "res"}
    return f"Реестр T3c2: reg {len(reg)}, res {len(done)}, reg без res {sum(1 for r in reg if (r['id'], r['h']) not in done)}."


def build() -> str:
    notes = NOTES.read_text() if NOTES.exists() else ""
    return "\n\n".join(["# C2_DEV — T3 (LightGBM), цикл 2, dev 2017–2021 (исследовательский результат, «потолок»; автор T3, kodir)",
                        "Числа собраны `c2report.py` из рядов, реестра и `F2_h*_table.json`; D1 — среднее 5 годовых QLIKE на общих ключах; ниже — лучше.",
                        "## Сводка: D1 dev по h, цикл 2 против цикла 1", summary(), registry()] + [section(h) for h in HS] + [notes])


if __name__ == "__main__":
    txt = build()
    if "--write" in sys.argv:
        MD.write_text(txt)
    elif "--check" in sys.argv:
        same = MD.exists() and MD.read_text() == txt
        print("report: OK" if same else "report: РАСХОЖДЕНИЕ")
        sys.exit(0 if same else 1)
    else:
        print(txt)
