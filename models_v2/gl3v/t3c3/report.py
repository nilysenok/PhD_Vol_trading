"""T3, цикл 3, h = 22: отчёты C3_DEV.md и C3_FULL.md из рядов (генератор). Числа вписываются только из рядов и реестра.

python3 -W ignore -m models_v2.gl3v.t3c3.report --write dev|full | --check dev|full   (--check ничего не пишет; неизвестный флаг — rc 2 без записи)
Счётчики реестра — только строки T3c3.* своей области (dev / full), не N программы (класс № 215).
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from models_v2.gl3v.common import evalq, m17, m17_table, reestr, stats
from models_v2.gl3v.t3 import post
from models_v2.gl3v.t3c3 import fit

S = fit.SEEDS
DEV_Y, FULL_Y = tuple(range(2017, 2022)), tuple(range(2017, 2026))
TOL = 1e-9


def _rd(name):
    return pd.read_parquet(fit.OUT / f"{name}.parquet")


def _mean(L, pre):
    return L[[f"{pre}{s}" for s in S]].mean(axis=1)


def load_dev():
    fr = {f"NOES{s}": _rd(f"T3c3.NOES.h22.s{s}") for s in S} | {f"M1{s}": _rd(f"T3c2.M1.h22.s{s}") for s in S}
    fr |= {"F3": _rd("T3c3.F3.h22.s0"), "F2": _rd("T3c2.F2.h22.s0"), "S0": _rd("T3.S0.h22.s42"), "C1": _rd("T3c2.C1.c2.h22.s0")}
    L = evalq.align(fr)
    L["NOES"], L["M1"] = _mean(L, "NOES"), _mean(L, "M1")
    return L, fr


def load_full():
    fr = {f"NOES{s}": _rd(f"T3c3.NOES.full.h22.s{s}") for s in S} | {f"BASE{s}": _rd(f"T3c3.F2base.full.h22.s{s}") for s in S}
    fr |= {"F3": _rd("T3c3.F3.full.h22.s0"), "F2": _rd("T3c3.F2av.full.h22.s0"), "S0": m17_table._saved("lightgbm")(22)[0][0]}
    L = evalq.align(fr)
    L["NOES"], L["BASE"] = _mean(L, "NOES"), _mean(L, "BASE")
    return L, fr


def _t(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def _f(x, nd=4):
    return f"{x:.{nd}f}"


def table_main(L, names, labels, years, base, y2026=False):
    R = m17.robust(L, names, years, base=base, tol=TOL)
    d1, d2 = evalq.d1(L, names, years=years), evalq.d2(L, names, years=years)
    head = ["ряд", "М17", "D1", "D2", f"бумаг лучше / хуже / равно против {base} (итог цикла 2)","М17 без 2020", "М17 без 2022", "LOTO размах"] + (["2026 (средний QLIKE)"] if y2026 else [])
    rows = []
    for n in names:
        r = R[n]
        cnt = "—" if r["n_impr"] is None else f"{r['n_impr']} / {r['n_worse']} / {r['n_eq']}"
        row = [labels[n], _f(r["m17"]), _f(d1[n]), _f(d2[n]), cnt, _f(r["crisis"]["без 2020"]), _f(r["crisis"]["без 2022"]), _f(r["loto"]["range"])]
        rows.append(row + ([_f(float(evalq.y2026(L, [n])[n]))] if y2026 else []))
    return _t(head, rows), R


def table_years(L, names, labels, years):
    by = evalq.by_year(L, names).loc[list(years)]
    yr, _ = m17.m17_by_year(L, names, years)
    rows = [[labels[n]] + [f"{_f(by.loc[y, n], 3)} / {_f(yr.loc[y, n], 3)}" for y in years] for n in names]
    return _t(["ряд (D1-год / М17-год)"] + [str(y) for y in years], rows)


def cmp_years(base: dict, cand: dict, years) -> dict:
    """Показатели R2 (как `post.compare`, но окно лет задаётся: full 2017–2025); DM NW — по строкам окна."""
    fr = {f"b{s}": df for s, df in base.items()} | {f"c{s}": df for s, df in cand.items()}
    L = evalq.align(fr)
    L = L[L["year"].isin(list(years))].reset_index(drop=True)
    bc, cc = [f"b{s}" for s in base], [f"c{s}" for s in cand]
    L["_b"], L["_c"] = L[bc].mean(axis=1), L[cc].mean(axis=1)
    d1 = evalq.d1(L, ["_b", "_c"] + bc + cc, years=years)
    yg = (1 - evalq.by_year(L, ["_b", "_c"]).loc[list(years), "_c"] / evalq.by_year(L, ["_b", "_c"]).loc[list(years), "_b"]) * 100
    bt = evalq.by_ticker(L, ["_b", "_c"], years)
    paired = set(base) == set(cand) and len(base) > 1
    return {"D1_base": float(d1["_b"]), "D1_cand": float(d1["_c"]), "gain_pct": float(evalq.rel_adv(d1["_c"], d1["_b"])), "years_better": int((yg > 0).sum()),
            "worst_year_pct": float(yg.min()), "tickers_better": int((bt["_c"] < bt["_b"]).sum()), "dm_nw_p1": float(stats.dm(L, "_b", "_c", 22)["nw"]["p1"]),
            "seeds_all_better": bool(all(d1[f"c{s}"] < d1[f"b{s}"] for s in base)) if paired else None}


def cmp_row(label, m):
    return [label, _f(m["D1_base"]), _f(m["D1_cand"]), f"{m['gain_pct']:+.2f}", m["years_better"], f"{m['worst_year_pct']:+.2f}", m["tickers_better"], _f(m["dm_nw_p1"], 3),
            "—" if m["seeds_all_better"] is None else m["seeds_all_better"]]


CMP_HEAD = ["сравнение (кандидат против базы)", "D1 база", "D1 кандидат", "эффект %", "лет лучше", "худший год %", "бумаг лучше", "NW p1", "все зёрна лучше"]


def dev_decision(fr):
    m = post.compare({s: fr[f"M1{s}"] for s in S}, {s: fr[f"NOES{s}"] for s in S}, 22)
    ok = post.r2_pass(m)
    conds = [("(а) эффект ≥ 1,0 %", f"{m['gain_pct']:+.2f} %", m["gain_pct"] >= 1.0),
             ("(б) лет лучше ≥ 3 и худший год ≥ −5 %", f"{m['years_better']} из 5, худший {m['worst_year_pct']:+.2f} %", m["years_better"] >= 3 and m["worst_year_pct"] >= -5.0),
             ("(в) бумаг лучше ≥ 10 из 17", f"{m['tickers_better']}", m["tickers_better"] >= 10),
             ("(г) DM NW p1 < 0,10", _f(m["dm_nw_p1"], 4), m["dm_nw_p1"] < 0.10),
             ("(д) лучше на каждом из 3 зёрен", str(m["seeds_all_better"]), bool(m["seeds_all_better"]))]
    return m, ok, conds


def counts(scope):
    rows = [r for r in reestr.read() if r["id"].startswith("T3c3.") and r["scope"] == scope and r["h"] == "22"]
    return sum(r["kind"] == "reg" for r in rows), sum(r["kind"] == "res" for r in rows)


def head_md(title, scope, src):
    reg, res = counts(scope)
    meta = json.loads((fit.OUT / f"{src}.h22.s42.json").read_text())
    return [f"# {title}", "", "Статус: исследовательский результат; dev 2017–2021 (строго t⁺ ≤ 31.12.2021) — «потолок»; full 2017–2025 открыт ранее, здесь — счёт по замороженной спецификации, не выбор. "
            "Раскрытие: гипотеза из диагностики круга 2 Н3, **dev просмотрен аналитиком до регистрации** (`C3_CARD.md` §0).",
            f"Карточка `C3_CARD.md`; регистрация до счёта; строки реестра T3c3.* области {scope}: reg {reg}, res {res}. Код ряда sha `{meta['code_sha'][:12]}`, данные sha `{meta['data_sha'][:12]}`, "
            f"lightgbm {meta['lightgbm']}. Ряды `data/regen/gl3v/T3/T3c3.*`. М17 и D1 — отдельными столбцами (М17 — основная агрегация, D1 — исходный способ).", ""]


def build_dev() -> str:
    L, fr = load_dev()
    names = ["F3", "F2", "NOES", "M1", "S0", "C1"]
    lab = {"F3": "F3 = NOES, геом. среднее 3 зёрен (цикл 3)", "F2": "F2 = итог цикла 2 (M1, геом. среднее)", "NOES": "NOES, среднее потерь 3 зёрен",
           "M1": "M1, среднее потерь 3 зёрен (база R2)", "S0": "S0 (dart, воспроизведение T3.S0)", "C1": "к1 цикла 2 (без модели)"}
    m, ok, conds = dev_decision(fr)
    tab, _ = table_main(L, names, lab, DEV_Y, "F2")
    out = head_md("C3_DEV — T3 (LightGBM), цикл 3, h = 22: без ранней остановки, dev 2017–2021", "dev", "T3c3.NOES")
    out += ["## Решение по R2 (NOES против T3c2.M1, зёрна парные 42–44)", ""] + _t(CMP_HEAD, [cmp_row("NOES против M1", m)]) + [""]
    out += _t(["условие R2", "значение", "выполнено"], [[c, v, "да" if p else "нет"] for c, v, p in conds]) + [""]
    out += [f"**Решение: {'ПРИНЯТА' if ok else 'ОТКЛОНЕНА'}** (`post.r2_pass`; порог не двигается, R7). " + ("Full — считать." if ok else "Full не считается."), ""]
    out += ["## М17 и D1 dev", ""] + tab + [""]
    out += ["## Эффект F3 против итога цикла 2, S0 и к1 (справочно; ворота — только R2 выше)", ""]
    cm = lambda b, c: post.compare({0: fr[b]}, {0: fr[c]}, 22)  # noqa: E731
    out += _t(CMP_HEAD, [cmp_row("F3 против F2 (итог цикла 2)", cm("F2", "F3")), cmp_row("F3 против S0", cm("S0", "F3")),
                         cmp_row("F3 против к1 цикла 2", cm("C1", "F3")), cmp_row("F2 против S0", cm("S0", "F2"))]) + [""]
    out += ["## По годам: средний QLIKE года / М17 года", ""] + table_years(L, names, lab, DEV_Y) + [""]
    out += ["## Число деревьев по шагам (NOES = n_json; M1 — `best_iteration` ранней остановки, зёрна 42/43/44)", ""]
    jn = {s: json.loads((fit.OUT / f"T3c3.NOES.h22.s{s}.json").read_text())["steps"] for s in S}
    jm = {s: json.loads((fit.OUT / f"T3c2.M1.h22.s{s}.json").read_text())["steps"] for s in S}
    rows = [[y, "/".join(str(jn[s][i]["n_trees"]) for s in S), "/".join(str(jm[s][i]["best_iteration"]) for s in S), jn[42][i]["n_fit"]] for i, y in enumerate(DEV_Y)]
    out += _t(["шаг", "деревьев NOES", "деревьев M1 (ES)", "строк в fit"], rows) + [""]
    out += ["## Не делалось", "R6 цикла 3 (плато, к2, тройки зёрен) — вне листа; поправка K, dart, другие n, h = 1, 5 — не запускались. S0 на dev — воспроизведение `T3.S0`, не печатный ряд.", ""]
    return "\n".join(out)


def build_full() -> str:
    out = head_md("C3_FULL — T3 (LightGBM), цикл 3, h = 22: без ранней остановки, full 2017–2025", "full", "T3c3.NOES.full") if (fit.OUT / "T3c3.NOES.full.h22.s42.json").exists() else None
    _, fr_d = load_dev()
    _, ok, _ = dev_decision(fr_d)
    if not ok:
        return "# C3_FULL — T3, цикл 3, h = 22\n\nНе считалось: ступень NOES не принята правилами R2 на dev (`C3_DEV.md`). Ряды full не создавались.\n"
    if out is None:
        return "# C3_FULL — T3, цикл 3, h = 22\n\nСтупень принята на dev; full ещё не посчитан.\n"
    L, fr = load_full()
    names = ["F3", "F2", "NOES", "BASE", "S0"]
    lab = {"F3": "F3 = NOES.full, геом. среднее 3 зёрен", "F2": "итог цикла 2 на full (M1, ES, геом. среднее; считан здесь)", "NOES": "NOES.full, среднее потерь 3 зёрен",
           "BASE": "M1 full (ES), среднее потерь 3 зёрен", "S0": "S0 печатный (диссертация, сохранённые прогнозы)"}
    tab, R = table_main(L, names, lab, FULL_Y, "F2", y2026=True)
    out += ["Итог цикла 2 на full в проекте раньше не считался (`C2_DEV_NOTES.md`); ряд `T3c3.F2base.full` — тот же код цикла 2 (`c2core.fit_one`), спецификация T3c2.M1, считан для сравнения, не для выбора. "
            "S0 на full — печатные прогнозы диссертации (другого ряда S0 на full нет).", ""]
    out += ["## М17 и D1 full 2017–2025, 2026 — отдельным столбцом", ""] + tab + [""]
    cm = lambda b, c: cmp_years({0: fr[b]}, {0: fr[c]}, FULL_Y)  # noqa: E731
    T = m17.per_ticker(L, ["F3", "F2", "S0"], FULL_Y)
    rows = [[f"F3 против {b}", f"{evalq.rel_adv(R['F3']['m17'], R[b]['m17']):+.2f}", f"{evalq.rel_adv(float(evalq.d1(L, ['F3'], years=FULL_Y)['F3']), float(evalq.d1(L, [b], years=FULL_Y)[b])):+.2f}",
             int((evalq.by_year(L, ["F3", b]).loc[list(FULL_Y)].eval("F3 < " + b)).sum()), int((T["F3"] < T[b]).sum())] for b in ("F2", "S0")]
    out += ["## Эффект F3 (%, + — лучше)", ""] + _t(["сравнение", "по М17", "по D1", "лет лучше из 9", "бумаг лучше из 17 (М17)"], rows) + [""]
    out += ["## По годам: средний QLIKE года / М17 года (2017–2025)", ""] + table_years(L, names, lab, FULL_Y) + [""]
    out += ["Цель блока Ж-309 для LightGBM h = 22: 0,850 (`TAB_CELLS`, «таблица 2 блока Ж-309») — справочно; ступень по ней не выбиралась.", ""]
    out += ["## Показатели правила R2 на full (окно 2017–2025; справочно, решение принято на dev)", ""]
    out += _t(CMP_HEAD, [cmp_row("NOES против M1 (зёрна парные)", cmp_years({s: fr[f"BASE{s}"] for s in S}, {s: fr[f"NOES{s}"] for s in S}, FULL_Y)),
                         cmp_row("F3 против F2 (full)", cm("F2", "F3")), cmp_row("F3 против S0 печатный", cm("S0", "F3"))]) + [""]
    return "\n".join(out)


BUILD = {"dev": build_dev, "full": build_full}
PATH = {"dev": fit.DOC / "C3_DEV.md", "full": fit.DOC / "C3_FULL.md"}


def main(a: list) -> int:
    if len(a) == 2 and a[0] in ("--write", "--check") and a[1] in BUILD:
        text = BUILD[a[1]]()
        if a[0] == "--write":
            PATH[a[1]].write_text(text)
            print(f"записан {PATH[a[1]].name}")
            return 0
        same = PATH[a[1]].exists() and PATH[a[1]].read_text() == text
        print(f"{PATH[a[1]].name}: " + ("совпадает с пересборкой" if same else "РАСХОДИТСЯ с пересборкой"))
        return 0 if same else 1
    print("python3 -m models_v2.gl3v.t3c3.report --write|--check dev|full")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
