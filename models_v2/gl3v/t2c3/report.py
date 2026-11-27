"""T2, цикл 3, h = 1: отчёты C3_DEV.md и C3_FULL.md из рядов (генератор). Числа вписываются только из рядов, реестра и таблиц сверки.

python3 -W ignore -m models_v2.gl3v.t2c3.report --write dev|full | --check dev|full   (--check ничего не пишет; неизвестный флаг — rc 2 без записи)
Счётчики реестра — только строки T2-C3-* (класс № 215), не N программы.
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from models_v2.gl3v.common import evalq, m17, reestr, stats
from models_v2.gl3v.t2 import store
from models_v2.gl3v.t2c3 import decide, fit

S, H, TOL = fit.SEEDS, fit.H, 1e-9
DEC = reestr.ROOT / "data/regen/gl3v/T2/decisions_c2_h1.json"
M17_ALL = reestr.ROOT / "docs/otchety/gl3v/M17/M17_ALL.csv"
LAB = {"ENS": "ансамбль зёрен (цикл 3): exp(среднее ln F)", "T2": "итог T2: среднее потерь трёх зёрен (база)"}
CMP = ["бумаг лучше / хуже / равно против итога T2", "М17 без 2020"]


def _f(x, nd=4):
    return f"{x:.{nd}f}"


def _t(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def load(scope):
    fr = fit.seed_frames(scope)
    L = evalq.align({f"s{s}": d for s, d in fr.items()} | {"ENS": store.load(fit.ENS[scope], H, 0)})
    L["T2"] = L[[f"s{s}" for s in S]].mean(axis=1)
    return L, fr


def table_main(L, years, full=False):
    R = m17.robust(L, ["ENS", "T2"], years, base="T2", tol=TOL)
    d1, d2 = evalq.d1(L, ["ENS", "T2"], years=years), evalq.d2(L, ["ENS", "T2"], years=years)
    head = ["ряд", "М17", "D1", "D2", CMP[0], CMP[1]] + (["М17 без 2022", "LOTO размах", "2026 (средний QLIKE)"] if full else ["LOTO размах"])
    rows = []
    for n in ("ENS", "T2"):
        r = R[n]
        cnt = "—" if r["n_impr"] is None else f"{r['n_impr']} / {r['n_worse']} / {r['n_eq']}"
        row = [LAB[n], _f(r["m17"]), _f(d1[n]), _f(d2[n]), cnt, _f(r["crisis"]["без 2020"])]
        row += [_f(r["crisis"]["без 2022"]), _f(r["loto"]["range"]), _f(float(evalq.y2026(L, [n])[n]))] if full else [_f(r["loto"]["range"])]
        rows.append(row)
    return _t(head, rows), R, d1


def table_years(L, years):
    by = evalq.by_year(L, ["ENS", "T2"]).loc[list(years)]
    yr, _ = m17.m17_by_year(L, ["ENS", "T2"], years)
    rows = [[LAB[n]] + [f"{_f(by.loc[y, n], 3)} / {_f(yr.loc[y, n], 3)}" for y in years] for n in ("ENS", "T2")]
    gain = [f"{evalq.rel_adv(float(by.loc[y, 'ENS']), float(by.loc[y, 'T2'])):+.2f}" for y in years]
    return _t(["ряд (D1-год / М17-год)"] + [str(y) for y in years], rows + [["эффект года, % (+ — лучше)"] + gain])


def counts(scope):
    rows = [r for r in reestr.read() if r["id"].startswith("T2-C3-") and r["scope"] == scope and r["h"] == str(H)]
    return sum(r["kind"] == "reg" for r in rows), sum(r["kind"] == "res" for r in rows)


def head_md(title, scope):
    reg, res = counts(scope)
    meta = json.loads(store.meta_path(fit.ENS[scope], H).read_text())
    return [f"# {title}", "", "Статус: исследовательский результат; dev 2017–2021 (строго t⁺ ≤ 31.12.2021) — «потолок»; full 2017–2025 открыт ранее, здесь — счёт по замороженной спецификации, "
            "не выбор. Раскрытие: гипотеза из диагностики круга 2 Н3, **dev просмотрен аналитиком до регистрации** (`C3_CARD.md` §0).",
            f"Карточка `C3_CARD.md`; регистрация до счёта; строки реестра T2-C3-* области {scope}: reg {reg}, res {res}. Код ряда sha `{meta['code_sha'][:12]}`, "
            f"входы — зёрна `{fit.BASE[scope]}` s42–44 (sha `{'` / `'.join(v[:8] for v in meta['inputs_sha'].values())}`). Ряд `data/regen/gl3v/T2/{fit.ENS[scope]}_h1_s0.parquet`. "
            "М17 и D1 — отдельными столбцами (М17 — основная агрегация, D1 — исходный способ).", ""]


def decision_md(m):
    c, A = decide.conditions(m), m["A"]
    ok = decide.verdict(m)
    rows = [["A1 выигрыш ≥ max(1,0 %; ½ размаха зёрен)", f"{m['gain_pct']:+.3f} % при пороге {m['thr']:.3f} % (½ размаха {m['half_range']:.3f} %)", c["A1"]],
            ["A2 лучше в ≥ 4 из 5 лет", f"{m['years_better']} из 5; по годам " + ", ".join(f"{y}: {g:+.2f}" for y, g in m["year_gain"].items()), c["A2"]],
            ["A3 знак на каждом зерне", "не применимо (детерминированно; один ряд). Справочно, ансамбль против зёрен, %: " + ", ".join(f"{g:+.2f}" for g in m["seeds_gain"]), "не входит"],
            ["A4 лучше на ≥ 12 из 17 бумаг", str(m["tickers_better"]), c["A4"]],
            ["A5 DM NW (лаг 1), односторонний p ≤ 0,10", f"p1 {m['p_nw1']:.3e}, t {m['t_nw']:.2f}", c["A5"]],
            ["A6 доля вне [0,5; 2] выше ≤ 2 п.п.; шагов с деревьями < 10 не больше",
             f"доля {m['out_prev']:.2f} → {m['out_new']:.2f} %; шагов < 10 (сумма по зёрнам) {m['trees_lt10_prev']} → {m['trees_lt10_new']}; толкование 2: {m['out_prev_alt']:.2f} → {m['out_new_alt']:.2f} %", c["A6"]],
            ["A7 QLIKE 2020 не хуже > 5 %", f"отношение {m['q2020_ratio']:.4f}", c["A7"]]]
    rows = [[a, b, "да" if v is True else ("нет" if v is False else v)] for a, b, v in rows]
    return _t(["условие", "значение", "выполнено"], rows) + ["", "Замечание к A5 и A4: по неравенству Йенсена разность потерь ансамбля и среднего зёрен неотрицательна в каждой строке, поэтому p DM почти нулевой и "
                                                           "17 из 17 бумаг лучше по построению — эти условия подтверждают знак, а не величину. Величина (+1,1 %) зависит от разброса зёрен (sd D1 зёрен ниже), dev — потолок.", "",
                                                           f"**Решение: {'ПРИНЯТА' if ok else 'ОТКЛОНЕНА'}** (`decide.verdict`: A1, A2, A4–A7; A3 исключён карточкой; порог не двигается). "
                                                           + ("Full — считать." if ok else "Full не считается."), ""]


def build_dev() -> str:
    L, fr = load("dev")
    m = decide.compare()
    d1_ref = json.loads(DEC.read_text())["F"]["vs_prev"]["Fk20"]["D1_prev"]
    tab, R, d1 = table_main(L, fit.YEARS["dev"])
    out = head_md("C3_DEV — T2 (XGBoost), цикл 3, h = 1: ансамбль зёрен, dev 2017–2021", "dev")
    out += ["## Решение по A1–A7 (ансамбль против T2-X2a, потеря зёрен — среднее)", ""] + decision_md(m)
    out += ["## М17 и D1 dev", ""] + tab + [""]
    out += [f"Эффект ансамбля, % (+ — лучше): по М17 {evalq.rel_adv(R['ENS']['m17'], R['T2']['m17']):+.3f}; по D1 {evalq.rel_adv(float(d1['ENS']), float(d1['T2'])):+.3f}.", ""]
    out += ["## По годам: средний QLIKE года / М17 года", ""] + table_years(L, fit.YEARS["dev"]) + [""]
    g = L[[f"s{s}" for s in S]].mean(axis=1) - L["ENS"]
    dz = evalq.d1(L, [f"s{s}" for s in S] + ["ENS"], years=fit.YEARS["dev"])
    out += ["## Зёрна и инвариант Йенсена", "", "D1 dev по зёрнам: " + ", ".join(f"{s}: {_f(dz[f's{s}'])}" for s in S) + f"; ансамбль {_f(dz['ENS'])}; sd зёрен {_f(float(dz[[f's{s}' for s in S]].std(ddof=1)))}.",
            f"По строкам (потеря среднего зёрен − потеря ансамбля): минимум {g.min():.3e}, среднее {g.mean():.3e}, строк {len(g)}; неравенство Йенсена выполнено (допуск {fit.JENSEN_TOL:.0e}).", ""]
    out += ["## Сверка", "", f"D1 итога T2 на dev = {_f(float(d1['T2']), 12)}; записано в `decisions_c2_h1.json` (D1_prev): {_f(d1_ref, 12)}; |разность| {abs(float(d1['T2']) - d1_ref):.1e} (допуск 1e-12).", ""]
    assert abs(float(d1["T2"]) - d1_ref) <= 1e-12, "D1 итога T2 не совпал с decisions_c2_h1.json"
    out += ["## Не делалось", "Другие агрегаты зёрен, больше зёрен, h = 5 и 22, поправка уровня L-S2 (класс A, А1), контроли K-b / K-v. Ступень — процедура над готовыми рядами, обучения нет.", ""]
    return "\n".join(out)


def _m17_all(window: str) -> pd.Series:
    d = pd.read_csv(M17_ALL)
    return d[(d["model"] == "t2") & (d["h"] == H) & (d["window"] == window)].iloc[0]


def build_full() -> str:
    if not decide.accepted():
        return "# C3_FULL — T2, цикл 3, h = 1\n\nНе считалось: ступень не принята правилом A1–A7 на dev (`C3_DEV.md`). Ряды full не создавались.\n"
    if not store.path(fit.ENS["full"], H, 0).exists():
        return "# C3_FULL — T2, цикл 3, h = 1\n\nСтупень принята на dev; full ещё не посчитан.\n"
    L, fr = load("full")
    Y = fit.YEARS["full"]
    tab, R, d1 = table_main(L, Y, full=True)
    ref = _m17_all("full")
    out = head_md("C3_FULL — T2 (XGBoost), цикл 3, h = 1: ансамбль зёрен, full 2017–2025", "full")
    out += ["Итог T2 на full — `T2-FULL` (зёрна 42–44, среднее потерь), тот же ряд, что в таблице М17; спецификация и ряд зёрен не пересчитывались.", ""]
    out += ["## М17 и D1 full 2017–2025, 2026 — отдельным столбцом", ""] + tab + [""]
    eff = [[b, f"{evalq.rel_adv(R['ENS']['m17'], R['T2']['m17']):+.3f}", f"{evalq.rel_adv(float(d1['ENS']), float(d1['T2'])):+.3f}"] for b in ("ансамбль против итога T2",)]
    by = evalq.by_year(L, ["ENS", "T2"]).loc[list(Y)]
    LY = L[L["year"].isin(list(Y))]
    dm = stats.dm(LY, "T2", "ENS", H)["nw"]["p1"]
    out += ["## Эффект ансамбля (%, + — лучше)", ""] + _t(["сравнение", "по М17", "по D1"], eff) + [""]
    out += [f"Лет лучше {int((by['ENS'] < by['T2']).sum())} из 9; бумаг лучше (М17) {R['ENS']['n_impr']} из 17; DM NW (лаг 1) p1 {dm:.3e}. Справочно: цель блока Ж-309 для XGBoost h = 1 — 0,390 "
            f"(`TAB_CELLS`); М17 ансамбля {_f(R['ENS']['m17'], 3)} — {'ниже' if R['ENS']['m17'] <= 0.390 else 'выше'} цели; ступень по цели не выбиралась.", ""]
    out += ["## По годам: средний QLIKE года / М17 года (2017–2025)", ""] + table_years(L, Y) + [""]
    out += ["## Сверка с таблицей М17", "", f"М17 итога T2: здесь {_f(R['T2']['m17'], 6)}; `M17_ALL.csv` (t2, h = 1, full): {_f(float(ref['M17']), 6)}; D1: здесь {_f(float(d1['T2']), 6)}, в таблице {_f(float(ref['D1']), 6)} "
            "(таблица хранит 6 знаков, допуск 5e-7; `C3_CARD_ADD1.md`).", ""]
    assert abs(R["T2"]["m17"] - float(ref["M17"])) <= 5e-7 and abs(float(d1["T2"]) - float(ref["D1"])) <= 5e-7, "итог T2 не совпал с M17_ALL.csv"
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
    print("python3 -m models_v2.gl3v.t2c3.report --write|--check dev|full")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
