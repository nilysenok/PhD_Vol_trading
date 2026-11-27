"""T3, цикл 5: отчёты C5_DEV.md и C5_FULL.md из рядов и реестра (генератор; числа — только из рядов).

python3 -W ignore -m models_v2.gl3v.t3c5.report --write|--check dev|full   (--check ничего не пишет; неизвестный флаг — rc 2 без записи)
Решения — `post.compare` + `post.r2_pass` (R2 карточки, без изменений). Счётчики реестра — только строки T3c5.* своей области (класс № 215).
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17_table, reestr
from models_v2.gl3v.t3 import post
from models_v2.gl3v.t3c3.report import CMP_HEAD, _f, _t, cmp_row, table_main, table_years
from models_v2.gl3v.t3c5 import fit

S, DEV_Y, FULL_Y = fit.SEEDS, tuple(range(2017, 2022)), tuple(range(2017, 2026))
NAME = {"LT22": "LT22 (h22): NOES + linear_tree против NOES", "LT1": "LT1 (h1): RG4 (K1p) + linear_tree против RG4 (K1p)"}
PAIR = {"LT22": ("T3c3.NOES.h22", "T3c5.LT22.h22", 22), "LT1": ("T3c2.RG4.h1", "T3c5.LT1.h1", 1)}


def _rd(n):
    return pd.read_parquet(fit.OUT / f"{n}.parquet")


def _mean(L, pre):
    return L[[f"{pre}{s}" for s in S]].mean(axis=1)


def load(h: int):
    b, c, _ = PAIR["LT22" if h == 22 else "LT1"]
    ab = ("T3c3.F3.h22.s0", "T3c5.LT22av.h22.s0") if h == 22 else ("T3c2.F2.h1.s0", "T3c5.LT1av.h1.s0")
    fr = {f"B{s}": _rd(f"{b}.s{s}") for s in S} | {f"C{s}": _rd(f"{c}.s{s}") for s in S} | {"Fb": _rd(ab[0]), "Fc": _rd(ab[1]), "S0": _rd(f"T3.S0.h{h}.s42"),
                                                                                     "C1": _rd(f"T3c2.C1.c2.h{h}.s0")}
    L = evalq.align(fr)
    L["B"], L["C"] = _mean(L, "B"), _mean(L, "C")
    return L, fr


def decide(step: str, fr: dict):
    h = PAIR[step][2]
    m = post.compare({s: fr[f"B{s}"] for s in S}, {s: fr[f"C{s}"] for s in S}, h)
    conds = [("(а) эффект ≥ 1,0 %", f"{m['gain_pct']:+.2f} %", m["gain_pct"] >= 1.0),
             ("(б) лет лучше ≥ 3 и худший год ≥ −5 %", f"{m['years_better']} из 5, худший {m['worst_year_pct']:+.2f} %", m["years_better"] >= 3 and m["worst_year_pct"] >= -5.0),
             ("(в) бумаг лучше ≥ 10 из 17", f"{m['tickers_better']}", m["tickers_better"] >= 10),
             ("(г) DM NW p1 < 0,10", _f(m["dm_nw_p1"], 4), m["dm_nw_p1"] < 0.10),
             ("(д) лучше на каждом из 3 зёрен", str(m["seeds_all_better"]), bool(m["seeds_all_better"]))]
    return m, post.r2_pass(m), conds


def accepted() -> dict:
    return {st: decide(st, load(PAIR[st][2])[1])[1] for st in NAME}


def counts(scope):
    rows = [r for r in reestr.read() if r["id"].startswith("T3c5.") and r["scope"] == scope]
    return sum(r["kind"] == "reg" for r in rows), sum(r["kind"] == "res" for r in rows)


def diag(fr: dict) -> list:
    """Диагностика расхождения: квантили ln(F/RV) зерна 42 базы и кандидата, доля строк с F/RV > 100 и год максимума."""
    rows = []
    for n, k in (("база", "B42"), ("кандидат", "C42")):
        e = np.log(fr[k]["f"] / fr[k]["rv"])
        yr = fr[k].assign(e=e).groupby(pd.to_datetime(fr[k]["date"]).dt.year)["e"].max().idxmax()
        rows.append([n, _f(e.quantile(0.01), 2), _f(e.median(), 2), _f(e.quantile(0.99), 2), _f(e.max(), 1), _f((e > np.log(100)).mean(), 4), yr])
    return _t(["зерно 42", "q01 ln(F/RV)", "медиана", "q99", "максимум", "доля F/RV > 100", "год максимума"], rows)


def build_dev() -> str:
    reg, res = counts("dev")
    meta = fit.json.loads((fit.OUT / "T3c5.LT1.h1.s42.json").read_text())
    out = ["# C5_DEV — T3 (LightGBM), цикл 5, dev 2017–2021: h = 22 (LT22) и h = 1 (LT1)", "",
           "Статус: исследовательский результат; dev 2017–2021 (строго t⁺ ≤ 31.12.2021) — «потолок». Раскрытие: dev просмотрен до регистрации (`C5_CARD.md` §1). "
           f"Карточка `C5_CARD.md`; регистрация до счёта; строки реестра T3c5.* области dev: reg {reg}, res {res}. Код ряда sha `{meta['code_sha'][:12]}`, данные sha `{meta['data_sha'][:12]}`, "
           f"lightgbm {meta['lightgbm']}. Ряды `data/regen/gl3v/T3/T3c5.*`. М17 и D1 — отдельными столбцами. Упрощение h = 5 — `T3/FIX/FIX_READY.md`.", ""]
    dec = {}
    for h, st, names, lab, base in (
            (22, "LT22", ["Fb", "Fc", "B", "C", "S0", "C1"], {"Fb": "F3 = NOES, геом. среднее (итог цикла 3, база)", "Fc": "LT22av = геом. среднее зёрен LT22", "B": "NOES, среднее потерь 3 зёрен",
                                                          "C": "LT22, среднее потерь 3 зёрен", "S0": "S0 (dart, воспроизведение)", "C1": "к1 цикла 2"}, "Fb"),
            (1, "LT1", ["Fb", "Fc", "B", "C", "S0", "C1"], {"Fb": "F2 = RG4 + AV (итог цикла 2, база)", "Fc": "LT1av = геом. среднее зёрен LT1", "B": "RG4 (K1p), среднее потерь 3 зёрен",
                                                        "C": "LT1 (K1p), среднее потерь 3 зёрен", "S0": "S0 (dart, воспроизведение)", "C1": "к1 цикла 2"}, "Fb")):
        L, fr = load(h)
        m, ok, conds = decide(st, fr)
        dec[st] = (m, ok)
        out += [f"## h = {h}", "", f"### {NAME[st]}", ""] + _t(CMP_HEAD, [cmp_row(NAME[st], m)]) + [""]
        out += _t(["условие R2", "значение", "выполнено"], [[c, v, "да" if p else "нет"] for c, v, p in conds]) + [""]
        out += [f"**Решение: {'ПРИНЯТА' if ok else 'ОТКЛОНЕНА'}** (`post.r2_pass`; порог не двигается, R7). " + ("Full — считать." if ok else "Full не считается."), ""]
        out += ["### Диагностика устойчивости прогнозов (ln F/RV)", ""] + diag(fr) + [""]
        tab, _ = table_main(L, names, lab, DEV_Y, base)
        tab = [ln.replace("(итог цикла 2)", f"(база таблицы: {base})") for ln in tab]
        out += ["### М17 и D1 dev", ""] + tab + ["", "### По годам: средний QLIKE года / М17 года", ""] + table_years(L, names, lab, DEV_Y) + [""]
    from models_v2.gl3v.t3c5 import fix
    c = fix.cell("dev", True)["R"]
    out += ["## Итог цикла 5 и следующая гипотеза", "", f"Принятых ступеней: {sum(ok for _, ok in dec.values())} из 2 (R2). Эффекты на D1 dev: LT22 {dec['LT22'][0]['gain_pct']:+.2f} %, LT1 {dec['LT1'][0]['gain_pct']:+.2f} %. "
            "Ступень `RG4f` (h1) — полный счёт принятого итога цикла 2, R2 не применяется (`C5_FULL.md`). «Почти прошла» не принимается (R7). Состояние: h = 22 — F3, h = 1 — F1 (full) / F2 (dev), h = 5 — упрощение U5 (`T3/FIX/FIX_READY.md`).", "",
            "**G5 опровергнута в данной постановке (причина названа диагностикой выше).** Линейные листья на h = 22 экстраполируют по необработанным признакам (объём, цена закрытия, годовые RV) и в 2020 году дают прогнозы на порядки выше факта; "
            "ридж-штраф `linear_lambda` = 10 фиксирован и не подбирался (карточка §3). На h = 1 расхождения нет (максимум ln F/RV сопоставим с базой), но эффект отрицателен: лучше базы 1 год из 5 и 1 бумага из 17.", "",
            "**Следующая содержательная гипотеза (второй цикл LightGBM использован; новый цикл — вне разрешения Ж-313 п. 10, ждёт решения).** Внешние 211 признаков добавляют дисперсию: на h = 5 упрощение до 23 собственных "
            f"признаков (`T3c5.U5`) даёт М17 dev {_f(c['a']['m17'])} → {_f(c['b']['m17'])} (КЛ4 у обеих; {100 * (1 - c['b']['m17'] / c['a']['m17']):.1f} % лучше точной, p1 «точная лучше» = {_f(fix.cell('dev', True)['p1'], 3)}), "
            "та же картина — у XGBoost (U_REPORT). Проверить ту же подвыборку 23 признаков на h = 22 (где наклон ln RV на ln F внутри бумаги 0,55 — переразброс формы, `C4_CARD.md` §1) и на h = 1 "
            "(где на dev 23 собственных признака дают 85–93 % gain) по R2 без новых послаблений, затем — калибровка КЛ4 и ансамбль зёрен. Линейные листья вернуть только с нормировкой признаков и ограничением линейной части.", ""]
    return "\n".join(out)


def build_full() -> str:  # xtask: длинная — линейная сборка таблиц full, каждая строка — одна таблица
    acc = accepted()
    if any(acc.values()):
        raise SystemExit(f"принятые ступени {[k for k, v in acc.items() if v]}: таблица full ступени ещё не реализована в генераторе")
    reg, res = counts("full")
    fr = {"F2f": _rd("T3c5.F2f.full.h1.s0")} | {f"R{s}": _rd(f"T3c5.RG4f.full.h1.s{s}") for s in S} | {f"T{s}": _rd(f"T3-FULL.h1.s{s}") for s in S}
    L = evalq.align(fr)
    L["F1"] = _mean(L, "T")  # F1 — среднее потерь трёх зёрен, как и F2f (раньше — одно зерно 42)
    names = ["F1", "F2f"]
    lab = {"F1": "F1 = T3-FULL h1 (K1p, текущий), среднее потерь 3 зёрен", "F2f": "F2f = RG4 + K1p, геом. среднее зёрен (итог цикла 2 на full)"}
    tab, R = table_main(L, names, lab, FULL_Y, "F1", y2026=True)
    tab = [ln.replace("(итог цикла 2)", "(база таблицы: F1)") for ln in tab]
    goal, f1, f2 = m17_table.TARGET["LGB"][0], R["F1"]["m17"], R["F2f"]["m17"]
    out = ["# C5_FULL — T3 (LightGBM), цикл 5: full 2017–2025", "",
           f"Статус: исследовательский результат (потолок): full открыт. Правило карточки: full — только для принятых ступеней; на dev ни LT22, ни LT1 не приняты (`C5_DEV.md`), поэтому `T3c5.LT*.full` не регистрировались. "
           f"Единственный расчёт full цикла — `RG4f`/`F2f` (h1): полный счёт принятого на dev цикла 2 итога, решение о замене F1 принято по dev цикла 2 (+1,6 %), не по full. Строки реестра T3c5.* области full: reg {reg}, res {res}.", "",
           "## h = 1: итог цикла 2 на full против F1", ""] + tab + ["", "### По годам: средний QLIKE года / М17 года", ""] + table_years(L, names, lab, FULL_Y) + [""]
    out += [f"Цель h1 М17 ≤ {goal:.3f}: F1 {f1:.4f} ({'достигнута' if f1 <= goal else 'не достигнута'}), F2f {f2:.4f} ({'достигнута' if f2 <= goal else 'не достигнута'}). "
            f"Разность F2f против F1 по М17 full: {100 * (1 - f2 / f1):+.2f} % (dev цикла 2: +1,6 %). Знак dev и full "
            + ("совпадает." if (f2 < f1) else "расходится: на dev F2 лучше, на full хуже — это просмотр full, замена F1 не отменяется и не подтверждается этим числом."), "",
           "## h = 22", "", f"Ступень LT22 не принята на dev; `T3c5.LT22.full` не считался. Остаётся F3: цель М17 ≤ {m17_table.TARGET['LGB'][2]:.3f}, текущее 0,928 (`SVOD`) — не достигнута.", ""]
    return "\n".join(out)


BUILD = {"dev": build_dev, "full": build_full}
PATH = {"dev": fit.DOC / "C5_DEV.md", "full": fit.DOC / "C5_FULL.md"}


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
    print("python3 -m models_v2.gl3v.t3c5.report --write|--check dev|full")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
