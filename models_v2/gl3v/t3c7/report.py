"""T3, цикл 7: отчёты C7_DEV.md и C7_FULL.md из рядов и реестра (генератор; числа — только из рядов).

python3 -W ignore -m models_v2.gl3v.t3c7.report --write|--check dev|full   (--check ничего не пишет; неизвестный флаг — rc 2 без записи)
Решения — `post.compare` + `post.r2_pass` (R2 карточки). Счётчики реестра — только строки T3c7.* своей области (класс № 215).
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from models_v2.gl3v.common import evalq, m17_table, reestr
from models_v2.gl3v.t3 import post
from models_v2.gl3v.t3c3.report import CMP_HEAD, _f, _t, cmp_row, table_main, table_years
from models_v2.gl3v.t3c7 import fit

DEV_Y, FULL_Y, GOAL = tuple(range(2017, 2022)), tuple(range(2017, 2026)), m17_table.TARGET["LGB"][2]
NAME = {"MON": "MON (h22): NOES с монотонностью по уровням RV против NOES", "WD": "WD (h22): NOES с весами по возрасту (полураспад 730 дней) против NOES",
        "LV": "LV (h22): NOES с num_leaves 46 против NOES", "S10": "S10 (h22): геом. среднее 10 зёрен NOES против F3 (3 зерна)"}


def _rd(n):
    return pd.read_parquet(fit.OUT / f"{n}.parquet")


def load(step: str, scope: str):
    """(таблица потерь, кадры): базовые зёрна B<s>, кандидатские C<s>, средние Fb (база), Fc (кандидат)."""
    sfx = ".full" if scope == "full" else ""
    a, b, seeds, _ = fit.STEP[step]
    fr = {"Fb": _rd(f"T3c3.F3{sfx}.h22.s0"), "Fc": _rd(f"{b + sfx}.h22.s0")}
    if step != "S10":
        fr |= {f"B{s}": _rd(f"T3c3.NOES{sfx}.h22.s{s}") for s in seeds} | {f"C{s}": _rd(f"{a + sfx}.h22.s{s}") for s in seeds}
    L = evalq.align(fr)
    if step != "S10":
        for k in ("B", "C"):
            L[k] = L[[f"{k}{s}" for s in seeds]].mean(axis=1)
    return L, fr


def decide(step: str, fr: dict):
    if step == "S10":
        m = post.compare({0: fr["Fb"]}, {0: fr["Fc"]}, fit.H)
    else:
        s = fit.STEP[step][2]
        m = post.compare({i: fr[f"B{i}"] for i in s}, {i: fr[f"C{i}"] for i in s}, fit.H)
    conds = [("(а) эффект ≥ 1,0 %", f"{m['gain_pct']:+.2f} %", m["gain_pct"] >= 1.0),
             ("(б) лет лучше ≥ 3 и худший год ≥ −5 %", f"{m['years_better']} из 5, худший {m['worst_year_pct']:+.2f} %", m["years_better"] >= 3 and m["worst_year_pct"] >= -5.0),
             ("(в) бумаг лучше ≥ 10 из 17", f"{m['tickers_better']}", m["tickers_better"] >= 10),
             ("(г) DM NW p1 < 0,10", _f(m["dm_nw_p1"], 4), m["dm_nw_p1"] < 0.10),
             ("(д) лучше на каждом из 3 зёрен", "не применяется (база — F3)" if step == "S10" else str(m["seeds_all_better"]),
              True if step == "S10" else bool(m["seeds_all_better"]))]
    return m, post.r2_pass(m), conds


def accepted() -> dict:
    return {st: decide(st, load(st, "dev")[1])[1] for st in fit.STEP}


def counts(scope):
    rows = [r for r in reestr.read() if r["id"].startswith("T3c7.") and r["scope"] == scope]
    return sum(r["kind"] == "reg" for r in rows), sum(r["kind"] == "res" for r in rows)


def _meta(step: str, scope: str) -> str:
    sfx, s0 = (".full" if scope == "full" else ""), fit.STEP[step][2][0]
    j = json.loads((fit.OUT / f"{fit.STEP[step][0] + sfx}.h22.s{s0}.json").read_text())
    return f"признаков {j['n_features']}; деревьев по шагам (зерно {s0}) {[q['n_trees'] for q in j['steps']]}; sha кода `{j['code_sha'][:12]}`, данных `{j['data_sha'][:12]}`, lightgbm {j['lightgbm']}"


def block(step: str, scope: str) -> list:
    yrs = DEV_Y if scope == "dev" else FULL_Y
    L, fr = load(step, scope)
    m, ok, conds = decide(step, fr)
    names = ["Fb", "Fc"] + ([] if step == "S10" else ["B", "C"])
    lab = {"Fb": "база F3, геом. среднее 3 зёрен", "Fc": "кандидат, геом. среднее зёрен" + (" (10)" if step == "S10" else ""),
           "B": "база NOES, среднее потерь 3 зёрен", "C": "кандидат, среднее потерь 3 зёрен"}
    out = [f"### {NAME[step]}", "", _meta(step, scope), ""] + _t(CMP_HEAD, [cmp_row(NAME[step], m)]) + [""]
    out += _t(["условие R2", "значение", "выполнено"], [[c, v, "да" if p else "нет"] for c, v, p in conds]) + [""]
    if scope == "dev":
        out += [f"**Решение: {'ПРИНЯТА' if ok else 'ОТКЛОНЕНА'}** (`post.r2_pass`; порог не двигается, R7). " + ("Full — считать." if ok else "Full не считается."), ""]
    tab, R = table_main(L, names, lab, yrs, "Fb", y2026=False)
    out += ["М17 и D1:", ""] + [ln.replace("(итог цикла 2)", "(база таблицы: Fb)") for ln in tab] + ["", "По годам: средний QLIKE года / М17 года (2020 и 2022 — только диагностика):", ""]
    out += table_years(L, names, lab, yrs) + [""]
    verdict = f" ({'достигнута' if R['Fc']['m17'] <= GOAL else 'не достигнута'})" if scope == "full" else " (цель задана для М17 full; на dev не сопоставляется)"
    out += [f"Цель М17 ≤ {GOAL:.3f}: кандидат {R['Fc']['m17']:.4f}{verdict}; база F3 {R['Fb']['m17']:.4f}; "
            f"разность {100 * (1 - R['Fc']['m17'] / R['Fb']['m17']):+.2f} % к F3. Цель — потолок, ступень по ней не выбиралась.", ""]
    return out


def build(scope: str) -> str:
    reg, res = counts(scope)
    acc = {} if scope == "dev" else accepted()
    steps = list(fit.STEP) if scope == "dev" else [s for s in fit.STEP if acc.get(s)]
    head = "# C7_DEV — T3 (LightGBM), цикл 7, h22, dev 2017–2021" if scope == "dev" else "# C7_FULL — T3 (LightGBM), цикл 7, h22, full 2017–2025 (принятые на dev ступени)"
    out = [head, "", "Статус: исследовательский результат (потолок). Раскрытие: до карточки варианты не запускались (`C7_CARD.md` вверху). "
           f"Карточка `C7_CARD.md`; регистрация до счёта; строки реестра T3c7.* области {scope}: reg {reg}, res {res}. Ряды `data/regen/gl3v/T3/T3c7.*`. "
           "Базы: `T3c3.NOES` (зёрна), `T3c3.F3` (среднее). Цель М17 full ≤ 0,850; сейчас F3 0,928.", ""]
    for s in steps:
        out += block(s, scope)
    if not steps:
        out += ["Принятых ступеней нет: full не считается.", ""]
    return "\n".join(out)


PATH = {"dev": fit.DOC / "C7_DEV.md", "full": fit.DOC / "C7_FULL.md"}


def main(a: list) -> int:
    if len(a) == 2 and a[0] in ("--write", "--check") and a[1] in PATH:
        text = build(a[1])
        if a[0] == "--write":
            PATH[a[1]].write_text(text)
            print(f"записан {PATH[a[1]].name}")
            return 0
        same = PATH[a[1]].exists() and PATH[a[1]].read_text() == text
        print(f"{PATH[a[1]].name}: " + ("совпадает с пересборкой" if same else "РАСХОДИТСЯ с пересборкой"))
        return 0 if same else 1
    print("python3 -m models_v2.gl3v.t3c7.report --write|--check dev|full")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
