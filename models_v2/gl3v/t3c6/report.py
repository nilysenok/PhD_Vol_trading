"""T3, цикл 6: отчёты C6_DEV.md и C6_FULL.md из рядов и реестра (генератор; числа — только из рядов).

python3 -W ignore -m models_v2.gl3v.t3c6.report --write|--check dev|full   (--check ничего не пишет; неизвестный флаг — rc 2 без записи)
Решения — `post.compare` + `post.r2_pass` (R2 карточки). Счётчики реестра — только строки T3c6.* своей области (класс № 215).
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from models_v2.gl3v.common import evalq, m17_table, reestr
from models_v2.gl3v.t3 import post
from models_v2.gl3v.t3c3.report import CMP_HEAD, _f, _t, cmp_row, table_main, table_years
from models_v2.gl3v.t3c6 import fit

S, DEV_Y, FULL_Y = fit.SEEDS, tuple(range(2017, 2022)), tuple(range(2017, 2026))
NAME = {"G22": "G22 (h22): NOES + gamma-цель против NOES", "A22": "A22 (h22): NOES на 23 собственных признаках против NOES",
        "T22": "T22 (h22): NOES, цель ln среднего RV [t+1, t+22], против NOES", "H1a": "H1a (h1): RG4 (K1p) на 23 признаках против RG4 (K1p)",
        "H1b": "H1b (h1): H1a, ≤ 8 листьев, против RG4 (K1p)", "U5s": "U5s (h5): U5 с вдвое меньшим числом листьев против U5 (справочно)"}
# (зёрна базы, среднее базы) по (h, область)
BASE = {(22, "dev"): ("T3c3.NOES.h22", "T3c3.F3.h22.s0"), (22, "full"): ("T3c3.NOES.full.h22", "T3c3.F3.full.h22.s0"),
        (1, "dev"): ("T3c2.RG4.h1", "T3c2.F2.h1.s0"), (1, "full"): ("T3c5.RG4f.full.h1", "T3c5.F2f.full.h1.s0"),
        (5, "dev"): ("T3c5.U5.h5", None), (5, "full"): ("T3c5.U5.full.h5", None)}
GOAL = {1: m17_table.TARGET["LGB"][0], 5: m17_table.TARGET["LGB"][1], 22: m17_table.TARGET["LGB"][2]}


def _rd(n):
    return pd.read_parquet(fit.OUT / f"{n}.parquet")


def load(step: str, scope: str):
    h, sfx = fit.STEP[step][2], ".full" if scope == "full" else ""
    bp, bav = BASE[(h, scope)]
    cp, cav = fit.STEP[step][0] + sfx, fit.STEP[step][1]
    fr = {f"B{s}": _rd(f"{bp}.s{s}") for s in S} | {f"C{s}": _rd(f"{cp}.h{h}.s{s}") for s in S}
    if bav:
        fr |= {"Fb": _rd(bav), "Fc": _rd(f"{cav + sfx}.h{h}.s0")}
    if h == 5 and scope == "full":
        fr |= {f"X{s}": _rd(f"T3-FULL.h5.s{s}") for s in S}
    L = evalq.align(fr)
    for k in ("B", "C", "X"):
        if f"{k}{S[0]}" in L:
            L[k] = L[[f"{k}{s}" for s in S]].mean(axis=1)
    return L, fr


def decide(step: str, fr: dict):
    m = post.compare({s: fr[f"B{s}"] for s in S}, {s: fr[f"C{s}"] for s in S}, fit.STEP[step][2])
    conds = [("(а) эффект ≥ 1,0 %", f"{m['gain_pct']:+.2f} %", m["gain_pct"] >= 1.0),
             ("(б) лет лучше ≥ 3 и худший год ≥ −5 %", f"{m['years_better']} из 5, худший {m['worst_year_pct']:+.2f} %", m["years_better"] >= 3 and m["worst_year_pct"] >= -5.0),
             ("(в) бумаг лучше ≥ 10 из 17", f"{m['tickers_better']}", m["tickers_better"] >= 10),
             ("(г) DM NW p1 < 0,10", _f(m["dm_nw_p1"], 4), m["dm_nw_p1"] < 0.10),
             ("(д) лучше на каждом из 3 зёрен", str(m["seeds_all_better"]), bool(m["seeds_all_better"]))]
    return m, post.r2_pass(m), conds


def accepted() -> dict:
    return {st: decide(st, load(st, "dev")[1])[1] for st in fit.STEP if st not in fit.CAND}


def counts(scope):
    rows = [r for r in reestr.read() if r["id"].startswith("T3c6.") and r["scope"] == scope]
    return sum(r["kind"] == "reg" for r in rows), sum(r["kind"] == "res" for r in rows)


def _meta(step: str, scope: str) -> str:
    sfx = ".full" if scope == "full" else ""
    j = json.loads((fit.OUT / f"{fit.STEP[step][0] + sfx}.h{fit.STEP[step][2]}.s42.json").read_text())
    nt = [q["n_trees"] for q in j["steps"]]
    return f"признаков {j['n_features']}; деревьев по шагам (зерно 42) {nt}; sha кода `{j['code_sha'][:12]}`, данных `{j['data_sha'][:12]}`, lightgbm {j['lightgbm']}"


def _names(h: int, scope: str):
    if h == 5:
        return (["B", "C"] if scope == "dev" else ["X", "B", "C"]), {"B": "U5 (23 признака), среднее потерь 3 зёрен", "C": "U5s (23 признака, листья/2), среднее потерь 3 зёрен",
                                                                  "X": "точная T3-FULL h5 (234), среднее потерь 3 зёрен"}, "B"
    lab = {"Fb": "база, геом. среднее зёрен", "Fc": "кандидат, геом. среднее зёрен", "B": "база, среднее потерь 3 зёрен", "C": "кандидат, среднее потерь 3 зёрен"}
    return ["Fb", "Fc", "B", "C"], lab, "Fb"


def block(step: str, scope: str) -> list:
    h, yrs = fit.STEP[step][2], (DEV_Y if scope == "dev" else FULL_Y)
    L, fr = load(step, scope)
    m, ok, conds = decide(step, fr)
    names, lab, base = _names(h, scope)
    out = [f"### {NAME[step]}", "", _meta(step, scope), ""] + _t(CMP_HEAD, [cmp_row(NAME[step], m)]) + [""]
    out += _t(["условие R2", "значение", "выполнено"], [[c, v, "да" if p else "нет"] for c, v, p in conds]) + [""]
    if scope == "dev":
        out += [("**Решение: справочно, вердикт — правило (42), Р4-STAT.**" if step in fit.CAND else
                 f"**Решение: {'ПРИНЯТА' if ok else 'ОТКЛОНЕНА'}** (`post.r2_pass`; порог не двигается, R7). " + ("Full — считать." if ok else "Full не считается.")), ""]
    tab, R = table_main(L, names, lab, yrs, base, y2026=scope == "full")
    tab = [ln.replace("(итог цикла 2)", f"(база таблицы: {base})") for ln in tab]
    out += ["М17 и D1:", ""] + tab + ["", "По годам: средний QLIKE года / М17 года (2020 и 2022 — только диагностика):", ""] + table_years(L, names, lab, yrs) + [""]
    c = "C" if "Fc" not in R else "Fc"
    verdict = f" ({'достигнута' if R[c]['m17'] <= GOAL[h] else 'не достигнута'})" if scope == "full" else " (цель задана для М17 full; на dev не сопоставляется)"
    out += [f"Цель М17 ≤ {GOAL[h]:.3f}: кандидат {R[c]['m17']:.4f}{verdict}; база {R[base]['m17']:.4f}; "
            f"разность {100 * (1 - R[c]['m17'] / R[base]['m17']):+.2f} % к базе. Цель — потолок, ступень по ней не выбиралась.", ""]
    return out


def build(scope: str) -> str:
    reg, res = counts(scope)
    acc = {} if scope == "dev" else accepted()
    steps = list(fit.STEP) if scope == "dev" else [s for s in fit.STEP if s in fit.CAND or acc.get(s)]
    head = ("# C6_DEV — T3 (LightGBM), цикл 6, dev 2017–2021" if scope == "dev" else "# C6_FULL — T3 (LightGBM), цикл 6, full 2017–2025 (принятые и кандидат U5s)")
    out = [head, "", "Статус: исследовательский результат (потолок). Раскрытие: проверка кода на шаге 2021, зерно 42, до регистрации — `C6_CARD.md` §0. "
           f"Карточка `C6_CARD.md`; регистрация до счёта; строки реестра T3c6.* области {scope}: reg {reg}, res {res}. Ряды `data/regen/gl3v/T3/T3c6.*`. "
           "Базы: h22 — `T3c3.NOES` / F3, h1 — `T3c2.RG4` (K1p) / F2, h5 — `T3c5.U5`.", ""]
    for h in (22, 1, 5):
        sh = [s for s in steps if fit.STEP[s][2] == h]
        if sh:
            out += [f"## h = {h}", ""] + [ln for s in sh for ln in block(s, scope)]
    if scope == "dev":
        out += ["## Расхождение LightGBM h5: 0,821 (диссертация) против 1,629 (воспроизведение)", "", "Причина не установлена в этом листе (строка в реестре расхождений остаётся, Ж-314 п. 8.5); исследование не проводилось дольше лимита листа.", ""]
    return "\n".join(out)


PATH = {"dev": fit.DOC / "C6_DEV.md", "full": fit.DOC / "C6_FULL.md"}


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
    print("python3 -m models_v2.gl3v.t3c6.report --write|--check dev|full")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
