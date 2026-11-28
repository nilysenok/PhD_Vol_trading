"""T3, цикл 9 (h22): отчёты C9_DEV.md и C9_FULL.md из рядов и реестра (генератор; числа — только из рядов).

python3 -W ignore -m models_v2.gl3v.t3c9.report --write|--check dev|full   (--check ничего не пишет; неизвестный флаг — rc 2 без записи)
Решения — `post.compare` + `post.r2_pass` + (е) p по перестановкам < 0,10 (карточка разд. 1а). Счётчики реестра — только строки T3c9.* своей области (№ 178/215).
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from models_v2.gl3v.common import evalq, m17_table, reestr
from models_v2.gl3v.t3 import post
from models_v2.gl3v.t3c3.report import CMP_HEAD, _f, _t, cmp_row, cmp_years, table_main, table_years
from models_v2.gl3v.t3c8 import fit as f8
from models_v2.gl3v.t3c8 import layers as lay
from models_v2.gl3v.t3c9 import fit, report_ctrl as rc

DEV_Y, FULL_Y = tuple(range(2017, 2022)), tuple(range(2017, 2026))
GOAL, NOW = m17_table.TARGET["LGB"][2], 0.9280  # цель М17 full h22 ≤ 0,850; текущая T3c3.F3
NAME = {"AG": "AG: агрегат ближнего (1–5) и дальнего (6–22) подотрезков, веса 5/22 и 17/22, против NOES",
        "MK": "MK: NOES + рыночные признаки (среднее ln RV 17 бумаг, отклонение бумаги) против NOES",
        "LV": "LV: NOES + уровень бумаги за 252 / 504 сессии и разрывы против NOES"}


def _rd(n):
    return pd.read_parquet(fit.OUT / f"{n}.parquet")


def load(step: str, scope: str):
    """(таблица потерь, кадры): Fb — F3, Fc — среднее ступени, B<s>, C<s> — зёрна; B, C — среднее потерь зёрен."""
    sfx, (a, b) = (".full" if scope == "full" else ""), fit.STEP[step]
    fr = {"Fb": _rd(fit.base_name(scope, "avg")), "Fc": _rd(f"{b + sfx}.h22.s0")}
    fr |= {f"B{s}": _rd(fit.base_name(scope, "seed", s)) for s in fit.SEEDS} | {f"C{s}": _rd(f"{a + sfx}.h22.s{s}")[["date", "ticker", "rv", "f"]] for s in fit.SEEDS}
    L = evalq.align(fr)
    for k in ("B", "C"):
        L[k] = L[[f"{k}{s}" for s in fit.SEEDS]].mean(axis=1)
    return L, fr


def decide(step: str, fr: dict, scope: str = "dev"):
    """(метрики, принята, условия): R2 (а)–(д) и (е); full — окно 2017–2025, справочно (решает dev)."""
    base, cand = {s: fr[f"B{s}"] for s in fit.SEEDS}, {s: fr[f"C{s}"] for s in fit.SEEDS}
    m = post.compare(base, cand, 22) if scope == "dev" else cmp_years(base, cand, FULL_Y)
    k, p = rc.p_ctrl(step, fr["C42"]) if scope == "dev" else (None, None)
    conds = [("(а) эффект ≥ 1,0 %", f"{m['gain_pct']:+.2f} %", m["gain_pct"] >= 1.0),
             ("(б) лет лучше ≥ 3 и худший год ≥ −5 %", f"{m['years_better']} из {len(DEV_Y) if scope == 'dev' else len(FULL_Y)}, худший {m['worst_year_pct']:+.2f} %", m["years_better"] >= 3 and m["worst_year_pct"] >= -5.0),
             ("(в) бумаг лучше ≥ 10 из 17", f"{m['tickers_better']}", m["tickers_better"] >= 10),
             ("(г) DM NW p1 < 0,10", _f(m["dm_nw_p1"], 4), m["dm_nw_p1"] < 0.10),
             ("(д) лучше на каждом из 3 зёрен", str(m["seeds_all_better"]), bool(m["seeds_all_better"]))]
    if scope == "dev":
        conds.append(("(е) p по перестановкам к2 < 0,10", f"k = {k}, p = {p:.4f}", p < 0.10))
    ok = scope == "dev" and post.r2_pass(m) and p < 0.10
    return m, ok, conds


def accepted() -> dict:
    return {st: decide(st, load(st, "dev")[1])[1] for st in fit.STEP}


def counts(scope):
    rows = [r for r in reestr.read() if r["id"].startswith("T3c9.") and r["scope"] == scope]
    return sum(r["kind"] == "reg" for r in rows), sum(r["kind"] == "res" for r in rows)


def n_at_registration(scope: str) -> int:
    """N программы на момент последней регистрации цикла 9 в области (пары со scope dev|full, time ≤ этого момента, плюс прежние раунды); поздние записи других команд не влияют."""
    rows = reestr.read()
    own = [r["time"] for r in rows if r["kind"] == "reg" and r["id"].startswith("T3c9.") and r["scope"] == scope]
    t = max(own or [r["time"] for r in rows if r["kind"] == "reg" and r["id"].startswith("T3c9.")])
    return len({(r["id"], r["h"]) for r in rows if r["kind"] == "reg" and r["scope"] in reestr.COUNTED_SCOPES and r["time"] <= t}) + reestr.n_prior()


def _meta(step: str, scope: str) -> str:
    sfx = ".full" if scope == "full" else ""
    j = json.loads((fit.OUT / f"{fit.STEP[step][0] + sfx}.h22.s42.json").read_text())
    st = j["steps"]["far"] if isinstance(j["steps"], dict) else j["steps"]
    return f"параметры {j['params']}; признаков {j['n_features']}; деревьев по шагам (зерно 42) {[q['n_trees'] for q in st]}; sha кода `{j['code_sha'][:12]}`, данных `{j['data_sha'][:12]}`, lightgbm {j['lightgbm']}"


def layer_rows(L_fr: dict, scope: str, yrs) -> list:
    """Вклад калибровки отдельно (п. 8 блока): слой KL1 поверх основы и кандидата — диагностика, вне решения (24)."""
    Lc = evalq.align({"Fb": L_fr["Fb"], "Fc": L_fr["Fc"], "FbL": lay.level_layer(f8.with_tp(L_fr["Fb"], 22, scope)), "FcL": lay.level_layer(f8.with_tp(L_fr["Fc"], 22, scope))})
    lab = {"Fb": "основа без слоя", "Fc": "кандидат без слоя", "FbL": "основа + слой KL1 (диагностика)", "FcL": "кандидат + слой KL1 (диагностика)"}
    tab, _ = table_main(Lc, ["Fb", "Fc", "FbL", "FcL"], lab, yrs, "Fb", y2026=False)
    return ["Вклад калибровки отдельно (слой KL1 — диагностика, не часть решения по ступени):", ""] + tab + [""]


def block(step: str, scope: str) -> list:
    yrs = DEV_Y if scope == "dev" else FULL_Y
    L, fr = load(step, scope)
    m, ok, conds = decide(step, fr, scope)
    names, lab = ["Fb", "Fc", "B", "C"], {"Fb": "основа F3, геом. среднее 3 зёрен", "Fc": "кандидат, геом. среднее 3 зёрен", "B": "основа, среднее потерь 3 зёрен", "C": "кандидат, среднее потерь 3 зёрен"}
    out = [f"### {NAME[step]}", "", _meta(step, scope), ""] + _t(CMP_HEAD, [cmp_row(NAME[step], m)]) + ["", rc.power_line(m), ""]
    out += _t(["условие", "значение", "выполнено"], [[c, v, "да" if p else "нет"] for c, v, p in conds]) + [""]
    if scope == "dev":
        out += [f"**Решение: {'ПРИНЯТА' if ok else 'ОТКЛОНЕНА'}** (`post.r2_pass` и (е); порог не двигается, R7). " + ("Full — считать." if ok else "Full не считается."), ""]
    tab, R = table_main(L, names, lab, yrs, "Fb", y2026=False)
    out += ["М17 и D1:", ""] + [ln.replace("(итог цикла 2)", "(база таблицы: Fb)") for ln in tab] + ["", "По годам: средний QLIKE года / М17 года (2020 и 2022 — только диагностика):", ""] + table_years(L, names, lab, yrs) + [""]
    verdict = f" ({'достигнута' if R['Fc']['m17'] <= GOAL else 'не достигнута'}; текущая {NOW:.4f}, разность {100 * (1 - R['Fc']['m17'] / NOW):+.2f} %)" if scope == "full" else " (цель задана для М17 full; на dev не сопоставляется)"
    out += [f"Цель М17 ≤ {GOAL:.3f}: кандидат {R['Fc']['m17']:.4f}{verdict}; основа {R['Fb']['m17']:.4f}; разность {100 * (1 - R['Fc']['m17'] / R['Fb']['m17']):+.2f} % к основе. Цель — потолок, ступень по ней не выбиралась.", ""]
    if scope == "dev":
        out += rc.ctrl_block(step, fr["C42"])
    if step == "AG":
        out += rc.ablation_ag(scope, {s: fr[f"B{s}"] for s in fit.SEEDS}, {s: fr[f"C{s}"] for s in fit.SEEDS})
    return out + layer_rows(fr, scope, yrs)


def build(scope: str) -> str:
    reg, res = counts(scope)
    acc = {} if scope == "dev" else accepted()
    steps = list(fit.STEP) if scope == "dev" else [s for s in fit.STEP if acc.get(s)]
    head = "# C9_DEV — T3 (LightGBM), цикл 9, h22, dev 2017–2021" if scope == "dev" else "# C9_FULL — T3 (LightGBM), цикл 9, h22, full 2017–2025 (принятые на dev ступени)"
    out = [head, "", "Статус: исследовательский результат (потолок): окно 2022–2025 просмотрено в циклах 1–4 и в диагностике Р5 (толкование (70)). "
           f"Карточка `C9_CARD.md` разд. 1а; регистрация до счёта; строки реестра T3c9.* области {scope}: reg {reg}, res {res}; N программы на момент регистрации области: {n_at_registration(scope)} "
           "(N идёт рядом с p каждой ступени). Ряды `data/regen/gl3v/T3/T3c9.*`. Основа — `T3c3.NOES` (зёрна), `T3c3.F3`. Цель М17 full h22 ≤ 0,850.", ""]
    for s in steps:
        out += block(s, scope)
    return "\n".join(out + (["Принятых ступеней нет: full не считается.", ""] if not steps else []))


PATH = {"dev": fit.DOC / "C9_DEV.md", "full": fit.DOC / "C9_FULL.md"}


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
    print("python3 -m models_v2.gl3v.t3c9.report --write|--check dev|full")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
