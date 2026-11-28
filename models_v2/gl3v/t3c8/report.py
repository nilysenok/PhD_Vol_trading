"""T3, цикл 8: отчёты C8_DEV.md и C8_FULL.md из рядов и реестра (генератор; числа — только из рядов).

python3 -W ignore -m models_v2.gl3v.t3c8.report --write|--check dev|full   (--check ничего не пишет; неизвестный флаг — rc 2 без записи)
Решения — `post.compare` + `post.r2_pass` (R2 карточки, порог p = 0,10). Счётчики реестра — только строки T3c8.* своей области (класс № 215).
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from models_v2.gl3v.common import evalq, m17_table, reestr
from models_v2.gl3v.t3 import post
from models_v2.gl3v.t3c3.report import CMP_HEAD, _f, _t, cmp_row, table_main, table_years
from models_v2.gl3v.t3c8 import fit, layers as lay

DEV_Y, FULL_Y = tuple(range(2017, 2022)), tuple(range(2017, 2026))
GOAL = {22: m17_table.TARGET["LGB"][2], 1: m17_table.TARGET["LGB"][0]}
NOW = {22: 0.9280, 1: 0.3737}  # текущие М17 full: T3c3.F3, T3c5.F2f (FIX)
NAME = {"L1": "L1 (h22): слой уровня KL1 (PIT) над NOES против NOES", "SM": "SM (h22): EWMA ln F, полураспад 5 сессий, над NOES против NOES",
        "LM": "LM (h22): NOES + признаки долгой памяти (среднее 126, максимум 66 и 126) против NOES", "QO": "QO (h22): NOES с целью QLIKE по ln F против NOES",
        "P1": "P1 (h1): сырой RG4 + слой KL1 (PIT) вместо K1p против RG4 + K1p", "W1": "W1 (h1): RG4 + K1p с весами по возрасту (полураспад 1095 дней) против RG4 + K1p"}


def _rd(n):
    return pd.read_parquet(fit.OUT / f"{n}.parquet")


def load(step: str, scope: str):
    """(таблица потерь, кадры): зёрна основы B<s> и кандидата C<s>, средние Fb (основа) и Fc (кандидат); для P1/W1 — ряды с K1p / слоем."""
    sfx, (a, b, h) = (".full" if scope == "full" else ""), fit.STEP[step]
    fr = {"Fb": _rd(fit.base_name(h, scope, "avg")), "Fc": _rd(f"{b + sfx}.h{h}.s0")}
    fr |= {f"B{s}": _rd(fit.base_name(h, scope, "seed", s)) for s in fit.SEEDS} | {f"C{s}": _rd(f"{a + sfx}.h{h}.s{s}") for s in fit.SEEDS}
    L = evalq.align(fr)
    for k in ("B", "C"):
        L[k] = L[[f"{k}{s}" for s in fit.SEEDS]].mean(axis=1)
    return L, fr


def decide(step: str, fr: dict):
    h = fit.STEP[step][2]
    m = post.compare({s: fr[f"B{s}"] for s in fit.SEEDS}, {s: fr[f"C{s}"] for s in fit.SEEDS}, h)
    conds = [("(а) эффект ≥ 1,0 %", f"{m['gain_pct']:+.2f} %", m["gain_pct"] >= 1.0),
             ("(б) лет лучше ≥ 3 и худший год ≥ −5 %", f"{m['years_better']} из 5, худший {m['worst_year_pct']:+.2f} %", m["years_better"] >= 3 and m["worst_year_pct"] >= -5.0),
             ("(в) бумаг лучше ≥ 10 из 17", f"{m['tickers_better']}", m["tickers_better"] >= 10),
             ("(г) DM NW p1 < 0,10", _f(m["dm_nw_p1"], 4), m["dm_nw_p1"] < 0.10),
             ("(д) лучше на каждом из 3 зёрен", str(m["seeds_all_better"]), bool(m["seeds_all_better"]))]
    return m, post.r2_pass(m), conds


def accepted() -> dict:
    return {st: decide(st, load(st, "dev")[1])[1] for st in fit.STEP}


def counts(scope):
    rows = [r for r in reestr.read() if r["id"].startswith("T3c8.") and r["scope"] == scope]
    return sum(r["kind"] == "reg" for r in rows), sum(r["kind"] == "res" for r in rows)


def n_at_registration(scope: str) -> int:
    """N программы на момент последней регистрации цикла 8 в области (пары (id, h) со scope dev|full, time ≤ этого момента, плюс N прежних раундов); не зависит от поздних записей других команд."""
    rows = reestr.read()
    own = [r["time"] for r in rows if r["kind"] == "reg" and r["id"].startswith("T3c8.") and r["scope"] == scope]
    t = max(own or [r["time"] for r in rows if r["kind"] == "reg" and r["id"].startswith("T3c8.")])  # full не регистрировали (нет принятых) — момент регистрации dev
    return len({(r["id"], r["h"]) for r in rows if r["kind"] == "reg" and r["scope"] in reestr.COUNTED_SCOPES and r["time"] <= t}) + reestr.n_prior()


def control_rows(step: str, scope: str, fr: dict) -> list:
    """Простой контроль L1 (слой уровня над NOES) против кандидата SM / LM / QO — абляция п. 5.3, не ворота; ряд L1 обязан быть на диске."""
    a, h = fit.STEP["L1"][0] + (".full" if scope == "full" else ""), fit.STEP[step][2]
    if step not in ("SM", "LM", "QO") or not all((fit.OUT / f"{a}.h{h}.s{s}.parquet").exists() for s in fit.SEEDS):
        return []
    m = post.compare({s: _rd(f"{a}.h{h}.s{s}") for s in fit.SEEDS}, {s: fr[f"C{s}"] for s in fit.SEEDS}, h)
    return ["Абляция против простого контроля — слой L1 над NOES (диагностика, не ворота):", ""] + _t(CMP_HEAD, [cmp_row(NAME[step].replace("против NOES", "против L1 над NOES"), m)]) + [""]


def _meta(step: str, scope: str) -> str:
    sfx = ".full" if scope == "full" else ""
    j = json.loads((fit.OUT / f"{fit.STEP[step][0] + sfx}.h{fit.STEP[step][2]}.s42.json").read_text())
    extra = f"; c: {j['c_min']:.3f}…{j['c_max']:.3f} (среднее {j['c_mean']:.3f})" if "c_mean" in j else ""
    nt = f"; деревьев по шагам (зерно 42) {[q['n_trees'] for q in j['steps']]}" if "steps" in j and j["steps"] and "n_trees" in j["steps"][0] else ""
    return f"параметры {j['params']}{extra}{nt}; sha кода `{j['code_sha'][:12]}`, данных `{j['data_sha'][:12]}`, lightgbm {j['lightgbm']}"


def block(step: str, scope: str) -> list:
    yrs, h = (DEV_Y if scope == "dev" else FULL_Y), fit.STEP[step][2]
    L, fr = load(step, scope)
    m, ok, conds = decide(step, fr)
    names, lab = ["Fb", "Fc", "B", "C"], {"Fb": "основа, геом. среднее 3 зёрен", "Fc": "кандидат, геом. среднее 3 зёрен", "B": "основа, среднее потерь 3 зёрен", "C": "кандидат, среднее потерь 3 зёрен"}
    out = [f"### {NAME[step]}", "", _meta(step, scope), ""] + _t(CMP_HEAD, [cmp_row(NAME[step], m)]) + [""]
    out += _t(["условие R2", "значение", "выполнено"], [[c, v, "да" if p else "нет"] for c, v, p in conds]) + [""]
    if scope == "dev":
        out += [f"**Решение: {'ПРИНЯТА' if ok else 'ОТКЛОНЕНА'}** (`post.r2_pass`; порог не двигается, R7). " + ("Full — считать." if ok else "Full не считается."), ""]
    tab, R = table_main(L, names, lab, yrs, "Fb", y2026=False)
    out += ["М17 и D1:", ""] + [ln.replace("(итог цикла 2)", "(база таблицы: Fb)") for ln in tab] + ["", "По годам: средний QLIKE года / М17 года (2020 и 2022 — только диагностика):", ""]
    out += table_years(L, names, lab, yrs) + [""]
    verdict = f" ({'достигнута' if R['Fc']['m17'] <= GOAL[h] else 'не достигнута'}; текущая {NOW[h]:.4f}, разность {100 * (1 - R['Fc']['m17'] / NOW[h]):+.2f} %)" if scope == "full" else " (цель задана для М17 full; на dev не сопоставляется)"
    out += [f"Цель М17 ≤ {GOAL[h]:.3f}: кандидат {R['Fc']['m17']:.4f}{verdict}; основа {R['Fb']['m17']:.4f}; разность {100 * (1 - R['Fc']['m17'] / R['Fb']['m17']):+.2f} % к основе. Цель — потолок, ступень по ней не выбиралась.", ""]
    return out + control_rows(step, scope, fr) + layer_rows(step, scope, L, fr, yrs)


def layer_rows(step: str, scope: str, L, fr, yrs) -> list:
    """Вклад калибровки отдельно (п. 8 блока): слой KL1 поверх основы и поверх кандидата — диагностика, вне правила (24); у L1/P1 слой уже в ряду."""
    h = fit.STEP[step][2]
    if step in ("L1", "P1") or h != 22:
        return []
    Lc = evalq.align({"Fb": fr["Fb"], "Fc": fr["Fc"], "FbL": lay.level_layer(fit.with_tp(fr["Fb"], h, scope)), "FcL": lay.level_layer(fit.with_tp(fr["Fc"], h, scope))})
    lab = {"Fb": "основа без слоя", "Fc": "кандидат без слоя", "FbL": "основа + слой KL1 (диагностика)", "FcL": "кандидат + слой KL1 (диагностика)"}
    tab, _ = table_main(Lc, ["Fb", "Fc", "FbL", "FcL"], lab, yrs, "Fb", y2026=False)
    return ["Вклад калибровки отдельно (слой KL1 — диагностика, не часть решения по ступени):", ""] + tab + [""]


def build(scope: str) -> str:
    reg, res = counts(scope)
    acc = {} if scope == "dev" else accepted()
    steps = list(fit.STEP) if scope == "dev" else [s for s in fit.STEP if acc.get(s)]
    head = "# C8_DEV — T3 (LightGBM), цикл 8, h22 и h1, dev 2017–2021" if scope == "dev" else "# C8_FULL — T3 (LightGBM), цикл 8, full 2017–2025 (принятые на dev ступени)"
    out = [head, "", "Статус: исследовательский результат (потолок): окно 2022–2025 просмотрено в циклах 1–4 и в диагностике Р5 (толкование (70)). "
           f"Карточка `C8_CARD.md`; регистрация до счёта; строки реестра T3c8.* области {scope}: reg {reg}, res {res}; N программы на момент регистрации области: {n_at_registration(scope)} "
           f"(N идёт рядом с p каждой ступени). Ряды `data/regen/gl3v/T3/T3c8.*`. "
           "Основы: h22 — `T3c3.NOES` (зёрна), `T3c3.F3`; h1 — `T3c2.RG4` (K1p) и `T3c2.F2` (dev), `T3c5.RG4f.full`, `T3c5.F2f.full` (full). Цели М17 full: h22 ≤ 0,850, h1 ≤ 0,370.", ""]
    for s in steps:
        out += block(s, scope)
    return "\n".join(out + (["Принятых ступеней нет: full не считается.", ""] if not steps else []))


PATH = {"dev": fit.DOC / "C8_DEV.md", "full": fit.DOC / "C8_FULL.md"}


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
    print("python3 -m models_v2.gl3v.t3c8.report --write|--check dev|full")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
