"""T3C14: отчёты C14_DEV.md и C14_FULL.md из рядов и решений (генератор; числа — только из рядов, мет и `C14_DECISIONS.json`).

python3 -W ignore -m models_v2.gl3v.t3c14.report --write|--check dev|full    (--check ничего не пишет; неизвестный флаг — rc 2 без записи)
N — по строкам `T3c14.*` решённых ступеней (класс № 178/215); sha кода — из записи расчёта (мета рядов), а не живого кода (№ 230 а).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.t2s4 import reg, sel
from models_v2.gl3v.t2s4.report import f, tab
from models_v2.gl3v.t3c14 import cal, chain, spec as S

PATH = {"dev": S.DOC / "C14_DEV.md", "full": S.DOC / "C14_FULL.md"}
CONTROLS = S.DOC / "C14_CONTROLS.json"
YEARS = list(range(2017, 2022))


def decided() -> list:
    return [k for k in S.ORDER if chain.dec(k)]


def own_ids() -> list:
    ks = decided()
    return ([f"{S.PREFIX}.CARD"] if ks else []) + [i for k in ks for i in [S.label(k)] + [f"{S.label(k)}.{v}" for v in S.CALS]]


def counts() -> int:
    have = {r["id"] for r in reestr.read() if r["kind"] == "reg"}
    miss = [i for i in own_ids() if i not in have]
    assert not miss, f"в реестре нет строк {miss}"
    return len(own_ids())


def code_shas(scope: str = "dev") -> str:
    out = set()
    for k in decided():
        for s in S.SEEDS:
            p = S.meta_path(k, scope, s)
            if p.exists():
                out.add(json.loads(p.read_text())["code_sha"][:12])
    return ", ".join(sorted(out)) or "—"


def inputs_sha() -> str:
    fs = [S.CARD] + ([S.DECISIONS] if S.DECISIONS.exists() else []) + [p for k in decided() for p in S.files(k, "dev")] + (S.base_files("dev") if decided() else [])
    return reg.sha_files(fs)[:16]


def r2_flags(m: dict) -> list:
    return [("(а) эффект D1 ≥ 1,0 %", f"{m['gain_pct']:+.3f} %", m["gain_pct"] >= 1.0), ("(б) лет лучше основы из 5 ≥ 3", f"{m['years_better']}", m["years_better"] >= 3),
            ("(б) худший год ≥ −5,0 % (граница включена)", f"{m['worst_year_pct']:+.2f} %", m["worst_year_pct"] >= -5.0), ("(в) бумаг лучше из 17 ≥ 10", f"{m['tickers_better']}", m["tickers_better"] >= 10),
            ("(г) DM (Ньюи–Уэст) односторонний p < 0,10", f"{m['dm_nw_p1']:.4f}", m["dm_nw_p1"] < 0.10), ("(д) лучше на каждом из 3 зёрен", "да" if m["seeds_all_better"] else "нет", bool(m["seeds_all_better"]))]


def verdict(d: dict) -> str:
    return "принята" if d["accepted"] else "не принята R2: " + ", ".join(t for t, _, ok in r2_flags(d["r2"]) if not ok)


def year_rows(base: list, cand: list) -> list:
    L = evalq.align({f"b{i}": d for i, d in enumerate(base)} | {f"c{i}": d for i, d in enumerate(cand)})
    L["_b"], L["_c"] = L[[f"b{i}" for i in range(len(base))]].mean(axis=1), L[[f"c{i}" for i in range(len(cand))]].mean(axis=1)
    by = evalq.by_year(L, ["_b", "_c"]).loc[YEARS]
    return [[y, f(by.loc[y, "_b"]), f(by.loc[y, "_c"]), f"{100 * (1 - by.loc[y, '_c'] / by.loc[y, '_b']):+.2f}"] for y in YEARS]


def cal_table(rows: list) -> list:
    return tab(["КЛ", "М17 dev", "снижение против КЛ0, %", "лет лучше из 5", "DM p1", "принята (24)", "выбрана"],
               [[c["variant"], f(c["M17"]), f"{c['rel_pct']:+.3f}", c["years_better"], f"{c['dm_p1']:.4f}", "да" if c["accepted"] else "нет", "да" if c["selected"] else ""] for c in rows])


def complexity(k: str) -> list:
    md = chain.models(k)
    bs = json.loads((S.OUT / f"{S.BASE['dev']}.h1.s42.json").read_text())["steps"]
    bt = f"{np.mean([m['n_trees'] for m in bs]):.0f}"
    return [S.label(k), md[0]["n_features"],f"{np.mean([m['n_trees'] for m in md]):.0f}", f"{np.mean([m['leaves'] for m in md]):.0f}",
            f"{np.median([m['fit_sec'] for m in md]):.1f}", f"{sum(m['fit_sec'] for m in md):.0f}", bt]


def stage_block(k: str) -> list:
    d, m = chain.dec(k), chain.dec(k)["r2"]
    raw, es = chain.raw_of(k)
    cand = cal.final_frames(raw, es, d["pick"], S.label(k), S.H)
    out = [f"### {k}: {S.STAGES[k][4]}", "", f"Решение: **{verdict(d)}**. КЛ ступени {d['pick']}; М17 dev {f(d['dev']['M17'])} против основы {f(d['base_dev']['M17'])} "
           f"({100 * (d['dev']['M17'] / d['base_dev']['M17'] - 1):+.2f} %); D1 dev {m['D1_cand']:.4f} против {m['D1_base']:.4f}.", ""]
    out += tab(["условие R2", "значение", "выполнено"], [[t, v, "да" if ok else "нет"] for t, v, ok in r2_flags(m)]) + [""]
    if "vs_parent" in d:
        v = d["vs_parent"]
        out += [f"Справочно (не решение): против родителя {d['parent']} эффект D1 {v['gain_pct']:+.3f} %, лет лучше {v['years_better']}, бумаг лучше {v['tickers_better']}, DM p1 {v['dm_nw_p1']:.4f}.", ""]
    out += ["Потери по годам (D1 по годам; среднее потерь трёх зёрен; с выбранной КЛ):", ""] + tab(["год", "основа", k, "эффект, %"], year_rows(chain.base_fin(), cand)) + [""]
    return out + [f"Калибровки на собственном ряде `{S.label(k)}` (правило (24); КЛ0 — без поправки):", ""] + cal_table(d["cal_rows"]) + [""]


def controls_block() -> list:
    acc = [k for k in decided() if chain.dec(k)["accepted"]]
    if not acc:
        return ["Контроли к1 и к2 — принятых ступеней нет: не считались (карточка, разд. 5).", ""]
    if not CONTROLS.exists():
        return [f"Принятые ступени {acc}: контроли к1/к2 обязательны (карточка, разд. 5) и в этом отчёте не посчитаны — передача.", ""]
    c = json.loads(CONTROLS.read_text())
    return ["Контроли принятых ступеней (в решение не входят):", ""] + tab(["ступень", "к1: основа против ступени+к1", "к2 p по перестановкам", "статус"], [[r["id"], r["k1"], r["k2"], r["status"]] for r in c["rows"]]) + [""]


def dev_text() -> list:
    head = ["# C14_DEV — LightGBM h1: межгоризонтные признаки и состав групп; калибровка по (24), R2 против основы, dev 2017–2021", ""]
    ks = decided()
    if not ks:
        return head + ["Решений ступеней ещё нет.", ""]
    out = head + [f"Статус: разработка 2018–2021 (строгое окно t⁺ ≤ 31.12.2021), исследовательский результат (потолок); окно 2022–2025 просмотрено (70). Карточка `T3/C14/CARD.md`, регистрация до счёта; "
                  f"строк реестра `{S.PREFIX}.*` решённых ступеней (карточка и КЛ-пары): {counts()}. sha кода расчёта (из мет рядов) `{code_shas()}`; снимок входов `{inputs_sha()}`. LightGBM `n_jobs = 1`; "
                  f"потери трёх зёрен усредняются (61). Основа — `T3c2.RG4` (K1p в ряду; = F2f на dev). Цель М17 h1 {S.GOAL:.3f}.", ""]
    rows = []
    for k in ks:
        d, m = chain.dec(k), chain.dec(k)["r2"]
        rows.append([k, d["pick"], f(d["dev"]["M17"]), f(d["base_dev"]["M17"]), f"{m['gain_pct']:+.2f}", m["years_better"], f"{m['worst_year_pct']:+.2f}", m["tickers_better"], f"{m['dm_nw_p1']:.3f}",
                     "да" if m["seeds_all_better"] else "нет", "принята" if d["accepted"] else "нет"])
    out += tab(["ступень", "КЛ", "М17 dev", "М17 dev основы", "эффект D1, %", "лет лучше", "худший год, %", "бумаг лучше", "DM p1", "зёрна", "R2"], rows) + [""]
    out += ["Состав ступеней (правило карточки, разд. 3):", ""] + [f"- {k}: {chain.status(k)}" for k in S.ORDER] + ["", "Порог (а) не двигается; «почти прошла» не принимается.", ""]
    for k in ks:
        out += stage_block(k)
    out += ["Сложность (43): среднее по моделям (зёрна × шаги) — деревьев, листьев, медиана времени обучения шага, сумма времени обучения по зёрнам и шагам; у основы — деревьев по шагам (зерно 42).", ""]
    out += tab(["версия", "входов", "деревьев", "листьев", "время шага, с (медиана)", "время ступени, с (сумма)", "деревьев основы"], [complexity(k) for k in ks]) + [""]
    out += controls_block()
    return out + [f"↺ Ступени независимы (R2 каждой против основы), а не накапливаются; {len(ks)} ступеней решено, поправка на множественность в R2 не заложена: принятие сопровождается контролями и N.", "",
                  "↺ Ряды g5, g22 начинаются 2017-01-03: в шагах 2017–2018 обучение без g (ограничение мощности, карточка разд. 4); dev-ряд g22 кончается 2021-11-30.", ""]


def geo(frames: list) -> pd.DataFrame:
    m = frames[0][["date", "ticker", "rv"]].copy()
    for i, fr in enumerate(frames):
        m = m.merge(fr[["date", "ticker", "f"]].rename(columns={"f": f"f{i}"}), on=["date", "ticker"], validate="one_to_one")
    m["f"] = np.exp(np.mean([np.log(m[f"f{i}"].to_numpy(float)) for i in range(len(frames))], axis=0))
    return m[["date", "ticker", "rv", "f"]]


def m17_full(frames: list) -> float:
    return sel.m17_pair(frames, frames, S.H, "full")["M17"]


def full_text() -> list:
    out = ["# C14_FULL — LightGBM h1, цикл C14, full 2017–2025", "", f"Статус: исследовательский результат (потолок); М17 full считается только у принятых по dev ступеней (70). Цель h1 {S.GOAL:.3f}. Снимок входов `{inputs_sha()}`.", ""]
    acc = [k for k in decided() if chain.dec(k)["accepted"]]
    if not acc:
        return out + ["Принятых ступеней нет (ни одна не прошла R2 на dev): full не считался, `.full`-строки в реестр не вносились.", ""]
    rows = []
    base = m17_full(sel.raw_frames([[S.OUT / f"{S.F2F_FULL}.h1.s0.parquet"]], S.H))
    for k in acc:
        if not all(p.exists() for p in S.files(k, "full")):
            rows.append([k, chain.dec(k)["pick"], "ряд full не посчитан", "", "", "", "", ""])
            continue
        raw, es = chain.raw_of(k, "full")
        fin = cal.final_frames(raw, es, chain.dec(k)["pick"], S.label(k), S.H)
        m, gm = sel.m17_pair(raw, fin, S.H, "full")["M17"], m17_full([geo(fin)])
        rows.append([k, chain.dec(k)["pick"], f(m), f(gm), f(base), S.GOAL, "да" if gm <= S.GOAL else "нет", f"{100 * (gm / base - 1):+.2f}"])
    return out + tab(["ступень", "КЛ", "М17 full (среднее потерь зёрен, (61))", "М17 full (геом. среднее прогнозов)", "М17 full итога основы F2f", "цель", "цель достигнута (геом.)", "против F2f, %"], rows) + [""]


def build(scope: str) -> str:
    return "\n".join(dev_text() if scope == "dev" else full_text()) + "\n"


def check(scope: str) -> int:
    ok = PATH[scope].exists() and PATH[scope].read_text() == build(scope)
    print(f"{PATH[scope].name}: " + ("совпадает с пересборкой" if ok else "РАСХОДИТСЯ с пересборкой"))
    return 0 if ok else 1


def main(a: list) -> int:
    if len(a) == 2 and a[0] in ("--write", "--check") and a[1] in PATH:
        if a[0] == "--check":
            return check(a[1])
        PATH[a[1]].write_text(build(a[1]))
        print(f"записан {PATH[a[1]].name}")
        return 0
    print("python3 -m models_v2.gl3v.t3c14.report --write|--check dev|full")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
