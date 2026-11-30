"""T3C12: отчёты C12_DEV.md и C12_FULL.md из рядов и решений (генератор; числа — только из рядов, мет и `C12_DECISIONS.json`).

python3 -W ignore -m models_v2.gl3v.t3c12.report --write|--check dev|full    (--check ничего не пишет; неизвестный флаг — rc 2 без записи)
N — по строкам `T3c12.*` решённых ступеней (класс № 178/215); sha кода — из записи расчёта (мета рядов), а не живого кода (№ 230 а).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.t2s4 import reg, sel
from models_v2.gl3v.t2s4.report import f, tab
from models_v2.gl3v.t3c12 import cal, chain, spec as S

PATH = {"dev": S.DOC / "C12_DEV.md", "full": S.DOC / "C12_FULL.md"}
CONTROLS = S.DOC / "C12_CONTROLS.json"
YEARS = list(range(2017, 2022))


def decided() -> list:
    return [k for h in (22, 1) for k in S.ORDER[h] if chain.dec(k)]


def own_ids() -> list:
    ids = []
    for h in (22, 1):
        ks = [k for k in S.ORDER[h] if chain.dec(k)]
        if ks:
            ids += [f"{S.PREFIX}.CARD@{h}"] + [i for k in ks for i in [S.label(k)] + [f"{S.label(k)}.{v}" for v in S.cals(k)]]
    return ids


def counts() -> int:
    have = {f"{r['id']}@{r['h']}" if r["id"].endswith("CARD") else r["id"] for r in reestr.read() if r["kind"] == "reg"}
    miss = [i for i in own_ids() if i not in have]
    assert not miss, f"в реестре нет строк {miss}"
    return len(own_ids())


def code_shas(scope: str = "dev") -> str:
    out = set()
    for k in decided():
        for s in S.SEEDS:
            p = S.meta_path(k, scope, s)
            if S.own_series(k) and p.exists():
                out.add(json.loads(p.read_text())["code_sha"][:12])
    return ", ".join(sorted(out)) or "—"


def inputs_sha() -> str:
    fs = [S.CARD, S.DECISIONS] + [p for k in decided() for p in S.files(k, "dev")] + [p for h in {S.STAGES[k][0] for k in decided()} for p in S.base_files(h)]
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


def base_meta(h: int) -> list:
    return json.loads((S.OUT / f"{S.BASE[h][0]}.h{h}.s42.json").read_text())["steps"]


def complexity(k: str, h: int) -> list:
    md, bs = chain.models(k), base_meta(h)
    bt = f"{np.mean([m['n_trees'] for m in bs]):.0f}"
    if not md:
        return [S.label(k), 234, "—", "—", "—", "—", bt]
    return [S.label(k), md[0]["n_features"], f"{np.mean([m['n_trees'] for m in md]):.0f}", f"{np.mean([m['leaves'] for m in md]):.0f}", f"{np.median([m['fit_sec'] for m in md]):.1f}",
            f"{sum(m['fit_sec'] for m in md):.0f}", bt]


def stage_block(k: str) -> list:
    d, h = chain.dec(k), S.STAGES[k][0]
    m = d["r2"]
    raw, es = chain.raw_of(k)
    cand = cal.final_frames(raw, es, d["pick"], S.label(k), h)
    base = chain.base_fin(h)
    out = [f"### {k} (h{h}): {S.STAGES[k][4]}", "", f"Решение: **{verdict(d)}**. КЛ ступени {d['pick']}; М17 dev {f(d['dev']['M17'])} против основы {f(d['base_dev']['M17'])} "
           f"({100 * (d['dev']['M17'] / d['base_dev']['M17'] - 1):+.2f} %); D1 dev {m['D1_cand']:.4f} против {m['D1_base']:.4f}.", ""]
    out += tab(["условие R2", "значение", "выполнено"], [[t, v, "да" if ok else "нет"] for t, v, ok in r2_flags(m)]) + [""]
    out += ["Потери по годам (D1 по годам; среднее потерь трёх зёрен; с выбранной КЛ):", ""] + tab(["год", "основа", k, "эффект, %"], year_rows(base, cand)) + [""]
    out += [f"Калибровки на собственном ряде `{S.label(k)}` (правило (24); КЛ0 — без поправки):", ""] + cal_table(d["cal_rows"]) + [""]
    return out


def status_lines() -> list:
    return [f"- {k} (h{S.STAGES[k][0]}): {chain.status(k)}" for h in (22, 1) for k in S.ORDER[h]]


def controls_block() -> list:
    acc = [k for k in decided() if chain.dec(k)["accepted"]]
    if not acc:
        return ["Контроли к1 и к2 — принятых ступеней нет: не считались (карточка, разд. 5).", ""]
    if not CONTROLS.exists():
        return [f"Принятые ступени {acc}: контроли к1/к2 обязательны (карточка, разд. 5) и в этом отчёте не посчитаны — передача.", ""]
    c = json.loads(CONTROLS.read_text())
    return ["Контроли принятых ступеней (в решение не входят):", ""] + tab(["ступень", "к1: основа против ступени+к1", "к2 p по перестановкам", "статус"], [[r["id"], r["k1"], r["k2"], r["status"]] for r in c["rows"]]) + [""]


def dev_text() -> list:
    head = ["# C12_DEV — LightGBM h22 и h1: набор признаков и калибровка уровня (КЛБ); калибровка по (24), R2 против основы, dev 2017–2021", ""]
    ks = decided()
    if not ks:
        return head + ["Решений ступеней ещё нет.", ""]
    out = head + [f"Статус: разработка 2018–2021 (строгое окно t⁺ ≤ 31.12.2021), исследовательский результат (потолок); окно 2022–2025 просмотрено (70). Карточка `T3/C12/CARD.md`, регистрация до счёта; "
                  f"строк реестра `{S.PREFIX}.*` решённых ступеней (reg, карточки по h и КЛ-пары): {counts()}. sha кода расчёта (из мет рядов) `{code_shas()}`; снимок входов `{inputs_sha()}`. LightGBM `n_jobs = 1`; "
                  "потери трёх зёрен усредняются (61). Основы: h22 — `T3c3.NOES` без калибровки (КЛ0; итог цикла 3 — F3, геометрическое среднее зёрен), h1 — `T3c2.RG4` (K1p в ряду). "
                  f"КЛБ: окно {S.KLB_W} сессий, рамка |ln c| ≤ {S.KLB_B}, шаг ≤ {S.KLB_STEP} за сессию, минимум {S.KLB_MIN} пар.", ""]
    rows = []
    for k in ks:
        d = chain.dec(k)
        m = d["r2"]
        rows.append([k, S.STAGES[k][0], d["pick"], f(d["dev"]["M17"]), f(d["base_dev"]["M17"]), f"{m['gain_pct']:+.2f}", m["years_better"], f"{m['worst_year_pct']:+.2f}", m["tickers_better"], f"{m['dm_nw_p1']:.3f}",
                     "да" if m["seeds_all_better"] else "нет", "принята" if d["accepted"] else "нет"])
    out += tab(["ступень", "h", "КЛ", "М17 dev", "М17 dev основы", "эффект D1, %", "лет лучше", "худший год, %", "бумаг лучше", "DM p1", "зёрна", "R2"], rows) + [""]
    out += ["Состав ступеней (правило карточки, разд. 3):", ""] + status_lines() + ["", "Порог (а) не двигается; «почти прошла» не принимается.", ""]
    for k in ks:
        out += stage_block(k)
    out += ["Сложность (43): среднее по моделям (зёрна × шаги) — деревьев, листьев, медиана времени обучения шага, сумма времени обучения по зёрнам и шагам; у основы — деревьев по шагам (зерно 42).", ""]
    out += tab(["версия", "входов", "деревьев", "листьев", "время шага, с (медиана)", "время ступени, с (сумма)", "деревьев основы"], [complexity(k, S.STAGES[k][0]) for k in ks]) + [""]
    out += controls_block()
    out += [f"↺ Ступени независимы (R2 каждой против основы), а не накапливаются; {len(ks)} ступеней решено, поправка на множественность в R2 не заложена: принятие сопровождается контролями и N.", "",
            "↺ До регистрации измерялось только техническое: тесты на синтетике и состав признаков по именам столбцов (карточка, разд. 1 п. 2); качества ступеней и full не считалось.", "",
            "↺ Диагностика остатка на dev для выбора групп h1 заменена прямой пробой групп (карточка, разд. 8 п. 3).", ""]
    return out


def geo(frames: list) -> pd.DataFrame:
    m = frames[0][["date", "ticker", "rv"]].copy()
    for i, fr in enumerate(frames):
        m = m.merge(fr[["date", "ticker", "f"]].rename(columns={"f": f"f{i}"}), on=["date", "ticker"], validate="one_to_one")
    m["f"] = np.exp(np.mean([np.log(m[f"f{i}"].to_numpy(float)) for i in range(len(frames))], axis=0))
    return m[["date", "ticker", "rv", "f"]]


def m17_full(frames: list, h: int) -> float:
    return sel.m17_pair(frames, frames, h, "full")["M17"]


def full_text() -> list:
    out = ["# C12_FULL — LightGBM h22 и h1, цикл C12, full 2017–2025", "", f"Статус: исследовательский результат (потолок); М17 full считается только у принятых по dev ступеней (70). Цели: h22 {S.GOALS[22]:.3f}, h1 {S.GOALS[1]:.3f}. "
           f"Снимок входов `{inputs_sha()}`.", ""]
    acc = [k for k in decided() if chain.dec(k)["accepted"]]
    if not acc:
        return out + ["Принятых ступеней нет (ни одна не прошла R2 на dev): full не считался, `.full`-строки в реестр не вносились.", ""]
    rows = []
    for k in acc:
        h = S.STAGES[k][0]
        base = m17_full(sel.raw_frames([[S.OUT / f"{S.BASE[h][2]}.h{h}.s0.parquet"]], h), h)
        if not all(p.exists() for p in S.files(k, "full")):
            rows.append([k, h, chain.dec(k)["pick"], "ряд full не посчитан", "", "", "", "", ""])
            continue
        raw, es = chain.raw_of(k, "full")
        fin = cal.final_frames(raw, es, chain.dec(k)["pick"], S.label(k), h)
        m, gm, g = sel.m17_pair(raw, fin, h, "full")["M17"], m17_full([geo(fin)], h), S.GOALS[h]
        rows.append([k, h, chain.dec(k)["pick"], f(m), f(gm), f(base), g, "да" if gm <= g else "нет", f"{100 * (g - gm) / g:+.1f}"])
    return out + tab(["ступень", "h", "КЛ", "М17 full (среднее потерь зёрен, (61))", "М17 full (геом. среднее прогнозов)", "М17 full итога основы", "цель", "цель достигнута (геом.)", "S = 100·(цель − факт)/цель, %"], rows) + [""]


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
    print("python3 -m models_v2.gl3v.t3c12.report --write|--check dev|full")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
