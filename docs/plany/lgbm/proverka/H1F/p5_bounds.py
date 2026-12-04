"""G5: границы обучения шага Y (независимый пересчёт по индексам make_split) + возмущение целей y пар с t⁺ ≥ 01.01.Y: прогнозы, ES, число деревьев шага Y не меняются.
Плюс: HP шагов (своя лог-медиана 2018–2021 против спецификации выпуска F2f full) и множитель K1p шага Y — по ES шага Y−1."""
import sys
sys.path.insert(0, "docs/plany/lgbm/proverka/H1F")
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import pc
from models_v2.gl3v.t3 import eng

inp, _ = pc.inputs()
pr, X, y, off, valid, cols = inp
F = pd.read_parquet(pc.SCR / "mine_vol_full.parquet")
X2 = np.hstack([X, pc.attach(pr, F)])
sp = pc.spec_full()
ok = True
rows = []
for Y in pc.YEARS:
    fit, es, test, ref = eng.make_split(pr, Y, sp)
    d, tp = pr["date"], pr["tp"]
    e1, e2 = pd.Timestamp(Y - 2, 12, 31), pd.Timestamp(Y - 1, 12, 31)
    c = {
        "fit t⁺ ≤ 31.12.(Y−2)": bool(tp[fit].max() <= e1),
        "es: год даты Y−1 и t⁺ ≤ 31.12.(Y−1)": bool((d[es].dt.year == Y - 1).all() and tp[es].max() <= e2),
        "ref (TR-финал) t⁺ ≤ 31.12.(Y−1), все закрытые пары": bool(tp[ref].max() <= e2 and len(ref) == int((tp <= e2).sum())),
        "fit ∩ es = ∅, es ⊂ ref": bool(not set(fit) & set(es) and set(es) <= set(ref)),
        "в fit/es/ref нет ни даты, ни t⁺ из года Y и позже": bool(all((d[i].dt.year < Y).all() and (tp[i].dt.year < Y).all() for i in (es, ref)) and (d[fit].dt.year < Y).all() and (tp[fit] <= e1).all()),
        "тест: год даты Y": bool((d[test].dt.year == Y).all()),
    }
    for s in pc.SEEDS:
        m = pickle.load(open(pc.step_paths("honest", s, Y), "rb"))
        mc, mt = m["chain"]["meta"], m["tr"]["meta"]
        c[f"s{s}: max_tp_fit цепочки/TR ≤ 31.12.(Y−2)"] = bool(pd.Timestamp(mc["max_tp_fit"]) <= e1 and pd.Timestamp(mt["max_tp_fit"]) <= e1)
        c[f"s{s}: max_tp_ref TR ≤ 31.12.(Y−1)"] = bool(pd.Timestamp(mt["max_tp_ref"]) <= e2 and mt["n_ref"] == len(ref))
        c[f"s{s}: n_trees TR = best_iteration первой модели"] = bool(mt["n_trees"] == max(1, mt["best_iteration"]) and mt["n_trees"] == mc["n_trees"] == mc["best_iteration"])
    ok &= all(c.values())
    rows.append((Y, c))
    print(Y, "проверок", len(c), "все True:", all(c.values()), [k for k, v in c.items() if not v])

# возмущение целей: пары с t⁺ ≥ 01.01.Y получают другой y (в обучающие, ES и финальные выборки шага Y они не должны попадать)
print("возмущение y пар с t⁺ ≥ 01.01.Y (y*7 для строк с t⁺ в годах ≥ Y), seed 42:")
for Y in (2019, 2022, 2025):
    tgt = (pr["tp"] >= pd.Timestamp(Y, 1, 1)).to_numpy()
    y2, off2 = y.copy(), off.copy()
    y2[tgt] = y2[tgt] + 5.0          # цель в ln-шкале: сдвиг +5 ≈ ×148
    inp2 = (pr, X, y2, off2, valid, cols)
    r = pc.run_step(inp2, X2, sp, 42, Y)
    base = pickle.load(open(pc.step_paths("honest", 42, Y), "rb"))
    same = {}
    for sub in ("chain", "tr"):
        same[sub] = bool(np.array_equal(r[sub]["test"]["f"].to_numpy(), base[sub]["test"]["f"].to_numpy())
                         and np.array_equal(r[sub]["es"]["f_es"].to_numpy(), base[sub]["es"]["f_es"].to_numpy())
                         and r[sub]["meta"]["n_trees"] == base[sub]["meta"]["n_trees"])
    n_changed = int(tgt.sum())
    print(f"  шаг {Y}: возмущено целей {n_changed}; прогнозы теста, ES и число деревьев без изменений: {same}")
    ok &= all(same.values())

# K1p шага Y — по ES шага Y−1
print("K1p: множитель шага Y из ES шага Y−1 (пересчёт своей формулой) против отношения рядов:")
from models_v2.gl3v.t3 import core  # noqa: E402
mc = {}
for Y in pc.YEARS:
    sc = pickle.load(open(pc.step_paths("honest", 42, Y), "rb"))
    mc[Y] = sc
es_all = pd.concat([mc[Y]["chain"]["es"] for Y in pc.YEARS], ignore_index=True)
for Y in (2017, 2022, 2025):
    prev = es_all[es_all["step"] == Y - 1]
    mine = 1.0 if len(prev) == 0 else float(np.exp(np.var(np.log(prev["rv"] + core.EPS) - np.log(prev["f_es"]), ddof=1) / 2))
    raw = mc[Y]["chain"]["test"]
    ass = pd.read_parquet(pc.SCR / "honest_chain.s42.parquet")
    ass = ass[ass["date"].dt.year == Y].merge(raw, on=["date", "ticker"], suffixes=("_k", "_r"))
    ratio = (ass["f_k"] / ass["f_r"])
    good = bool(np.allclose(ratio, mine, rtol=1e-12))
    ok &= good
    print(f"  Y={Y}: множитель в ряде {ratio.iloc[0]:.9f}, своя формула по ES шага Y−1: {mine:.9f}, совпало: {good}; ES-строк шага Y−1 {len(prev)}")

# HP: своя лог-медиана 2018–2021 против спецификации выпуска
chain = json.loads(Path("docs/otchety/gl3v/T3/C2/chain_h1.json").read_text())["spec"]["hp_by_year"]
hp21 = [chain[str(Y)] for Y in range(2018, 2022)]
med = {}
for k in hp21[0]:
    v = np.array([h[k] for h in hp21], float)
    m = float(np.exp(np.median(np.log(v)))) if k in ("num_leaves", "min_child_samples", "learning_rate", "reg_alpha", "reg_lambda") else float(np.median(v))
    med[k] = int(round(m)) if k in ("num_leaves", "min_child_samples", "max_depth", "subsample_freq", "n_estimators") else m
hp_ok = all(sp["hp_by_year"][str(Y)] == med for Y in range(2022, 2027)) and all(sp["hp_by_year"][str(Y)] == chain[str(Y)] for Y in range(2017, 2022))
print("HP шагов 2022–2026 = своя медиана 2018–2021; 2017–2021 = chain_h1.json:", hp_ok)
ok &= hp_ok
print("G5", "OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
