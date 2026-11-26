"""T3, цикл 1: итог F (цепочка принятых ступеней), плато соседей, контроли C1 (к1) и C2 (к2), устойчивость R6, таблица.

Запуск: OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.t3.fstage <h> spec | run | table
F на dev: 3 seed; full — не запускается (по протоколу его открывает дирижёр после теста и проверки).
"""
from __future__ import annotations

import json
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, reestr, stats
from models_v2.gl3v.t3 import core, eng, keys, post, s4, stage

CODE = eng.code_sha(eng.__file__, core.__file__, post.__file__, stage.__file__, s4.__file__, __file__)
NB = (("num_leaves", 1.5, "mul"), ("min_child_samples", 2.0, "mul"), ("learning_rate", 1.5, "mul"), ("colsample_bytree", 0.2, "add"))


def accepted_s4(h):
    recs = [json.loads(x) for x in stage.paths(h)[1].read_text().splitlines()]
    c = []
    for v in ("S4a", "S4s", "S4b"):
        r = [x for x in recs if x["cfg"] == v]
        if r and r[-1]["chain"]["verdict"] == "accept":
            c.append((r[-1]["chain"]["gain_pct"], v))
    c.sort(reverse=True)
    if not c:
        return None
    if len(c) > 1 and c[0][0] - c[1][0] < 0.5:
        simple = {"S4b": 3, "S4a": 4, "S4s": 4}
        return min((c[0][1], c[1][1]), key=lambda v: simple[v])
    return c[0][1]


def final_spec(h):
    ch = stage.chain_get(h)
    spec, v = dict(ch["spec"]), accepted_s4(h)
    if v:
        spec["hp_by_year"] = {str(Y): hp for Y, hp in s4.choices(h, v).items()}
    return spec, ch["k"], v


def hp_of(spec, h, Y):
    base = {k: core.load_params(h)[k] for k, _, _ in NB}
    return {**base, **spec["hp_by_year"].get(str(Y), {})}


def neighbor(spec, h, axis, f, kind, sign):
    out = {**spec, "hp_by_year": {}}
    for Y in range(2017, 2022):
        hp = hp_of(spec, h, Y)
        v = hp[axis]
        v = v * f ** sign if kind == "mul" else min(1.0, max(0.1, v + sign * f))
        hp = {**hp, axis: int(round(v)) if axis in ("num_leaves", "min_child_samples") else float(v)}
        out["hp_by_year"][str(Y)] = {**spec["hp_by_year"].get(str(Y), {}), **hp}
    return out


def d1_series(fc):
    L = evalq.align({"x": fc})
    return float(evalq.d1(L, ["x"], years=post.YEARS)["x"])


C1_IDS = ("T3.C1", "T3.C1.r2")  # первый id (прежний) испорчен: ряд записан раньше регистрации (reg → ряд проверяется по mtime)


def c1_state(i, h) -> str:
    """free — не зарегистрирован; resume — зарегистрирован, ряда нет; done — ряд не старше регистрации; bad — ряд записан до регистрации."""
    reg = [r for r in reestr.read() if r["kind"] == "reg" and r["id"] == i and r["h"] == str(h)]
    p = eng.OUT / f"{i}.h{h}.s0.parquet"
    if not reg:
        return "free"
    if not p.exists():
        return "resume"
    return "done" if p.stat().st_mtime >= datetime.fromisoformat(reg[0]["time"]).timestamp() else "bad"


def c1_pick(h):
    for i in C1_IDS:
        if (s := c1_state(i, h)) != "bad":
            return i, s
    raise RuntimeError(f"h={h}: все id контроля к1 {C1_IDS} испорчены — добавить следующий (.rN)")


def c1_run(h, spec, kind):
    """Контроль к1: регистрация (новый id, если прежний испорчен) → расчёт → результат. Возвращает (id, D1)."""
    i, st = c1_pick(h)
    p = eng.OUT / f"{i}.h{h}.s0.parquet"
    if st == "free":
        reestr.register(i, "T3", "1", "dev", CODE, eng.spec_sha({"c1": spec}, h, ()), "к1: расширяющееся среднее ln RV по бумаге (fit-часть)", h=h)
    if st != "done":
        pr, X, y, _ = eng.matrix(h, spec["feat"])
        keys.refuse_overwrite(p)
        post.control_c1(pr, y, lambda q, Y: eng.make_split(q, Y, spec), kind).to_parquet(p)
    d1 = d1_series(pd.read_parquet(p))
    if not any(r["kind"] == "res" and r["id"] == i and r["h"] == str(h) for r in reestr.read()):
        reestr.record(i, d1, h=h)
    return i, d1


def series(nm, sp, h, kind):
    """Сосед плато / перестановка к2 (часть F, C2): с диска — только если спецификация в JSON совпала с ожидаемой; иначе расчёт. D1 ряда."""
    p = eng.OUT / f"{nm}.h{h}.s42.parquet"
    if not p.exists():
        eng.run(nm, sp, h, 42, kind=kind)
    elif not keys.json_matches(eng.OUT, nm, h, (42,), sp, kind):
        raise keys.CacheKeyError(f"{nm} h={h}: спецификация в JSON ряда не совпала с ожидаемой — считать под новым именем")
    return d1_series(pd.read_parquet(p))


def run(h):
    spec, kind, v4 = final_spec(h)
    S = stage.SEEDS3
    stage.ensure_run("T3.F", spec, h, S, f"F dev: цепочка принятых ступеней; S4={v4}; K={kind}", kind=kind)
    f_d1 = d1_series(stage.load_fc("T3.F", h, (42,))[42])
    # плато соседей (dev, 1 seed) — часть конфигурации F
    pl = {}
    for axis, f, k in NB:
        for sign in (1, -1):
            nm = f"T3.Fnb.{axis}.{'p' if sign > 0 else 'm'}"
            pl[nm] = series(nm, neighbor(spec, h, axis, f, k, sign), h, kind)
    c1_id, c1_d1 = c1_run(h, spec, kind)  # контроль к1: регистрация до расчёта
    # контроль к2: 19 блочных перестановок, 1 seed, спецификация F
    if not stage.is_registered("T3.C2", h):
        reestr.register("T3.C2", "T3", "1", "dev", CODE, eng.spec_sha({"c2": spec}, h, (42,)), "к2: 19 блочных перестановок признаков (блок 22), seed 1…19", h=h)
    c2 = {k: series(f"T3.C2p{k}", {**spec, "perm": k}, h, kind) for k in range(1, 20)}
    p_c2 = (1 + sum(1 for v in c2.values() if v <= f_d1)) / 20
    reestr.record("T3.C2", float(np.mean(list(c2.values()))), h=h)
    out = {"h": h, "spec": spec, "S4": v4, "F_D1_seed42": f_d1, "plateau": pl, "C1_id": c1_id, "C1_D1": c1_d1, "C2_D1": c2, "C2_p": p_c2}
    (stage.DOC / f"F_h{h}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    print(json.dumps({k: out[k] for k in ("S4", "F_D1_seed42", "C1_D1", "C2_p")}, default=float))


def table(h):
    """Сводка F: D1/D2 по годам, к S1a и печатной (S0), DM, бумаги, R6, R9."""
    ch = stage.chain_get(h)
    S = stage.SEEDS3
    fr = {f"F{s}": f for s, f in stage.load_fc("T3.F", h, S).items()}
    fr |= {f"S1a{s}": f for s, f in stage.load_fc(stage.S1A, h, S).items()}
    fr["S0"] = pd.read_parquet(eng.OUT / f"T3.S0.h{h}.s42.parquet")
    fr["C1"] = pd.read_parquet(eng.OUT / f"{c1_pick(h)[0]}.h{h}.s0.parquet")  # действующий id к1 (после исправления — T3.C1.r2)
    L = evalq.align(fr)
    for n in ("F", "S1a"):
        L[n] = L[[f"{n}{s}" for s in S]].mean(axis=1)
    names = ["F", "S1a", "S0", "C1"]
    Y = list(post.YEARS)
    d1, d2 = evalq.d1(L, names, years=Y), evalq.d2(L, names, years=Y)
    by = evalq.by_year(L, names).loc[Y]
    bt = evalq.by_ticker(L, names, Y)
    dm = {b: stats.dm(L, b, "F", h) for b in ("S1a", "S0")}
    d1s = evalq.d1(L, [f"F{s}" for s in S], years=Y)
    fs = [d1s[f"F{s}"] for s in S]
    no2020 = L[L["year"] != 2020]
    f42 = fr["F42"].set_index(["date", "ticker"])["f"].reindex(pd.MultiIndex.from_frame(L[["date", "ticker"]])).to_numpy()
    ratio = L.assign(r=L["rv"].to_numpy() / f42).groupby(["ticker", "year"])["r"].median()
    top = L.groupby("date")["F"].mean().nlargest(22).index
    L22 = L[~L["date"].isin(top)]
    r6 = {"better_than_S1a_years": int((by["F"] < by["S1a"]).sum()), "better_than_S0_years": int((by["F"] < by["S0"]).sum()),
          "better_than_S1a_tickers": int((bt["F"] < bt["S1a"]).sum()), "better_than_S0_tickers": int((bt["F"] < bt["S0"]).sum()),
          "D1_no2020_F": float(evalq.d1(no2020, ["F"], years=[2017, 2018, 2019, 2021])["F"]),
          "D1_no2020_S1a": float(evalq.d1(no2020, ["S1a"], years=[2017, 2018, 2019, 2021])["S1a"]),
          "seed_range_pct": float((max(fs) - min(fs)) / np.mean(fs) * 100)}
    out = {"h": h, "D1": d1.to_dict(), "D2": d2.to_dict(), "by_year": by.round(4).to_dict(), "gain_vs_S1a_pct": float(evalq.rel_adv(d1["F"], d1["S1a"])),
           "gain_vs_S0_pct": float(evalq.rel_adv(d1["F"], d1["S0"])), "dm_nw_p1_vs_S1a": dm["S1a"]["nw"]["p1"], "dm_nw_p1_vs_S0": dm["S0"]["nw"]["p1"],
           "dm_simple_p1_vs_S1a": dm["S1a"]["simple"]["p1"], "R6": r6, "D1_without_22_dates": float(evalq.d1(L22, ["F"], years=Y)["F"]),
           "scale_share_median_ratio_outside_0.5_2": float(((ratio < 0.5) | (ratio > 2)).mean())}
    (stage.DOC / f"F_h{h}_table.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(out, ensure_ascii=False, default=float, indent=1))


if __name__ == "__main__":
    hh, cmd = int(sys.argv[1]), sys.argv[2]
    {"spec": lambda h: print(json.dumps(final_spec(h), indent=1, default=float)), "run": run, "table": table,
     "c1": lambda h: print(json.dumps(dict(zip(("C1_id", "C1_D1"), c1_run(h, *final_spec(h)[:2])))))}[cmd](hh)
