"""Режимы --table, --check, --dump-check, --control листа В20-IC: счёт готовых ступеней, таблицы, запись и сверка (--check ничего не пишет). Таблицы пишутся только при готовых 540 обучениях;
при неполном наборе печатается счёт готовых ступеней («частично») и ничего не записывается. Построение таблиц — функции `lgbm_h22s.outputs` (импорт, не правятся), ряды — `score.Ctx`."""
from __future__ import annotations

import json

import pandas as pd

from models_v2.gl3v.lgbm_h22bag import define as DB, score as SB
from models_v2.gl3v.lgbm_h22ic import define as D, score as SC, store as ST
from models_v2.gl3v.lgbm_h22n import panel
from models_v2.gl3v.lgbm_h22s import matrix as M, outputs as OS, score as SS

DOC = ST.REPO / "docs/plany/lgbm/gipotezy_h22_r14"
FILES = ("IC_A_odinochnye.csv", "IC_B_sravnenie.csv", "IC_VERDICT.csv", "IC_SVODKA.csv", "IC_META.csv")
CONTROL_FILE = "IC_KONTROL.csv"


def ready_stages(root, mats) -> list:
    return [r["stage"] for r in ST.status(root, mats=mats) if r["models_done"] == r["models_total"]]


def compute(root, mats: ST.Mats, ready: list, out=ST.OUT) -> dict:
    w = SB.build_world(root)
    Dd, S = w["D"], w["S"]
    keys, cb = SB.Keys(mats.get(ready[0])[0], Dd), {}
    if len({M.rows_sha(mats.get(s)[0]) for s in ready}) != 1:
        raise SystemExit("отказ: строки пар разных ступеней не совпали")
    bag1 = SB.singles(root, w, keys, cb)
    SB.bag_series(root, w, keys, cb, "BAG8", range(1, 9), True)
    SB.bag_series(root, w, keys, cb, "BAG", range(1, DB.B + 1), True)
    by = {Y: SB.year_m17(Dd, S["ENS.ALL"], Y) for Y in SS.YEARS}
    bag8 = bag1[bag1["b"] <= 8]
    c = SC.Ctx(root, mats, keys, out)
    blocks = {st: SS.stage_block(w, c, st, by, float(bag8["M17_dev"].max() - bag8["M17_dev"].min())) for st in ready}
    for st, b in blocks.items():
        if all(b["rule"].values()):
            b["k1"] = SS.k1_row(w, st)
    return {"w": w, "bag1": bag1, "bag8": bag8, "blocks": blocks, "ready": ready, "mats": mats, "root": root, "ctx": c, "keys": keys}


def meta_table(root, mats) -> pd.DataFrame:
    dsha, code, rows = panel.data_sha(root), ST.code_sha(), []
    for (st, m, Y, s, b) in ST.jobs():
        k = ST.key_of(st, m, Y, s, b, dsha, mats.get(st)[4], code, ST.cons_of(st, m, mats.get(st)[3]))
        rows.append(json.loads(ST.path_of(st, m, Y, s, b, k, "json").read_text()))
    d = pd.DataFrame(rows)[["stage", "member", "year", "seed", "b", "n_inputs", "n_fit_split", "n_use", "n_drop", "frac_drop", "n_trees", "trees_mixed", "trees_own", "trees_ext", "wall_s",
                            "max_tp_fit", "max_date_test", "n_test"]]
    return d.sort_values(["stage", "member", "year", "seed", "b"]).reset_index(drop=True)


def texts(R: dict) -> dict:
    f = OS.FMT
    return {"IC_A_odinochnye.csv": OS.table_a(R).to_csv(index=False, float_format=f), "IC_B_sravnenie.csv": OS.table_b(R).to_csv(index=False, float_format=f),
            "IC_VERDICT.csv": OS.verdict_rows(R).to_csv(index=False), "IC_SVODKA.csv": OS.svodka(R).to_csv(index=False, float_format=f),
            "IC_META.csv": meta_table(R["root"], R["mats"]).to_csv(index=False, float_format="%.3f")}


def dump_check(root, mats) -> int:
    """Разбор дампов: по метам всех готовых моделей — деревья со смешением групп. У H22-71 / H22-71K обязано быть 0; у H22-72 / H22-72K — описательно (ограничения взаимодействий нет)."""
    dsha, code, rows = panel.data_sha(root), ST.code_sha(), []
    for st in D.STAGES + D.CONTROLS:
        cols, msha = mats.get(st)[3], mats.get(st)[4]
        for (_, m, Y, s, b) in ST.jobs((st,)):
            k = ST.key_of(st, m, Y, s, b, dsha, msha, code, ST.cons_of(st, m, cols))
            if ST.have(st, m, Y, s, b, k):
                rows.append({"stage": st, "member": m, **json.loads(ST.path_of(st, m, Y, s, b, k, "json").read_text())})
    d = pd.DataFrame(rows)
    if d.empty:
        print("dump: нет готовых моделей")
        return 3
    g = d.groupby(["stage", "member"]).agg(models=("n_trees", "size"), trees=("n_trees", "sum"), mixed=("trees_mixed", "sum"), own_only=("trees_own", "sum"), ext_only=("trees_ext", "sum"))
    print(g.to_string())
    ic = d[d["stage"].isin(("H22-71", "H22-71K"))]
    ok = int(ic["trees_mixed"].sum()) == 0
    print(f"dump: {'OK' if ok else 'НАРУШЕНО'} (у ступеней с ограничением взаимодействий смешанных деревьев {int(ic['trees_mixed'].sum())} из {int(ic['n_trees'].sum())}; моделей {len(ic)})")
    return 0 if ok else 1


def control(root, mats) -> int:
    ready = [r["stage"] for r in ST.status(root, mats=mats, stages=D.STAGES + D.CONTROLS) if r["models_done"] == r["models_total"]]
    if not all(s in ready for s in D.STAGES + D.CONTROLS):
        print(f"отказ: контроли требуют готовых ступеней и контролей; готовы {ready}")
        return 3
    w = SB.build_world(root)
    keys = SB.Keys(mats.get("H22-71")[0], w["D"])
    t = SC.control_rows(root, w, SC.Ctx(root, mats, keys), mats)
    print(t.T.to_string())
    (DOC / CONTROL_FILE).write_text(t.to_csv(index=False, float_format=OS.FMT))
    print("write:", CONTROL_FILE)
    return 0


def main(mode: str, root) -> int:
    mats = ST.Mats(root)
    if mode == "--dump-check":
        return dump_check(root, mats)
    if mode == "--control":
        return control(root, mats)
    ready = ready_stages(root, mats)
    if not ready:
        print("отказ: ни одна ступень не готова (270 обучений на ступень); таблицы не считаются")
        return 3
    R = compute(root, mats, ready)
    print(OS.table_b(R).to_string())
    print(OS.svodka(R).T.to_string())
    print(OS.verdict_rows(R).to_string())
    if len(ready) < len(D.STAGES):
        print(f"частично: готовы ступени {ready}; таблицы не записываются (ждут 540)")
        return 3
    T = texts(R)
    if mode == "--table":
        for n, t in T.items():
            (DOC / n).write_text(t)
        for st in ready:
            R["w"]["D"][["date", "ticker", "rv"]].assign(f=R["w"]["S"][f"{st}.A8.ALL"]).to_parquet(ST.OUT / f"{st}_A8.h22.dev.parquet", index=False)
        print("write:", *T)
        return 0
    bad = [n for n, t in T.items() if not (DOC / n).exists() or (DOC / n).read_text() != t]
    print("check: OK" if not bad else f"check: РАСХОЖДЕНИЕ {bad}")
    return 1 if bad else 0
