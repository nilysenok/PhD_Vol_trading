"""Режимы --table, --check, --dump-check листа В22-REG: счёт готовых ступеней, таблицы, запись и сверка (--check ничего не пишет). Таблицы пишутся по готовым ступеням (270 обучений на ступень);
ступень, не дошедшая до 270, в таблицы не входит. Построение таблиц — функции `lgbm_h22s.outputs` (импорт, не правятся), ряды — `score.Ctx`; справочный ряд H22-63 — сохранённые ряды `h22s`."""
from __future__ import annotations

import json

import pandas as pd

from models_v2.gl3v.lgbm_h22bag import define as DB, score as SB
from models_v2.gl3v.lgbm_h22n import panel
from models_v2.gl3v.lgbm_h22r import define as D, score as SC, store as ST, undef as UN
from models_v2.gl3v.lgbm_h22s import matrix as M, outputs as OS, score as SS, store as S22

DOC = ST.REPO / "docs/plany/lgbm/gipotezy_h22_r17"
FILES = ("REG_A_odinochnye.csv", "REG_B_sravnenie.csv", "REG_VERDICT.csv", "REG_SVODKA.csv", "REG_SPRAVKA.csv", "REG_NECHISLO.csv", "REG_DIAGNOSTIKA.csv", "REG_DEREVYA.csv", "REG_META.csv")


def ready_stages(root, mats) -> list:
    return [r["stage"] for r in ST.status(root, mats=mats) if r["models_done"] == r["models_total"]]


def compute(root, mats: ST.Mats, ready: list, out=ST.OUT) -> dict:
    w = SB.build_world(root)
    Dd, S = w["D"], w["S"]
    keys, cb = SB.Keys(mats.get(ready[0])[0], Dd), {}
    m22 = S22.Mats(root)
    if len({M.rows_sha(mats.get(s)[0]) for s in ready} | {M.rows_sha(m22.get("H22-63")[0])}) != 1:
        raise SystemExit("отказ: строки пар разных ступеней не совпали")
    bag1 = SB.singles(root, w, keys, cb)
    SB.bag_series(root, w, keys, cb, "BAG8", range(1, 9), True)
    SB.bag_series(root, w, keys, cb, "BAG", range(1, DB.B + 1), True)
    by = {Y: SB.year_m17(Dd, S["ENS.ALL"], Y) for Y in SS.YEARS}
    bag8 = bag1[bag1["b"] <= 8]
    rng8 = float(bag8["M17_dev"].max() - bag8["M17_dev"].min())
    c = SC.Ctx(root, mats, keys, out)
    blocks, undef = {}, {}
    for st in ready:
        SS.stage_series(w, c, st, "A8", range(1, 9), True)
        if UN.is_undefined(w, st):  # прогноз не конечен: A8 не определена, правило не вычисляется (undef.py)
            SS.stage_series(w, c, st, "FULL", [0], True)
            for b in range(1, 9):
                SS.stage_series(w, c, st, f"b{b}", [b])
            undef[st] = UN.block(w, st, by)
        else:
            blocks[st] = SS.stage_block(w, c, st, by, rng8)
    SS.stage_block(w, SS.Ctx(root, m22, keys), "H22-63", by, rng8)  # справочный ряд H22-63 из сохранённых рядов h22s
    for st, b in blocks.items():
        if all(b["rule"].values()):
            b["k1"] = SS.k1_row(w, st)
    return {"w": w, "bag1": bag1, "bag8": bag8, "blocks": blocks, "undef": undef, "ready": ready, "mats": mats, "root": root, "ctx": c, "keys": keys, "by": by, "rng8": rng8}


def view(R: dict) -> dict:
    """Те же данные для функций `lgbm_h22s.outputs`: только ступени с определённой A8."""
    return {**R, "ready": list(R["blocks"])}


def meta_table(root, mats, ready, out=ST.OUT) -> pd.DataFrame:
    dsha, code, rows = panel.data_sha(root), ST.code_sha(), []
    for (st, m, Y, s, b) in ST.jobs(ready):
        rows.append(ST.load_meta(st, m, Y, s, b, dsha, mats.get(st)[4], code, out))
    cols = ["stage", "member", "year", "seed", "b", "n_inputs", "n_fit_split", "n_use", "n_drop", "frac_drop", "n_trees", "extra_trees", "ffbn", "linear_tree", "lin_lambda", "monotone", "lin_trees",
            "lin_leaves", "leaves", "wall_s", "max_tp_fit", "max_date_test", "n_test"]
    return pd.DataFrame(rows)[cols].sort_values(["stage", "member", "year", "seed", "b"]).reset_index(drop=True)


def svodka(R: dict) -> pd.DataFrame:
    V = view(R)
    d = OS.svodka(V) if V["ready"] else pd.DataFrame()
    if len(d):
        d = pd.concat([d, pd.DataFrame([SC.e_reads(b["range"], R["rng8"]) for b in R["blocks"].values()])], axis=1)
    u = pd.DataFrame([UN.svodka_row(R, b) for b in R["undef"].values()])
    d = pd.concat([d, u], ignore_index=True)
    d["порог_плохого_2020"] = SC.ens_bad_threshold(R["by"])
    return d


def table_a(R: dict) -> pd.DataFrame:
    return pd.concat([OS.table_a(view(R))] + [b["one"] for b in R["undef"].values()], ignore_index=True)


def table_b(R: dict) -> pd.DataFrame:
    return pd.concat([OS.table_b(view(R)), pd.DataFrame([r for b in R["undef"].values() for r in UN.table_b_rows(R, b)])], ignore_index=True)


def verdict_rows(R: dict) -> pd.DataFrame:
    d = OS.verdict_rows(view(R)) if R["blocks"] else pd.DataFrame()
    return pd.concat([d, pd.DataFrame([r for b in R["undef"].values() for r in UN.verdict_rows(b)])], ignore_index=True)


def texts(R: dict, out=ST.OUT) -> dict:
    f, w = OS.FMT, R["w"]
    ref = pd.concat([SC.ref_rows(w, st, "H22-63.A8.ALL") for st in R["blocks"]] + [SC.ref_full(w, st, "H22-63.A8.ALL") for st in R["undef"]], ignore_index=True)
    nonfin = pd.concat([UN.realizations_table(b) for b in R["undef"].values()], ignore_index=True) if R["undef"] else pd.DataFrame(columns=["ступень", "версия", "строк_с_прогнозом_не_конечным"])
    return {"REG_A_odinochnye.csv": table_a(R).to_csv(index=False, float_format=f), "REG_B_sravnenie.csv": table_b(R).to_csv(index=False, float_format=f),
            "REG_VERDICT.csv": verdict_rows(R).to_csv(index=False), "REG_SVODKA.csv": svodka(R).to_csv(index=False, float_format=f), "REG_SPRAVKA.csv": ref.to_csv(index=False, float_format=f),
            "REG_NECHISLO.csv": nonfin.to_csv(index=False), "REG_DIAGNOSTIKA.csv": UN.diagnostics(R["root"], R["mats"], R["ready"], out).to_csv(index=False, float_format="%.4f"),
            "REG_DEREVYA.csv": SC.trees_table(R["root"], R["mats"], R["ready"], out).to_csv(index=False, float_format="%.1f"),
            "REG_META.csv": meta_table(R["root"], R["mats"], R["ready"], out).to_csv(index=False, float_format="%.3f")}


def dump_check(root, mats, out=ST.OUT) -> int:
    """Параметры ступени присутствуют в каждой готовой модели (мета из строки модели при обучении): extra_trees / ffbn у H22-90, линейные листья и lambda у H22-91, монотонность 7 у MON."""
    dsha, code, rows = panel.data_sha(root), ST.code_sha(), []
    for st in D.STAGES:
        msha = mats.get(st)[4]
        for (_, m, Y, s, b) in ST.jobs((st,)):
            k = ST.key_of(st, m, Y, s, b, dsha, msha, code, ST.cons_of(st, m))
            if ST.have(st, m, Y, s, b, k, out):
                rows.append({"stage": st, "member": m, **json.loads(ST.path_of(st, m, Y, s, b, k, "json", out).read_text())})
    d = pd.DataFrame(rows)
    if d.empty:
        print("dump: нет готовых моделей")
        return 3
    g = d.groupby(["stage", "member"]).agg(models=("n_trees", "size"), trees=("n_trees", "sum"), extra=("extra_trees", "min"), ffbn=("ffbn", "min"), lin=("linear_tree", "min"), lin_trees=("lin_trees", "sum"),
                                           lin_leaves=("lin_leaves", "sum"), leaves=("leaves", "sum"), mono_min=("monotone", "min"), mono_max=("monotone", "max"))
    print(g.to_string())
    bad90 = d[(d["stage"] == "H22-90") & ((d["extra_trees"] != 1) | (d["ffbn"] != D.FFBN) | (d["linear_tree"] != 0))]
    bad91 = d[(d["stage"] == "H22-91") & (((d["member"] == "F3") & ((d["linear_tree"] != 1) | (d["lin_leaves"] <= 0))) | ((d["member"] == "MON") & ((d["linear_tree"] != 0) | (d["lin_leaves"] != 0))))]  # F3 — линейные листья есть, MON — нет
    mon = d[(d["member"] == "MON") & (d["monotone"] != 7)]
    ok = bad90.empty and bad91.empty and mon.empty
    print(f"dump: {'OK' if ok else 'НАРУШЕНО'} (моделей {len(d)}; без параметров H22-90 {len(bad90)}, H22-91: F3 без линейных листьев или MON с ними {len(bad91)}, MON без монотонности 7 {len(mon)})")
    return 0 if ok else 1


def main(mode: str, root) -> int:
    mats = ST.Mats(root)
    if mode == "--dump-check":
        return dump_check(root, mats)
    ready = ready_stages(root, mats)
    if not ready:
        print("отказ: ни одна ступень не готова (270 обучений на ступень); таблицы не считаются")
        return 3
    R = compute(root, mats, ready)
    print(table_b(R).to_string())
    print(svodka(R).T.to_string())
    print(verdict_rows(R).to_string())
    T = texts(R)
    if len(ready) < len(D.STAGES):
        print(f"частично: готовы ступени {ready} (файлы содержат только их)")
    if mode == "--table":
        for n, t in T.items():
            (DOC / n).write_text(t)
        for st in R["blocks"]:  # ряд A8 пишется только у ступеней, где он определён
            R["w"]["D"][["date", "ticker", "rv"]].assign(f=R["w"]["S"][f"{st}.A8.ALL"]).to_parquet(ST.OUT / f"{st}_A8.h22.dev.parquet", index=False)
        print("write:", *T)
        return 0
    bad = [n for n, t in T.items() if not (DOC / n).exists() or (DOC / n).read_text() != t]
    print("check: OK" if not bad else f"check: РАСХОЖДЕНИЕ {bad}")
    return 1 if bad else 0
