"""Режимы --table, --check, --dump-check листа В23-LOSS: счёт готовых ступеней, таблицы, запись и сверка (--check ничего не пишет). Таблицы пишутся по готовым ступеням (270 обучений на ступень).
Построение таблиц — функции `lgbm_h22r.outputs` / `lgbm_h22s.outputs` (импорт, не правятся: работают от словаря результата `R`), ряды — `score.Ctx`; ступень с неопределённой A8 (прогноз не конечен)
оформляется `lgbm_h22r.undef` (правило не вычисляется, ничего не подменяется). Только dev."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22bag import define as DB, score as SB
from models_v2.gl3v.lgbm_h22l import define as D, score as SC, store as ST
from models_v2.gl3v.lgbm_h22n import panel
from models_v2.gl3v.lgbm_h22r import outputs as OR, undef as UN
from models_v2.gl3v.lgbm_h22s import outputs as OS, score as SS

DOC = ST.REPO / "docs/plany/lgbm/gipotezy_h22_r18"
PRE = "LOSS"
NAMES = ("A_odinochnye", "B_sravnenie", "VERDICT", "SVODKA", "SPRAVKA", "NECHISLO", "DIAGNOSTIKA", "DEREVYA", "META")
META_COLS = ["stage", "member", "year", "seed", "b", "n_inputs", "n_fit_split", "n_use", "n_drop", "n_irao", "frac_drop", "n_trees", "objective", "max_delta_step", "weighted", "w_min", "w_sum",
             "monotone", "ln_f_min", "ln_f_max", "wall_s", "max_tp_fit", "max_date_test", "n_test"]


def ready_stages(root, mats) -> list:
    return [r["stage"] for r in ST.status(root, mats=mats) if r["models_done"] == r["models_total"]]


def compute(root, mats: ST.Mats, ready: list, out=ST.OUT) -> dict:
    w = SB.build_world(root)
    Dd, S = w["D"], w["S"]
    keys, cb = SB.Keys(mats.get(ready[0])[0], Dd), {}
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
        if UN.is_undefined(w, st):  # прогноз не конечен: A8 не определена, правило не вычисляется
            SS.stage_series(w, c, st, "FULL", [0], True)
            for b in range(1, 9):
                SS.stage_series(w, c, st, f"b{b}", [b])
            undef[st] = UN.block(w, st, by)
        else:
            blocks[st] = SS.stage_block(w, c, st, by, rng8)
    for st, b in blocks.items():
        if all(b["rule"].values()):
            b["k1"] = SS.k1_row(w, st)
    return {"w": w, "bag1": bag1, "bag8": bag8, "blocks": blocks, "undef": undef, "ready": ready, "mats": mats, "root": root, "ctx": c, "keys": keys, "by": by, "rng8": rng8}


def meta_table(root, mats, ready, out=ST.OUT) -> pd.DataFrame:
    dsha, code = panel.data_sha(root), ST.code_sha()
    rows = [{"stage": st, **ST.load_meta(st, m, Y, s, b, dsha, mats.get(st)[4], code, out)} for (st, m, Y, s, b) in ST.jobs(ready)]
    return pd.DataFrame(rows)[META_COLS].sort_values(["stage", "member", "year", "seed", "b"]).reset_index(drop=True)


def diagnostics(root, mats: ST.Mats, stages, out=ST.OUT) -> pd.DataFrame:
    """Прогнозы членов по шагам (ln f до слоёв): число строк, нечисловых, ln f > 50 и > 700, максимум, минимум, медиана — по всем моделям ступени, члена и года."""
    dsha, code, rows = panel.data_sha(root), ST.code_sha(), []
    for st in stages:
        msha = mats.get(st)[4]
        for m in D.MEMBERS:
            for Y in DB.YEARS:
                raws = [ST.load_raw(st, m, Y, s, b, dsha, msha, code, out) for s in DB.SEEDS for b in D.BS]
                a = np.concatenate(raws)
                rows.append({"ступень": st, "член": m, "год": Y, "моделей": len(raws), "строк": len(a), "не_конечных": int((~np.isfinite(a)).sum()), "строк_ln_f_больше_50": int((a > 50).sum()),
                             "строк_ln_f_больше_700": int((a > 700).sum()), "максимум": float(np.nanmax(a)), "минимум": float(np.nanmin(a)), "медиана": float(np.nanmedian(a))})
    return pd.DataFrame(rows)


def texts(R: dict, out=ST.OUT) -> dict:
    f, w = OS.FMT, R["w"]
    ref = pd.concat([SC.ref_rows(w, st) for st in R["blocks"]] + [SC.ref_rows(w, st, (("полный набор строк", "FULL"),)) for st in R["undef"] if UN.nonfinite(w["S"][f"{st}.FULL.ALL"]) == 0], ignore_index=True)
    nonfin = pd.concat([UN.realizations_table(b) for b in R["undef"].values()], ignore_index=True) if R["undef"] else pd.DataFrame(columns=["ступень", "версия", "строк_с_прогнозом_не_конечным"])
    T = {"A_odinochnye": OR.table_a(R).to_csv(index=False, float_format=f), "B_sravnenie": OR.table_b(R).to_csv(index=False, float_format=f), "VERDICT": OR.verdict_rows(R).to_csv(index=False),
         "SVODKA": OR.svodka(R).to_csv(index=False, float_format=f), "SPRAVKA": ref.to_csv(index=False, float_format=f), "NECHISLO": nonfin.to_csv(index=False),
         "DIAGNOSTIKA": diagnostics(R["root"], R["mats"], R["ready"], out).to_csv(index=False, float_format="%.4f"),
         "DEREVYA": SC.trees_table(R["root"], R["mats"], R["ready"], out).to_csv(index=False, float_format="%.1f"), "META": meta_table(R["root"], R["mats"], R["ready"], out).to_csv(index=False, float_format="%.3f")}
    return {f"{PRE}_{k}.csv": v for k, v in T.items()}


def dump_check(root, mats, out=ST.OUT) -> int:
    """Параметры ступени присутствуют в каждой готовой модели (мета из строки модели при обучении): objective / max_delta_step, исключённые строки IRAO, веса, монотонность 7 у MON."""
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
    g = d.groupby(["stage", "member"]).agg(models=("n_trees", "size"), trees=("n_trees", "sum"), obj_min=("objective", "min"), obj_max=("objective", "max"), mds=("max_delta_step", "min"),
                                           irao_min=("n_irao", "min"), irao_max=("n_irao", "max"), weighted=("weighted", "min"), w_min=("w_min", "min"), mono_min=("monotone", "min"), mono_max=("monotone", "max"))
    print(g.to_string())
    s96, s97 = d[d["stage"] == "H22-96"], d[d["stage"] == "H22-97"]
    bad96 = s96[(s96["objective"] != "gamma") | (s96["max_delta_step"] != 2.0) | (s96["n_irao"] <= 0) | (s96["weighted"] != 0)]
    bad97 = s97[(s97["objective"] != "regression") | (s97["weighted"] != 1) | (s97["w_sum"] <= 0) | (s97["n_irao"] != 0)]
    mon = d[(d["member"] == "MON") & (d["monotone"] != 7)]
    ok = bad96.empty and bad97.empty and mon.empty
    print(f"dump: {'OK' if ok else 'НАРУШЕНО'} (моделей {len(d)}; H22-96 без gamma / IRAO {len(bad96)}, H22-97 без весов или с IRAO {len(bad97)}, MON без монотонности 7 {len(mon)})")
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
    print(OR.table_b(R).to_string())
    print(OR.svodka(R).T.to_string())
    print(OR.verdict_rows(R).to_string())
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
