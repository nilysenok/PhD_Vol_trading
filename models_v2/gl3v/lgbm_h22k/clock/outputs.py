"""Режимы --table и --check листа В21-CLOCK: счёт готовых ступеней, таблицы, запись и сверка (--check ничего не пишет). Таблицы пишутся, когда готовы быстрые ступени и контроли (H22-80, H22-81, C80, C81);
H22-82 добавляется, когда готовы её 270 обучений (повторный --table перезаписывает таблицы целиком). Таблицы строк «H22-63» — известная опорная строка листа В18-STAC (ряды не пересчитываются).
"""
from __future__ import annotations

import json

import pandas as pd

from models_v2.gl3v.lgbm_h22k.clock import define as D, score as SC, store as ST
from models_v2.gl3v.lgbm_h22n import panel
from models_v2.gl3v.lgbm_h22s import matrix as M0, outputs as O, store as S0

DOC = ST.REPO / "docs/plany/lgbm/gipotezy_h22_r15"
FMT = O.FMT
FILES = ("CLOCK_A_odinochnye.csv", "CLOCK_B_sravnenie.csv", "CLOCK_VERDICT.csv", "CLOCK_SVODKA.csv", "CLOCK_VS_H2263.csv", "CLOCK_META.csv")


def ready(root, mats) -> tuple:
    """(готовые ступени из H22-80, H22-81, H22-82; готовые контроли); пусто для неполных."""
    rows = {r["stage"]: r["models_done"] == r["models_total"] for r in ST.status(root, mats=mats)}
    return [s for s in D.STAGES if rows[s]], [c for c in D.CONTROLS if rows[c]]


def verdict(R: dict) -> pd.DataFrame:
    """Вердикт (а)–(ж) по строгой читке (е), плюс (е) в мягкой читке 0,0315 — отдельной строкой; `H22-63` — известная строка В18-STAC."""
    v, extra = O.verdict_rows(R), []
    for st, b in R["blocks"].items():
        extra.append({"ступень": st, "условие": "(е) в мягкой читке: размах < 0,0315", "значение": f"{b['range']:.4f}", "выполнено": "да" if SC.rule_soft(b) else "нет"})
    return pd.concat([v, pd.DataFrame(extra)], ignore_index=True).sort_values(["ступень"], kind="stable").reset_index(drop=True)


def meta_table(root, mats, stages: list) -> pd.DataFrame:
    dsha, code, rows = panel.data_sha(root), ST.code_sha(), []
    for (st, m, Y, s, b) in ST.jobs(stages):
        k = S0.key_of(st, m, Y, s, b, dsha, mats.get(st)[4], code)
        rows.append(json.loads(S0.path_of(st, m, Y, s, b, k, "json", ST.OUT).read_text()))
    d = pd.DataFrame(rows)[["stage", "member", "year", "seed", "b", "n_inputs", "n_fit_split", "n_use", "n_drop", "frac_drop", "n_trees", "wall_s", "max_tp_fit", "max_date_test", "n_test"]]
    return d.sort_values(["stage", "member", "year", "seed", "b"]).reset_index(drop=True)


def texts(R: dict, stages: list, ctl: list) -> dict:
    return {"CLOCK_A_odinochnye.csv": O.table_a(R).to_csv(index=False, float_format=FMT), "CLOCK_B_sravnenie.csv": O.table_b(R).to_csv(index=False, float_format=FMT),
            "CLOCK_VERDICT.csv": verdict(R).to_csv(index=False), "CLOCK_SVODKA.csv": O.svodka(R).to_csv(index=False, float_format=FMT),
            "CLOCK_VS_H2263.csv": SC.vs_rows(R).to_csv(index=False, float_format=FMT), "CLOCK_META.csv": meta_table(R["root"], R["mats"].mine, stages + ctl).to_csv(index=False, float_format="%.3f")}


def main(mode: str, root) -> int:
    mats, mats0 = ST.Mats(root), S0.Mats(root)
    stages, ctl = ready(root, mats)
    if not {"H22-80", "H22-81"} <= set(stages) or len(ctl) < 2:
        print(f"отказ: быстрые ступени и контроли не готовы (ступени {stages}, контроли {ctl}); таблицы не считаются")
        return 3
    R = SC.build(root, mats, mats0, stages, ctl)
    print(O.table_b(R).to_string())
    print(O.svodka(R).T.to_string())
    print(verdict(R).to_string())
    print(SC.vs_rows(R).T.to_string())
    T = texts(R, stages, ctl)
    if mode == "--table":
        for n, t in T.items():
            (DOC / n).write_text(t)
        for st in stages:
            R["w"]["D"][["date", "ticker", "rv"]].assign(f=R["w"]["S"][f"{st}.A8.ALL"]).to_parquet(ST.OUT / f"{st}_A8.h22.dev.parquet", index=False)
        print("write:", *T, f"(ступени {stages}, контроли {ctl})")
        return 0
    bad = [n for n, t in T.items() if not (DOC / n).exists() or (DOC / n).read_text() != t]
    print("check: OK" if not bad else f"check: РАСХОЖДЕНИЕ {bad}")
    return 1 if bad else 0
