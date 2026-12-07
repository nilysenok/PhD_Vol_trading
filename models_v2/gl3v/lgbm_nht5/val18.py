"""`--val18`: четыре члена прогона → 28 кандидатов → М17 валидации 2018 → таблица и «по правилу: X». Строки 2019 года не оцениваются, их цели не читаются.

Входы — `lgbm_nhv.h5v.load` (предикат даты < 2019-01-01 при чтении, опора: до 2018 года — общий файл, 2018 год — файл прогона). Теста 2019 не открывает.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_nhv import guard, h5v, spec as Sv
from models_v2.gl3v.lgbm_nht5 import members, mix, spec


def width_ok(text: str) -> bool:
    return max(len(x) for x in text.splitlines()) <= spec.WIDTH


def score_all(per_member: dict, hj: pd.DataFrame) -> dict:
    """{имя кандидата: {m17, rows, w_mean}} — М17 на строках валидации 2018 (кадры зёрен)."""
    out = {}
    for c in spec.candidates():
        fr = mix.candidate_frames(c, {m: d["val"] for m, d in per_member.items()}, hj)
        out[c.name] = {"m17": mix.m17(fr), "rows": int(len(fr[0])), "w_mean": float(sum(f["w"].mean() for f in fr) / len(fr))}
    return out


def run(ext: Path, out_dir: Path = spec.OUT) -> dict:
    t0, log = time.time(), []
    W = h5v.load(ext, log)
    per = {v: members.member(W, v) for v in spec.MEMBERS}
    known = members.known_answer(per)
    hj = mix.hj_of(W[4])
    sc = score_all(per, hj)
    ref_p = json.loads((Sv.part_path(5, "P")).read_text())["m17"]
    known["P_smes"] = {"max_abs_diff": abs(sc["P"]["m17"] - ref_p), "rows": sc["P"]["rows"], "rows_ref": spec.KNOWN_ROWS}
    pick = spec.select({n: v["m17"] for n, v in sc.items()})
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat([f.assign(view=v, seed=s) for v, d in per.items() for s, f in zip(spec.SEEDS, d["val"])], ignore_index=True)[["view", "seed", "date", "ticker", "rv", "tp", "G"]].to_parquet(out_dir / "VAL18_CHLENY.parquet", index=False)
    res = {"cands": sc, "pick": pick.name, "known": known, "known_ok": members.known_ok(known), "reads_problems": guard.reads_problems(log),
           "n_train": {v: d["n_train"] for v, d in per.items()}, "seconds": round(time.time() - t0, 1), "written": time.strftime("%d.%m.%Y %H:%M:%S")}
    (out_dir / "VAL18_SMESI.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out_dir / "READS_VAL18.json").write_text(json.dumps({"reads": log}, default=str) + "\n", encoding="utf-8")
    return res


def comma(x: float, nd: int = 6) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def table(res: dict) -> tuple:
    """(CSV-кадр в порядке карточки, текст md ≤ 60 знаков по возрастанию М17 + «по правилу: X»)."""
    rows = [{"n": i + 1, "cand": c.name, "members": len(c.members), "S": "да" if c.s else "нет", "m17_val18": res["cands"][c.name]["m17"], "w_mean": res["cands"][c.name]["w_mean"]} for i, c in enumerate(spec.candidates())]
    df = pd.DataFrame(rows)
    best = df["m17_val18"].min()
    near = int((df["m17_val18"] <= best * (1 + spec.TIE_REL)).sum())
    srt = df.sort_values("m17_val18", kind="stable")
    head = ["# VAL18_SMESI: h5, валидация 2018, 28 кандидатов", "", "| № | кандидат | членов | S | М17 вал.18 |", "|--:|:--|--:|:-:|--:|"]
    body = [f"| {r.n} | {r.cand} | {r.members} | {r.S} | {comma(r.m17_val18)} |" for r in srt.itertuples()]
    foot = ["", "Порядок — по возрастанию М17; № — по карточке.", f"В пределах 0,1 % от наименьшей: {near}.", f"по правилу: {res['pick']}"]
    return df, "\n".join(head + body + foot) + "\n"


def write_table(res: dict, doc: Path = spec.DOC) -> str:
    df, text = table(res)
    doc.mkdir(parents=True, exist_ok=True)
    df.to_csv(doc / "VAL18_SMESI.csv", index=False)
    (doc / "VAL18_SMESI.md").write_text(text, encoding="utf-8")
    return text


def cmd_val18(ext: Path) -> int:
    res = run(ext)
    for v, r in res["known"].items():
        print(f"известный ответ {v}: max|Δ| {r['max_abs_diff']:.3e}, строк {r['rows']} (допуск {spec.KNOWN_TOL:g})")
    print(write_table(res), end="")
    print(f"известный ответ: {'OK' if res['known_ok'] else 'РАСХОЖДЕНИЕ'}; нарушений чтения {len(res['reads_problems'])}; {res['seconds']} с")
    return 0 if res["known_ok"] and not res["reads_problems"] and width_ok(table(res)[1]) else 1


def cmd_table() -> int:
    res = json.loads((spec.OUT / "VAL18_SMESI.json").read_text())
    text = write_table(res)
    print(text, end="")
    return 0 if width_ok(text) and len(res["cands"]) == 28 else 1


def cmd_reads() -> int:
    log = json.loads((spec.OUT / "READS_VAL18.json").read_text())["reads"]
    bad = guard.reads_problems(log)
    print(f"чтений {len(log)}; нарушений {len(bad)}", *bad, sep="\n  ")
    return 0 if log and not bad else 1
