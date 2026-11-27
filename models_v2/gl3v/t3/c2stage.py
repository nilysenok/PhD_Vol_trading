"""T3, цикл 2: оркестратор ступеней M1 → Y1 → RG → B (регистрация ДО расчёта; решения по правилам карточки C2_CARD §4 — в jsonl).

Запуск: OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.t3.c2stage <h> run <cfg…> | seed <cfg> <seed> | judge <M1|Y1|RG|B> | table | show
Состояние цепочки: C2/chain_h<h>.json (начало — итог цикла 1: fstage.final_spec); решения: C2/decisions_h<h>.jsonl (только дополняется);
спецификации кандидатов: C2/spec_<cfg>_h<h>.json (записываются при регистрации и дальше читаются оттуда).
"""
from __future__ import annotations

import json
import sys

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t3 import c2core, c2dart, eng, fstage, post, stage

DOC = c2dart.DOC
SEEDS3 = (42, 43, 44)
CODE = c2core.code_of(c2dart.__file__, __file__)
# sha кода до правки c2dart (ослаблено `num_trees == n` → `<= n`, 26.11 после замечания на h = 5: LightGBM остановил dart на 626 из 634 деревьев;
# на выход честных прогонов правка не влияет). Строки реестра, зарегистрированные под этим sha, остаются действующими (↺ в C2_DEV.md).
CODE_PRE = "22fbc845268ea264782096c26c49da5f0c09066ef1a75b7abade505fba312fa1"
CX = {"M1": 1, "Y1": 1, "RG1": 1, "RG2": 2, "RG3": 2, "RG4": 3, "B1": 3, "B2": 4}
STAGES = {"M1": ["M1"], "Y1": ["Y1"], "RG": ["RG1", "RG2", "RG3", "RG4"], "B": ["B1", "B2"]}
NOTES = {"M1": "признаки mix вместо pit (R1)", "Y1": "цель ln(RV/rv_m)", "RG1": "min_child_samples x2", "RG2": "min_child_samples x4, reg_lambda 10",
         "RG3": "extra_trees, min_child_samples x2", "RG4": "num_leaves/2, mcs x2, lr x0,5, деревьев x2",
         "B1": "dart, n по прошлым шагам, json-HP", "B2": "dart, n по прошлым шагам, HP цепочки"}


def chain_get(h) -> dict:
    p = DOC / f"chain_h{h}.json"
    if p.exists():
        return json.loads(p.read_text())
    spec, kind, _ = fstage.final_spec(h)
    return {"spec": spec, "kind": kind, "base_cfg": "T3.F", "branch": "gbdt", "accepted": []}


def chain_put(h, ch):
    (DOC / f"chain_h{h}.json").write_text(json.dumps(ch, indent=1, ensure_ascii=False, default=float))


def log(h, rec):
    with open(DOC / f"decisions_h{h}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=float) + "\n")


def dart_spec(s: dict, hp: dict, hpy: dict) -> dict:
    d = eng.mk(feat=s["feat"], boost="dart", split="P", esy=1, metric="l2", hp=hp, hp_by_year=hpy)
    if s.get("tgt") == "rel":
        d["tgt"] = "rel"
    d["dart_past"] = True
    return d


def cand_spec(h, name, ch) -> dict:
    s = ch["spec"]
    if name == "M1":
        return {**s, "feat": s["feat"].replace("pit", "mix")}
    if name == "Y1":
        return {**s, "tgt": "rel"}
    if name.startswith("RG"):
        return c2core.regularize(s, h, name)
    return dart_spec(s, {}, {}) if name == "B1" else dart_spec(s, s["hp"], s["hp_by_year"])


def register(cfg, spec, h, kind, note) -> str:
    """Регистрация (если нет) до расчёта; при повторе ключ и код обязаны совпасть (Д5)."""
    i, key = f"T3c2.{cfg}", eng.spec_sha({**spec, "_k": kind}, h, SEEDS3)
    rows = [r for r in reestr.read() if r["kind"] == "reg" and r["id"] == i and r["h"] == str(h)]
    if not rows:
        reestr.register(i, "T3", "2", "dev", CODE, key, note, h=h)
    elif rows[0]["params_sha"] != key or rows[0]["code_sha"] not in (CODE, CODE_PRE):
        raise RuntimeError(f"{i} h={h}: ключ или код изменились после регистрации — новый id (.r2)")
    return i


def spec_of(h, cfg, ch):
    f = DOC / f"spec_{cfg}_h{h}.json"
    if f.exists():
        return json.loads(f.read_text())
    s = cand_spec(h, cfg, ch)
    return s


def compute(h, cfg, seeds=SEEDS3):
    ch = chain_get(h)
    spec = spec_of(h, cfg, ch)
    kind = None if cfg.startswith("B") else ch["kind"]
    i = register(cfg, spec, h, kind, NOTES[cfg])
    DOC.mkdir(parents=True, exist_ok=True)
    (DOC / f"spec_{cfg}_h{h}.json").write_text(json.dumps(spec, indent=1, ensure_ascii=False, default=float))
    for s in seeds:
        if (eng.OUT / f"{i}.h{h}.s{s}.parquet").exists():
            continue
        if cfg.startswith("B"):
            c2dart.finish(i, spec, h, s)
        else:
            c2core.run(i, spec, h, s, kind=kind, extra_code=(c2dart.__file__, __file__))


def judge(h, name):
    ch = chain_get(h)
    rule = "R1" if name == "M1" else "R2"
    cands = []
    for n in STAGES[name]:
        if not (DOC / f"spec_{n}_h{h}.json").exists():
            continue  # B2 запускается только при принятой RG
        i = f"T3c2.{n}"
        fr = stage.load_fc(i, h, SEEDS3)
        d1 = stage.d1_of(fr)
        if not any(r["kind"] == "res" and r["id"] == i and r["h"] == str(h) for r in reestr.read()):
            reestr.record(i, d1, h=h)
        m = post.compare(stage.load_fc(ch["base_cfg"], h, SEEDS3), fr, h)
        v = "accept" if (rule == "R1" or post.r2_pass(m)) else "reject"
        log(h, {"stage": name, "cfg": n, "h": h, "rule": rule, "base": ch["base_cfg"], "verdict": v, **m})
        if v == "accept":
            cands.append((m["gain_pct"], n))
    if not cands:
        ch["accepted"].append({"stage": name, "chosen": None})
        print("не принята ни одна:", name)
    else:
        cands.sort(key=lambda t: -t[0])
        pick = cands[0][1]
        if len(cands) > 1 and cands[0][0] - cands[1][0] < 0.5:
            pick = min((cands[0][1], cands[1][1]), key=lambda n: CX[n])
        ch["spec"] = json.loads((DOC / f"spec_{pick}_h{h}.json").read_text())
        ch["base_cfg"] = f"T3c2.{pick}"
        if pick.startswith("B"):
            ch["kind"], ch["branch"] = None, "dart"
        ch["accepted"].append({"stage": name, "chosen": pick, "gain_pct": dict((n, g) for g, n in cands)[pick]})
        print("принята:", pick)
    chain_put(h, ch)


def table(h):
    print("| ступень | кандидат | D1 база | D1 кандидат | эффект % | лет лучше | худший год % | бумаг | NW p1 | seeds | решение |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for x in (json.loads(s) for s in (DOC / f"decisions_h{h}.jsonl").read_text().splitlines()):
        if "D1_base" not in x:
            continue
        print(f"| {x['stage']} | {x['cfg']} | {x['D1_base']:.4f} | {x['D1_cand']:.4f} | {x['gain_pct']:+.2f} | {x['years_better']} | "
              f"{x['worst_year_pct']:+.1f} | {x['tickers_better']} | {x['dm_nw_p1']:.3f} | {x['seeds_all_better']} | {x['verdict']} |")


if __name__ == "__main__":
    hh, cmd = int(sys.argv[1]), sys.argv[2]
    if cmd == "run":
        for a in sys.argv[3:]:
            compute(hh, a)
    elif cmd == "seed":
        compute(hh, sys.argv[3], (int(sys.argv[4]),))
    elif cmd == "judge":
        judge(hh, sys.argv[3])
    elif cmd == "table":
        table(hh)
    elif cmd == "show":
        print(json.dumps(chain_get(hh), ensure_ascii=False, indent=1, default=float))
