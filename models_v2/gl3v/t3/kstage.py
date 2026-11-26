"""T3, цикл 1: ступень K (поправка уровня, post-hoc) и S1e_K*. Регистрация до расчёта; сравнение по R2.

Запуск: OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.t3.kstage <h> run | commit | s1e
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t3 import core, eng, keys, post, stage

CODE = eng.code_sha(eng.__file__, core.__file__, post.__file__, stage.__file__, __file__)
NOTES = {"K1": "c = exp(s²/2), s² ES-блока шага", "K1p": "то же, ES-блок предыдущего шага (Y=2017: c = 1)",
         "K2": "s² = (1,4826·MAD)²", "K3": "s² по трём последним ES-блокам", "K4": "s²_i по бумаге со сжатием (n0 = 50)",
         "K5": "c* = mean(RV/F) на ES-блоке", "K6": "Дуан: c = mean(exp(e)) (≡ K5 с точностью до eps)"}


def k_run(cfg, kind, base, h, seeds, note):
    """Применяет K к прогнозам `base` (по seed), пишет прогнозы cfg; регистрация до расчёта; ключ — включая sha файлов базы (Д5)."""
    src = [keys.file_sha(eng.OUT / f"{base}.h{h}.{p}s{s}.parquet") for s in seeds for p in ("", "es.")]
    key = eng.spec_sha({"k": kind, "base": base, "base_sha": src}, h, seeds)
    if (eng.OUT / f"{cfg}.h{h}.s{seeds[-1]}.parquet").exists():
        keys.check_cached(reestr.read(), cfg, h, key, CODE, [keys.v1({"k": kind, "base": base}, h, seeds, core.load_params(h))])
        return
    if not stage.is_registered(cfg, h):
        reestr.register(cfg, "T3", "1", "dev", CODE, key, note, h=h)
    fr = {}
    for s in seeds:
        fc = pd.read_parquet(eng.OUT / f"{base}.h{h}.s{s}.parquet")
        es = pd.read_parquet(eng.OUT / f"{base}.h{h}.es.s{s}.parquet")
        fr[s] = post.apply_k(kind, fc, es)
        fr[s].to_parquet(eng.OUT / f"{cfg}.h{h}.s{s}.parquet")
    reestr.record(cfg, stage.d1_of(fr), h=h)


def compare_log(h, name, rule, pairs, seeds_c):
    out = {"cfg": name, "h": h, "rule": rule}
    for lab, c, b, sb in pairs:
        m = post.compare(stage.load_fc(b, h, sb), stage.load_fc(c, h, seeds_c), h)
        m["base"], m["cand"], m["verdict"] = b, c, stage.verdict(rule, m)
        out[lab] = m
    out["cand_chain"] = pairs[-1][1]
    stage.log(h, out)


def run_all(h):
    ch = stage.chain_get(h)
    for kind in post.KINDS:
        solo = f"T3.{kind}"
        chain = solo if ch["base_cfg"] == stage.S1A else solo + "@c"
        k_run(solo, kind, stage.S1A, h, stage.SEEDS3, NOTES[kind] + " [solo, к S1a]")
        pairs = [("solo", solo, stage.S1A, stage.SEEDS3)]
        if chain != solo:
            k_run(chain, kind, ch["base_cfg"], h, stage.SEEDS3, NOTES[kind] + " [цепочка]")
            pairs.append(("chain", chain, ch["base_cfg"], stage.SEEDS3))
        compare_log(h, kind, "R2", pairs, stage.SEEDS3)


def run_s1e(h):
    for kind in ("K1", "K5"):
        cfg = f"T3.S1e_{kind}"
        k_run(cfg, kind, "T3.S1e", h, (42,), "S1e × " + kind + " (post-hoc)")
        compare_log(h, f"S1e_{kind}", "R2", [("vs_S1e", cfg, "T3.S1e", (42,)), ("vs_S1a", cfg, stage.S1A, stage.SEEDS3)], (42,))


def commit(h):
    ch = stage.chain_get(h)
    recs = [json.loads(x) for x in stage.paths(h)[1].read_text().splitlines()]
    c = []
    for kind in post.KINDS:
        r = [x for x in recs if x["cfg"] == kind][-1]
        m = r.get("chain") or r["solo"]
        if m["verdict"] == "accept":
            c.append((m["gain_pct"], kind))
    c.sort(reverse=True)
    pick = c[0][1] if c else None
    if len(c) > 1 and c[0][0] - c[1][0] < 0.5:
        simple = {"K1": 1, "K1p": 2, "K2": 3, "K5": 3, "K6": 3, "K3": 4, "K4": 5}
        pick = min((c[0][1], c[1][1]), key=lambda k: simple[k])
    ch["k"] = pick
    ch["accepted"].append({"stage": "K", "chosen": pick, "gains": c})
    stage.chain_put(h, ch)
    print("K принята:", pick, c)


if __name__ == "__main__":
    hh, cmd = int(sys.argv[1]), sys.argv[2]
    {"run": run_all, "s1e": run_s1e, "commit": commit}[cmd](hh)
