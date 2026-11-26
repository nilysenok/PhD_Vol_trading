"""«По одному» (вклад ступени к X0b) и контроли K-a, K-v, K-b поверх замороженной спецификации h (decisions_h<h>.json[FREEZE]).

CLI: python3 -m models_v2.gl3v.t2.extras --h {1,5,22}. Регистрация — до расчёта; перезапуск продолжает с готовых рядов.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.t2 import chain, core, ctrl, level, rule, steps, store
from models_v2.gl3v.t2.spec import SEEDS, Spec


def alone_specs(h: int) -> dict:
    """Вклад к X0 по одному: матрица, HP, разбиение X0b, меняется одна ступень (карточка 3.1, строки «-A»)."""
    b = chain.X0B
    d = {"X2a-A": replace(b, split="p1"), "X2b-A": replace(b, split="p0"), "X3c-A": replace(b, trees="es1000"),
         "X4a-A": replace(b, hp="h0", trees="es1000"), "X6a-A": replace(b, target="rel")}
    if h != 1:
        d["X6b-A"] = replace(b, target="avg")
    return d


def run_alone(ch: chain.Chain, x0: dict) -> None:
    for n, sp in alone_specs(ch.h).items():
        ser = ch.cfg(f"T2-{n}{ch.sfx}", sp, f"вклад {n[:-2]} к X0b по одному")
        r = rule.compare(x0, ser, ch.h, 0.0)
        ch.dec[n] = {"winner": "справочно", "vs_prev": {n: r}}
        ch.save_dec()


def run_kv(ch: chain.Chain, fin: Spec, fin_ser: dict) -> None:
    sp8 = replace(fin, cols8=True, level="S0")
    cx = ch.ctx(sp8)

    def fn(seed):
        df = steps.run_config(cx, sp8, seed)
        return level.apply(cx, sp8, seed, df, fin.level) if fin.level != "S0" else df

    ser = ch.produce(f"T2-K-v{ch.sfx}", replace(sp8, level=fin.level), fn, note="K-v: 8 входов HARJ_D0, финальная схема цепочки")
    r = rule.compare(ser, fin_ser, ch.h, 1.0)  # K-v как «предыдущая», финальная — «новая»
    ch.dec["K-v"] = {"winner": "контроль (в)", "vs_prev": {"K-v": r}}
    ch.save_dec()


def run_ka(ch: chain.Chain, fin_ser: dict) -> None:
    cx = ch.ctx(chain.X1A)
    ser = ch.produce(f"T2-K-a{ch.sfx}", chain.X1A, lambda s: ctrl.k_a(cx), seeds=(42,), note="K-a: среднее RV обучающих пар бумаги")
    d_ka = rule.d1_seed(ser)[42]
    d_f = float(np.mean(list(rule.d1_seed(fin_ser).values())))
    ch.dec["K-a"] = {"winner": "контроль (а)", "D1_Ka": d_ka, "D1_final": d_f, "final_better": bool(d_f < d_ka)}
    ch.save_dec()


def run_kb(ch: chain.Chain, fin: Spec, fid: str, fin_ser: dict) -> None:
    """30 перестановок; p = (1 + #{D1_perm ≤ D1_obs})/31, D1_obs — финальный ряд seed 42; HP, деревья, множитель — из несдвинутого прогона."""
    h = ch.h
    sp = replace(fin, level="S0")
    ch.reg(f"T2-K-b{ch.sfx}", fin, f"K-b: {ctrl.N_PERM} перестановок, лаг 252–750 на бумагу; финальная схема {fid}", n_perm=ctrl.N_PERM)
    cx = ch.ctx(fin)
    raw = pd.read_parquet(store.path(fid, h, 42))
    trees = {int(k): int(v) for k, v in raw.groupby("step")["trees"].first().items()}
    fac = {int(k): float(v) for k, v in raw.groupby("step")["F"].sum().div(raw.groupby("step")["F0"].sum()).items()}
    hps = {Y: steps.hp_for(fin, h, Y) for Y in core.YEARS}
    path = store.OUT / f"kb_h{h}{ch.sfx}.json"
    res = json.loads(path.read_text()) if path.exists() else []
    for p in range(len(res), ctrl.N_PERM):
        res.append(ctrl.perm_d1(cx, sp, p, trees, hps, fac))
        path.write_text(json.dumps(res))
        print(f"h={h} K-b perm {p} D1={res[-1]:.5f}", flush=True)
    d1_obs = rule.d1_seed({42: fin_ser[42]})[42]
    pv = ctrl.p_value(d1_obs, res)
    ch.dec["K-b"] = {"winner": "контроль (б)", "D1_obs_seed42": d1_obs, "D1_perm_mean": float(np.mean(res)), "D1_perm_min": float(np.min(res)),
                     "p": pv, "n_perm": len(res), "n_not_worse": int(sum(v <= d1_obs for v in res))}
    ch.save_dec()
    ch.record(f"T2-K-b{ch.sfx}", float(np.mean(res)))
    print(f"h={h} K-b p={pv:.4f} D1_obs={d1_obs:.5f} perm mean={np.mean(res):.5f}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, required=True)
    ap.add_argument("--only", default="all", help="alone — только «по одному» (не требует FREEZE); all — всё")
    ap.add_argument("--sep", action="store_true", help="писать решения в decisions_extra_h<h>.json (параллельно с идущей цепочкой)")
    ap.add_argument("--rev", default="", help="ревизия цепочки (chain --rev): ids с суффиксом .<rev>, FREEZE — из decisions_h<h>.<rev>.json")
    a = ap.parse_args()
    ch = chain.Chain(a.h, a.rev)
    fz = ch.dec.get("FREEZE")
    if a.sep:
        ch.dec_path = store.OUT / f"decisions_extra_h{a.h}{ch.sfx}.json"
        ch.dec = json.loads(ch.dec_path.read_text()) if ch.dec_path.exists() else {}
    ch.ctx(chain.X1A)
    x0 = {s: store.load("T2-X0b", a.h, s, ch.keys) for s in SEEDS}
    run_alone(ch, x0)
    if a.only == "alone":
        return 0
    fin, fid = Spec(**fz["spec"]), "T2-" + fz["last_id"]
    fin_ser = {s: store.load(fid, a.h, s, ch.keys) for s in SEEDS}
    run_ka(ch, fin_ser)
    run_kv(ch, fin, fin_ser)
    run_kb(ch, fin, fid, fin_ser)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
