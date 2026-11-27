"""Контроли T2 цикла 2 на итоговой спецификации (после FREEZE): K-v (8 входов HAR-D0) и K-b (перестановка признаков во времени, 30).

CLI: python3 -m models_v2.gl3v.t2.c2_ctrl --h {1,5,22}. Регистрация до расчёта; sha кода контролей — свой (модуль + c2_steps + c2_spec).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq
from models_v2.gl3v.t2 import c2_chain as K, c2_steps as S, core, ctrl, rule, store
from models_v2.gl3v.t2.c2_spec import Spec2

N_PERM = 30


def code_sha() -> str:
    h = hashlib.sha256()
    for n in ("c2_spec", "c2_steps", "c2_ctrl"):
        h.update(n.encode() + (Path(__file__).parent / f"{n}.py").read_bytes())
    return h.hexdigest()


def frozen(c: K.C2) -> tuple:
    fz = c.dec["FREEZE"]
    return Spec2(**fz["spec"]), fz["final_id"], fz["raw_id"]


def control_kv(c: K.C2) -> dict:
    sp, _, _ = frozen(c)
    spv = sp.with_(cols8=True, fsel="all", k=0)
    cx, raw_sp = c.ctx(spv), spv.with_(level="S0")

    def fn(s):
        df, info = S.run_config2(cx, raw_sp, s)
        return (S.apply_levels(cx, raw_sp, s, df, (spv.level,))[spv.level], info) if spv.level != "S0" else (df, info)
    return c.produce(K.cid("Kv"), spv, fn, note="K-v: 8 входов HAR-D0, итоговая схема")


def perm_d1(c: K.C2, cx, raw_sp: Spec2, p: int, meta: dict, fac: dict) -> float:
    """D1_dev ряда с признаками, сдвинутыми по перестановке p; число деревьев, столбцы и множитель — из несдвинутого прогона seed 42."""
    sh = ctrl.shifted(cx, ctrl.draw_lags(cx, p))
    hps, fr = meta.get("hp", {}), []
    for Y in core.YEARS:
        idx = hps[str(Y)]["cols"] if str(Y) in hps else None
        if idx is None and raw_sp.fsel == "k":
            raise RuntimeError("нет сохранённых столбцов отбора для K-b")
        F0 = S.step_fixed(sh, raw_sp, Y, 42, int(meta["trees"][str(Y)]), idx if raw_sp.fsel != "pc" else None)
        i = sh.test(Y, sh.target(raw_sp.target)[1] if raw_sp.target == "rel" else np.ones(sh.n, dtype=bool))
        fr.append(pd.DataFrame({"date": cx.date[i], "ticker": cx.ticker[i], "rv": cx.y[i], "f": F0 * fac[Y]}))
    return float(evalq.d1(evalq.align({"m": pd.concat(fr, ignore_index=True)}), ["m"], core.YEARS)["m"])


def control_kb(c: K.C2) -> dict:
    from models_v2.gl3v.common import reestr
    sp, fid, rid = frozen(c)
    cx, f = c.ctx(sp), store.OUT / f"kb_c2_h{c.h}.json"
    c.reg(K.cid("Kb"), sp, f"K-b: {N_PERM} перестановок, seed 42", n_perm=N_PERM)
    meta = json.loads(store.meta_path(rid, c.h).read_text())["seeds"]["42"]
    fin = c.load(fid, (42,))[42]
    fac = fin.groupby("step")["factor"].first().to_dict() if "factor" in fin else {Y: 1.0 for Y in core.YEARS}
    d1_obs = rule.d1_seed({42: fin})[42]
    res = json.loads(f.read_text()) if f.exists() else {"d1_perm": []}
    for p in range(len(res["d1_perm"]), N_PERM):
        res["d1_perm"].append(perm_d1(c, cx, sp.with_(level="S0"), p, meta, fac))
        res.update({"d1_obs": d1_obs, "p": ctrl.p_value(d1_obs, res["d1_perm"]), "n": len(res["d1_perm"])})
        f.write_text(json.dumps(res, indent=1, sort_keys=True))
        print(f"h={c.h} K-b perm {p} D1={res['d1_perm'][-1]:.4f} obs={d1_obs:.4f} p={res['p']:.4f}", flush=True)
    if not any(r["kind"] == "res" and r["id"] == K.cid("Kb") and r["h"] == str(c.h) for r in reestr.read()):
        reestr.record(K.cid("Kb"), float(d1_obs), h=c.h)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, required=True)
    a = ap.parse_args()
    c = K.C2(a.h)
    c.code = code_sha()
    control_kv(c)
    control_kb(c)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
