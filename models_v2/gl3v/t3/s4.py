"""T3, цикл 1: S4 — переподбор гиперпараметров внутри шага (S4a LHS-100, S4s LHS-60 мелкая область, S4b — медиана выборов S4a).

Запуск: OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.t3.s4 <h> search <S4a|S4s> <Y> | final <S4a|S4s|S4b>
Внутренние фолды шага Y: V = Y−1 (fit ≤ Y−3, ES Y−2, оценка Y−1) и V = Y−2; оценка — QLIKE строк года V с t⁺ ≤ 31.12.(Y−1) (PIT).
Отсечение: раунд 1 — все точки на фолде Y−1 (seed 42) → 25 (S4s — 15); раунд 2 — на фолде Y−2 → 6 по crit = mean + 0,25·(max − mean);
раунд 3 — финалисты ещё на seed 43, 44 (оба фолда); выбор — минимум crit среднего по seed. Y = 2017 — HP базы; Y = 2018 — один фолд.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import qmc

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t3 import core, eng, post, stage

CODE = eng.code_sha(eng.__file__, core.__file__, post.__file__, stage.__file__, __file__)
AXES = {  # имя: (lo, hi, шкала, int)
    "S4a": {"num_leaves": (4, 255, "log", True), "min_child_samples": (5, 200, "log", True),
            "learning_rate": (0.02, 0.2, "log", False), "colsample_bytree": (0.4, 1.0, "lin", False),
            "subsample": (0.5, 1.0, "lin", False), "reg_alpha": (1e-3, 10, "log", False), "reg_lambda": (1e-3, 30, "log", False)},
    "S4s": {"num_leaves": (4, 31, "log", True), "max_depth": (2, 5, "lin", True), "min_child_samples": (20, 200, "log", True),
            "learning_rate": (0.02, 0.1, "log", False), "colsample_bytree": (0.5, 1.0, "lin", False),
            "subsample": (0.6, 0.8, "lin", False), "reg_lambda": (0.5, 30, "log", False)},
}
N_LHS = {"S4a": 100, "S4s": 60}
KEEP = {"S4a": 25, "S4s": 15}


def lhs(variant: str, n: int | None = None) -> list[dict]:
    ax = AXES[variant]
    u = qmc.LatinHypercube(d=len(ax), seed=42).random(n or N_LHS[variant])
    out = []
    for row in u:
        p = {}
        for (k, (lo, hi, sc, isint)), x in zip(ax.items(), row):
            v = float(np.exp(np.log(lo) + x * (np.log(hi) - np.log(lo)))) if sc == "log" else lo + x * (hi - lo)
            p[k] = int(round(v)) if isint else v
        p["subsample_freq"] = 1
        out.append(p)
    return out


def score(pr, X, y, spec, kind, h, hp, V, seed, Y) -> float:
    """QLIKE строк года V с t⁺ ≤ 31.12.(Y−1); поправка K (если принята) — по ES-блоку фолда."""
    sp = {**spec, "hp": hp, "hp_by_year": {}}
    need = {"K1p": 2, "K3": 3}.get(kind, 1)  # K1p/K3 берут ES-блоки предыдущих шагов с теми же HP
    outs = [eng.fit_one(pr, X, y, V - j, sp, h, seed) for j in range(need) if V - j >= 2017]
    te = outs[0]["test"]
    if kind:
        te = post.apply_k(kind, te, pd.concat([o["es"] for o in outs[::-1]], ignore_index=True))
    m = (pr.loc[te.index, "tp"] <= pd.Timestamp(Y - 1, 12, 31)).to_numpy() & (te["rv"] > 0).to_numpy()
    r = te.loc[m, "rv"].to_numpy() / te.loc[m, "f"].to_numpy()
    return float(np.mean(r - np.log(r) - 1))


def crit(v: list[float]) -> float:
    a = np.asarray(v, float)
    return float(a.mean() + 0.25 * (a.max() - a.mean()))


def search(h: int, variant: str, Y: int, n: int | None = None, save: bool = True) -> dict:
    ch = stage.chain_get(h)
    spec, kind = ch["spec"], ch["k"]
    pr, X, y, _ = eng.matrix(h, spec["feat"])
    folds = [V for V in (Y - 1, Y - 2) if V >= 2017]
    cands = lhs(variant, n)
    sc = lambda hp, V, s: score(pr, X, y, spec, kind, h, hp, V, s, Y)
    r1 = np.array([sc(c, folds[0], 42) for c in cands])
    k1 = np.argsort(r1)[: (KEEP[variant] if n is None else max(3, len(cands) // 4))]
    f1 = {int(i): [r1[i]] for i in k1}
    if len(folds) > 1:
        for i in k1:
            f1[int(i)].append(sc(cands[i], folds[1], 42))
    k2 = sorted(f1, key=lambda i: crit(f1[i]))[:6]
    res = {}
    for i in k2:
        per = [[f1[i][j]] for j in range(len(folds))]
        for s in (43, 44):
            for j, V in enumerate(folds):
                per[j].append(sc(cands[i], V, s))
        res[i] = crit([float(np.mean(p)) for p in per])
    win = min(res, key=lambda i: res[i])
    out = {"h": h, "variant": variant, "Y": Y, "folds": folds, "k_inner": kind, "n_cands": len(cands),
           "winner": cands[win], "winner_crit": res[win], "finalists": {str(i): {"crit": res[i], "hp": cands[i]} for i in k2},
           "round1_qlike": [float(v) for v in r1], "chain_spec": spec}
    if save:
        (stage.DOC / f"S4_h{h}_{variant}_Y{Y}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def med_hp(hps: list[dict]) -> dict:
    """Покомпонентная медиана: лог-шкала для num_leaves, min_child, lr, λ; линейная для остальных."""
    out = {}
    for k in hps[0]:
        v = np.array([p[k] for p in hps], float)
        if k in ("num_leaves", "min_child_samples", "learning_rate", "reg_alpha", "reg_lambda"):
            m = float(np.exp(np.median(np.log(v))))
        else:
            m = float(np.median(v))
        out[k] = int(round(m)) if k in ("num_leaves", "min_child_samples", "max_depth", "subsample_freq") else m
    return out


def choices(h: int, variant: str) -> dict:
    src = "S4a" if variant == "S4b" else variant
    ch = {Y: json.loads((stage.DOC / f"S4_h{h}_{src}_Y{Y}.json").read_text())["winner"] for Y in range(2018, 2022)}
    if variant != "S4b":
        return ch
    return {Y: (med_hp([ch[v] for v in range(2018, Y)]) if Y > 2018 else ch[2018]) for Y in ch}


def final(h: int, variant: str):
    ch = stage.chain_get(h)
    hp_by = {str(Y): hp for Y, hp in choices(h, variant).items()}
    spec = {**ch["spec"], "hp_by_year": hp_by}
    cfg = f"T3.{variant}"
    k = ch["k"]
    stage.ensure_run(cfg, spec, h, stage.SEEDS3, f"{variant}: HP по шагам 2018–2021 (2017 — база) на цепочке; K={k}", kind=k)
    base = stage.k_base(ch)
    m = post.compare(stage.load_fc(base, h, stage.SEEDS3), stage.load_fc(cfg, h, stage.SEEDS3), h)
    m["base"], m["cand"], m["verdict"] = base, cfg, stage.verdict("R2", m)
    stage.log(h, {"cfg": variant, "h": h, "rule": "R2", "chain": m, "cand_chain": cfg})
    print(json.dumps(m, ensure_ascii=False, default=float, indent=1))


def register_search(h: int, variant: str):
    ch = stage.chain_get(h)
    if not stage.is_registered(f"T3.{variant}", h):
        try:
            reestr.register(f"T3.{variant}", "T3", "1", "dev", CODE, eng.spec_sha({"s4": variant, "chain": ch["spec"], "k": ch["k"]}, h, stage.SEEDS3),
                            f"{variant}: переподбор HP внутри шага (LHS-{N_LHS.get(variant, 'медиана')})", h=h)
        except reestr.RegistryError:
            pass


if __name__ == "__main__":
    hh, cmd, var = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    if cmd == "search":
        register_search(hh, var)
        o = search(hh, var, int(sys.argv[4]))
        print(var, o["Y"], o["winner"], o["winner_crit"])
    elif cmd == "final":
        if var == "S4b":
            register_search(hh, var)
        final(hh, var)
