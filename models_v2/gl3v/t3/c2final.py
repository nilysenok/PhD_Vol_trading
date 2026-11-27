"""T3, цикл 2: итог F2 = цепочка + AV (геометрическое среднее 3 зёрен), контроли C1.c2 / C1b / C2.c2, плато, тройки зёрен.

Запуск: OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.t3.c2final <h> av | c1 | c1b | plateau | triples | perm <k0> <k1> | record
Регистрация (reestr.register) до расчёта каждой строки; ряды не перезаписываются (keys.refuse_overwrite). Таблица R6 — c2r6.
"""
from __future__ import annotations
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr, wf
from models_v2.gl3v.t3 import c2core, c2dart, c2stage, eng, fstage, keys, post, stage

CODE = c2core.code_of(c2dart.__file__, c2stage.__file__, __file__)
OUT, DOC, S3 = eng.OUT, c2dart.DOC, stage.SEEDS3
TRIPLES = ((42, 43, 44), (45, 46, 47), (48, 49, 50))


def reg(i, h, key, note):
    if not any(r["kind"] == "reg" and r["id"] == i and r["h"] == str(h) for r in reestr.read()):
        reestr.register(i, "T3", "2", "dev", CODE, key, note, h=h)


def rec(i, h, d1):
    if not any(r["kind"] == "res" and r["id"] == i and r["h"] == str(h) for r in reestr.read()):
        reestr.record(i, float(d1), h=h)


def geo(frames: list) -> pd.DataFrame:
    """Геометрическое среднее прогнозов: exp(среднее ln f) по общим ключам (порядок строк первого ряда)."""
    base = frames[0][["date", "ticker", "rv"]].copy()
    ix = pd.MultiIndex.from_frame(base[["date", "ticker"]])
    lf = np.mean([np.log(f.set_index(["date", "ticker"])["f"].reindex(ix).to_numpy()) for f in frames], axis=0)
    assert np.isfinite(lf).all(), "ключи прогнозов зёрен не совпали"
    return base.assign(f=np.exp(lf))


def av(h):
    ch = c2stage.chain_get(h)
    fr = stage.load_fc(ch["base_cfg"], h, S3)
    key = eng.spec_sha({**ch["spec"], "_k": ch["kind"], "_av": list(S3)}, h, S3)
    for cfg, note in (("AV", "геометрическое среднее 3 зёрен ветки цепочки"), ("F2", "итог цикла 2 = AV (цепочка + усреднение зёрен)")):
        reg(f"T3c2.{cfg}", h, key, note)
        p = OUT / f"T3c2.{cfg}.h{h}.s0.parquet"
        if not p.exists():
            keys.refuse_overwrite(p)
            geo(list(fr.values())).to_parquet(p)
    d = pd.read_parquet(OUT / f"T3c2.AV.h{h}.s0.parquet")
    m = post.compare(fr, {0: d}, h)
    rec("T3c2.AV", h, fstage.d1_series(d))
    rec("T3c2.F2", h, fstage.d1_series(d))
    c2stage.log(h, {"stage": "AV", "cfg": "AV", "h": h, "rule": "R1", "base": ch["base_cfg"], "verdict": "accept", **m})
    print(f"AV h={h}: D1 {m['D1_base']:.4f} → {m['D1_cand']:.4f} ({m['gain_pct']:+.2f} %)")


def split_fn(spec, branch):
    if branch == "dart":
        return lambda q, Y: (lambda f, e, t, r: (r, e, t, r))(*eng.make_split(q, Y, {**spec, "split": "P", "esy": 1}))
    return lambda q, Y: eng.make_split(q, Y, spec)


def c1(h):
    ch = c2stage.chain_get(h)
    spec, kind = ch["spec"], (None if ch["branch"] == "dart" else ch["kind"])
    pr, _, _, _, _, _ = c2core.matrix2(h, spec["feat"], spec.get("tgt", "ln"))
    reg("T3c2.C1.c2", h, eng.spec_sha({"c1c2": spec, "_k": kind}, h, ()), "к1 на fit-части F2 × K F2 (на dart — без K)")
    p = OUT / f"T3c2.C1.c2.h{h}.s0.parquet"
    if not p.exists():
        keys.refuse_overwrite(p)
        post.control_c1(pr, np.log(pr["y"].to_numpy(float) + c2core.EPS), split_fn(spec, ch["branch"]), kind).to_parquet(p)
    rec("T3c2.C1.c2", h, fstage.d1_series(pd.read_parquet(p)))


def c1b(h):
    """Диагностика: расширяющееся среднее ln RV по бумаге на всех закрытых парах × c = mean(RV/exp(mu)) тех же пар (PIT)."""
    ch = c2stage.chain_get(h)
    spec = ch["spec"]
    pr, _, _, _, _, _ = c2core.matrix2(h, spec["feat"], spec.get("tgt", "ln"))
    reg("T3c2.C1b", h, eng.spec_sha({"c1b": spec["feat"]}, h, ()), "диагностика: к1 с PIT-множителем mean(RV/exp(mu)) по закрытым парам")
    p = OUT / f"T3c2.C1b.h{h}.s0.parquet"
    if not p.exists():
        keys.refuse_overwrite(p)
        lr, parts = np.log(pr["y"].to_numpy(float) + c2core.EPS), []
        for Y in wf.STEPS["dev"]:
            _, _, test, ref = eng.make_split(pr, Y, {**eng.mk(split="P"), "split": "P"})
            mu = pd.Series(lr[ref]).groupby(pr.loc[ref, "ticker"].to_numpy()).mean()
            c = float(np.mean(pr.loc[ref, "y"].to_numpy() / np.exp(pr.loc[ref, "ticker"].map(mu).to_numpy())))
            parts.append(pr.loc[test, ["date", "ticker"]].assign(rv=pr.loc[test, "y"].to_numpy(), f=c * np.exp(pr.loc[test, "ticker"].map(mu).to_numpy())))
        pd.concat(parts, ignore_index=True).to_parquet(p)
    rec("T3c2.C1b", h, fstage.d1_series(pd.read_parquet(p)))


def fixed_n_run(spec, h, seed, n_by_year, X, y, off, valid, pr) -> pd.DataFrame:
    """dart с фиксированным n шага (плато и к2 на ветке dart; ↺3 карточки): fit = все закрытые пары."""
    parts = []
    for Y in wf.STEPS["dev"]:
        _, _, test, ref = eng.make_split(pr, Y, {**spec, "split": "P", "esy": 1})
        ref = ref[valid[ref]]
        m = lgb.LGBMRegressor(**eng._params(spec, h, seed, Y, n_by_year[Y])).fit(X[ref], y[ref])
        parts.append(pr.loc[test, ["date", "ticker"]].assign(rv=pr.loc[test, "y"].to_numpy(), f=c2core.pred(m, X, off, test)))
    return pd.concat(parts, ignore_index=True)


def n_by_year(h) -> dict:
    ch = c2stage.chain_get(h)
    return {int(k): v for k, v in json.loads((OUT / f"{ch['base_cfg']}.h{h}.s42.json").read_text())["n_selected"].items()}


def run_variant(spec, h, seed, kind, branch, perm=None) -> pd.DataFrame:
    pr, X, y, off, valid, _ = c2core.matrix2(h, spec["feat"], spec.get("tgt", "ln"))
    if perm:
        X = X[eng.perm_rows(pr, perm)]
    if branch == "dart":
        return fixed_n_run(spec, h, seed, n_by_year(h), X, y, off, valid, pr)
    parts = [c2core.fit_one(pr, X, y, off, valid, Y, spec, h, seed) for Y in wf.STEPS["dev"]]
    fc, es = pd.concat([q["test"] for q in parts], ignore_index=True), pd.concat([q["es"] for q in parts], ignore_index=True)
    return post.apply_k(kind, fc, es) if kind else fc


def series(nm, spec, h, seed, kind, branch, perm=None) -> float:
    p = OUT / f"{nm}.h{h}.s{seed}.parquet"
    if not p.exists():
        run_variant(spec, h, seed, kind, branch, perm).to_parquet(p)
    return fstage.d1_series(pd.read_parquet(p))


def plateau(h):
    ch = c2stage.chain_get(h)
    spec, kind = ch["spec"], (None if ch["branch"] == "dart" else ch["kind"])
    reg("T3c2.F2.R6", h, eng.spec_sha({"plateau": spec, "_k": kind}, h, (42,)), "плато 8 соседей (1 seed) F2; на dart — n шага фиксирован")
    nb = lambda s, ax, f, k, sg: fstage.neighbor(s, h, ax, f, k, sg)  # noqa: E731
    base = {**spec, "hp": {}} if ch["branch"] == "dart" else spec
    res = {}
    for ax, f, k in fstage.NB:
        for sg in (1, -1):
            nm = f"T3c2.Fnb.{ax}.{'p' if sg > 0 else 'm'}"
            res[nm] = series(nm, nb(base, ax, f, k, sg), h, 42, kind, ch["branch"])
    rec("T3c2.F2.R6", h, np.mean(list(res.values())))
    print("plateau", {k: round(v, 4) for k, v in res.items()})


def perm(h, k0, k1):
    ch = c2stage.chain_get(h)
    spec, kind = ch["spec"], (None if ch["branch"] == "dart" else ch["kind"])
    reg("T3c2.C2.c2", h, eng.spec_sha({"c2c2": spec, "_k": kind}, h, (42,)), "к2: 19 блочных перестановок (блок 22), 1 seed; на dart n шага фиксирован")
    for k in range(k0, k1 + 1):
        series(f"T3c2.C2p{k}", {**spec, "perm": k}, h, 42, kind, ch["branch"], perm=k)


def triples(h):
    ch = c2stage.chain_get(h)
    spec = ch["spec"]
    reg("T3c2.F2s", h, eng.spec_sha({"triples": spec}, h, (45, 46, 47, 48, 49, 50)), "размах D1 по тройкам зёрен 45–47, 48–50 (R6)")
    for s in (45, 46, 47, 48, 49, 50):
        if (OUT / f"T3c2.F2s.h{h}.s{s}.parquet").exists():
            continue
        if ch["branch"] == "dart":
            c2dart.finish(f"T3c2.F2s", spec, h, s)
        else:
            c2core.run("T3c2.F2s", spec, h, s, kind=ch["kind"], extra_code=(c2dart.__file__, c2stage.__file__))


def record_all(h):
    perms = [fstage.d1_series(pd.read_parquet(OUT / f"T3c2.C2p{k}.h{h}.s42.parquet")) for k in range(1, 20)]
    rec("T3c2.C2.c2", h, np.mean(perms))
    ch = c2stage.chain_get(h)
    d = [fstage.d1_series(geo([pd.read_parquet(OUT / f"T3c2.F2s.h{h}.s{s}.parquet") for s in t])) for t in TRIPLES[1:]]
    rec("T3c2.F2s", h, np.mean(d))


if __name__ == "__main__":
    hh, cmd = int(sys.argv[1]), sys.argv[2]
    if cmd == "table":  # G11: диспетчер на c2r6 (чтение рядов и реестра, считать ничего не нужно)
        from models_v2.gl3v.t3 import c2r6
        c2r6.table(hh)
        sys.exit(0)
    {"av": av, "c1": c1, "c1b": c1b, "plateau": plateau, "triples": triples, "record": record_all}.get(cmd, lambda h: perm(h, int(sys.argv[3]), int(sys.argv[4])))(hh)
