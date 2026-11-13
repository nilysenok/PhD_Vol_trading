"""S-AM-SYN (Ж-268; `docs/otchety/harj_struct/S_AM_SPEC.md`, разд. 5): синтетический допуск — четыре ряда, R, слои X1 и W5 на реальных признаках, активности, B_mix, cfg8, π, β·g и синтетической Y.
Статус: DEVELOPMENT. Реальная RV t⁺ не читается (`am_walk.ctx` всегда с `rv` = Y); реестр и `AM/{am,amt,amx,amp}.parquet` не пишутся.
Истина: ln F* = ln F⁰ + π·ln 𝓜_CK(θ*; признаки S-AM), F⁰ = W5-G (`Ctx.lnf0`); Y = F*·Z, Z = `iv_syn.noise(default_rng(SeedSequence([20261113, 268, r])), 2198, "cal")`, r = 0…7.
Сценарии: mem θ* = (1, 1, 0, 0, k, k); real — то же с k_real (g_s ≥ 0,1 % Q_or); level θ* = (0, 0, −0,05, −0,05, 0, 0); null θ* = 0. k — наименьшее из {0; 0,5; 1; 2; 3} с g_s(k) ≥ 0,5 % Q_or (нет — k = 3, «максимум в границах»);
g_s(k) = mean_{активные j}(r − ln r − 1), r = F*(θ*; S-AM)/F*(θ*; S-AMT) — аналитически, до прохода; Q_or = mean_{активные j} ℓ(Z, 1) по 8 повторам.
Допуск: (а) mem: Δ(AM−AMT) < 0 ∧ Δ(AM−AMP) < 0 ∧ share_s = [Q(AMT) − Q(AM)]/g_s ≥ 0,15; (в) null: Δ(AM−AMT), Δ(AMP−AMT), Δ(AMX−AMT) ≥ −0,15 % (Δ — в % Q(AMT), средние по повторам). Порог не меняется.
Запуск: `python3 -W ignore -m models_v2.s18.am_syn --plan | --write | --check | --check-iso` (проверки — `am_syn_chk.py`); `--write` — 2 процесса."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd

from models_v2.s18 import am_walk as W
from models_v2.s18 import cm_model as CM
from models_v2.s18 import iv_syn as IS
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW

ROOT = IS.ROOT
CSV, SPEC = ROOT / "docs/otchety/harj_struct/S_AM_SYN.csv", ROOT / "docs/otchety/harj_struct/S_AM_SPEC.md"
KEY, REPS, SEED = "S.AM.SYN", 8, (20261113, 268)
SHARE_MIN, NULL_MIN, THR, THR_REAL, GRID = 0.15, -0.15, 0.005, 0.001, (0.0, 0.5, 1.0, 2.0, 3.0)
LEVEL = (0.0, 0.0, -0.05, -0.05, 0.0, 0.0)
_w: dict = {}


def noise_of(r: int, n: int = 2198) -> np.ndarray:
    return IS.noise(np.random.default_rng(np.random.SeedSequence([*SEED, r])), n, "cal")


def theta_mem(k: float) -> tuple:
    return (1.0, 1.0, 0.0, 0.0, k, k)


def world() -> dict:
    """Y-независимые входы: ln F⁰, π, активная маска, ln 𝓜(θ) по S-AM и S-AMT (ctx с единичной rv-заглушкой, реальная RV не читается)."""
    if not _w:
        cs = {k: W.ctx(k, np.ones(2198)) for k in ("AM", "AMT")}
        c = cs["AM"]
        act = np.zeros(len(c.x), bool)
        for a, b in RW.month_bounds(c):
            act[a:b] = len(RL.pool_of("CK", c.D, c.x, a)) >= RW.MIN_POOL
        _w.update(cs=cs, lnf0=c.lnf0.copy(), pi=c.lv.pi.copy(), act=act, d=c.x["d"].copy())
    return _w


def lnM(kind: str, th) -> np.ndarray:
    c = world()["cs"][kind]
    return np.log(CM.forward(torch.as_tensor(np.asarray(th, float)), c.view(np.arange(len(c.x))), "CK")["M"].numpy())


def lnF_star(th) -> np.ndarray:
    w = world()
    return w["lnf0"] + w["pi"] * lnM("AM", th)


def g_s(k: float) -> float:
    w, th = world(), theta_mem(k)
    r = np.exp(w["pi"] * (lnM("AM", th) - lnM("AMT", th)))[w["act"]]
    return float(np.mean(r - np.log(r) - 1.0))


def q_or(reps: int = REPS) -> float:
    act = world()["act"]
    return float(np.mean([RL.ell(z[act], np.zeros(act.sum())).mean() for z in (noise_of(r) for r in range(reps))]))


def choose(qor: float, frac: float, gs: dict) -> tuple:
    for k in GRID:
        if gs[k] >= frac * qor:
            return k, False
    return GRID[-1], True


def plan(reps: int = REPS) -> dict:
    gs, qo = {k: g_s(k) for k in GRID}, q_or(reps)
    k, bound = choose(qo, THR, gs)
    kr, _ = choose(qo, THR_REAL, gs)
    return dict(g_s=gs, Q_or=qo, k=k, k_real=kr, bound=bound)


def qo_of(y, name, th) -> float:
    """Оракул: ℓ(Y, F*) на активных днях, ln F* — с плюсом (для null — ln F⁰)."""
    w = world()
    return float(RL.ell(y[w["act"]], (w["lnf0"] if name == "null" else lnF_star(th))[w["act"]]).mean())


def one_rep(args) -> dict:
    name, th, r = args
    t0, w = time.time(), world()
    y = np.exp(w["lnf0"] + w["pi"] * lnM("AM", th)) * noise_of(r) if name != "null" else np.exp(w["lnf0"]) * noise_of(r)
    out = dict(name=name, r=r, Q={}, Qfr={}, adm={}, theta={}, ntr={}, sec={})
    for kind in W.KINDS:
        t1, c = time.time(), W.ctx(kind, y)
        df = W.walk(kind, c)
        m = df["active"].to_numpy()
        out["Q"][kind] = float(RL.ell(y[m], np.log(df["F"].to_numpy())[m]).mean())
        out["Qfr"][kind] = float(RL.ell(y[m], np.log(df["F_fr"].to_numpy())[m]).mean())
        mo = df[df["active"]].groupby("refit_R")[[c_ for c_ in df.columns if c_.startswith(("gam_", "th_"))]].first()
        out["adm"][kind] = float((mo.abs().sum(axis=1) > 0).mean())
        out["theta"][kind] = mo.iloc[-1].to_dict()
        out["ntr"][kind] = int(df["n_train"].sum())
        out["sec"][kind] = time.time() - t1
    out["Qo"] = qo_of(y, name, th)
    out["wall"] = time.time() - t0
    return out


def rows_of(name, reps: list, gs=None) -> list:
    q = {k: np.array([r["Q"][k] for r in reps]) for k in W.KINDS}
    qt, rows = q["AMT"].mean(), []
    for k in W.KINDS:
        rows += [("S.%s.%s.Q" % (name, k), q[k].mean(), "диагностика"), ("S.%s.%s.Q_sd" % (name, k), q[k].std(ddof=1), "диагностика"),
                 ("S.%s.%s.Qfr" % (name, k), float(np.mean([r["Qfr"][k] for r in reps])), "диагностика"),
                 ("S.%s.%s.adm" % (name, k), float(np.mean([r["adm"][k] for r in reps])), "диагностика")]
        if k != "AMT":
            rows.append(("S.%s.%s.dq_pct" % (name, k), 100 * (q[k].mean() - qt) / qt, "допуск" if (name, k) in (("mem", "AM"), ("null", "AM"), ("null", "AMP"), ("null", "AMX")) else "диагностика"))
    rows += [("S.%s.AM_vs_AMP.dq_pct" % name, 100 * (q["AM"].mean() - q["AMP"].mean()) / q["AMP"].mean(), "допуск" if name == "mem" else "диагностика"),
             ("S.%s.AM_vs_AMT.dq_sd_rep" % name, float((100 * (q["AM"] - q["AMT"]) / q["AMT"]).std(ddof=1)), "диагностика"),
             ("S.%s.oracle_dq_pct" % name, 100 * (np.mean([r["Qo"] for r in reps]) - qt) / qt, "диагностика")]
    if gs:
        rows += [("S.%s.%s.share_s" % (name, k), (qt - q[k].mean()) / gs, "допуск" if (name, k) == ("mem", "AM") else "диагностика") for k in ("AM", "AMX", "AMP")]
    for k in ("AM", "AMX"):
        for par in reps[0]["theta"][k]:
            rows.append(("S.%s.%s.theta_last.%s" % (name, k, par), float(np.mean([r["theta"][k][par] for r in reps])), "диагностика (д)"))
    return rows


def admission(v: dict) -> dict:
    a = dict(share=v["S.mem.AM.share_s"], d_amt=v["S.mem.AM.dq_pct"], d_amp=v["S.mem.AM_vs_AMP.dq_pct"])
    c = dict(d_am=v["S.null.AM.dq_pct"], d_amp=v["S.null.AMP.dq_pct"], d_amx=v["S.null.AMX.dq_pct"])
    pa = a["share"] >= SHARE_MIN and a["d_amt"] < 0 and a["d_amp"] < 0
    pv = min(c.values()) >= NULL_MIN
    return dict(a=bool(pa), v=bool(pv), admitted=bool(pa and pv), a_vals=a, v_vals=c, share_min=SHARE_MIN, null_min_pct=NULL_MIN)


def run(pl: dict, reps: int = REPS) -> tuple:
    import multiprocessing as mp
    sc = [("mem", theta_mem(pl["k"])), ("level", LEVEL), ("null", (0.0,) * 6)] + ([("real", theta_mem(pl["k_real"]))] if pl["k_real"] != pl["k"] else [])
    tasks = [(n, th, r) for n, th in sc for r in range(reps)]
    res = {n: [] for n, _ in sc}
    t0 = time.time()
    with mp.get_context("spawn").Pool(2) as pool:
        for o in pool.imap_unordered(one_rep, tasks):
            res[o["name"]].append(o)
            print("%s r=%d: %.0f с (проходы %s), всего %.0f с" % (o["name"], o["r"], o["wall"], {k: round(v) for k, v in o["sec"].items()}, time.time() - t0), flush=True)
    res = {n: sorted(v, key=lambda o: o["r"]) for n, v in res.items()}
    if pl["k_real"] == pl["k"]:
        res["real"] = res["mem"]
    return res, time.time() - t0


def build_rows(pl: dict, res: dict) -> list:
    rows = [("A.g_s.%g" % k, g, "справочно") for k, g in pl["g_s"].items()]
    rows += [("A.Q_or", pl["Q_or"], "справочно"), ("A.k", pl["k"], "допуск"), ("A.k_real", pl["k_real"], "диагностика"), ("A.k_bound", float(pl["bound"]), "допуск")]
    for name, k in (("mem", pl["k"]), ("real", pl["k_real"]), ("level", None), ("null", None)):
        rows += rows_of(name, res[name], pl["g_s"][k] if k is not None else None)
    return rows


def _num(x) -> str:
    return repr(float(x))


def write(reps: int = REPS) -> dict:
    from models_v2.s18 import r_reg as RR
    pl = plan(reps)
    print("g_s по сетке k %s; Q_or %.6g; k = %g%s; k_real = %g" % ({k: round(g, 6) for k, g in pl["g_s"].items()}, pl["Q_or"], pl["k"], " (максимум в границах)" if pl["bound"] else "", pl["k_real"]), flush=True)
    res, sec = run(pl, reps)
    rows = build_rows(pl, res)
    v = {k: x for k, x, _ in rows}
    adm = admission(v)
    pd.DataFrame([(k, _num(x), s) for k, x, s in rows], columns=["key", "value", "status"]).to_csv(CSV, index=False, lineterminator="\n")
    raw = RR.CKPT.read_text(encoding="utf-8")
    if RR._dump(json.loads(raw)) != raw:
        raise SystemExit("CHECKPOINT.json: формат не совпадает с indent 1 / sorted keys")
    cp = json.loads(RR.CKPT.read_text(encoding="utf-8"))      # слияние по свежему содержимому: один ключ
    cp[KEY] = dict(adm, k=pl["k"], k_real=pl["k_real"], k_bound=bool(pl["bound"]), g_s={"%g" % k: g for k, g in pl["g_s"].items()}, Q_or=pl["Q_or"], reps=reps,
                   csv_sha256=hashlib.sha256(CSV.read_bytes()).hexdigest(), spec_sha256=hashlib.sha256(SPEC.read_bytes()).hexdigest(), written_at=RR.now_text(), wall_sec=sec,
                   means={n: {k: [v["S.%s.%s.Q" % (n, k)], v["S.%s.%s.Q_sd" % (n, k)]] for k in W.KINDS} for n in ("mem", "real", "level", "null")})
    tmp = RR.CKPT.with_suffix(".json.tmp")
    tmp.write_text(RR._dump(cp), encoding="utf-8")
    tmp.replace(RR.CKPT)
    return adm


def main(argv=None) -> int:
    from models_v2.s18 import am_syn_chk as chk
    a = list(sys.argv[1:] if argv is None else argv)
    if a == ["--write"]:
        print("S.AM.SYN:", write())
        return 0
    if a == ["--plan"]:
        print(plan())
        return 0
    cmds = {"--check": chk.check_syn, "--check-iso": chk.check_iso}
    if len(a) == 1 and a[0] in cmds:
        return chk.run(cmds[a[0]], a[0])
    print("usage: python3 -W ignore -m models_v2.s18.am_syn --plan | --write | --check | --check-iso")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
