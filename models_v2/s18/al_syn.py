"""S-AL (Ж-270; `docs/otchety/harj_struct/S_AL_SPEC.md`, разд. 5.3–5.6, 5.8), лист AL-SYN: допуск на ПРОВЕРОЧНОМ наборе сидов [20261114, 270, 2, r], r = 0…R − 1, R = `S.AL.TUNE.R`.
Статус: DEVELOPMENT. S-mem, S-int, S-null — ряды AM, AMT, AMP; S-weak — AM, AMT; обе процедуры одним проходом `al_rule.walk2`. Реальная RV t⁺ не читается (сторож `amd_guard`).
Мера (5.4): e_o(F) = mean_{активные} ℓ(F*, ln F_o) против F* СВОЕГО сценария; share_e(proc) = [e(AMT) − e(AM)]/g_s; интервалы — среднее ± t_{0,95; R−1}·sd/√R (ddof = 1).
Допуск (5.6): (а) mem: lo share_e,new(F) ≥ 0,10 ∧ hi Δe_new(AM − AMP) < 0; (а′) int: lo share_e,new(F) ≥ 0,10; (в) null: ΔQ_new(AM − AMT), ΔQ_new(AMP − AMT) ≥ −0,15 % Q(AMT); admitted = (а) ∧ (а′) ∧ (в) кодом.
Пороги, R, сиды и сценарии не меняются при любом результате. Запись — только при `S.AL.TUNE` с Н.1, Н.2 и R = `S.AL.TUNE.R` (5.8).
Запуск: `python3 -W ignore -m models_v2.s18.al_syn --write | --check-pre | --check | --check-iso | --check-report` (проверки — `al_syn_chk.py`); `--write` — 2 процесса."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
from models_v2.s18 import amd_guard as G

G.install()     # первой строкой входа, до любого чтения parquet

import hashlib
import json
import math
import sys
import time

import numpy as np
import pandas as pd

from models_v2.s18 import al_rule as AR
from models_v2.s18 import al_tune as T
from models_v2.s18 import al_world as AW
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW

ROOT = AW.ROOT
CSV, SPEC = ROOT / "docs/otchety/harj_struct/S_AL_SYN.csv", ROOT / "docs/otchety/harj_struct/S_AL_SPEC.md"
CKPT = ROOT / "docs/otchety/harj_x1/CHECKPOINT.json"
KEY, TUNE_KEY, SEED = "S.AL.SYN", "S.AL.TUNE", (20261114, 270, 2)
SCENS, PROCS = ("mem", "int", "null", "weak"), ("old", "new")
KINDS = {"mem": ("AM", "AMT", "AMP"), "int": ("AM", "AMT", "AMP"), "null": ("AM", "AMT", "AMP"), "weak": ("AM", "AMT")}
SHARE_MIN, NULL_MIN, QOR = 0.10, -0.15, 0.23263315913819718
MEAS = (("e", "F", True), ("efr", "F_fr", True), ("q", "F", False), ("qfr", "F_fr", False))   # (имя, колонка, против F*, а не против Y)


def tq(R: int) -> float:
    from scipy import stats
    return float(stats.t.ppf(0.95, R - 1))


def pre(R: int, cp: dict | None = None) -> list:
    """Предпосылки 5.8: есть `S.AL.TUNE`, n1_ok ∧ Н.2 пройдена, R = `S.AL.TUNE.R`. Пусто — можно запускать."""
    cp = json.loads(CKPT.read_text(encoding="utf-8")) if cp is None else cp
    k = cp.get(TUNE_KEY)
    if not k:
        return ["нет ключа S.AL.TUNE"]
    bad = []
    if not k.get("n1_ok"):
        bad.append("S.AL.TUNE: Н.1 не пройдена")
    if not (k.get("n2") or {}).get("passed"):
        bad.append("S.AL.TUNE: Н.2 не пройдена")
    if R != k.get("R"):
        bad.append("R = %r ≠ S.AL.TUNE.R = %r" % (R, k.get("R")))
    return bad


def walk_kind(kind: str, y) -> dict:
    """Единственный путь прохода: `al_rule.walk2` на синтетическом ctx (AL-M14)."""
    return AR.walk2(AW.ctx(kind, y))


def metrics(scen: str, y, res: dict, fs=None) -> dict:
    """Числа одного ряда: e, efr — против F* своего сценария; q, qfr — реализованные против Y; fs — F* (None — из мира)."""
    fs = np.exp(AW.lnF_star(scen)) if fs is None else fs
    f = {}
    for proc in PROCS:
        df = res[proc]
        m = df["active"].to_numpy(bool)
        for name, col, vs_star in MEAS:
            f["%s.%s" % (name, proc)] = float(RL.ell((fs if vs_star else y)[m], np.log(df[col].to_numpy())[m]).mean())
    return f


def one(args: tuple) -> dict:
    """Один повтор (сценарий, r): ряды сценария, обе процедуры; единственный шум — `al_world.y_of(scen, "valid", r)`."""
    scen, r = args
    t0, y = time.time(), AW.y_of(scen, "valid", r)
    f, bad = dict(n1m=0.0, n1t=0.0, n1c=0.0), []
    for kind in KINDS[scen]:
        res = walk_kind(kind, y)
        b, nm, nt, nc = T.n1_check(res["old"], res["new"])
        bad += ["%s %s r=%d: Н.1 %s" % (scen, kind, r, s) for s in b]
        f["n1m"], f["n1t"], f["n1c"] = f["n1m"] + nm, f["n1t"] + nt, f["n1c"] + nc
        mo = res["new"][res["new"]["active"].to_numpy(bool)].groupby("refit_R").first()
        f["tf." + kind], f["chg." + kind] = float(mo["tie"].mean()), nc / nm
        for lam in (0.0,) + tuple(RW.LAMS):
            f["lam_%g.%s" % (lam, kind)] = float((mo["lam"] == lam).mean())
        for g in ("gam_c", "gam_p"):
            f["%s.%s" % (g, kind)] = float(mo[g].mean())
        f.update({"%s.%s.%s" % (k.split(".")[0], kind, k.split(".")[1]): v for k, v in metrics(scen, y, res).items()})
    return dict(scen=scen, r=r, f=f, bad=bad, wall=time.time() - t0)


def ci(x) -> tuple:
    x = np.asarray(x, float)
    mean, sd = float(x.mean()), float(x.std(ddof=1))
    hw = tq(len(x)) * sd / math.sqrt(len(x))
    return mean, sd, hw, mean - hw, mean + hw


def ci_rows(name: str, x, status: str = "диагностика") -> list:
    return [("%s.%s" % (name, s), v, status) for s, v in zip(("mean", "sd", "hw", "lo", "hi"), ci(x))]


def verdict(a_lo, a_hi, ap_lo, v_amt, v_amp, share_min: float = SHARE_MIN, null_min: float = NULL_MIN) -> dict:
    """admitted = (а) ∧ (а′) ∧ (в) по 5.6; пороги объявлены и не читаются из результатов."""
    a, ap, v = bool(a_lo >= share_min and a_hi < 0), bool(ap_lo >= share_min), bool(v_amt >= null_min and v_amp >= null_min)
    return dict(a=a, ap=ap, v=v, admitted=bool(a and ap and v))


def derive(F: dict, R: int) -> list:
    """Строки (key, value, status) допуска и диагностик (г)–(з) из плоских чисел повторов. Всё выводится кодом."""
    rs, rows = range(R), []
    f = lambda s, r, k: F[(s, r)][k]
    share = lambda s, p, m: [(f(s, r, "%s.AMT.%s" % (m, p)) - f(s, r, "%s.AM.%s" % (m, p))) / AW.GS[s] for r in rs]
    for s in ("mem", "int", "weak"):
        for p in PROCS:
            for m, _, _ in MEAS:
                rows += ci_rows("Y.%s.%s.share_%s" % (s, p, m), share(s, p, m), "допуск" if (s != "weak" and p == "new" and m == "e") else "диагностика")
        for p in PROCS:
            rows += ci_rows("Y.%s.%s.d_AM_AMT_e" % (s, p), [f(s, r, "e.AM.%s" % p) - f(s, r, "e.AMT.%s" % p) for r in rs])
    for s in ("mem", "int"):
        rows += ci_rows("Y.%s.new_minus_old.share_e" % s, np.array(share(s, "new", "e")) - np.array(share(s, "old", "e")))      # (д) взаимодействие
    d_amp = [f("mem", r, "e.AM.new") - f("mem", r, "e.AMP.new") for r in rs]
    rows += ci_rows("Y.mem.new.d_AM_AMP_e", d_amp, "допуск")
    rows += [("Y.null.cost_e_new_minus_old.%s" % k, float(np.mean([f("null", r, "e.%s.new" % k) - f("null", r, "e.%s.old" % k) for r in rs])), "диагностика") for k in ("AM", "AMT")]
    rows += [("Y.null.cost_pct_Qor.%s" % k, 100 * dict((a, b) for a, b, _ in rows)["Y.null.cost_e_new_minus_old.%s" % k] / QOR, "диагностика") for k in ("AM", "AMT")]   # (е)
    q = lambda k: float(np.mean([f("null", r, "q.%s.new" % k) for r in rs]))
    v_amt, v_amp = 100 * (q("AM") - q("AMT")) / q("AMT"), 100 * (q("AMP") - q("AMT")) / q("AMT")
    rows += [("Y.null.dq_new_AM_ALT_pct", v_amt, "допуск"), ("Y.null.dq_new_AMP_ALT_pct", v_amp, "допуск")]    # как К2 (`am_syn.py:123`): 100·(mean Q − mean Q_ALT)/mean Q_ALT
    for k in ("AM", "AMP"):     # диагностика: среднее по повторам пошагового процента (решение — по определению К2 выше)
        rows += ci_rows("Y.null.dq_new_%s_ALT_pct_perrep" % k, [100 * (F[("null", r)]["q.%s.new" % k] - F[("null", r)]["q.AMT.new"]) / F[("null", r)]["q.AMT.new"] for r in rs])
    d = dict((a, b) for a, b, _ in rows)
    vd = verdict(d["Y.mem.new.share_e.lo"], d["Y.mem.new.d_AM_AMP_e.hi"], d["Y.int.new.share_e.lo"], v_amt, v_amp)
    rows += [("Y.pass_a", float(vd["a"]), "допуск"), ("Y.pass_a1", float(vd["ap"]), "допуск"), ("Y.pass_v", float(vd["v"]), "допуск"), ("Y.admitted", float(vd["admitted"]), "допуск")]
    for s in SCENS:                                                                                                          # (ж), (з) и средние по повторам
        for k in sorted(k for k in F[(s, 0)] if k.split(".")[0] in ("tf", "chg", "gam_c", "gam_p") or k.startswith("lam_")):
            rows.append(("Y.%s.%s" % (s, k), float(np.mean([f(s, r, k) for r in rs])), "диагностика"))
        for k in sorted(k for k in F[(s, 0)] if k.split(".")[0] in ("e", "efr", "q", "qfr")):
            rows += [("Y.%s.%s.%s" % (s, k, a), b, "диагностика") for a, b in zip(("mean", "sd"), ci([f(s, r, k) for r in rs])[:2])]
    return rows


def rep_rows(res: dict) -> list:
    return [("S.%s.r%d.%s" % (res["scen"], res["r"], k), v, "диагностика") for k, v in res["f"].items()]


def run(R: int) -> tuple:
    import multiprocessing as mp
    bad = pre(R)
    if bad:
        raise SystemExit("AL-SYN не запущен (5.8): %s" % bad)
    t0, out = time.time(), []
    with mp.get_context("spawn").Pool(2) as pool:
        for o in pool.imap_unordered(one, [(s, r) for r in range(R) for s in SCENS]):
            out.append(o)
            print("%s r=%d: %.0f с, всего %.0f с" % (o["scen"], o["r"], o["wall"], time.time() - t0), flush=True)
    return sorted(out, key=lambda o: (SCENS.index(o["scen"]), o["r"])), time.time() - t0


def write() -> dict:
    from models_v2.s18 import r_reg as RR
    R = json.loads(CKPT.read_text(encoding="utf-8")).get(TUNE_KEY, {}).get("R")
    res, sec = run(R)
    bad = [b for o in res for b in o["bad"]]
    if bad:
        raise SystemExit("Н.1 не выполнено на проверочном наборе (ошибка кода; ничего не записано): %s" % bad[:5])
    return emit([x for o in res for x in rep_rows(o)], R, sec)


def rederive() -> dict:
    """Пересчёт производных строк и ключа из СОХРАНЁННЫХ повторов CSV без нового прогона (`--rederive`); wall_sec — из прежнего ключа."""
    df = pd.read_csv(CSV, dtype=str)
    cp = json.loads(CKPT.read_text(encoding="utf-8"))
    rows = [(k, float(v), s) for k, v, s in df.itertuples(index=False) if k.startswith("S.")]
    return emit(rows, cp[KEY]["R"], cp[KEY]["wall_sec"])


def emit(reps: list, R: int, sec: float) -> dict:
    from models_v2.s18 import r_reg as RR
    der = derive(T.flat_of(reps), R)
    rows = der + reps
    raw = RR.CKPT.read_text(encoding="utf-8")           # все отказы — до любой записи (№ 174)
    if RR._dump(json.loads(raw)) != raw:
        raise SystemExit("CHECKPOINT.json: формат не совпадает с indent 1 / sorted keys")
    cp = json.loads(raw)
    if pre(R, cp):
        raise SystemExit("AL-SYN: запись отказана (5.8): %s" % pre(R, cp))
    if len({k.split(".")[1] for k, _, _ in reps}) != 4 or len(T.flat_of(reps)) != 4 * R:
        raise SystemExit("AL-SYN: повторов не 4·R")
    pd.DataFrame([(k, repr(float(v)), s) for k, v, s in rows], columns=["key", "value", "status"]).to_csv(CSV, index=False, lineterminator="\n")
    v = {k: x for k, x, _ in der}
    cp[KEY] = key_of(v, R, hashlib.sha256(CSV.read_bytes()).hexdigest(), hashlib.sha256(SPEC.read_bytes()).hexdigest(), sec, RR.now_text())
    tmp = RR.CKPT.with_suffix(".json.tmp")
    tmp.write_text(RR._dump(cp), encoding="utf-8")
    tmp.replace(RR.CKPT)
    return cp[KEY]


def key_of(v: dict, R: int, csv_sha: str, spec_sha: str, sec: float, at: str) -> dict:
    g = lambda *ks: {k: v[k] for k in ks}
    return dict(R=R, seeds=list(SEED), g_s=dict(AW.GS), q_or=QOR, thresholds=dict(share_min=SHARE_MIN, null_min_pct=NULL_MIN),
                a=dict(passed=bool(v["Y.pass_a"]), **g("Y.mem.new.share_e.mean", "Y.mem.new.share_e.lo", "Y.mem.new.share_e.hi", "Y.mem.new.d_AM_AMP_e.mean", "Y.mem.new.d_AM_AMP_e.hi")),
                a1=dict(passed=bool(v["Y.pass_a1"]), **g("Y.int.new.share_e.mean", "Y.int.new.share_e.lo", "Y.int.new.share_e.hi")),
                v=dict(passed=bool(v["Y.pass_v"]), **g("Y.null.dq_new_AM_ALT_pct", "Y.null.dq_new_AMP_ALT_pct")), admitted=bool(v["Y.admitted"]),
                sd=g("Y.mem.new.share_e.sd", "Y.int.new.share_e.sd", "Y.mem.new.d_AM_AMP_e.sd"), csv_sha256=csv_sha, spec_sha256=spec_sha, written_at=at, wall_sec=sec)


def main(argv=None) -> int:
    from models_v2.s18 import al_syn_chk as chk
    a = list(sys.argv[1:] if argv is None else argv)
    if a == ["--write"]:
        print("S.AL.SYN:", write())
        return 0
    if a == ["--rederive"]:
        print("S.AL.SYN:", rederive())
        return 0
    cmds = {"--check": chk.check_all, "--check-pre": chk.check_pre, "--check-iso": chk.check_iso, "--check-report": chk.check_report}
    if len(a) == 1 and a[0] in cmds:
        return chk.run(cmds[a[0]], a[0])
    print("usage: python3 -W ignore -m models_v2.s18.al_syn --write | --check | --check-pre | --check-iso | --check-report")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
