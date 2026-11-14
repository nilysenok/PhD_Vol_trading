"""S-AL (Ж-270; `docs/otchety/harj_struct/S_AL_SPEC.md`, разд. 5.4–5.5), лист AL-TUNE: настройка на НАСТРОЕЧНОМ наборе сидов [20261114, 270, 1, r], r = 0…15.
Статус: DEVELOPMENT. Сценарии S-mem, S-int, S-null; ряды AM, AMT; обе процедуры одним проходом `al_rule.walk2`. Реальная RV t⁺ не читается (сторож `amd_guard`).
Мера: e_o(F) = mean_{активные} ℓ(F*, ln F_o) против известной истины (5.4); share_e(proc) = [e(AMT) − e(AM)]/g_s.
Н.1 (технический): G новой ≡ G старой; вне ничьих всё побитно; в ничьей λ* = `decide_ref(G, "gbar")`.
Н.2 (условие перехода к AL-SYN): S-mem, d_r = share_new − share_old; d̄ > 0 ∧ нижняя граница 90 % (t = 1,753, 15 ст. св.) > 0.
Н.3 (правило): ŝd = max(sd share_new(AM; F) на S-mem и S-int, ddof = 1); R — наименьшее из {16; 32; 64; 96} с 1,645·ŝd/√R ≤ 0,075 (нет — 96 и флаг). Н.4 — диагностика.
Ничего не подбирается: порог, R и сиды объявлены до счёта. Запуск: `python3 -W ignore -m models_v2.s18.al_tune --write | --check | --check-rules | --check-iso` (проверки — `al_tune_chk.py`); `--write` — 2 процесса."""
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
from models_v2.s18 import al_spec_chk as SC
from models_v2.s18 import al_world as AW
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW

ROOT = AW.ROOT
CSV, SPEC = ROOT / "docs/otchety/harj_struct/S_AL_TUNE.csv", ROOT / "docs/otchety/harj_struct/S_AL_SPEC.md"
KEY, NREP, SCENS, KINDS, PROCS = "S.AL.TUNE", 16, ("mem", "int", "null"), ("AM", "AMT"), ("old", "new")
T95, Z, THR, GRID = 1.753, 1.645, 0.075, (16, 32, 64, 96)


def pick_R(sd: float, z: float = Z, thr: float = THR, grid: tuple = GRID) -> tuple:
    """Н.3: наименьшее R из сетки с z·sd/√R ≤ thr; нет — последнее и флаг «разброс выше расчётного»."""
    for R in grid:
        if z * sd / math.sqrt(R) <= thr:
            return R, False
    return grid[-1], True


def n1_check(old: pd.DataFrame, new: pd.DataFrame) -> tuple:
    """Н.1 по помесячным колонкам двух проходов: (замечания, активных месяцев, месяцев с ничьей, месяцев с изменённым λ*)."""
    # слои X1/W5 (F, X1_R, pi, beta_gap) — рекурсия по датам: изменённый C в ничьей месяце несёт состояние дальше, поэтому вне ничьих сравниваются λ*, w, G, c, m, θ, C, F_fr
    bad, cols = [], [c for c in old.columns if c not in ("tie", "lam_other", "F", "X1_R", "pi", "beta_gap")]
    if list(old.columns) != list(new.columns):
        return ["колонки старой и новой различаются"], 0, 0, 0
    gw = [c for c in cols if c.startswith(("G_", "w_"))]
    if not old[gw].equals(new[gw]):
        bad.append("G или w новой ≠ старой")
    tie = new["tie"].to_numpy(bool)
    if not old.loc[~tie, cols].reset_index(drop=True).equals(new.loc[~tie, cols].reset_index(drop=True)):
        bad.append("вне ничьих новая ≠ старой побитно")
    mo = new[new["active"].to_numpy(bool)].groupby("refit_R").first()
    for _, r in mo[mo["tie"].to_numpy(bool)].iterrows():
        g = {lam: [v for v in (r["G_%s_b%d" % (k, b + 1)] for b in range(RW.NB)) if np.isfinite(v)] for k, lam in zip(RW.LK, RW.LAMS)}
        if r["lam"] != SC.decide_ref(g, "gbar")[0]:
            bad.append("в ничьей λ* ≠ decide_ref(G, gbar)")
    mo_o = old[old["active"].to_numpy(bool)].groupby("refit_R").first()
    return bad, len(mo), int(mo["tie"].sum()), int((mo["lam"] != mo_o["lam"]).sum())


def one(args: tuple) -> dict:
    """Один повтор (сценарий, r): оба ряда, обе процедуры; плоский словарь чисел. Единственный источник шума — `al_world.y_of(scen, "tune", r)`."""
    scen, r = args
    t0, y = time.time(), AW.y_of(scen, "tune", r)
    fs, f, bad = np.exp(AW.lnF_star(scen)), {}, []
    f["n1m"] = f["n1t"] = f["n1c"] = 0.0
    for kind in KINDS:
        res = AR.walk2(AW.ctx(kind, y))
        b, nm, nt, nc = n1_check(res["old"], res["new"])
        bad += ["%s %s r=%d: Н.1 %s" % (scen, kind, r, s) for s in b]
        f["n1m"], f["n1t"], f["n1c"] = f["n1m"] + nm, f["n1t"] + nt, f["n1c"] + nc
        mo = res["new"][res["new"]["active"].to_numpy(bool)].groupby("refit_R").first()
        f["tf." + kind], f["chg." + kind] = float(mo["tie"].mean()), nc / nm
        for lam in (0.0,) + tuple(RW.LAMS):
            f["lam_%g.%s" % (lam, kind)] = float((mo["lam"] == lam).mean())
        for g in ("gam_c", "gam_p"):
            f["%s.%s" % (g, kind)] = float(mo[g].mean())
        for proc in PROCS:
            df = res[proc]
            m = df["active"].to_numpy(bool)
            for nm_, col in (("e", "F"), ("efr", "F_fr")):
                f["%s.%s.%s" % (nm_, kind, proc)] = float(RL.ell(fs[m], np.log(df[col].to_numpy())[m]).mean())
            f["q.%s.%s" % (kind, proc)] = float(RL.ell(y[m], np.log(df["F"].to_numpy())[m]).mean())
    return dict(scen=scen, r=r, f=f, bad=bad, wall=time.time() - t0)


def share(F: dict, scen: str, r: int, proc: str, m: str = "e") -> float:
    f = F[(scen, r)]
    return (f["%s.AMT.%s" % (m, proc)] - f["%s.AM.%s" % (m, proc)]) / AW.GS[scen]


def derive(F: dict, nrep: int = NREP) -> list:
    """Н.1–Н.4 из плоских чисел повторов; строки (key, value, status). Всё выводится кодом по объявленным правилам."""
    rs, rows = range(nrep), []
    n1m, n1t, n1c = (sum(F[(s, r)]["n1" + k] for s in SCENS for r in rs) for k in "mtc")
    rows += [("N1.months", n1m, "технический"), ("N1.ties", n1t, "технический"), ("N1.changed", n1c, "технический")]
    d = np.array([share(F, "mem", r, "new") - share(F, "mem", r, "old") for r in rs])
    db, sd = float(d.mean()), float(d.std(ddof=1))
    lo, hi = db - T95 * sd / math.sqrt(nrep), db + T95 * sd / math.sqrt(nrep)
    rows += [("N2.d_bar", db, "условие перехода"), ("N2.sd", sd, "условие перехода"), ("N2.lo", lo, "условие перехода"), ("N2.hi", hi, "условие перехода"), ("N2.pass", float(db > 0 and lo > 0), "условие перехода")]
    sds = {s: float(np.std([share(F, s, r, "new") for r in rs], ddof=1)) for s in ("mem", "int")}
    sh = max(sds.values())
    R, flag = pick_R(sh)
    rows += [("N3.sd_mem", sds["mem"], "правило"), ("N3.sd_int", sds["int"], "правило"), ("N3.sd_hat", sh, "правило"), ("N3.R", float(R), "правило"), ("N3.flag_high_spread", float(flag), "правило")]
    for s in ("mem", "int"):
        for proc in PROCS:
            for m, tag in (("e", "share_F"), ("efr", "share_Ffr"), ("q", "share_Q")):
                rows.append(("N4.%s.%s.%s" % (s, proc, tag), float(np.mean([share(F, s, r, proc, m) for r in rs])), "диагностика"))
    for kind in KINDS:
        rows.append(("N4.null.cost_e_new_minus_old.%s" % kind, float(np.mean([F[("null", r)]["e.%s.new" % kind] - F[("null", r)]["e.%s.old" % kind] for r in rs])), "диагностика"))
        for s in SCENS:
            for k in sorted(k for k in F[(s, 0)] if k.startswith(("tf.", "chg.", "gam_c.", "gam_p.", "lam_")) and k.endswith("." + kind)):
                rows.append(("N4.%s.%s" % (s, k), float(np.mean([F[(s, r)][k] for r in rs])), "диагностика"))
    return rows


def rep_rows(res: dict) -> list:
    return [("S.%s.r%d.%s" % (res["scen"], res["r"], k), v, "диагностика") for k, v in res["f"].items()]


def run(tasks: list) -> tuple:
    import multiprocessing as mp
    t0, out = time.time(), []
    with mp.get_context("spawn").Pool(2) as pool:
        for o in pool.imap_unordered(one, tasks):
            out.append(o)
            print("%s r=%d: %.0f с, всего %.0f с" % (o["scen"], o["r"], o["wall"], time.time() - t0), flush=True)
    return sorted(out, key=lambda o: (SCENS.index(o["scen"]), o["r"])), time.time() - t0


def flat_of(rows: list) -> dict:
    F: dict = {}
    for key, v, _ in rows:
        p = key.split(".", 3)
        if p[0] == "S" and len(p) == 4:
            F.setdefault((p[1], int(p[2][1:])), {})[p[3]] = v
    return F


def write() -> dict:
    from models_v2.s18 import r_reg as RR
    res, sec = run([(s, r) for s in SCENS for r in range(NREP)])
    bad = [b for o in res for b in o["bad"]]
    if bad:
        raise SystemExit("Н.1 не выполнено (ошибка кода, разбор до причины; ничего не записано): %s" % bad[:5])
    rows = [x for o in res for x in rep_rows(o)]
    F = flat_of(rows)
    der = derive(F)
    rows = der + rows
    raw = RR.CKPT.read_text(encoding="utf-8")       # все отказы — до любой записи (№ 174)
    if RR._dump(json.loads(raw)) != raw:
        raise SystemExit("CHECKPOINT.json: формат не совпадает с indent 1 / sorted keys")
    pd.DataFrame([(k, repr(float(v)), s) for k, v, s in rows], columns=["key", "value", "status"]).to_csv(CSV, index=False, lineterminator="\n")
    v = {k: x for k, x, _ in der}
    cp = json.loads(raw)       # слияние по свежему содержимому: один ключ
    cp[KEY] = dict(n1_ok=not bad, n1_problems=bad[:20], n1_months=int(v["N1.months"]), n1_ties=int(v["N1.ties"]), n1_changed=int(v["N1.changed"]),
                   n2=dict(d_bar=v["N2.d_bar"], lo=v["N2.lo"], hi=v["N2.hi"], sd=v["N2.sd"], passed=bool(v["N2.pass"])), sd_hat=v["N3.sd_hat"], R=int(v["N3.R"]),
                   flag_high_spread=bool(v["N3.flag_high_spread"]), seeds=[20261114, 270, 1], reps=NREP, csv_sha256=hashlib.sha256(CSV.read_bytes()).hexdigest(),
                   spec_sha256=hashlib.sha256(SPEC.read_bytes()).hexdigest(), written_at=RR.now_text(), wall_sec=sec)
    tmp = RR.CKPT.with_suffix(".json.tmp")
    tmp.write_text(RR._dump(cp), encoding="utf-8")
    tmp.replace(RR.CKPT)
    return cp[KEY]


def main(argv=None) -> int:
    from models_v2.s18 import al_tune_chk as chk
    a = list(sys.argv[1:] if argv is None else argv)
    if a == ["--write"]:
        print("S.AL.TUNE:", write())
        return 0
    cmds = {"--check": chk.check_all, "--check-rules": chk.check_rules, "--check-iso": chk.check_iso}
    if len(a) == 1 and a[0] in cmds:
        return chk.run(cmds[a[0]], a[0])
    print("usage: python3 -W ignore -m models_v2.s18.al_tune --write | --check | --check-rules | --check-iso")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
