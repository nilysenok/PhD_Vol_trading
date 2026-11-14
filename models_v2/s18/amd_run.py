"""AMD-3 (Ж-269 п. 2; `docs/otchety/harj_struct/AMD_PLAN.md`, разд. 3–4, 7.1, 8): счёт лестницы на синтетике К2 — задачи (ступень × сценарий × ряд × r).
Статус: DIAGNOSTIC. Реестр отбора и CHECKPOINT не затрагиваются; реальная RV t⁺ не читается (сторож `amd_guard`).
Публичное API:
- `KEY` — sha256[:16] кода (amd_guard, amd_world, amd_walk, amd_run, r_loss, r_walk); части `OUT/parts/<KEY>/` (по задаче, переиспользуются при том же ключе);
- `lam_fix_of(rows) -> float`: мода λ* (по активным месяцам) ступени L3, «память», ряд AM, все повторы; ничья — больший λ; нулевая мода — отказ (разд. 3.3);
- `write(ext=None)`: фаза 1 — L3, D-tie, L0, L1, D-m; λ_fix; фаза 2 — L2, P1, D-l1, D-l2 при `steps(λ_fix)`; 2 процесса; `OUT/reps.parquet`
  (строка = задача: Q_fr, Q_x1, Q_F, Q_f0, Q_or, gam_c_med, gam_p_med, theta_last (json), lam_star (json, по месяцам), adm, sec, lam_fix, code_key);
- D-ext: `--write-ext STEP_A STEP_B` — те же две ступени на r = 8…31, `OUT/reps_ext.parquet`, пометка «диагностика точности, вывода о допуске нет».
Запуск: `python3 -W ignore -m models_v2.s18.amd_run --write | --check | --write-ext A B` (`--check` только читает)."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
from models_v2.s18 import amd_guard as G

G.install()     # первой строкой входа, до любого чтения parquet

import hashlib
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import amd_walk as AK
from models_v2.s18 import amd_world as AW
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW

torch.set_num_threads(1)
ROOT = AW.ROOT
OUT = ROOT / "data/regen/harj_struct/AMD"
SCENS, REPS, EXT_REPS = ("mem", "null"), range(8), range(8, 32)
PH1, PH2 = ("L3", "D-tie", "L0", "L1", "D-m"), ("L2", "P1", "D-l1", "D-l2")
ORDER = list(AK.STEPS)
NOTE_EXT = "диагностика точности, вывода о допуске нет"
CODE = ("amd_guard", "amd_world", "amd_walk", "amd_run", "r_loss", "r_walk")
KEY = hashlib.sha256(b"".join((Path(__file__).parent / (n + ".py")).read_bytes() for n in CODE)).hexdigest()[:16]
CHECKS = ("docs/otchety/harj_x1/CHECKPOINT.json", "docs/otchety/harj_x1/ALL_TRIALS.csv")


def lam_fix_of(rows) -> float:
    """Мода λ* по активным месяцам L3 / «память» / AM; ничья — больший λ (разд. 3.3)."""
    cnt: dict = {}
    for r in rows:
        if (r["step"], r["scen"], r["kind"]) == ("L3", "mem", "AM"):
            for lam in json.loads(r["lam_star"]):
                cnt[lam] = cnt.get(lam, 0) + 1
    if not cnt:
        raise SystemExit("amd_run: нет строк L3/mem/AM для λ_fix")
    top = max(cnt.values())
    lam = max(k for k, v in cnt.items() if v == top)
    if lam <= 0.0:
        raise SystemExit("amd_run: мода λ* = 0 (θ = 0) — λ_fix не определён правилом, стоп")
    return float(lam)


def _oracle(scen: str, y, w) -> tuple:
    a = w["act"]
    lnfs = w["lnf0"] + (w["pi"] * AW.lnM("AM", AW.AS.theta_mem(AW.K_MEM)) if scen == "mem" else 0.0)
    return float(RL.ell(y[a], w["lnf0"][a]).mean()), float(RL.ell(y[a], lnfs[a]).mean())


def one_step(step: str, table: dict, scen: str, kind: str, r: int, c, y, w) -> dict:
    t0 = time.time()
    df = AK.walk_step(step, c, table=table)
    m = df["active"].to_numpy()
    q = {k: float(RL.ell(y[m], np.log(df[k].to_numpy())[m]).mean()) for k in ("F_fr", "X1_R", "F")}
    gc = [k for k in df.columns if k.startswith(("gam_", "th_"))]
    mo = df[m].groupby("refit_R")[["lam"] + gc].first()
    q0, qo = _oracle(scen, y, w)
    mode, lam, rule = table[step]
    return dict(step=step, scen=scen, kind=kind, r=r, mode=mode, lam=lam, rule=rule, Q_fr=q["F_fr"], Q_x1=q["X1_R"], Q_F=q["F"], Q_f0=q0, Q_or=qo,
                gam_c_med=float(mo["gam_c"].median()), gam_p_med=float(mo["gam_p"].median()), theta_last=json.dumps(mo.iloc[-1][gc].to_dict()),
                lam_star=json.dumps([float(v) for v in mo["lam"]]), adm=float((mo[gc].abs().sum(axis=1) > 0).mean()), sec=time.time() - t0)


def job(a) -> tuple:
    steps, table, scen, kind, r = a
    w = AW.world()
    y = AW.y_of(scen, r)
    c = AW.ctx(kind, y)
    rows = [one_step(s, table, scen, kind, r, c, y, w) for s in steps]
    return rows, bool(G.leaked())


def _part(sub: str, row: dict) -> Path:
    return OUT / "parts" / KEY / sub / ("%s__%s_%s_%d.json" % (row["step"], row["scen"], row["kind"], row["r"]))


def _load(sub: str, s: str, scen: str, kind: str, r: int, ent: tuple):
    p = _part(sub, dict(step=s, scen=scen, kind=kind, r=r))
    if not p.exists():
        return None
    row = json.loads(p.read_text(encoding="utf-8"))
    return row if (row["mode"], row["rule"]) == (ent[0], ent[2]) and (ent[2] != "fixed" or row["lam"] == ent[1]) else None


def run_phase(steps, table, reps, sub: str) -> list:
    todo, rows = [], []
    for scen in SCENS:
        for kind in AW.KINDS:
            for r in reps:
                need = [s for s in steps if _load(sub, s, scen, kind, r, table[s]) is None]
                if need:
                    todo.append((need, table, scen, kind, r))
    t0 = time.time()
    if todo:
        with mp.get_context("spawn").Pool(2) as pool:
            for out, leak in pool.imap_unordered(job, todo):
                if leak:
                    raise SystemExit("amd_run: READ_LOG с rv — стоп")
                for row in out:
                    p = _part(sub, row)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(json.dumps(row), encoding="utf-8")
                print("%s %s r=%d: %s; всего %.0f с" % (out[0]["scen"], out[0]["kind"], out[0]["r"], {o["step"]: round(o["sec"], 1) for o in out}, time.time() - t0), flush=True)
    return [_load(sub, s, scen, kind, r, table[s]) for s in steps for scen in SCENS for kind in AW.KINDS for r in reps]


def _save(rows: list, lam_fix: float, name: str, note: str = "") -> pd.DataFrame:
    df = pd.DataFrame(rows).assign(lam_fix=lam_fix, code_key=KEY, note=note)
    df["_o"] = df["step"].map({s: i for i, s in enumerate(ORDER)})
    df = df.sort_values(["_o", "scen", "kind", "r"]).drop(columns="_o").reset_index(drop=True)
    tmp = OUT / (name + ".tmp")
    df.to_parquet(tmp)
    tmp.replace(OUT / name)
    return df


def write() -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    r1 = run_phase(PH1, AK.STEPS, REPS, "main")
    lam_fix = lam_fix_of(r1)
    table = AK.steps(lam_fix)
    for r in r1:        # поле λ у L3 и D-tie не используется проходом; в таблице — λ_fix ступени (разд. 3.1)
        r["lam"] = table[r["step"]][1]
    print("λ_fix = %g (мода λ* L3 / «память» / AM)" % lam_fix, flush=True)
    r2 = run_phase(PH2, table, REPS, "main")
    return _save(r1 + r2, lam_fix, "reps.parquet")


def write_ext(a: str, b: str) -> pd.DataFrame:
    lam_fix = float(pd.read_parquet(OUT / "reps.parquet", columns=["lam_fix"])["lam_fix"].iloc[0])
    table = AK.steps(lam_fix)
    if a == b or a not in table or b not in table:
        raise SystemExit("amd_run: ступени %r, %r не из %s" % (a, b, list(table)))
    print("D-ext (%s): %s; %s, r = 8…31" % (NOTE_EXT, a, b), flush=True)
    return _save(run_phase((a, b), table, EXT_REPS, "ext"), lam_fix, "reps_ext.parquet", NOTE_EXT)


def check() -> list:
    bad, p = [], OUT / "reps.parquet"
    before = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in CHECKS}
    if not p.exists():
        return ["нет reps.parquet"]
    df = pd.read_parquet(p)
    want = {(s, sc, k, r) for s in AK.STEPS for sc in SCENS for k in AW.KINDS for r in REPS}
    got = list(zip(df["step"], df["scen"], df["kind"], df["r"]))
    if len(got) != 288 or set(got) != want:
        bad.append("состав строк: %d, ожидалось 288 = 9 × 32 (%d различных, не хватает %d)" % (len(got), len(set(got)), len(want - set(got))))
    if set(df["code_key"]) != {KEY}:
        bad.append("ключ кода %s ≠ %s" % (sorted(set(df["code_key"])), KEY))
    if not bad:
        lam_fix = lam_fix_of(df.to_dict("records"))
        if set(df["lam_fix"]) != {lam_fix}:
            bad.append("λ_fix в файле %s ≠ моде L3 %g" % (sorted(set(df["lam_fix"])), lam_fix))
        for s, (mode, lam, rule) in AK.steps(lam_fix).items():
            d = df[df["step"] == s]
            if (set(d["mode"]), set(d["lam"]), set(d["rule"])) != ({mode}, {lam}, {rule}):
                bad.append("ступень %s ≠ объявленной (%s, %g, %s)" % (s, mode, lam, rule))
        if not np.isfinite(df[["Q_fr", "Q_x1", "Q_F", "Q_f0", "Q_or", "gam_c_med", "gam_p_med", "adm"]].to_numpy(float)).all():
            bad.append("не конечные значения")
    if G.leaked():
        bad.append("READ_LOG с rv: %s" % G.leaked())
    if before != {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in CHECKS}:
        bad.append("CHECKPOINT/ALL_TRIALS изменились")
    return bad


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    if a == ["--write"]:
        df = write()
        print("--write: %d строк, ключ %s" % (len(df), KEY))
        return 0
    if len(a) == 3 and a[0] == "--write-ext":
        print("--write-ext: %d строк" % len(write_ext(a[1], a[2])))
        return 0
    if a != ["--check"]:
        print("usage: python3 -W ignore -m models_v2.s18.amd_run --write | --check | --write-ext STEP_A STEP_B")
        return 2
    bad = check()
    print("--check: %s" % ("ok" if not bad else "FAIL " + "; ".join(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
