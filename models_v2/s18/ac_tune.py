"""S-AC (Ж-271/Ж-272; `docs/otchety/harj_struct/S_AC_SPEC.md`, разд. 5.7), лист AC-TUNE: настроечный набор сидов [20261114, 271, 1, r], r = 0…15.
Статус: DEVELOPMENT. Сценарии S-mem′, S-int′, S-null′; ряды AM, AMT; уровни А и Б; обе процедуры одним проходом `al_rule.walk2` над `ac_world.ctx` (боевой путь, № 182 в).
Истины — `ac_or.world` (кэш AC-OR `AC/tune/<scen>_r<r>.npz`, побитная неподвижная точка проверяется всегда). Реальная RV t⁺ не читается (сторож `amd_guard`); проверочный набор не вызывается.
Н.1 (технический): `al_tune.n1_check` без правок во всех проходах. Н.3 (правило): ŝd = max(sd share_new(AM; F_Б) на S-mem′ и S-int′, ddof = 1), знаменатель ḡ_full из `S.AC.OR`;
R — `al_tune.pick_R` (наименьшее из {16; 32; 64; 96} с 1,645·ŝd/√R ≤ 0,075; нет — 96 и флаг). Н.4 — диагностика (share на А со знаменателем ḡ_A и на Б).
Запуск: `python3 -W ignore -m models_v2.s18.ac_tune --write | --check` (проверки — `ac_tune_chk.py`, только чтение); `--write` — 2 процесса."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
from models_v2.s18 import amd_guard as G

G.install()     # первой строкой входа, до любого чтения parquet

import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd

from models_v2.s18 import ac_or as AO
from models_v2.s18 import ac_world as AC
from models_v2.s18 import al_rule as AR
from models_v2.s18 import al_tune as AT

ROOT = AC.ROOT
CSV, SPEC = ROOT / "docs/otchety/harj_struct/S_AC_TUNE.csv", ROOT / "docs/otchety/harj_struct/S_AC_SPEC.md"
KEY, NREP, SCENS, KINDS, PROCS, LEVELS = "S.AC.TUNE", 16, ("mem", "int", "null"), ("AM", "AMT"), ("old", "new"), ("A", "B")
SEEDS = [20261114, 271, 1]
pick_R = AT.pick_R


def denoms(cp: dict) -> dict:
    """Знаменатели из `S.AC.OR` (verdict «годен», без замен сценариев, 16 повторов, сиды настроечного набора): {(сценарий, уровень): ḡ}."""
    o = cp.get("S.AC.OR")
    if not o or o.get("verdict") != "годен" or o.get("reps") != NREP or o.get("seeds") != SEEDS:
        raise SystemExit("S.AC.OR: нет ключа, verdict ≠ «годен», reps ≠ 16 или сиды ≠ настроечным")
    if o["attempts"].get("mem") != ["mem"] or o["attempts"].get("int") != ["int"]:
        raise SystemExit("S.AC.OR: сценарии заменены (5.3) — AC-TUNE объявлен на S-mem′, S-int′ без замены")
    return {(s, lv): float(o["g_full" if lv == "B" else "g_A"][s]) for s in ("mem", "int") for lv in LEVELS}


def one(args: tuple) -> dict:
    """Один повтор (сценарий, r): оба уровня, оба ряда, обе процедуры; плоский словарь чисел. Единственный источник шума — кэш/генерация `ac_or.world`."""
    scen, r = args
    t0, g, f, bad = time.time(), AO.world(scen, r), {}, []
    f["n1m"] = f["n1t"] = f["n1c"] = 0.0
    for lv in LEVELS:
        for kind in KINDS:
            res = AR.walk2(AC.ctx(kind, lv, g))
            b, nm, nt, nc = AT.n1_check(res["old"], res["new"])
            bad += ["%s %s %s r=%d: Н.1 %s" % (scen, lv, kind, r, s) for s in b]
            f["n1m"], f["n1t"], f["n1c"] = f["n1m"] + nm, f["n1t"] + nt, f["n1c"] + nc
            mo = res["new"][res["new"]["active"].to_numpy(bool)].groupby("refit_R").first()
            tag = "%s.%s" % (lv, kind)
            f["tf." + tag], f["chg." + tag] = float(mo["tie"].mean()), nc / nm
            for lam in (0.0,) + tuple(AT.RW.LAMS):
                f["lam_%g.%s" % (lam, tag)] = float((mo["lam"] == lam).mean())
            for gm in ("gam_c", "gam_p"):
                f["%s.%s" % (gm, tag)] = float(mo[gm].mean())
            for proc in PROCS:
                df = res[proc]
                f["e.%s.%s" % (tag, proc)] = AC.e_of(g["F"], df["F"].to_numpy(float))
                f["efr.%s.%s" % (tag, proc)] = AC.e_of(g["F"], df["F_fr"].to_numpy(float))
    return dict(scen=scen, r=r, f=f, bad=bad, bad_calls=len([c for c in AC.CALLS if c[0] != "tune"]), leaked=len(G.leaked()), wall=time.time() - t0)


def share(F: dict, gd: dict, scen: str, r: int, proc: str, lv: str = "B", m: str = "e") -> float:
    f = F[(scen, r)]
    return (f["%s.%s.AMT.%s" % (m, lv, proc)] - f["%s.%s.AM.%s" % (m, lv, proc)]) / gd[(scen, lv)]


def derive(F: dict, gd: dict, nrep: int = NREP) -> list:
    """Н.1, Н.3, Н.4 из плоских чисел повторов; строки (key, value, status). Всё выводится кодом по объявленным правилам."""
    rs, rows = range(nrep), []
    n1m, n1t, n1c = (sum(F[(s, r)]["n1" + k] for s in SCENS for r in rs) for k in "mtc")
    rows += [("N1.months", n1m, "технический"), ("N1.ties", n1t, "технический"), ("N1.changed", n1c, "технический")]
    sds = {s: float(np.std([share(F, gd, s, r, "new") for r in rs], ddof=1)) for s in ("mem", "int")}
    sh = max(sds.values())
    R, flag = pick_R(sh)
    rows += [("N3.sd_mem", sds["mem"], "правило"), ("N3.sd_int", sds["int"], "правило"), ("N3.sd_hat", sh, "правило"), ("N3.R", float(R), "правило"), ("N3.flag_high_spread", float(flag), "правило")]
    for s in ("mem", "int"):
        for lv in LEVELS:
            for proc in PROCS:
                for m, tag in (("e", "share_F"), ("efr", "share_Ffr")):
                    rows.append(("N4.%s.%s.%s.%s" % (s, lv, proc, tag), float(np.mean([share(F, gd, s, r, proc, lv, m) for r in rs])), "диагностика"))
    for lv in LEVELS:
        for kind in KINDS:
            rows.append(("N4.null.%s.cost_e_new_minus_old.%s" % (lv, kind), float(np.mean([F[("null", r)]["e.%s.%s.new" % (lv, kind)] - F[("null", r)]["e.%s.%s.old" % (lv, kind)] for r in rs])), "диагностика"))
            for s in SCENS:
                for k in sorted(k for k in F[(s, 0)] if k.startswith(("tf.", "chg.", "gam_c.", "gam_p.", "lam_")) and k.endswith(".%s.%s" % (lv, kind))):
                    rows.append(("N4.%s.%s" % (s, k), float(np.mean([F[(s, r)][k] for r in rs])), "диагностика"))
    return rows


def rep_rows(res: dict) -> list:
    return [("S.%s.r%d.%s" % (res["scen"], res["r"], k), v, "диагностика") for k, v in res["f"].items()]


def flat_of(rows: list) -> dict:
    F: dict = {}
    for key, v, _ in rows:
        p = key.split(".", 3)
        if p[0] == "S" and len(p) == 4:
            F.setdefault((p[1], int(p[2][1:])), {})[p[3]] = v
    return F


def run(tasks: list) -> tuple:
    import multiprocessing as mp
    t0, out = time.time(), []
    with mp.get_context("spawn").Pool(2) as pool:
        for o in pool.imap_unordered(one, tasks):
            out.append(o)
            print("%s r=%d: %.0f с, всего %.0f с" % (o["scen"], o["r"], o["wall"], time.time() - t0), flush=True)
    return sorted(out, key=lambda o: (SCENS.index(o["scen"]), o["r"])), time.time() - t0


def _refuse(cp: dict) -> None:
    """Запись — один раз: `S.AC.TUNE` или `S.AC.SYN` уже в CHECKPOINT — отказ до любой записи (R фиксируется до проверочного набора)."""
    for k in (KEY, "S.AC.SYN"):
        if k in cp:
            raise SystemExit("ключ %s уже в CHECKPOINT: настройка записывается один раз; ничего не записано" % k)


def write() -> dict:
    from models_v2.s18 import r_reg as RR
    raw = RR.CKPT.read_text(encoding="utf-8")        # все отказы — до любой записи (№ 174, 186)
    if RR._dump(json.loads(raw)) != raw:
        raise SystemExit("CHECKPOINT.json: формат не совпадает с indent 1 / sorted keys")
    _refuse(json.loads(raw))
    gd = denoms(json.loads(raw))
    res, sec = run([(s, r) for s in SCENS for r in range(NREP)])
    bad = [b for o in res for b in o["bad"]] + ["проверочный набор или реальная RV: bad_calls=%d leaked=%d" % (o["bad_calls"], o["leaked"]) for o in res if o["bad_calls"] or o["leaked"]]
    if bad:
        raise SystemExit("Н.1 или изоляция не выполнены (ошибка кода, разбор до причины; ничего не записано): %s" % bad[:5])
    rows = [x for o in res for x in rep_rows(o)]
    der = derive(flat_of(rows), gd)
    rows = der + rows
    _refuse(json.loads(RR.CKPT.read_text(encoding="utf-8")))
    if json.loads(RR.CKPT.read_text(encoding="utf-8")) != json.loads(raw):
        raise SystemExit("CHECKPOINT.json изменился во время счёта — ничего не записано")
    pd.DataFrame([(k, repr(float(v)), s) for k, v, s in rows], columns=["key", "value", "status"]).to_csv(CSV, index=False, lineterminator="\n")
    v = {k: x for k, x, _ in der}
    cp = json.loads(raw)       # слияние по свежему содержимому: один ключ, прочие побитно те же
    cp[KEY] = dict(n1_ok=True, n1_months=int(v["N1.months"]), n1_ties=int(v["N1.ties"]), n1_changed=int(v["N1.changed"]), sd_hat=v["N3.sd_hat"], sd_mem=v["N3.sd_mem"], sd_int=v["N3.sd_int"],
                   R=int(v["N3.R"]), flag_high_spread=bool(v["N3.flag_high_spread"]), g_full={s: gd[(s, "B")] for s in ("mem", "int")}, g_A={s: gd[(s, "A")] for s in ("mem", "int")},
                   rule=dict(z=AT.Z, thr=AT.THR, grid=list(AT.GRID), ddof=1), seeds=SEEDS, reps=NREP, csv_sha256=hashlib.sha256(CSV.read_bytes()).hexdigest(),
                   spec_sha256=hashlib.sha256(SPEC.read_bytes()).hexdigest(), written_at=RR.now_text(), wall_sec=sec)
    tmp = RR.CKPT.with_suffix(".json.tmp")
    tmp.write_text(RR._dump(cp), encoding="utf-8")
    tmp.replace(RR.CKPT)
    return cp[KEY]


def main(argv=None) -> int:
    from models_v2.s18 import ac_tune_chk as chk
    a = list(sys.argv[1:] if argv is None else argv)
    if a == ["--write"]:
        print("S.AC.TUNE:", write())
        return 0
    if a == ["--check"]:
        return chk.run(chk.check_all, "--check")
    print("usage: python3 -W ignore -m models_v2.s18.ac_tune --write | --check")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
