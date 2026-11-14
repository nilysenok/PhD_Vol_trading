"""S-AC, лист AC-OR: таблица `S_AC_OR.csv`, ключ `S.AC.OR`, запись и проверки O.G1 / O.G2 (`GATES_AC.md`). `--check`, `--check-pre` только читают (хэш выходов до и после).
Запуск: `python3 -W ignore -m models_v2.s18.ac_or --write | --check | --check-pre` (запись — один раз; `S.AC.OR` или `S.AC.SYN` уже в CHECKPOINT — отказ, ḡ_full не пересчитывается)."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
from models_v2.s18 import amd_guard as G

G.install()

import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd

from models_v2.s18 import ac_or as O
from models_v2.s18 import ac_world as AC

CSV, SPEC = O.ROOT / "docs/otchety/harj_struct/S_AC_OR.csv", O.ROOT / "docs/otchety/harj_struct/S_AC_SPEC.md"
KEY = "S.AC.OR"
NOTE = "мера e = r − ln r − 1, r = F*/F (ac_world.e_of); отступление AC-CORE от r_loss.ell (расхождение 1e-17), единообразно во всех листах AC"


def _sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows_of(R: dict) -> list:  # xtask: длинная — плоский перечень строк таблицы по ролям, без ветвлений
    rows = [("meta.e_measure", NOTE, "отступление AC-CORE"), ("meta.seeds", "%s r=0..%d" % (list(AC.SEEDS["tune"]), O.NREP - 1), "настроечный набор"), ("verdict", R["verdict"], "правило 5.3/5.6")]
    for role in O.ROLES:
        name = R["fin"].get(role, role)
        o = R["res"][name]
        p, g, nm = O.precheck(o["g"]), o["g"], o["cand_names"]
        eb = {k: float(np.mean(o["eb"][i])) for i, k in enumerate(nm)}
        pre = "S.%s." % role
        rows += [(pre + "name", name, "сценарий"), (pre + "replaced", repr(R["ks"].get(role) is not None), "замена 5.3")]
        rows += [(pre + "theta_star.%d" % i, repr(float(v)), "сценарий") for i, v in enumerate(o["th_star"])]
        rows += [(pre + "theta_or.%d" % i, repr(float(v)), "О.1 правило") for i, v in enumerate(o["theta_or"])]
        rows += [(pre + "theta_or.source", o["sel"], "О.1 правило"), (pre + "o1.converged", repr(o["converged"]), "О.1 правило"), (pre + "o1.drop_pct_gfull", repr(100 * float(o["drop"]) / p["mean"]), "О.1 правило")]
        rows += [(pre + "o2.g_full", repr(p["mean"]), "О.2 условие годности"), (pre + "o2.sd", repr(p["sd"]), "О.2 условие годности"), (pre + "o2.lo90", repr(p["lo"]), "О.2 условие годности"), (pre + "o2.ok", repr(p["ok"]), "О.2 условие годности")]
        rows += [(pre + "g_r%d" % r, repr(float(v)), "О.2 условие годности") for r, v in enumerate(g)]
        rows += [(pre + "o3.e_theta_star", repr(eb["theta_star"]), "диагностика"), (pre + "o3.e_zero", repr(eb["zero"]), "диагностика"), (pre + "o3.g_A", repr(float(np.mean(o["ea_A"]))), "диагностика")]
        rows += [(pre + "o3.theta_A.%d" % i, repr(float(v)), "диагностика") for i, v in enumerate(o["cand_th"][nm.index("theta_A")])]
        rows += [(pre + "o3.theta_NM.%d" % i, repr(float(v)), "диагностика") for i, v in enumerate(o["cand_th"][nm.index("theta_NM")])]
        rows += [(pre + "o3.loc.%d.%s" % (i // 2, "plus" if i % 2 == 0 else "minus"), repr(float(v)), "диагностика") for i, v in enumerate(o["loc"])]
        rows += [(pre + "o3.nfev_nm1", repr(int(o["nfev"][0])), "диагностика"), (pre + "o3.nfev_nm2", repr(int(o["nfev"][1])), "диагностика")]
    for name, o in sorted(R["res"].items()):
        p = O.precheck(o["g"])
        rows += [("attempt.%s.%s" % (name, k), repr(v), "попытка") for k, v in (("g_full", p["mean"]), ("lo90", p["lo"]), ("ok", p["ok"]), ("converged", o["converged"]))]
    return rows


def ckpt_of(R: dict, csv_sha: str, sec: float) -> dict:
    from models_v2.s18 import r_reg as RR
    f = {r: R["res"][R["fin"].get(r, r)] for r in O.ROLES}
    pc = {r: O.precheck(f[r]["g"]) for r in O.ROLES}
    return dict(verdict=R["verdict"], seeds=list(AC.SEEDS["tune"]), reps=O.NREP, csv_sha256=csv_sha, spec_sha256=_sha(SPEC), written_at=RR.now_text(), wall_sec=sec,
                scen={r: dict(name=R["fin"].get(r, r), theta=[float(v) for v in f[r]["th_star"]], noise=f[r]["noise"], replaced=R["ks"].get(r) is not None, k=R["ks"].get(r)) for r in O.ROLES},
                theta_or={r: [float(v) for v in f[r]["theta_or"]] for r in O.ROLES}, g_full={r: pc[r]["mean"] for r in O.ROLES}, g_full_lo90={r: pc[r]["lo"] for r in O.ROLES},
                g_A={r: float(np.mean(f[r]["ea_A"])) for r in O.ROLES}, o1={r: dict(converged=f[r]["converged"], source=f[r]["sel"], drop_pct_gfull=100 * float(f[r]["drop"]) / pc[r]["mean"]) for r in O.ROLES},
                o2={r: pc[r]["ok"] for r in O.ROLES}, attempts=R["att"], e_measure=NOTE)


def _pool_runner(pool):
    def run(tasks: list) -> dict:
        out = {}
        for o in pool.imap_unordered(O.theta_or, tasks):
            out[o["name"]] = o
            print("%s: θ_or %s, ḡ_full %.6f, сошёлся %s, %.0f с" % (o["name"], np.round(o["theta_or"], 3).tolist(), o["g"].mean(), o["converged"], o["wall"]), flush=True)
        return out
    return run


def _refuse_before() -> dict:
    from models_v2.s18 import r_reg as RR
    raw = RR.CKPT.read_text(encoding="utf-8")
    if RR._dump(json.loads(raw)) != raw:
        raise SystemExit("CHECKPOINT.json: формат не совпадает с indent 1 / sorted keys")
    cp = json.loads(raw)
    for k in (KEY, "S.AC.SYN"):
        if k in cp:
            raise SystemExit("ключ %s уже в CHECKPOINT: ḡ_full и θ_T^or фиксируются один раз до проверочного набора (AC-M14); ничего не записано" % k)
    return cp


def write() -> dict:
    import multiprocessing as mp
    from models_v2.s18 import r_reg as RR
    _refuse_before()
    t0 = time.time()
    with mp.get_context("spawn").Pool(2) as pool:
        R = O.orchestrate(_pool_runner(pool))
    bad = [(n, o["bad_calls"], o["leaked"]) for n, o in R["res"].items() if o["bad_calls"] or o["leaked"]]
    if bad or [c for c in AC.CALLS if c[0] != "tune"] or G.leaked():
        raise SystemExit("вызовов шума вне настроечного набора или чтений rv: %s (ничего не записано)" % bad)
    rows = rows_of(R)
    cp = _refuse_before()                    # все отказы — до любой записи (№ 174); слияние по свежему содержимому
    others = dict(cp)
    pd.DataFrame(rows, columns=["key", "value", "status"]).to_csv(CSV, index=False, lineterminator="\n")
    cp[KEY] = ckpt_of(R, _sha(CSV), time.time() - t0)
    tmp = RR.CKPT.with_suffix(".json.tmp")
    tmp.write_text(RR._dump(cp), encoding="utf-8")
    tmp.replace(RR.CKPT)
    back = json.loads(RR.CKPT.read_text(encoding="utf-8"))
    if {k: v for k, v in back.items() if k != KEY} != others:
        raise SystemExit("прочие ключи CHECKPOINT изменились — ошибка записи")
    return back[KEY]


def _replay() -> dict:
    return O.orchestrate(lambda tasks: {t[0]: O.load_or(t[0]) for t in tasks})


def _snap() -> str:
    from models_v2.s18 import r_reg as RR
    h = hashlib.sha256()
    for p in [CSV, RR.CKPT] + sorted(O.OR_DIR.glob("*.npz")):
        h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()


def check_pre(R=None, cp=None) -> list:
    """O.G2: предпроверка и правило замены по сохранённым g (без счёта миров): ключ и CSV совпадают с пересчётом по `AC/tune/or_*.npz`."""
    from models_v2.s18 import r_reg as RR
    cp = json.loads(RR.CKPT.read_text(encoding="utf-8"))[KEY] if cp is None else cp
    R = _replay() if R is None else R
    bad = []
    if cp["verdict"] != R["verdict"]:
        bad.append("verdict %s ≠ %s" % (cp["verdict"], R["verdict"]))
    for r in O.ROLES:
        if cp["scen"][r]["name"] != R["fin"].get(r, r):
            bad.append("scen %s: %s ≠ %s" % (r, cp["scen"][r]["name"], R["fin"].get(r, r)))
        if r in ("mem", "int") and r in R["fin"]:
            bad += ["%s: попытка %s годна, но взята более поздняя" % (r, n) for n in R["att"][r][:-1] if O.good(R["res"][n])]
        if cp["o2"][r] != O.precheck(R["res"][R["fin"].get(r, r)]["g"])["ok"]:
            bad.append("o2 %s не сходится" % r)
    for n, o in R["res"].items():
        if o["name"] != n or o["bad_calls"] or o["leaked"]:
            bad.append("результат %s: имя / вызовы шума / чтения rv" % n)
    if _sha(CSV) != cp["csv_sha256"] or CSV.read_text(encoding="utf-8") != pd.DataFrame(rows_of(R), columns=["key", "value", "status"]).to_csv(index=False, lineterminator="\n"):
        bad.append("S_AC_OR.csv не совпадает с ключом или пересчётом")
    return bad


def check_g1(R: dict) -> list:
    """O.G1: из кэша миров (побитная неподвижная точка проверяется в `world`) воспроизводятся ē_Б всех кандидатов, g, выбор θ_T^or; локальная проверка."""
    bad = []
    for r in O.ROLES:
        o = R["res"][R["fin"].get(r, r)]
        for rr in range(O.NREP):
            if not (O.OR_DIR / ("%s_r%d.npz" % (o["name"], rr))).exists():
                return ["нет кэша мира %s r=%d (проверка не пишет)" % (o["name"], rr)]
        AC.SCEN[o["name"]] = (tuple(float(v) for v in o["th_star"]), o["noise"])
        W = [O.world(o["name"], rr) for rr in range(O.NREP)]
        for i, k in enumerate(o["cand_names"]):
            if O.e_b(W, o["cand_th"][i]) != o["eb"][i].tolist():
                bad.append("%s: ē_Б(%s) не воспроизведён побитно" % (o["name"], k))
        means = [float(np.mean(e)) for e in o["eb"]]
        if o["sel"] != o["cand_names"][int(np.argmin(means))] or o["g"].tolist() != o["eb"][int(np.argmin(means))].tolist():
            bad.append("%s: θ_T^or не минимум ē_Б" % o["name"])
        if o["converged"] != bool(o["drop"] <= O.DROP * o["g"].mean()):
            bad.append("%s: флаг сходимости" % o["name"])
        if o["converged"] and min(o["loc"]) < o["g"].mean() - O.DROP * o["g"].mean():
            bad.append("%s: сосед ±0,05 снижает ē_Б больше 1 %%" % o["name"])
    return bad


def check() -> int:
    from models_v2.s18 import r_reg as RR
    s0 = _snap()
    cp = json.loads(RR.CKPT.read_text(encoding="utf-8"))[KEY]
    R = _replay()
    bad = check_pre(R, cp) + check_g1(R)
    if [c for c in AC.CALLS if c[0] != "tune"] or G.leaked():
        bad.append("вызов шума вне настроечного набора или чтение rv")
    if _snap() != s0:
        bad.append("--check изменил выходы")
    print("O.G1:", "OK" if not bad else bad, "| spec sha %s" % ("совпадает" if _sha(SPEC) == cp["spec_sha256"] else "изменена после записи (справочно)"))
    return 1 if bad else 0


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    if a == ["--write"]:
        return print(KEY, write()) or 0
    if a == ["--check"]:
        return check()
    if a == ["--check-pre"]:
        s0, bad = _snap(), check_pre()
        bad += ["--check-pre изменил выходы"] if _snap() != s0 else []
        print("O.G2:", "OK" if not bad else bad)
        return 1 if bad else 0
    print("usage: python3 -W ignore -m models_v2.s18.ac_or --write | --check | --check-pre")
    return 2


if __name__ == "__main__":
    raise SystemExit(O.main(sys.argv[1:]))
