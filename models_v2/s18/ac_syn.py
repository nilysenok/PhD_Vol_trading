"""S-AC (Ж-271/Ж-272; `docs/otchety/harj_struct/S_AC_SPEC.md` разд. 5.8, 7; `S_AC_SPEC_ADD.md` разд. 2), лист AC-SYN: допуск на ПРОВЕРОЧНОМ наборе [20261114, 271, 2, r], r = 0…R − 1, R = `S.AC.TUNE.R`.
Статус: DEVELOPMENT. Ряды: S-mem′, S-int′ — AM, AMT, AMP (Б), AM, AMT (А); S-null′ — AM, AMT, AMP (Б; на А при θ* = 0 π* = π⁰, уровень совпадает с Б — не считается); S-rob′ — AM, AMT (Б);
S-weak′ (Ж-272, диагностика) — AM, AMT на А и Б. Обе процедуры — `al_rule.walk2` над `ac_world.ctx`; один Z на повтор у истины и всех рядов (AC-M21). Реальная RV t⁺ не читается (сторож `amd_guard`).
Мера: e_o(F) = `ac_world.e_of` против F* СВОЕГО повтора; share = [e(AMT) − e(AM)]/ḡ из `S.AC.OR` (`ac_syn_der.derive`). admitted = (а) ∧ (а′) ∧ (в) — только из строк уровня Б; S-weak′, S-rob′, уровень А — «диагностика».
Отказы (нет OR «годен», нет TUNE n1_ok, R ≠ TUNE.R, нет FREEZE, sha модулей ≠ FREEZE до или после, `S.AC.SYN` уже есть) — до первой записи. Флаг проверочного сида ставит только `run` (через `_init` пула).
Где что (контракт 9 называет `ac_syn.verdict`, `ac_syn.derive`): `derive` и `verdict` (`al_syn.verdict` внутри `derive`, только строки Б) — в `ac_syn_der.py`, здесь `derive` — ссылка; `verdict` отдельным именем здесь нет; `pre`, `pre_in`, `one`, `run`, `write` — здесь; заморозка — `ac_freeze.py`; проверки — `ac_syn_chk.py` (Y.G2), `ac_syn_chk_b.py` (Y.G1, Y.G3, Y.G4, A.G2).
Запуск: `python3 -W ignore -m models_v2.s18.ac_syn --write | --check-pre | --check | --check-freeze | --check-iso | --check-weak` (проверки только читают); `--write` — 2 процесса."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
from models_v2.s18 import amd_guard as G

G.install()     # первой строкой входа, до любого чтения parquet

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import ac_or as AO
from models_v2.s18 import ac_syn_der as D
from models_v2.s18 import ac_tune as AT
from models_v2.s18 import ac_world as AC
from models_v2.s18 import al_rule as AR
from models_v2.s18 import al_tune as ATN
from models_v2.s18 import iv_syn as IS
from models_v2.s18 import r_loss as RL

ROOT = AC.ROOT
OUT = Path(os.environ.get("AC_OUT_DIR") or ROOT / "docs/otchety/harj_struct")
CSV, SPEC = OUT / "S_AC_SYN.csv", ROOT / "docs/otchety/harj_struct/S_AC_SPEC.md"
CKPT = Path(os.environ.get("AC_CKPT") or ROOT / "docs/otchety/harj_x1/CHECKPOINT.json")
KEY, OR_KEY, TUNE_KEY, FREEZE_KEY = "S.AC.SYN", "S.AC.OR", "S.AC.TUNE", "S.AC.FREEZE"
SEED, SCENS, PROCS, LV, WEAK = AC.SEEDS["valid"], D.SCENS, D.PROCS, D.LV, D.WEAK
SHARE_MIN, NULL_MIN, derive = D.SHARE_MIN, D.NULL_MIN, D.derive


def load(path: Path | None = None) -> dict:
    return json.loads((path or CKPT).read_text(encoding="utf-8"))


def gd_of(cp: dict) -> dict:
    """Знаменатели {(сценарий, уровень): ḡ} только из `S.AC.OR` (ḡ_full — Б, ḡ_A — А; S-weak′ — подключ `weak`)."""
    gd, o = AT.denoms(cp), cp[OR_KEY]
    gd.update({("rob", "B"): float(o["g_full"]["rob"]), ("rob", "A"): float(o["g_A"]["rob"]), ("weak", "B"): float(o["weak"]["g_full"]), ("weak", "A"): float(o["weak"]["g_A"])})
    return gd


def pre_in(R: int, cp: dict) -> list:
    """Входы 5.8: `S.AC.OR` «годен» (без замен), `S.AC.TUNE` с n1_ok, R = `S.AC.TUNE.R`. Пусто — входы в порядке."""
    bad = []
    try:
        gd_of(cp)
    except SystemExit as e:
        bad.append(str(e))
    except KeyError as e:
        bad.append("S.AC.OR: нет поля %s (S-weak′ — `ac_or --weak` до FREEZE)" % e)
    if (cp.get(OR_KEY) or {}).get("attempts", {}).get("rob", ["rob"]) != ["rob"]:
        bad.append("S.AC.OR: S-rob′ заменён")
    k = cp.get(TUNE_KEY)
    if not k:
        return bad + ["нет ключа S.AC.TUNE"]
    if not k.get("n1_ok"):
        bad.append("S.AC.TUNE: Н.1 не пройдена")
    if R != k.get("R"):
        bad.append("R = %r ≠ S.AC.TUNE.R = %r" % (R, k.get("R")))
    return bad


def pre(R: int, cp: dict | None = None) -> list:
    """Предпосылки 5.8 и 7: входы + `S.AC.FREEZE` есть, sha модулей, замыкание и копии входов = FREEZE. Пусто — можно запускать."""
    from models_v2.s18 import ac_freeze as AF
    cp = load() if cp is None else cp
    bad = pre_in(R, cp)
    return bad + (["нет ключа S.AC.FREEZE"] if not cp.get(FREEZE_KEY) else [] if bad else AF.problems(cp[FREEZE_KEY], cp))


def _init(flag: bool) -> None:
    """Единственное место, где ставится флаг проверочного сида; вызывается только из пула `run` (после сверки FREEZE)."""
    AC.set_valid_flag(flag)


def one(args: tuple, name: str = "valid") -> dict:
    """Один повтор (сценарий, r): одна генерация истины, все ряды и обе процедуры от одного Z. name="tune" — только смоук (настроечный набор)."""
    scen, r = args
    t0, kind, bad, f = time.time(), AC.SCEN[scen][1], [], dict(n1m=0.0, n1t=0.0, n1c=0.0)
    g = AO.world(scen, r) if name == "tune" else AC.world_rep(scen, name, r)
    z = IS.noise(np.random.default_rng(np.random.SeedSequence([*AC.SEEDS[name], r])), AC.N, kind)
    if not (np.array_equal(g["z"], z) and np.array_equal(g["Y"], g["F"] * g["z"])):
        bad.append("%s r=%d: Z истины ≠ Z набора %s (AC-M21)" % (scen, r, name))
    f["iters"] = float(g["iters"])
    for lv, kinds in LV[scen].items():
        for kd in kinds:
            res, tag = AR.walk2(AC.ctx(kd, lv, g)), "%s.%s" % (lv, kd)
            b, nm, nt, nc = ATN.n1_check(res["old"], res["new"])
            bad += ["%s %s r=%d: Н.1 %s" % (scen, tag, r, s) for s in b]
            f["n1m"], f["n1t"], f["n1c"] = f["n1m"] + nm, f["n1t"] + nt, f["n1c"] + nc
            mo = res["new"][res["new"]["active"].to_numpy(bool)].groupby("refit_R").first()
            f["tf." + tag], f["chg." + tag] = float(mo["tie"].mean()), nc / nm
            f.update({"lam_%g.%s" % (lam, tag): float((mo["lam"] == lam).mean()) for lam in (0.0,) + tuple(ATN.RW.LAMS)})
            f.update({"%s.%s" % (gm, tag): float(mo[gm].mean()) for gm in ("gam_c", "gam_p")})
            for p in PROCS:
                df, m = res[p], res[p]["active"].to_numpy(bool)
                for pre_, col in (("", "F"), ("fr", "F_fr")):
                    fx = df[col].to_numpy(float)
                    f["e%s.%s.%s" % (pre_, tag, p)] = AC.e_of(g["F"], fx)
                    f["q%s.%s.%s" % (pre_, tag, p)] = float(RL.ell(g["Y"][m], np.log(fx)[m]).mean())
    return dict(scen=scen, r=r, f=f, bad=bad, bad_calls=len([c for c in AC.CALLS if c[0] != name]), leaked=len(G.leaked()), wall=time.time() - t0)


def _task(a: tuple) -> dict:
    return one(a[:2], a[2])


def rep_rows(res: dict) -> list:
    return [("S.%s.r%d.%s" % (res["scen"], res["r"], k), v, WEAK if res["scen"] == "weak" else D.DIAG) for k, v in res["f"].items()]


def run(R: int) -> tuple:
    """Проверочный набор: отказы (5.8, 7) — до первого повтора; sha модулей — до и после; флаг сида — только в процессах пула."""
    import multiprocessing as mp
    bad = pre(R)
    if bad:
        raise SystemExit("AC-SYN не запущен (5.8): %s" % bad)
    t0, out = time.time(), []
    with mp.get_context("spawn").Pool(2, initializer=_init, initargs=(True,)) as pool:
        for o in pool.imap_unordered(_task, [(s, r, "valid") for r in range(R) for s in SCENS]):
            out.append(o)
            print("%s r=%d: %.0f с, всего %.0f с" % (o["scen"], o["r"], o["wall"], time.time() - t0), flush=True)
    bad = pre(R)                                       # sha после последнего повтора: ничего ещё не записано
    if bad:
        raise SystemExit("AC-SYN: после расчёта предпосылки нарушены, ничего не записано: %s" % bad)
    return sorted(out, key=lambda o: (SCENS.index(o["scen"]), o["r"])), time.time() - t0


def write() -> dict:
    from models_v2.s18 import ac_freeze as AF
    from models_v2.s18 import r_reg as RR
    raw = CKPT.read_text(encoding="utf-8")                                  # все отказы — до любой записи (№ 174, 186)
    cp = json.loads(raw)
    if RR._dump(cp) != raw:
        raise SystemExit("CHECKPOINT.json: формат не совпадает с indent 1 / sorted keys")
    if KEY in cp:
        raise SystemExit("S.AC.SYN уже записан: допуск запускается один раз (Ж-271 п. 5)")
    R, started, sb = (cp.get(TUNE_KEY) or {}).get("R"), RR.now_text(), AF.sha_now(cp.get(FREEZE_KEY) or {})
    res, sec = run(R)
    sa = AF.sha_now(cp[FREEZE_KEY])
    bad = [b for o in res for b in o["bad"]] + ["проверочный набор вне сида или реальная RV: %s r=%d" % (o["scen"], o["r"]) for o in res if o["bad_calls"] or o["leaked"]]
    if bad or sb != sa or load() != cp:
        raise SystemExit("AC-SYN: Н.1, изоляция, sha или CHECKPOINT нарушены (ничего не записано): %s" % (bad[:5] or "sha / CHECKPOINT"))
    return emit([x for o in res for x in rep_rows(o)], R, sec, cp, started, sb, sa)


def emit(reps: list, R: int, sec: float, cp: dict, started: str, sb: dict, sa: dict) -> dict:
    from models_v2.s18 import r_reg as RR
    flat = AT.flat_of(reps)
    if set(flat) != {(s, r) for s in SCENS for r in range(R)} or pre_in(R, cp):
        raise SystemExit("AC-SYN: состав повторов ≠ %d сценариев × R = %d или входы нарушены (ничего не записано)" % (len(SCENS), R))
    der = derive(flat, R, gd_of(cp))
    pd.DataFrame([(k, repr(float(v)), s) for k, v, s in der + reps], columns=["key", "value", "status"]).to_csv(CSV, index=False, lineterminator="\n")
    cp = dict(cp)
    cp[KEY] = key_of({k: x for k, x, _ in der}, R, hashlib.sha256(CSV.read_bytes()).hexdigest(), hashlib.sha256(SPEC.read_bytes()).hexdigest(), sec, RR.now_text(), started, sb, sa, cp)
    tmp = CKPT.with_suffix(".json.tmp")
    tmp.write_text(RR._dump(cp), encoding="utf-8")
    tmp.replace(CKPT)
    return cp[KEY]


def key_of(v: dict, R: int, csv_sha: str, spec_sha: str, sec: float, at: str, started: str, sb: dict, sa: dict, cp: dict) -> dict:
    g, gd = (lambda *ks: {k: v[k] for k in ks}), gd_of(cp)
    sh = lambda s, lv: g(*["Y.%s.%s.new.share_e.%s" % (s, lv, x) for x in ("mean", "lo", "hi")])
    return dict(R=R, seeds=list(SEED), theta_star={s: AC.SCEN[s][0] for s in SCENS}, g_full={s: gd[(s, "B")] for s in ("mem", "int", "rob", "weak")}, g_A={s: gd[(s, "A")] for s in ("mem", "int", "rob", "weak")},
                thresholds=dict(share_min=SHARE_MIN, null_min_pct=NULL_MIN),
                a=dict(passed=bool(v["Y.pass_a"]), **sh("mem", "B"), **g("Y.mem.B.new.d_AM_AMP_e.mean", "Y.mem.B.new.d_AM_AMP_e.hi")), a1=dict(passed=bool(v["Y.pass_a1"]), **sh("int", "B")),
                v=dict(passed=bool(v["Y.pass_v"]), **g("Y.null.B.dq_new_AM_AMT_pct", "Y.null.B.dq_new_AMP_AMT_pct")), admitted=bool(v["Y.admitted"]),
                sd=g("Y.mem.B.new.share_e.sd", "Y.int.B.new.share_e.sd", "Y.mem.B.new.d_AM_AMP_e.sd"), weak=dict(status=WEAK, B=sh("weak", "B"), A=sh("weak", "A")),
                csv_sha256=csv_sha, spec_sha256=spec_sha, sha_before=sb, sha_after=sa, started_at=started, written_at=at, wall_sec=sec)


def main(argv=None) -> int:
    from models_v2.s18 import ac_syn_chk as chk
    from models_v2.s18 import ac_syn_chk_b as chb
    a = list(sys.argv[1:] if argv is None else argv)
    if a == ["--write"]:
        print("S.AC.SYN:", write())
        return 0
    cmds = {"--check": chk.check_all, "--check-pre": chb.check_pre, "--check-freeze": chb.check_freeze, "--check-iso": chb.check_iso, "--check-weak": chb.check_weak}
    if len(a) == 1 and a[0] in cmds:
        return chk.run(cmds[a[0]], a[0])
    print("usage: python3 -W ignore -m models_v2.s18.ac_syn --write | --check | --check-pre | --check-freeze | --check-iso | --check-weak")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
