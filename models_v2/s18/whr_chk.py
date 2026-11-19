"""W15-HR, синтетика допуска, фиксация и единственный допуск (карточка `docs/otchety/harj_struct/W15/HR/CARD.md`, разд. 10; гейты `W15/HR/GATES.md`; seeds — `W15/HR/SEEDS.md`).
Образец — `wbd_chk` (не меняется, не импортируется). Проверки до фиксации — `whr_pre`. Только синтетика над W9 (кадр `whr_walk.syn_frame`, rv = NaN).
- `--pre [имя]` — проверки `whr_pre` (inputs, recon, nest, norv, level, pit, reg, scan); только чтение.
- `--smoke` — тот же код условий допуска на seeds разработки (84510…84579); **не допуск**, ничего не пишет.
- `--freeze` — эталон sha (`FREEZE.json`: файлы `FILES_FIX` и отдельно замыкание импортов и входов, без слияния словарей, № 192); повтор или при `ADMIT.*` — отказ; `--check-freeze` — сверка.
- `--admit` — единственный допуск (только координатор): отказ до замка при `ADMIT.*`, без W15/HR в таблице волн, без `FREEZE.json` или при расхождении sha, при seeds ≠ SEEDS.md;
  замок `ADMIT.lock` (`"v": "whr-lock-1"`) до первого расчёта, не снимается; итог `ADMIT.json` (`"v": "whr-admit-1"`, снимок «до», отличия по объединению ключей).
- `--lock-test` — замок и единственность на копии в scratchpad `whr/lock/` (seeds разработки); `--check` — состояние фиксации и допуска, только чтение.
Условия (все обязательны; процедура W15-HR1): A-B8 — средняя цена шума HR1 к W9 на активных датах вне маски по первым 5 реализациям нуля ≤ 0,50 %; A-B8w — по 50 ≤ 0,50 %;
A-NZ — мир эффекта Δ, 20 реализаций: доля = (q̄_W9 − q̄_HR1)/(q̄_W9 − q̄_orc) ≥ 0,40, q̄_HR1 < q̄_W9, знаменатель ≥ 0,002; A-SH — R²_shape среднее ≥ 0,50, min sd(ln A)/sd(g) ≥ 0,25;
A-F — F > 0 и конечен во всех прогонах; плюс `--pre`. Контроль HRk — справочно (печать и файл).
Запуск: python3 -W ignore -m models_v2.s18.whr_chk --pre [имя] | --smoke | --freeze | --check-freeze | --admit | --lock-test | --check"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from models_v2.s18 import whr_pre as P  # noqa: E402
from models_v2.s18 import whr_syn as SY  # noqa: E402
from models_v2.s18 import whr_walk as WW  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402

ROOT, OUTD = P.ROOT, P.OUTD
ADMIT, LOCK, FREEZE = OUTD / "ADMIT.json", OUTD / "ADMIT.lock", OUTD / "FREEZE.json"
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/whr")
B8_MAX, NZ_MIN, SH_MIN, SD_MIN, DEN_MIN, N_B8 = 0.50, 0.40, 0.50, 0.25, 0.002, 5
MAIN = "hr1"
_R = lambda a, b: tuple(range(a, b))  # noqa: E731
CFG = {"admit": dict(null=_R(95500, 95550), eff=_R(95550, 95570)),
       "smoke": dict(null=_R(84510, 84560), eff=_R(84560, 84580)),
       "lock": dict(null=_R(84580, 84585), eff=_R(84585, 84587))}
FILES_FIX = ["models_v2/s18/whr_%s.py" % m for m in ("graph", "walk", "syn", "pre", "chk")] + ["docs/otchety/harj_struct/W15/HR/%s" % f for f in ("CARD.md", "DIFF.md", "SEEDS.md", "GATES.md", "RISKS.md", "REG.json")]


def _wx(path: Path, text: str) -> None:
    """Эксклюзивная запись (существующий файл — FileExistsError, перезаписи нет)."""
    with open(path, "x", encoding="utf-8") as fh:
        fh.write(text)


def _shas() -> dict:
    return {"files": {f: P.sha(ROOT / f) for f in FILES_FIX}, "closure": P.closure()}


def freeze_diff(path: Path = FREEZE) -> list:
    """Расхождения с эталоном: каждый файл `FILES_FIX` и каждый файл замыкания отдельно (№ 192); нет эталона — расхождение."""
    if not path.exists():
        return ["нет %s (эталон пишет `--freeze` при фиксации)" % path.name]
    fr = json.loads(path.read_text(encoding="utf-8"))
    if fr.get("v") != "whr-freeze-1" or set(fr.get("sha256", {})) != {"files", "closure"} or list(fr["sha256"]["files"]) != FILES_FIX:
        return ["%s: формат ≠ whr-freeze-1 или список файлов ≠ FILES_FIX" % path.name]
    cur, bad = _shas(), []
    for part in ("files", "closure"):
        old, new = fr["sha256"][part], cur[part]
        bad += ["%s: %s %s" % (part, k, "нет в текущем дереве" if k not in new else "sha изменён") for k in old if new.get(k) != old[k]]
        bad += ["%s: %s нет в эталоне" % (part, k) for k in new if k not in old]
    return bad


def freeze(path: Path = FREEZE) -> int:
    if path.exists() or ADMIT.exists() or LOCK.exists():
        raise SystemExit("%s или ADMIT.* уже есть — эталон один и пишется до допуска, отказ" % path.name)
    s = _shas()
    miss = [f for f in FILES_FIX if s["files"][f] == "нет"]
    if miss:
        raise SystemExit("нет файлов фиксации %s — эталон не пишется" % miss)
    _wx(path, json.dumps({"v": "whr-freeze-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "sha256": s}, ensure_ascii=False, indent=1))
    print("эталон %s записан: файлов %d, замыкание %d" % (path.name, len(s["files"]), len(s["closure"])))
    return 0


def _act(df) -> np.ndarray:
    return (df["active"] & ~df["masked"]).to_numpy()


def _null(cfg: dict, res: dict) -> list:
    D, bad = P.frame(), []
    cost = {v: [] for v in WW.VARS}
    for sd in cfg["null"]:
        Ds = KS.with_rv(D, SY.null(D, sd))
        for v in WW.VARS:
            df = WW.assemble(Ds, v, WW.walk(Ds, v))
            a, Fv = _act(df), df["F"].to_numpy()
            bad += [] if np.isfinite(Fv).all() and (Fv > 0).all() else ["A-F %s: F не конечен или ≤ 0 (нуль, seed %d)" % (v, sd)]
            cost[v].append(100.0 * (KS.qlike(Ds["rv"][a], Fv[a]) / KS.qlike(Ds["rv"][a], Ds["F0"][a]) - 1.0))
    for v, c in cost.items():
        c = np.array(c)
        nb = min(N_B8, len(c))
        g = c[: len(c) // nb * nb].reshape(-1, nb).mean(1)
        r = dict(b8=float(c[:nb].mean()), mean_all=float(c.mean()), n_all=len(c), sd=float(c.std(ddof=1)) if len(c) > 1 else 0.0, groups_over=int((g > B8_MAX).sum()), groups=len(g),
                 group_min=float(g.min()), group_max=float(g.max()), per_seed=[round(float(x), 6) for x in c])
        res["null_" + v] = r
        main = v == MAIN
        print("%s %s: B8 (первые %d) = %.3f %% (≤ %.2f); среднее по %d = %.3f %%; sd %.3f; групп по 5 > %.2f: %d из %d [min %.3f; max %.3f]"
              % ("A-B8/A-B8w" if main else "справочно", WW.VARS[v]["id"], nb, r["b8"], B8_MAX, r["n_all"], r["mean_all"], r["sd"], B8_MAX, r["groups_over"], r["groups"], r["group_min"], r["group_max"]))
        if main:
            bad += [] if r["b8"] <= B8_MAX else ["A-B8 HR1: %.3f %% > %.2f %%" % (r["b8"], B8_MAX)]
            bad += [] if r["mean_all"] <= B8_MAX else ["A-B8w HR1: %.3f %% > %.2f %%" % (r["mean_all"], B8_MAX)]
    return bad


def _eff(cfg: dict, res: dict) -> list:
    D, bad = P.frame(), []
    g, orc = SY.g_eff(D), SY.oracle(D)
    q = {v: [] for v in WW.VARS}
    sh, sdr, lev = ({v: [] for v in WW.VARS} for _ in range(3))
    q0, qo = [], []
    for sd in cfg["eff"]:
        Ds = KS.with_rv(D, SY.eff(D, sd))
        for v in WW.VARS:
            df = WW.assemble(Ds, v, WW.walk(Ds, v))
            a, Fv = _act(df), df["F"].to_numpy()
            bad += [] if np.isfinite(Fv).all() and (Fv > 0).all() else ["A-F %s: F не конечен или ≤ 0 (эффект, seed %d)" % (v, sd)]
            la, o = df["lnA"].to_numpy()[a], g[a]
            q[v].append(KS.qlike(Ds["rv"][a], Fv[a]))
            sh[v].append(1.0 - float(np.var(la - o)) / float(np.var(o)))
            sdr[v].append(float(np.std(la)) / float(np.std(o)))
            lev[v].append(float(np.mean(la - o)))
        q0.append(KS.qlike(Ds["rv"][a], Ds["F0"][a]))
        qo.append(KS.qlike(Ds["rv"][a], orc[a]))
    m0, mo = float(np.mean(q0)), float(np.mean(qo))
    den = m0 - mo
    ok = ~D["mask_hr"]
    res["eff_world"] = dict(q_W9=m0, q_orc=mo, den=den, amp=SY.AMP, sd_g=float(np.std(g[ok])), n=len(cfg["eff"]), corr_delta_k1=float(np.corrcoef(D["delta"][ok], D["k1"][ok])[0, 1]))
    print("мир эффекта: a = %.2f, sd(g) = %.4f; q̄_W9 = %.6f, q̄_orc = %.6f, знаменатель %.6f (≥ %.3f); corr(Δ, ln K1/W9) = %.3f"
          % (SY.AMP, res["eff_world"]["sd_g"], m0, mo, den, DEN_MIN, res["eff_world"]["corr_delta_k1"]))
    bad += [] if den >= DEN_MIN else ["A-NZ: знаменатель %.6f < %.3f" % (den, DEN_MIN)]
    for v in WW.VARS:
        mv = float(np.mean(q[v]))
        r = dict(q=mv, share=(m0 - mv) / den, r2_shape=float(np.mean(sh[v])), r2_shape_min=float(np.min(sh[v])), sd_ratio_mean=float(np.mean(sdr[v])), sd_ratio_min=float(np.min(sdr[v])),
                 level_err=float(np.mean(lev[v])), vs_W9_pct=100 * (mv / m0 - 1), share_per_seed_sd=float(np.std([(a0 - b) / den for a0, b in zip(q0, q[v])], ddof=1)))
        res["eff_" + v] = r
        main = v == MAIN
        print("%s %s: доля %.3f (sd по повторам %.3f); R²_shape %.3f (min %.3f); sd(ln A)/sd(g) %.3f (min %.3f); ошибка уровня %+.4f; к W9 %.3f %%"
              % ("A-NZ/A-SH" if main else "контроль", WW.VARS[v]["id"], r["share"], r["share_per_seed_sd"], r["r2_shape"], r["r2_shape_min"], r["sd_ratio_mean"], r["sd_ratio_min"], r["level_err"], r["vs_W9_pct"]))
        if main:
            bad += [] if r["share"] >= NZ_MIN and mv < m0 else ["A-NZ HR1: доля %.3f < %.2f или не лучше W9" % (r["share"], NZ_MIN)]
            bad += [] if r["r2_shape"] >= SH_MIN and r["sd_ratio_min"] >= SD_MIN else ["A-SH HR1: R²_shape %.3f < %.2f или min sd-доля %.3f < %.2f" % (r["r2_shape"], SH_MIN, r["sd_ratio_min"], SD_MIN)]
    return bad


def syn(cfg: dict) -> tuple:
    res = {}
    bad = _null(cfg, res) + _eff(cfg, res)
    return bad, res


def _seeds_ok(cfg: dict) -> bool:
    return list(cfg["null"]) == list(range(95500, 95550)) and list(cfg["eff"]) == list(range(95550, 95570))


def admit(cfg: dict, out: Path, lock: Path, pre=None) -> int:
    """Единственный допуск. Боевой путь (`out == ADMIT`): отказ до замка без подключения, без `FREEZE.json`, при расхождении sha, при seeds ≠ SEEDS.md; замок — до первого расчёта, не снимается."""
    if out.exists() or lock.exists():
        raise SystemExit("%s или %s уже есть — допуск один, повторный запуск отказан до расчёта" % (out.name, lock.name))
    if pre is None and not P.connected():
        raise SystemExit("W15 (команда HR) не подключена в таблице волн — допуск отказан до расчёта, замок не пишется")
    if out == ADMIT:
        if not _seeds_ok(cfg):
            raise SystemExit("seeds ≠ SEEDS.md (95500…95569) — отказ до замка")
        moved = freeze_diff(FREEZE)
        if moved:
            raise SystemExit("sha ≠ эталону FREEZE.json (%d: %s) — допуск отказан до замка, ничего не записано" % (len(moved), "; ".join(moved[:10])))
    lock.write_text(json.dumps({"v": "whr-lock-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "seeds": {k: [v[0], v[-1]] for k, v in cfg.items()}, "sha256": _shas()},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print("замок %s записан до расчёта" % lock.name)
    before = P.snapshot(out.parent, (out.name, lock.name, FREEZE.name))
    bad = (pre or P.run_pre)()
    b, res = syn(cfg)
    bad["syn"] = b
    after = P.snapshot(out.parent, (out.name, lock.name, FREEZE.name))
    changed = sorted(f for f in set(before) | set(after) if before.get(f) != after.get(f))
    ok = not changed and not any(bad.values())
    rec = {"v": "whr-admit-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "admitted": ok, "fail": {k: x for k, x in bad.items() if x}, "read_only": not changed, "changed_files": changed,
           "snapshot_before": before, "sha256": _shas(), "seeds": {k: [v[0], v[-1]] for k, v in cfg.items()}, "result": res}
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print("только чтение: %s %s; записан %s; admit: %s" % (not changed, changed or "", out.name, "ok" if ok else "FAIL " + ", ".join(k for k, x in bad.items() if x)))
    return 0 if ok else 1


def lock_test() -> list:
    d = SCR / "lock"
    d.mkdir(parents=True, exist_ok=True)
    out, lock, bad, order = d / "ADMIT.json", d / "ADMIT.lock", [], []
    for p in (out, lock):
        if p.exists():
            p.unlink()
    rc = admit(CFG["lock"], out, lock, pre=lambda: order.append(lock.exists()) or {})
    lk, rec = json.loads(lock.read_text(encoding="utf-8")), json.loads(out.read_text(encoding="utf-8"))
    bad += [] if order == [True] else ["замок не существовал к началу расчёта"]
    bad += [] if lk["v"] == "whr-lock-1" and set(lk["sha256"]) == {"files", "closure"} and "models_v2/s18/whr_walk.py" in lk["sha256"]["closure"] else ["содержимое замка"]
    bad += [] if rec["v"] == "whr-admit-1" and "null_hr1" in rec["result"] and lock.stat().st_mtime <= out.stat().st_mtime else ["содержимое результата или порядок записи"]
    for what in ("замок и результат", "только замок"):
        if what == "только замок":
            out.unlink()
        try:
            admit(CFG["lock"], out, lock, pre=lambda: bad.append("расчёт при существующем %s" % what) or {})
            bad.append("повтор при существующем %s не отказан" % what)
        except SystemExit as e:
            print("lock-test: повтор при существующем %s отказан до расчёта: %s" % (what, e))
    for p in (out, lock):
        if p.exists():
            p.unlink()
    lock2, out2 = d / "ADMIT2.lock", d / "ADMIT2.json"

    def boom():
        raise RuntimeError("исключение в середине допуска (подложено)")
    try:
        admit(CFG["lock"], out2, lock2, pre=boom)
    except RuntimeError:
        pass
    bad += [] if lock2.exists() and not out2.exists() else ["исключение в середине: замок снят или записан результат"]
    try:
        admit(CFG["lock"], out2, lock2, pre=lambda: bad.append("расчёт после исключения") or {})
        bad.append("повтор после исключения не отказан")
    except SystemExit:
        print("lock-test: после исключения замок остался, результата нет, повтор отказан: True")
    lock2.unlink()
    nf = freeze_diff(d / "FREEZE_absent.json")
    bad += [] if nf and nf[0].startswith("нет ") else ["freeze_diff без эталона не даёт расхождения"]
    bad += [] if not _seeds_ok(CFG["smoke"]) and not _seeds_ok(CFG["lock"]) and _seeds_ok(CFG["admit"]) else ["проверка seeds допуска слепа"]
    print("lock-test: без эталона — расхождение «%s»; seeds разработки отвергаются проверкой seeds допуска: %s" % (nf[0] if nf else "", not _seeds_ok(CFG["smoke"])))
    print("lock-test: первый допуск rc %d; замок до расчёта %s; W15/HR в таблице волн: %s; боевые ADMIT.* существуют: %s" % (rc, order == [True], P.connected(), ADMIT.exists() or LOCK.exists()))
    return bad + (["боевой ADMIT.* существует"] if ADMIT.exists() or LOCK.exists() else [])


def check() -> int:
    bad = freeze_diff() if FREEZE.exists() else ["нет FREEZE.json"]
    a = json.loads(ADMIT.read_text(encoding="utf-8")) if ADMIT.exists() else {}
    print("check: ADMIT: %s; замок: %s; W15/HR подключена: %s; фиксация: %s" % (("admitted = %s" % a.get("admitted")) if a else "нет", LOCK.exists(), P.connected(), "ok" if not bad else "; ".join(bad[:5])))
    return 1 if bad else 0


def main(argv) -> int:
    if "--admit" in argv:
        return admit(CFG["admit"], ADMIT, LOCK)
    if "--freeze" in argv:
        return freeze()
    if "--check-freeze" in argv:
        b = freeze_diff()
        print("check-freeze: %s" % ("ok" if not b else "FAIL " + "; ".join(b[:10])))
        return 1 if b else 0
    if "--check" in argv:
        return check()
    mode = next((m for m in ("pre", "smoke", "lock-test") if "--" + m in argv), None)
    if mode is None:
        print(__doc__)
        return 2
    before = P.snapshot()
    if mode == "pre":
        j = argv.index("--pre") + 1
        names = [argv[j]] if j < len(argv) and argv[j] in P.CHECKS else None
        bad = P.run_pre(names)
    elif mode == "smoke":
        print("ПРОВЕРКА ИСПОЛНИМОСТИ (seeds разработки, не допуск): %s" % {k: "%d…%d" % (v[0], v[-1]) for k, v in CFG["smoke"].items()})
        bad = {"syn": syn(CFG["smoke"])[0]}
    else:
        bad = {"lock": lock_test()}
    ro = P.snapshot() == before
    ok = ro and not any(bad.values())
    print("только чтение (реестр, ключи, 16 входов, документы W9/X и W15/HR кроме ADMIT.*, FREEZE.json; выходов W15/HR нет: %s) до и после равны: %s" % (not WW.OUT.exists(), ro))
    print("%s: %s" % (mode, "ok" if ok else "FAIL " + ", ".join(k for k, b in bad.items() if b)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
