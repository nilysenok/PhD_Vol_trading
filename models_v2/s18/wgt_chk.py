"""W13-GT, настройка, фиксация и единственный допуск (карточка `docs/otchety/harj_struct/GT/CARD.md` разд. 8–9; гейты `GT/GATES.md`; seeds — `GT/SEEDS.md`). Образец — `wme_chk` (его код не меняется). Проверки P1–P12 — `wgt_pre`.
Только синтетика: реальные d, t⁺, B, s, C_R, gap; цель Y — синтетическая; сигнал «g» на реальной RV не вызывается.
- `--pre [имя]` — P1–P12 (`wgt_pre`: deriv, issued, pit, nest, eta, known, finite, syn, iso; без имени — все); только чтение.
- `--tune` — настройка мира (а) на seeds 93600–93639: k и пригодность мира (разд. 8.4); GT не запускается; `TUNE.json` пишется один раз.
- `--freeze` — эталон sha (`FREEZE.json`: файлы `FILES_FIX` и отдельно замыкание импортов); повтор или при `ADMIT.*` — отказ; `--check-freeze` — сверка.
- `--admit` — единственный допуск (только координатор): отказ до замка при `ADMIT.*`, без подключения W13 (GT), без `FREEZE.json`, при расхождении sha, при seeds ≠ `SEEDS.md`; замок `ADMIT.lock` до первого расчёта; итог `ADMIT.json`.
- `--check-admit A-NZ|A-PURE|A-B8|A-CH|A-F` — чтение `ADMIT.json`; `--lock-test` — замок на копии в scratchpad; `--check` — состояние фиксации и допуска, только чтение; `--time` — оценка длительности `--admit`.
Запуск: python3 -W ignore -m models_v2.s18.wgt_chk --pre [имя] | --tune | --freeze | --check-freeze | --admit | --check-admit X | --lock-test | --check | --time"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from models_v2.s18 import w1_guard as GU  # noqa: E402
from models_v2.s18 import wgt_core as K  # noqa: E402
from models_v2.s18 import wgt_pre as P  # noqa: E402
from models_v2.s18 import wgt_syn as S  # noqa: E402

ROOT, OUTD = K.ROOT, P.OUTD
ADMIT, LOCK, FREEZE, TUNE = OUTD / "ADMIT.json", OUTD / "ADMIT.lock", OUTD / "FREEZE.json", OUTD / "TUNE.json"
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/gt/impl")
NZ_MIN, B8_MAX, TUNE_G, TUNE_PURE = 0.40, 0.50, 0.005, 0.20
TUNE_SEEDS = tuple(range(93600, 93640))
_R = lambda a, b: tuple(range(a, b))
CFG = {"admit": dict(a=_R(93700, 93800), b=_R(93800, 93850), c=_R(93850, 93950), g_cal=_R(93950, 93960), g_stress=_R(93960, 93970), g_inj=_R(93970, 93980)),
       "lock": dict(a=(93300,), b=(93301, 93302), c=(93303,), g_cal=(93304,), g_stress=(93305,), g_inj=(93306,))}
FILES_FIX = ["models_v2/s18/wgt_%s.py" % m for m in ("core", "syn", "pre", "chk", "run")] + ["docs/otchety/harj_struct/GT/%s" % f for f in ("CARD.md", "SEEDS.md", "GATES.md", "TUNE.json", "REG.json", "DIFF.md", "RISKS.md", "DUP.md")]


def connected() -> bool:
    return "W13" in GU.WAVE_TEAMS and "GT" in tuple(GU.WAVE_TEAMS["W13"])


def _wx(path: Path, text: str) -> None:
    """Эксклюзивная запись (существующий файл — FileExistsError, перезаписи нет)."""
    with open(path, "x", encoding="utf-8") as fh:
        fh.write(text)


def tune() -> int:
    if TUNE.exists() or FREEZE.exists() or ADMIT.exists():
        raise SystemExit("TUNE.json (или FREEZE.json / ADMIT.*) уже есть — настройка одна, отказ")
    i, rows = P.inp(), {}
    for k in (1, 2, 3, 4):
        reps = [S.repeat(i, k, "a", s, run_gt=False) for s in TUNE_SEEDS]
        gap = np.array([r["e"]["half"] - r["e"]["or"] for r in reps])
        rows[k] = dict(g=float(gap.mean()), sd=float(gap.std(ddof=1)), share_pure=S.summarize(reps)["share_pure"], q_or=float(np.mean([r["q_or"] for r in reps])))
        print("tune: k = %d: ḡ = %.3e (%.2f %% Q_or); sd %.3e; share(pure) %.3f" % (k, rows[k]["g"], 100 * rows[k]["g"] / rows[k]["q_or"], rows[k]["sd"], rows[k]["share_pure"]), flush=True)
    k = next((k for k in (1, 2, 3, 4) if rows[k]["g"] >= TUNE_G * rows[k]["q_or"]), 4)
    r, n = rows[k], len(TUNE_SEEDS)
    lo = r["g"] - 1.645 * r["sd"] / np.sqrt(n)
    valid = bool(lo > 0 and r["share_pure"] <= TUNE_PURE)
    rec = dict(v="gt-tune-1", time_local=time.strftime("%Y-%m-%d %H:%M:%S %Z"), seeds=[TUNE_SEEDS[0], TUNE_SEEDS[-1]], k=k, boundary=not (r["g"] >= TUNE_G * r["q_or"]), g_bar=r["g"], sd=r["sd"],
               g_lower=float(lo), share_pure=r["share_pure"], q_or=r["q_or"], valid=valid, by_k={str(a): b for a, b in rows.items()})
    _wx(TUNE, json.dumps(rec, ensure_ascii=False, indent=1))
    print("tune: k = %d%s; ḡ − 1,645·sd/√40 = %.3e (%s 0); share(pure) = %.3f (%s %.2f); мир %s" % (k, " (максимум в границах)" if rec["boundary"] else "", lo, ">" if lo > 0 else "≤", r["share_pure"],
                                                                                                "≤" if r["share_pure"] <= TUNE_PURE else ">", TUNE_PURE, "пригоден" if valid else "НЕГОДЕН — стоп до допуска"))
    return 0 if valid else 1


def _shas() -> dict:
    return {"files": {f: P.sha(ROOT / f) for f in FILES_FIX}, "closure": P.closure()}


def _frozen() -> dict:
    """sha эталона и его сверки; ленивые зависимости импортируются заранее — замыкание одинаково при `--freeze` и при `--admit` до замка."""
    from models_v2.s18 import cm_layers, wgt_run  # noqa: F401
    return _shas()


def freeze_diff(path: Path = FREEZE) -> list:
    """Расхождения текущих sha с эталоном: каждый файл `FILES_FIX` и каждый файл замыкания отдельно (без слияния словарей, № 192); нет эталона — расхождение."""
    if not path.exists():
        return ["нет %s (эталон пишет `--freeze` при фиксации)" % path.name]
    fr = json.loads(path.read_text(encoding="utf-8"))
    if fr.get("v") != "wgt-freeze-1" or set(fr.get("sha256", {})) != {"files", "closure"} or list(fr["sha256"]["files"]) != FILES_FIX:
        return ["%s: формат ≠ wgt-freeze-1 или список файлов ≠ FILES_FIX" % path.name]
    cur, bad = _frozen(), []
    for part in ("files", "closure"):
        old, new = fr["sha256"][part], cur[part]
        bad += ["%s: %s %s" % (part, k, "нет в текущем дереве" if k not in new else "sha изменён") for k in old if new.get(k) != old[k]]
        bad += ["%s: %s нет в эталоне" % (part, k) for k in new if k not in old]
    return bad


def freeze(path: Path = FREEZE) -> int:
    if path.exists() or ADMIT.exists() or LOCK.exists():
        raise SystemExit("%s или ADMIT.* уже есть — эталон один и пишется до допуска, отказ" % path.name)
    if not TUNE.exists() or not json.loads(TUNE.read_text(encoding="utf-8")).get("valid"):
        raise SystemExit("нет TUNE.json или мир негоден (valid ≠ true) — эталон не пишется")
    s = _frozen()
    miss = [f for f in FILES_FIX if s["files"][f] == "нет"]
    if miss:
        raise SystemExit("нет файлов фиксации %s — эталон не пишется" % miss)
    _wx(path, json.dumps({"v": "wgt-freeze-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "sha256": s}, ensure_ascii=False, indent=1))
    print("эталон %s записан: файлов %d, замыкание %d" % (path.name, len(s["files"]), len(s["closure"])))
    return 0


def _seeds_ok(cfg: dict) -> bool:
    return [s for v in cfg.values() for s in v] == list(range(93700, 93980))


def _world_ab(reps: dict, res: dict, bad: list) -> None:
    for w, nm in (("a", "NZ"), ("c", "CH")):
        se, sq = S.summarize(reps[w]), S.summarize(reps[w], "q")
        ok = se["share_gt"] >= NZ_MIN and se["mean"]["gt"] < se["mean"]["half"]
        res["A-" + nm] = dict(ok=bool(ok), share_gt=se["share_gt"], e_gt=se["mean"]["gt"], e_half=se["mean"]["half"], e_or=se["mean"]["or"], share_ctrl=se["share_ctrl"], share_q_gt=sq["share_gt"], n=se["n"])
        bad += [] if ok else ["A-%s: доля %.3f < %.2f или ē(GT) ≥ ē(F^½)" % (nm, se["share_gt"], NZ_MIN)]
        print("A-%s: share(GT) = %.3f (≥ %.2f), ē(GT) = %.5f < ē(F^½) = %.5f; ē(F^or) %.5f; share(ctrl) %.3f; по реализованной QLIKE share(GT) %.3f; dπ GT %.3f, ctrl %.3f"
              % (nm, se["share_gt"], NZ_MIN, se["mean"]["gt"], se["mean"]["half"], se["mean"]["or"], se["share_ctrl"], sq["share_gt"], np.mean([r["dpi"] for r in reps[w]]), np.mean([r["dpi_ctrl"] for r in reps[w]])))
        if w == "a":
            ok_p = se["mean"]["gt"] < se["pure_e"]
            res["A-PURE"] = dict(ok=bool(ok_p), e_gt=se["mean"]["gt"], e_pure=se["pure_e"], pure=se["pure"], share_pure=se["share_pure"])
            bad += [] if ok_p else ["A-PURE: ē(GT) %.5f ≥ ē(pure) %.5f" % (se["mean"]["gt"], se["pure_e"])]
            print("A-PURE: ē(GT) = %.5f против ē(%s) = %.5f (share(pure) %.3f)" % (se["mean"]["gt"], se["pure"], se["pure_e"], se["share_pure"]))
        else:
            eh = {n: np.mean([r["eh"][n] for r in reps[w]], 0) for n in reps[w][0]["eh"]}
            hs = [(eh["half"][j] - eh["gt"][j]) / (eh["half"][j] - eh["or"][j]) for j in (0, 1)]
            res["A-CH"]["share_halves"] = [float(x) for x in hs]
            print("A-CH: доли по половинам (до / после позиции 1099): GT %.3f / %.3f" % tuple(hs))


def syn(cfg: dict, k: int) -> tuple:
    """Миры допуска. -> (нарушения, результат). Печатает доли, e, c, π − π*, долю больших шагов."""
    i, bad, res, reps = P.inp(), [], {}, {}
    for w, seeds in cfg.items():
        reps[w] = [S.repeat(i, k, w, s) for s in seeds]
        bad += ["A-F %s seed %d" % (w, r["seed"]) for r in reps[w] if not r["finite"]]
        print("мир %s: повторов %d, π ∈ [%.4f; %.4f], доля шагов |Δ logit| > 5: %.4f" % (w, len(reps[w]), min(r["pi_lo"] for r in reps[w]), max(r["pi_hi"] for r in reps[w]), np.mean([r["big"] for r in reps[w]])), flush=True)
    _world_ab(reps, res, bad)
    cs = np.array([r["c"] for r in reps["b"]])
    nb = min(5, len(cs))
    g5 = cs[: len(cs) // nb * nb].reshape(-1, nb).mean(1)
    ok5, okw = bool(cs[:nb].mean() <= B8_MAX), bool(cs.mean() <= B8_MAX)
    res["A-B8"] = dict(ok=ok5 and okw, b8_first5=float(cs[:nb].mean()), b8w_all=float(cs.mean()), n_all=len(cs), groups=[round(float(x), 4) for x in g5], per_seed=[round(float(x), 5) for x in cs],
                       d_e_gt_ctrl=float(np.mean([r["e"]["gt"] - r["e"]["ctrl"] for r in reps["b"]])))
    bad += [] if ok5 else ["A-B8: %.3f %% > %.2f %%" % (cs[:nb].mean(), B8_MAX)]
    bad += [] if okw else ["A-B8w: %.3f %% > %.2f %%" % (cs.mean(), B8_MAX)]
    print("A-B8: среднее c по первым %d = %.3f %% (≤ %.2f); A-B8w по %d = %.3f %% (≤ %.2f); групп по 5 > %.2f: %d из %d; Δe(GT − ctrl) = %+.2e"
          % (nb, cs[:nb].mean(), B8_MAX, len(cs), cs.mean(), B8_MAX, B8_MAX, int((g5 > B8_MAX).sum()), len(g5), res["A-B8"]["d_e_gt_ctrl"]))
    res["A-F"] = dict(ok=not any(b.startswith("A-F") for b in bad), runs=sum(len(v) for v in reps.values()))
    for w in ("g_cal", "g_stress", "g_inj"):
        se = S.summarize(reps[w])
        print("диагностика %s: share(GT) %.3f, ē(GT) %.5f, ē(F^½) %.5f, c среднее %.3f %%" % (w, se["share_gt"], se["mean"]["gt"], se["mean"]["half"], np.mean([r["c"] for r in reps[w]])))
        res["diag_" + w] = dict(share_gt=se["share_gt"], e_gt=se["mean"]["gt"], e_half=se["mean"]["half"])
    return bad, res


def admit(cfg: dict, out: Path, lock: Path, pre=None, k: int | None = None) -> int:
    """Единственный допуск. Боевой путь (`out == ADMIT`): отказ до замка без `FREEZE.json`, при расхождении sha, при seeds ≠ SEEDS.md, без пригодного TUNE.json; замок — до первого расчёта, не снимается."""
    if out.exists() or lock.exists():
        raise SystemExit("%s или %s уже есть — допуск один, повторный запуск отказан до расчёта" % (out.name, lock.name))
    if pre is None and not connected():
        raise SystemExit("W13 (команда GT) не подключена в таблице волн — допуск отказан до расчёта, замок не пишется")
    if out == ADMIT:
        if not _seeds_ok(cfg):
            raise SystemExit("seeds ≠ SEEDS.md (93700–93979) — отказ до замка")
        moved = freeze_diff(FREEZE)
        if moved:
            raise SystemExit("sha кода/файлов ≠ эталону FREEZE.json (%d: %s) — допуск отказан до замка, ничего не записано" % (len(moved), "; ".join(moved[:10])))
        t = json.loads(TUNE.read_text(encoding="utf-8"))
        if not t.get("valid"):
            raise SystemExit("TUNE.json: мир негоден — допуск отказан до замка")
        k = int(t["k"])
    lock.write_text(json.dumps({"v": "wgt-lock-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "seeds": {a: [b[0], b[-1]] for a, b in cfg.items()}, "k": k, "sha256": _shas()}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("замок %s записан до расчёта" % lock.name)
    before = P.snapshot(out.parent, (out.name, lock.name))
    bad = (pre or P.run_pre)()
    b, res = syn(cfg, 1 if k is None else k)
    bad["syn"] = b
    after = P.snapshot(out.parent, (out.name, lock.name))
    changed = sorted(f for f in set(before) | set(after) if before.get(f) != after.get(f))
    ok = not changed and not any(bad.values())
    rec = {"v": "wgt-admit-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "admitted": ok, "fail": {a: x for a, x in bad.items() if x}, "read_only": not changed, "changed_files": changed,
           "snapshot_before": before, "sha256": _shas(), "seeds": {a: [c[0], c[-1]] for a, c in cfg.items()}, "k": k, "result": res}
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print("только чтение: %s %s; записан %s; admit: %s" % (not changed, changed or "", out.name, "ok" if ok else "FAIL " + ", ".join(a for a, x in bad.items() if x)))
    return 0 if ok else 1


def check_admit(name: str) -> int:
    if not ADMIT.exists():
        print("check-admit %s: нет ADMIT.json" % name)
        return 1
    r = json.loads(ADMIT.read_text(encoding="utf-8"))["result"].get(name)
    ok = bool(r and r.get("ok"))
    print("check-admit %s: %s %s" % (name, "ok" if ok else "FAIL", json.dumps(r, ensure_ascii=False)[:300]))
    return 0 if ok else 1


def lock_test() -> list:
    d = SCR / "lock"
    d.mkdir(parents=True, exist_ok=True)
    out, lock, bad, order = d / "ADMIT.json", d / "ADMIT.lock", [], []
    for p in (out, lock):
        if p.exists():
            p.unlink()
    rc = admit(CFG["lock"], out, lock, pre=lambda: order.append(lock.exists()) or {}, k=1)
    lk = json.loads(lock.read_text(encoding="utf-8"))
    bad += [] if order == [True] else ["замок не существовал к началу расчёта"]
    bad += [] if lk["v"] == "wgt-lock-1" and set(lk["sha256"]) == {"files", "closure"} and "models_v2/s18/wgt_core.py" in lk["sha256"]["closure"] else ["содержимое замка"]
    bad += [] if lock.stat().st_mtime <= out.stat().st_mtime else ["порядок записи замок → результат"]
    for what in ("замок и результат", "только замок"):
        if what == "только замок":
            out.unlink()
        try:
            admit(CFG["lock"], out, lock, pre=lambda: bad.append("расчёт при существующем %s" % what) or {}, k=1)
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
        admit(CFG["lock"], out2, lock2, pre=boom, k=1)
    except RuntimeError:
        pass
    bad += [] if lock2.exists() and not out2.exists() else ["исключение в середине: замок снят или записан результат"]
    try:
        admit(CFG["lock"], out2, lock2, pre=lambda: bad.append("расчёт после исключения") or {}, k=1)
        bad.append("повтор после исключения не отказан")
    except SystemExit:
        print("lock-test: после исключения замок остался, результата нет, повтор отказан: True")
    lock2.unlink()
    print("lock-test: первый допуск rc %d; замок до расчёта %s; W13/GT в таблице волн: %s; боевые ADMIT.* существуют: %s" % (rc, order == [True], connected(), ADMIT.exists() or LOCK.exists()))
    return bad + (["боевой ADMIT.* существует"] if ADMIT.exists() or LOCK.exists() else [])


def check() -> int:
    """Только чтение: фиксация, настройка, допуск."""
    bad = freeze_diff() if FREEZE.exists() else ["нет FREEZE.json"]
    t = json.loads(TUNE.read_text(encoding="utf-8")) if TUNE.exists() else {}
    a = json.loads(ADMIT.read_text(encoding="utf-8")) if ADMIT.exists() else {}
    print("check: TUNE k = %s, valid = %s; ADMIT: %s; замок: %s; фиксация: %s" % (t.get("k"), t.get("valid"), ("admitted = %s" % a.get("admitted")) if a else "нет", LOCK.exists(), "ok" if not bad else "; ".join(bad[:5])))
    return 1 if bad else 0


def estimate() -> int:
    i, t0 = P.inp(), time.time()
    P.run_pre()
    pre_t, tot = time.time() - t0, 0.0
    for w, n in dict(a=100, b=50, c=100, g_cal=10, g_stress=10, g_inj=10).items():
        t1 = time.time()
        S.repeat(i, 2, w, 93110)
        dt = time.time() - t1
        tot += n * dt
        print("time: мир %s — %.2f с на повтор × %d = %.0f с" % (w, dt, n, n * dt))
    print("time: --pre %.0f с + миры %.0f с = %.1f мин (+ накладные ~10 %%; --tune — 160 прогонов контроля)" % (pre_t, tot, (pre_t + tot) / 60))
    return 0


def main(argv) -> int:
    if "--pre" in argv:
        j = argv.index("--pre") + 1
        names = [argv[j]] if j < len(argv) and not argv[j].startswith("--") else None
        if names and names[0] not in P.CHECKS:
            return 2
        before = P.snapshot()
        bad = P.run_pre(names)
        ro = P.snapshot() == before
        print("pre: %s (только чтение: %s)" % ("ok" if ro and not any(bad.values()) else "FAIL", ro))
        return 0 if ro and not any(bad.values()) else 1
    if "--tune" in argv:
        return tune()
    if "--freeze" in argv:
        return freeze()
    if "--check-freeze" in argv:
        b = freeze_diff()
        print("check-freeze: %s" % ("ok" if not b else "FAIL " + "; ".join(b[:10])))
        return 1 if b else 0
    if "--admit" in argv:
        return admit(CFG["admit"], ADMIT, LOCK)
    if "--check-admit" in argv:
        return check_admit(argv[argv.index("--check-admit") + 1])
    if "--lock-test" in argv:
        b = lock_test()
        print("lock-test: %s" % ("ok" if not b else "FAIL " + "; ".join(b)))
        return 1 if b else 0
    if "--check" in argv:
        return check()
    if "--time" in argv:
        return estimate()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
