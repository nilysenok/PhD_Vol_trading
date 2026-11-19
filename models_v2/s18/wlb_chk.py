"""W15-LB, синтетика допуска, хвост, фиксация и единственный допуск (карточка `docs/otchety/harj_struct/W15/LB/CARD.md`, разд. 9–10; гейты `W15/LB/GATES.md`; seeds — `W15/LB/SEEDS.md`).
Образец — `wbd_chk` (не меняется). Проверки до фиксации — `wlb_pre`. Только синтетика над W9 (кадр `wlb_walk.syn_frame`, rv = NaN).
- `--pre [имя]` — проверки `wlb_pre` (inputs, known, nest, oos, pit, reg, scan); только чтение.
- `--smoke` — тот же код условий допуска на seeds разработки (84610…84684); **не допуск**, ничего не пишет.
- `--tail` — чувствительность к редким большим ошибкам (диагностика, CARD разд. 9; seeds 84693…84697); ничего не пишет.
- `--freeze` — эталон sha (`FREEZE.json`: файлы `FILES_FIX` и отдельно замыкание импортов и входов, без слияния словарей, № 192); повтор или при `ADMIT.*` — отказ; `--check-freeze` — сверка.
- `--admit` — единственный допуск (только координатор): отказ до замка при `ADMIT.*`, без W15/LB в таблице волн, без `FREEZE.json` или при расхождении sha, при seeds ≠ SEEDS.md;
  замок `ADMIT.lock` (`"v": "wlb-lock-1"`) до первого расчёта, не снимается; итог `ADMIT.json` (`"v": "wlb-admit-1"`, снимок «до», отличия по объединению ключей).
- `--lock-test` — замок и единственность на копии в scratchpad `w15/lb/lock/` (seeds разработки); `--check` — состояние фиксации и допуска, только чтение.
Условия (все обязательны; процедура W15-LB1): A-B8 — средняя цена шума LB1 к W9 на активных датах вне маски по первым 5 реализациям нуля ≤ 0,50 %; A-B8w — по 50 ≤ 0,50 %;
A-NZ — мир хвоста, 20 реализаций: доля = (q̄_W9 − q̄_LB1)/(q̄_W9 − q̄_orc) ≥ 0,40, q̄_LB1 < q̄_W9, знаменатель ≥ 0,002; A-F — F > 0 и конечен во всех прогонах; плюс `--pre`.
Контроли LB0, LBc, LBn, LBd, логнормальный мир, R²_shape, sd ln(J/J₀) — справочно (печать и файл).
Запуск: python3 -W ignore -m models_v2.s18.wlb_chk --pre [имя] | --smoke | --tail | --freeze | --check-freeze | --admit | --lock-test | --check"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from models_v2.s18 import r_loss as RL  # noqa: E402
from models_v2.s18 import wlb_pre as P  # noqa: E402
from models_v2.s18 import wlb_syn as SY  # noqa: E402
from models_v2.s18 import wlb_walk as WW  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402

ROOT, OUTD = P.ROOT, P.OUTD
ADMIT, LOCK, FREEZE = OUTD / "ADMIT.json", OUTD / "ADMIT.lock", OUTD / "FREEZE.json"
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w15/lb")
B8_MAX, NZ_MIN, DEN_MIN, N_B8 = 0.50, 0.40, 0.002, 5
_R = lambda a, b: tuple(range(a, b))  # noqa: E731
CFG = {"admit": dict(null=_R(95600, 95650), eff=_R(95650, 95670), ln=_R(95670, 95675)),
       "smoke": dict(null=_R(84610, 84660), eff=_R(84660, 84680), ln=_R(84680, 84685)),
       "lock": dict(null=_R(84685, 84690), eff=_R(84690, 84692), ln=_R(84692, 84693))}
TAIL = dict(null=(84693, 84694), eff=(84695, 84696), up=(84697,))
FILES_FIX = ["models_v2/s18/wlb_%s.py" % m for m in ("data", "walk", "syn", "pre", "chk")] + ["docs/otchety/harj_struct/W15/LB/%s" % f for f in ("CARD.md", "DIFF.md", "SEEDS.md", "GATES.md", "RISKS.md", "REG.json")]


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
    if fr.get("v") != "wlb-freeze-1" or set(fr.get("sha256", {})) != {"files", "closure"} or list(fr["sha256"]["files"]) != FILES_FIX:
        return ["%s: формат ≠ wlb-freeze-1 или список файлов ≠ FILES_FIX" % path.name]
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
    _wx(path, json.dumps({"v": "wlb-freeze-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "sha256": s}, ensure_ascii=False, indent=1))
    print("эталон %s записан: файлов %d, замыкание %d" % (path.name, len(s["files"]), len(s["closure"])))
    return 0


def _run(Ds: dict, v: str):
    df = WW.assemble(Ds, v, WW.walk(Ds, v))
    return (df["active"] & ~df["masked"]).to_numpy(), df


def _null(cfg: dict, res: dict) -> list:
    D, bad = P.frame(), []
    cost = {v: [] for v in WW.VARS}
    for sd in cfg["null"]:
        Ds = KS.with_rv(D, SY.null(D, sd))
        for v in WW.VARS:
            a, df = _run(Ds, v)
            Fv = df["F"].to_numpy()
            bad += [] if np.isfinite(Fv).all() and (Fv > 0).all() else ["A-F %s: F не конечен или ≤ 0 (нуль, seed %d)" % (v, sd)]
            cost[v].append(100.0 * (KS.qlike(Ds["rv"][a], Fv[a]) / KS.qlike(Ds["rv"][a], Ds["F0"][a]) - 1.0))
    for v, c in cost.items():
        c = np.array(c)
        nb = min(N_B8, len(c))
        g = c[: len(c) // nb * nb].reshape(-1, nb).mean(1)
        r = dict(b8=float(c[:nb].mean()), mean_all=float(c.mean()), n_all=len(c), sd=float(c.std(ddof=1)) if len(c) > 1 else 0.0, groups_over=int((g > B8_MAX).sum()), groups=len(g),
                 group_min=float(g.min()), group_max=float(g.max()), per_seed=[round(float(x), 6) for x in c])
        res["null_" + v] = r
        main = v == "lb1"
        print("%s %s: B8 (первые %d) = %.3f %% (≤ %.2f); среднее по %d = %.3f %%; sd %.3f; групп по 5 > %.2f: %d из %d [min %.3f; max %.3f]"
              % ("A-B8/A-B8w" if main else "справочно", WW.VARS[v]["id"], nb, r["b8"], B8_MAX, r["n_all"], r["mean_all"], r["sd"], B8_MAX, r["groups_over"], r["groups"], r["group_min"], r["group_max"]))
        if main:
            bad += [] if r["b8"] <= B8_MAX else ["A-B8 LB1: %.3f %% > %.2f %%" % (r["b8"], B8_MAX)]
            bad += [] if r["mean_all"] <= B8_MAX else ["A-B8w LB1: %.3f %% > %.2f %%" % (r["mean_all"], B8_MAX)]
    return bad


def _world(seeds, gen, orc_of, key: str, res: dict, main: bool) -> list:
    """Мир с эффектом: доли всех рядов к доступному оракулу; R²_shape, sd-доля, ошибка уровня; sd ln(J/J₀) у LB1. main — условие A-NZ у LB1."""
    D, bad = P.frame(), []
    orc = orc_of(D)
    g = np.log(orc / D["F0"])
    q = {v: [] for v in WW.VARS}
    sh, sdr, lev, rat = ({v: [] for v in WW.VARS} for _ in range(4))
    q0, qo = [], []
    for sd in seeds:
        Ds = KS.with_rv(D, gen(D, sd))
        for v in WW.VARS:
            a, df = _run(Ds, v)
            Fv = df["F"].to_numpy()
            bad += [] if np.isfinite(Fv).all() and (Fv > 0).all() else ["A-F %s: F не конечен или ≤ 0 (%s, seed %d)" % (v, key, sd)]
            la, o = df["lnA"].to_numpy()[a], g[a]
            q[v].append(KS.qlike(Ds["rv"][a], Fv[a]))
            sh[v].append(1.0 - float(np.var(la - o)) / float(np.var(o)))
            sdr[v].append(float(np.std(la)) / float(np.std(o)))
            lev[v].append(float(np.mean(la - o)))
            rat[v].append(float(np.std((df["lnJ"] - df["lnJ0"]).to_numpy()[a])) if v == "lb1" else np.nan)
        q0.append(KS.qlike(Ds["rv"][a], Ds["F0"][a]))
        qo.append(KS.qlike(Ds["rv"][a], orc[a]))
    m0, mo = float(np.mean(q0)), float(np.mean(qo))
    den = m0 - mo
    res[key + "_world"] = dict(q_W9=m0, q_orc=mo, den=den, sd_g=float(np.std(g[~D["mask_lb"]])), n=len(seeds))
    print("мир «%s»: sd(g) = %.4f; q̄_W9 = %.6f, q̄_orc = %.6f, знаменатель %.6f (≥ %.3f)" % (key, res[key + "_world"]["sd_g"], m0, mo, den, DEN_MIN))
    if main:
        bad += [] if den >= DEN_MIN else ["A-NZ: знаменатель %.6f < %.3f" % (den, DEN_MIN)]
    for v in WW.VARS:
        mv = float(np.mean(q[v]))
        r = dict(q=mv, share=(m0 - mv) / den, r2_shape=float(np.mean(sh[v])), r2_shape_min=float(np.min(sh[v])), sd_ratio_mean=float(np.mean(sdr[v])), sd_ratio_min=float(np.min(sdr[v])),
                 level_err=float(np.mean(lev[v])), vs_W9_pct=100 * (mv / m0 - 1), share_per_seed_sd=float(np.std([(a0 - b) / den for a0, b in zip(q0, q[v])], ddof=1)) if len(q0) > 1 else 0.0,
                 sd_ln_J_over_J0=float(np.mean(rat[v])) if v == "lb1" else None)
        res[key + "_" + v] = r
        is_main = main and v == "lb1"
        print("%s %s: доля %.3f (sd по повторам %.3f); R²_shape %.3f (min %.3f); sd(ln A)/sd(g) %.3f (min %.3f); ошибка уровня %+.4f; к W9 %.3f %%%s"
              % ("A-NZ" if is_main else "справочно", WW.VARS[v]["id"], r["share"], r["share_per_seed_sd"], r["r2_shape"], r["r2_shape_min"], r["sd_ratio_mean"], r["sd_ratio_min"], r["level_err"],
                 r["vs_W9_pct"], "; sd ln(J/J₀) %.4f" % r["sd_ln_J_over_J0"] if v == "lb1" else ""))
        if is_main:
            bad += [] if r["share"] >= NZ_MIN and mv < m0 else ["A-NZ LB1: доля %.3f < %.2f или не лучше W9" % (r["share"], NZ_MIN)]
    return bad


def syn(cfg: dict) -> tuple:
    res = {}
    bad = _null(cfg, res) + _world(cfg["eff"], SY.eff, SY.oracle, "eff", res, True)
    _world(cfg["ln"], SY.lnorm, SY.lnorm_oracle, "ln", res, False)       # логнормальный мир — только диагностика
    return bad, res


def tail(seeds: dict = TAIL) -> list:
    """Чувствительность к редким большим ошибкам (CARD разд. 9): по активным месяцам — доля 1 % крупнейших e^{r} в Σ e^{r} на Ω; ln J₀ и sd ln J(z) на R со всеми остатками и без 1 %."""
    D, rows = P.frame(), []
    Zm = D["Z"]["main"][:, WW.ZCOL]
    for key, gen in (("null", SY.null), ("eff", SY.eff), ("up", lambda D_, s: SY.eff(D_, s, k=2.0))):     # up — скачки вверх κ = +2 (CARD разд. 12, раскрытие 2)
        for sd in seeds[key]:
            Ds = KS.with_rv(D, gen(D, sd))
            e = np.log(Ds["rv"] / Ds["F0"])
            top, dj0, sdf, sdt = [], [], [], []
            for a, b, r in WW.walk(Ds, "lb1"):
                if not r["active"]:
                    continue
                Pp = RL.pool_of("CK", None, Ds["x"], a)
                T = Pp[~Ds["mask_lb"][Pp]]
                R = np.arange(a, b)
                R = R[~Ds["mask_lb"][R]]
                rr, Om, _ = WW.oos(e, Zm, T)
                x = np.exp(rr)
                keep = x < np.quantile(x, 0.99)
                top.append(float(x[~keep].sum() / x.sum()))
                dj0.append(float(np.log(x.mean()) - np.log(x[keep].mean())))
                if len(R) < 2:       # месяц, все строки которого в маске (2022-04): разброс на R не определён
                    continue
                XO, XR = WW.M.std(Zm[Om], Zm[R])
                XOk, XRk = WW.M.std(Zm[Om][keep], Zm[R])
                sdf.append(float(np.std(XR @ WW.QM.fit_point(XO, x, WW.LAM))))
                sdt.append(float(np.std(XRk @ WW.QM.fit_point(XOk, x[keep], WW.LAM))))
            rows.append((key, sd, np.mean(top), np.mean(dj0), np.max(np.abs(dj0)), np.mean(sdf), np.mean(sdt)))
            print("tail [%s %d]: месяцев %d; доля 1 %% крупнейших e^{r} в Σ e^{r} %.3f; ln J₀ (все − без 1 %%) среднее %.4f, max %.4f; sd ln J(z) на R: все %.4f, без 1 %% %.4f"
                  % (key, sd, len(top), *rows[-1][2:]))
    return []


def _seeds_ok(cfg: dict) -> bool:
    return list(cfg["null"]) == list(range(95600, 95650)) and list(cfg["eff"]) == list(range(95650, 95670)) and list(cfg["ln"]) == list(range(95670, 95675))


def admit(cfg: dict, out: Path, lock: Path, pre=None) -> int:
    """Единственный допуск. Боевой путь (`out == ADMIT`): отказ до замка без подключения, без `FREEZE.json`, при расхождении sha, при seeds ≠ SEEDS.md; замок — до первого расчёта, не снимается."""
    if out.exists() or lock.exists():
        raise SystemExit("%s или %s уже есть — допуск один, повторный запуск отказан до расчёта" % (out.name, lock.name))
    if pre is None and not P.connected():
        raise SystemExit("W15 (команда LB) не подключена в таблице волн — допуск отказан до расчёта, замок не пишется")
    if out == ADMIT:
        if not _seeds_ok(cfg):
            raise SystemExit("seeds ≠ SEEDS.md (95600…95674) — отказ до замка")
        moved = freeze_diff(FREEZE)
        if moved:
            raise SystemExit("sha ≠ эталону FREEZE.json (%d: %s) — допуск отказан до замка, ничего не записано" % (len(moved), "; ".join(moved[:10])))
    lock.write_text(json.dumps({"v": "wlb-lock-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "seeds": {k: [v[0], v[-1]] for k, v in cfg.items()}, "sha256": _shas()},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print("замок %s записан до расчёта" % lock.name)
    before = P.snapshot(out.parent, (out.name, lock.name, FREEZE.name))
    bad = (pre or P.run_pre)()
    b, res = syn(cfg)
    bad["syn"] = b
    after = P.snapshot(out.parent, (out.name, lock.name, FREEZE.name))
    changed = sorted(f for f in set(before) | set(after) if before.get(f) != after.get(f))
    ok = not changed and not any(bad.values())
    rec = {"v": "wlb-admit-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "admitted": ok, "fail": {k: x for k, x in bad.items() if x}, "read_only": not changed, "changed_files": changed,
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
    bad += [] if lk["v"] == "wlb-lock-1" and set(lk["sha256"]) == {"files", "closure"} and "models_v2/s18/wlb_walk.py" in lk["sha256"]["closure"] else ["содержимое замка"]
    bad += [] if rec["v"] == "wlb-admit-1" and "null_lb1" in rec["result"] and lock.stat().st_mtime <= out.stat().st_mtime else ["содержимое результата или порядок записи"]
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
    print("lock-test: первый допуск rc %d; замок до расчёта %s; W15/LB в таблице волн: %s; боевые ADMIT.* существуют: %s" % (rc, order == [True], P.connected(), ADMIT.exists() or LOCK.exists()))
    return bad + (["боевой ADMIT.* существует"] if ADMIT.exists() or LOCK.exists() else [])


def check() -> int:
    bad = freeze_diff() if FREEZE.exists() else ["нет FREEZE.json"]
    a = json.loads(ADMIT.read_text(encoding="utf-8")) if ADMIT.exists() else {}
    print("check: ADMIT: %s; замок: %s; W15/LB подключена: %s; фиксация: %s" % (("admitted = %s" % a.get("admitted")) if a else "нет", LOCK.exists(), P.connected(), "ok" if not bad else "; ".join(bad[:5])))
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
    mode = next((m for m in ("pre", "smoke", "tail", "lock-test") if "--" + m in argv), None)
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
    elif mode == "tail":
        print("ЧУВСТВИТЕЛЬНОСТЬ К РЕДКИМ БОЛЬШИМ ОШИБКАМ (диагностика, seeds разработки): %s" % TAIL)
        bad = {"tail": tail()}
    else:
        bad = {"lock": lock_test()}
    ro = P.snapshot() == before
    ok = ro and not any(bad.values())
    print("только чтение (реестр, ключи, rck, склад K, W9-U1n, документы W9/X и W15/LB кроме ADMIT.*, FREEZE.json; выходов W15/LB нет: %s) до и после равны: %s" % (not WW.OUT.exists(), ro))
    print("%s: %s" % (mode, "ok" if ok else "FAIL " + ", ".join(k for k, b in bad.items() if b)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
