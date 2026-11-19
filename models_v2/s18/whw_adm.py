"""W15-HW, условия допуска, эталон и единственный допуск (карточка `docs/otchety/harj_struct/W15/HW/CARD.md` разд. 8; seeds — `W15/HW/SEEDS.md`). Образец — `wsv_adm` (не меняется, не импортируется).
Только синтетика над W9 (`whw_syn`); реальные цели не участвуют. Вызывается из `whw_chk` (`--smoke`, `--lock-test`, `--freeze`, `--admit`).
Условия (обязательны для W15-HW1; HWd, HWp — та же процедура с другими целями, печать):
  A-B8: средняя цена HW1 к W9 c = 100·(Q(Y, F)/Q(Y, W9) − 1) на активных датах вне маски по 5 реализациям NULL ≤ 0,50 %; A-B8w: то же по 50 ≤ 0,50 %;
  A-NZ: EFF, доля оракула (q̄_W9 − q̄_HW1)/(q̄_W9 − q̄_orc) по средним QLIKE сценария ≥ 0,40 и q̄_HW1 < q̄_W9; A-DEN: (q̄_W9 − q̄_orc)/q̄_W9 ≥ 1 %;
  A-F: F > 0 и конечен во всех прогонах трёх рядов; плюс всё из `whw_chk --pre`.
Справочно (не условия): HWd, HWp во всех мирах; мир PROP; 10 групп по 5 в NULL; R²_shape, sd-доля, ошибка уровня, средняя доля F_L в F;
у какой группы изменился прогноз — средние |ln(Fl/(s·W9))| и |ln(Fs/((1−s)·W9))| на активных датах.
`freeze` — эталон `FREEZE.json` (`"v": "whw-freeze-1"`: sha каждого файла `FILES_FIX` и каждого файла замыкания отдельно); повтор или при `ADMIT.*` — отказ.
`admit` — отказ до замка: при `ADMIT.*`, без W15/HW в таблице волн, без эталона, при расхождении sha (каждый файл, № 192), при seeds ≠ `SEEDS.md`; замок `"v": "whw-lock-1"` — до первого расчёта,
не снимается; результат `"v": "whw-admit-1"`."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from models_v2.s18 import whw_chk as CK
from models_v2.s18 import whw_syn as SY
from models_v2.s18 import whw_walk as SW

B8_MAX, NZ_MIN, DEN_MIN, N_B8 = 0.50, 0.40, 0.01, 5
CFG = {
    "admit": dict(null=tuple(range(95400, 95450)), eff=tuple(range(95450, 95470)), prop=tuple(range(95470, 95480))),
    "smoke": dict(null=tuple(range(84410, 84460)), eff=tuple(range(84460, 84480)), prop=tuple(range(84480, 84490))),
    "lock": dict(null=tuple(range(84490, 84495)), eff=tuple(range(84495, 84497)), prop=(84497,)),
}
VS = tuple(SW.VARS)
LOCKD = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w15/hw/lock")


def _cost(Ds: dict, df) -> tuple:
    a, F = CK.act(df), df["F"].to_numpy()
    fin = bool(np.isfinite(F).all() and (F > 0).all())
    y = Ds["Y"]["y"]
    return 100.0 * (SY.qlike(y[a], F[a]) / SY.qlike(y[a], Ds["F0"][a]) - 1.0), fin, a


def _null(cfg: dict, res: dict) -> list:
    D, bad, cost = CK._D(), [], {v: [] for v in VS}
    for sd in cfg["null"]:
        Ds = SY.with_y(D, SY.null(D, sd))
        for v in VS:
            c, fin, _ = _cost(Ds, CK.run(Ds, v))
            cost[v].append(c)
            bad += [] if fin else ["A-F %s: F не конечен или ≤ 0 (NULL, seed %d)" % (v, sd)]
    for v, c in cost.items():
        c = np.array(c)
        nb = min(N_B8, len(c))
        g = c[: len(c) // nb * nb].reshape(-1, nb).mean(1)
        r = dict(b8=float(c[:nb].mean()), b8_seeds=list(cfg["null"][:nb]), mean_all=float(c.mean()), n_all=len(c), sd=float(c.std(ddof=1)) if len(c) > 1 else 0.0,
                 groups_over=int((g > B8_MAX).sum()), groups=len(g), group_min=float(g.min()), group_max=float(g.max()), per_seed=[round(float(x), 6) for x in c])
        res["null_" + v] = r
        print("%s %s: B8 (seeds %d…%d) = %.3f %% (≤ %.2f); среднее по %d = %.3f %%; sd %.3f; групп по 5 с B8 > %.2f — %d из %d [min %.3f; max %.3f]"
              % ("A-B8/A-B8w" if v == "hw1" else "справочно", SW.VARS[v]["id"], cfg["null"][0], cfg["null"][nb - 1], r["b8"], B8_MAX, r["n_all"], r["mean_all"], r["sd"], B8_MAX,
                 r["groups_over"], r["groups"], r["group_min"], r["group_max"]))
        if v == "hw1":
            bad += [] if r["b8"] <= B8_MAX else ["A-B8 W15-HW1: %.3f %% > %.2f %%" % (r["b8"], B8_MAX)]
            bad += [] if r["mean_all"] <= B8_MAX else ["A-B8w W15-HW1: %.3f %% > %.2f %%" % (r["mean_all"], B8_MAX)]
    return bad


def _groups(df, a) -> tuple:
    """Средние |ln(Fl/(s·W9))| и |ln(Fs/((1−s)·W9))| на активных датах (у HWd короткой части нет — NaN)."""
    s, W = df["s"].to_numpy()[a], df["W9"].to_numpy()[a]
    gl = float(np.mean(np.abs(np.log(df["Fl"].to_numpy()[a] / (s * W)))))
    fs = df["Fs"].to_numpy()[a]
    gs = float(np.mean(np.abs(np.log(fs / ((1.0 - s) * W))))) if (fs > 0).all() and (s < 1).all() else float("nan")
    return gl, gs


def _world(cfg: dict, wn: str, res: dict) -> list:
    D, bad = CK._D(), []
    orc = SY.oracle(D, wn)
    lo = np.log(orc / D["F0"])
    q, sh, sdr, lev, fpf, gls, gss = ({v: [] for v in VS} for _ in range(7))
    q0, qo = [], []
    for sd in cfg[wn]:
        Ds = SY.with_y(D, SY.WORLDS[wn](D, sd))
        for v in VS:
            df = CK.run(Ds, v)
            _, fin, a = _cost(Ds, df)
            la, o = df["lnA"].to_numpy()[a], lo[a]
            q[v].append(SY.qlike(Ds["Y"]["y"][a], df["F"].to_numpy()[a]))
            sh[v].append(1.0 - float(np.var(la - o)) / float(np.var(o)))
            sdr[v].append(float(np.std(la)) / float(np.std(o)))
            lev[v].append(float(np.mean(la - o)))
            fpf[v].append(float(np.mean((df["Fl"] / df["F"]).to_numpy()[a])))
            gl, gs = _groups(df, a)
            gls[v].append(gl)
            gss[v].append(gs)
            bad += [] if fin else ["A-F %s: F не конечен или ≤ 0 (%s, seed %d)" % (v, wn, sd)]
        q0.append(SY.qlike(Ds["Y"]["y"][a], Ds["F0"][a]))
        qo.append(SY.qlike(Ds["Y"]["y"][a], orc[a]))
    m0, mo = float(np.mean(q0)), float(np.mean(qo))
    den = (m0 - mo) / m0
    res["%s_den" % wn] = dict(q_W9=m0, q_orc=mo, den_rel=den, seeds=[cfg[wn][0], cfg[wn][-1]])
    print("%s [%s]: q̄_W9 %.6f, q̄_orc %.6f; относительный знаменатель %.3f %% (≥ %.0f %%)" % ("A-DEN" if wn == "eff" else "справочно", wn, m0, mo, 100 * den, 100 * DEN_MIN))
    if wn == "eff":
        bad += [] if den >= DEN_MIN else ["A-DEN: знаменатель %.3f %% < %.0f %% — мир непригоден" % (100 * den, 100 * DEN_MIN)]
    for v in VS:
        mv = float(np.mean(q[v]))
        r = dict(q=mv, share_oracle=(m0 - mv) / (m0 - mo), vs_W9_pct=100 * (mv / m0 - 1), r2_shape=float(np.mean(sh[v])), sd_ratio_mean=float(np.mean(sdr[v])),
                 sd_ratio_min=float(np.min(sdr[v])), level_err=float(np.mean(lev[v])), fl_share=float(np.mean(fpf[v])), dln_slow=float(np.mean(gls[v])),
                 dln_short=float(np.mean(gss[v])), sd_share_by_rep=float(np.std([(m0 - x) / (m0 - mo) for x in q[v]], ddof=1)))
        res["%s_%s" % (wn, v)] = r
        cond = wn == "eff" and v == "hw1"
        print("%s [%s] %s: доля оракула %.3f (sd по повторам %.3f); к W9 %+.2f %%; R²_shape %.3f; sd(ln A)/sd(ln A*) %.3f (min %.3f); ошибка уровня %+.4f; доля F_L в F %.3f; "
              "|Δ ln| медленной части %.3f, короткой %.3f" % ("A-NZ" if cond else "справочно", wn, SW.VARS[v]["id"], r["share_oracle"], r["sd_share_by_rep"], r["vs_W9_pct"], r["r2_shape"],
                                                             r["sd_ratio_mean"], r["sd_ratio_min"], r["level_err"], r["fl_share"], r["dln_slow"], r["dln_short"]))
        if cond:
            bad += [] if r["share_oracle"] >= NZ_MIN and mv < m0 else ["A-NZ W15-HW1: доля %.3f < %.2f или не лучше W9" % (r["share_oracle"], NZ_MIN)]
    if wn == "eff":
        print("справочно [eff]: доля HW1 − доля HWd = %+.3f; доля HWp − доля HWd = %+.3f" % (res["eff_hw1"]["share_oracle"] - res["eff_hwd"]["share_oracle"],
                                                                                  res["eff_hwp"]["share_oracle"] - res["eff_hwd"]["share_oracle"]))
    return bad


def syn(cfg: dict) -> tuple:
    """-> (bad, res): A-B8, A-B8w, A-NZ, A-DEN, A-F и справочный мир PROP."""
    res = {}
    bad = _null(cfg, res) + _world(cfg, "eff", res) + _world(cfg, "prop", res)
    res["A-F"] = dict(ok=not any(b.startswith("A-F") for b in bad))
    return bad, res


def _shas() -> dict:
    from models_v2.s18 import whw_model  # noqa: F401  замыкание одинаково при `--freeze` и `--admit`
    return {"files": {f: CK.sha(CK.WD.ROOT / f) for f in CK.FILES_FIX}, "closure": CK.closure()}


def freeze_diff(path: Path = CK.FREEZE) -> list:
    """Расхождения текущих sha с эталоном: каждый файл `FILES_FIX` и каждый файл замыкания отдельно (без слияния словарей, № 192); нет эталона — расхождение."""
    if not path.exists():
        return ["нет %s (эталон пишет `--freeze` при фиксации)" % path.name]
    fr = json.loads(path.read_text(encoding="utf-8"))
    if fr.get("v") != "whw-freeze-1" or set(fr.get("sha256", {})) != {"files", "closure"} or list(fr["sha256"]["files"]) != CK.FILES_FIX:
        return ["%s: формат ≠ whw-freeze-1 или список файлов ≠ FILES_FIX" % path.name]
    cur, bad = _shas(), []
    for part in ("files", "closure"):
        old, new = fr["sha256"][part], cur[part]
        bad += ["%s: %s %s" % (part, k, "нет в текущем дереве" if k not in new else "sha изменён") for k in old if new.get(k) != old[k]]
        bad += ["%s: %s нет в эталоне" % (part, k) for k in new if k not in old]
    return bad


def freeze(path: Path = CK.FREEZE, admit_out: Path = CK.ADMIT, admit_lock: Path = CK.LOCK) -> int:
    if path.exists() or admit_out.exists() or admit_lock.exists():
        raise SystemExit("%s или ADMIT.* уже есть — эталон один и пишется до допуска, отказ" % path.name)
    s = _shas()
    miss = [f for f in CK.FILES_FIX if s["files"][f] == "нет"] + [k for k, v in s["closure"].items() if v == "нет"]
    if miss:
        raise SystemExit("нет файлов фиксации %s — эталон не пишется" % miss)
    path.write_text(json.dumps({"v": "whw-freeze-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "sha256": s}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("эталон %s записан: файлов %d, замыкание %d" % (path.name, len(s["files"]), len(s["closure"])))
    return 0


def _seeds_ok(cfg: dict) -> bool:
    return [s for v in cfg.values() for s in v] == list(range(95400, 95480))


def admit(cfg: dict, out: Path, lock: Path, pre=None, freeze_path: Path = CK.FREEZE) -> int:
    """Единственный допуск. Отказ до замка: замок или результат есть; без W15/HW в таблице волн; боевой путь — seeds ≠ SEEDS.md; эталон нет или sha расходятся.
    Замок — до первого расчёта, не снимается. `pre` — подмена набора проверок (только `--lock-test`)."""
    if out.exists() or lock.exists():
        raise SystemExit("%s или %s уже есть — допуск один, повторный запуск отказан до расчёта" % (out.name, lock.name))
    if pre is None and not CK.connected():
        raise SystemExit("W15 / HW нет в таблице волн — допуск отказан до расчёта, замок не пишется")
    if out == CK.ADMIT and not _seeds_ok(cfg):
        raise SystemExit("seeds ≠ SEEDS.md (95400–95479) — отказ до замка")
    moved = freeze_diff(freeze_path)
    if moved:
        raise SystemExit("sha кода/файлов ≠ эталону %s (%d: %s) — допуск отказан до замка, ничего не записано" % (freeze_path.name, len(moved), "; ".join(moved[:10])))
    lock.write_text(json.dumps({"v": "whw-lock-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "seeds": {k: [v[0], v[-1]] for k, v in cfg.items()}, "sha256": _shas()},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print("замок %s записан до расчёта" % lock.name)
    before = CK.snapshot(out.parent, (out.name, lock.name, freeze_path.name))
    bad = (pre or CK.pre)()
    print("ДОПУСК: seeds %s" % {k: "%d…%d" % (v[0], v[-1]) for k, v in cfg.items()})
    b, res = syn(cfg)
    bad["syn"] = b
    ro = CK.snapshot(out.parent, (out.name, lock.name, freeze_path.name)) == before
    ok = ro and not any(bad.values())
    rec = {"v": "whw-admit-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "admitted": ok, "fail": {k: x for k, x in bad.items() if x}, "read_only": ro,
           "sha256": _shas(), "seeds": {k: [v[0], v[-1]] for k, v in cfg.items()}, "result": res}
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print("только чтение до и после равны: %s; записан %s; admit: %s" % (ro, out.name, "ok" if ok else "FAIL " + ", ".join(k for k, x in bad.items() if x)))
    return 0 if ok else 1


def lock_test() -> list:
    """Замок, эталон и единственность на временных путях scratchpad `w15/hw/lock/` (seeds разработки `CFG["lock"]`); проверки `--pre` заменены пустым набором."""
    d = LOCKD
    d.mkdir(parents=True, exist_ok=True)
    fr, out, lock, bad = d / "FREEZE.json", d / "ADMIT.json", d / "ADMIT.lock", []
    for p in d.glob("*"):
        p.unlink()
    try:
        admit(CFG["lock"], out, lock, pre=lambda: bad.append("расчёт без эталона") or {}, freeze_path=fr)
        bad.append("допуск без эталона не отказан")
    except SystemExit as e:
        print("lock-test: без эталона допуск отказан до замка (замок записан: %s): %s" % (lock.exists(), e))
    bad += [] if not lock.exists() and not out.exists() else ["без эталона записан замок или результат"]
    freeze(fr, out, lock)
    try:
        freeze(fr, out, lock)
        bad.append("повторный --freeze не отказан")
    except SystemExit as e:
        print("lock-test: повторный --freeze отказан: %s" % e)
    order = []
    rc = admit(CFG["lock"], out, lock, pre=lambda: order.append(lock.exists()) or {}, freeze_path=fr)
    rec, lk = json.loads(out.read_text(encoding="utf-8")), json.loads(lock.read_text(encoding="utf-8"))
    bad += [] if order == [True] else ["замок не существовал к началу расчёта"]
    bad += [] if lk["v"] == "whw-lock-1" and lk["seeds"]["null"] == [84490, 84494] and "closure" in lk["sha256"] else ["содержимое замка"]
    bad += [] if rec["v"] == "whw-admit-1" and "null_hw1" in rec["result"] and lock.stat().st_mtime <= out.stat().st_mtime else ["содержимое результата или порядок записи"]
    for what in ("замок и результат", "только замок"):
        if what == "только замок":
            out.unlink()
        b0 = out.exists()
        try:
            admit(CFG["lock"], out, lock, pre=lambda: bad.append("расчёт начат при существующем %s" % what) or {}, freeze_path=fr)
            bad.append("повтор при существующем %s не отказан" % what)
        except SystemExit as e:
            print("lock-test: повтор при существующем %s отказан до расчёта: %s" % (what, e))
        bad += [] if out.exists() == b0 else ["повтор изменил наличие результата (%s)" % what]
    for p in (out, lock):
        if p.exists():
            p.unlink()
    try:
        freeze(fr, out, lock)
        bad.append("повторный --freeze после допуска не отказан")
    except SystemExit:
        pass
    m = json.loads(fr.read_text(encoding="utf-8"))
    k0 = CK.FILES_FIX[0]
    m["sha256"]["files"][k0] = "0" * 64
    fr2 = d / "FREEZE2.json"
    fr2.write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
    try:
        admit(CFG["lock"], out, lock, pre=lambda: bad.append("расчёт при чужом sha") or {}, freeze_path=fr2)
        bad.append("допуск при расхождении sha не отказан")
    except SystemExit as e:
        print("lock-test: при расхождении sha (%s) отказ до замка (замок записан: %s): %s" % (k0, lock.exists(), str(e)[:120]))
    bad += [] if not lock.exists() else ["при расхождении sha записан замок"]
    lock2, out2 = d / "ADMIT2.lock", d / "ADMIT2.json"

    def boom():
        raise RuntimeError("исключение в середине допуска (подложено)")
    try:
        admit(CFG["lock"], out2, lock2, pre=boom, freeze_path=fr)
    except RuntimeError:
        pass
    bad += [] if lock2.exists() and not out2.exists() else ["исключение в середине: замок снят или записан результат"]
    try:
        admit(CFG["lock"], out2, lock2, pre=lambda: bad.append("расчёт после исключения") or {}, freeze_path=fr)
        bad.append("повтор после исключения не отказан")
    except SystemExit:
        print("lock-test: после исключения в середине замок остался, результата нет, повтор отказан: True")
    try:
        admit(CFG["smoke"], CK.ADMIT, d / "ADMIT3.lock", pre=lambda: bad.append("расчёт при чужих seeds") or {}, freeze_path=fr)
        bad.append("боевой путь с seeds разработки не отказан")
    except SystemExit as e:
        print("lock-test: боевой путь с seeds ≠ SEEDS.md отказан до замка: %s" % e)
    for p in d.glob("*"):
        p.unlink()
    boev = [p.name for p in (CK.ADMIT, CK.LOCK, CK.FREEZE) if p.exists()]
    print("lock-test: первый допуск rc %d; замок до расчёта %s; боевые FREEZE.json, ADMIT.* существуют: %s" % (rc, order == [True], boev or "нет"))
    return bad + (["боевой %s существует" % boev] if boev else [])
