"""W3 команда L: проверки до расчёта (только чтение; `docs/otchety/harj_struct/W3/L/CARD.md` разд. 3–6, `RISKS.md`). Цели t⁺ D_M в потерях не используются: в PIT прохода цель синтетическая;
реальная RV — только во вложении `nest` (воспроизведение сохранённого `rck.parquet`).
Блоки: inputs (даты D_M — sha пакета, окно M = rck, склад, гиперпараметры по сессиям < 2018, конечность z, отсечка R_MAX, диагностика без целей),
nest (память X_m без изменений ⇒ проход = S-RCK побитно; подмена апостериора на P̄ ⇒ const побитно, на argmax ⇒ map побитно; признаки отличаются только c_m, p_m),
pit_feat (порча c, p после d0 не меняет память ≤ d0 ни в одном режиме и гиперпараметры; мутанты: сглаживание, v0 и P̄ по всей выборке, сдвиг с переносом),
pit_walk (синтетическая цель: порча целей t⁺ > D не меняет месяц D; мутант «закрыто + 1»; путь — боевой `r_walk.fit_month`), known (синтетика: ступень, всплеск, шум),
code (запись только после регистрации; `--run` до регистрации — отказ без каталога выходов; CLI без аргументов — отказ), archive (sha складов, контролей, файла ключей и реестра программы до/после).
Запуск: python3 -W ignore -m models_v2.s18.wl_chk --all | --inputs | --nest | --pit-feat | --pit-walk | --known | --code; rc 0 — всё ok."""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import io
import subprocess
import sys

import numpy as np
import pandas as pd

from models_v2.s18 import cm_feat as CF
from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as W
from models_v2.s18 import wl_bocpd as B
from models_v2.s18 import wl_walk as WW

R = WW.ROOT
GUARD = {"R/rck.parquet": "97d6fff2", "RD/rcd.parquet": "88b6b8e2", "CM/feat.parquet": "e31691e0", "C/C_sessions.parquet": "c7141053"}
OTHER = ["data/regen/harj_x1/W5/w5g.parquet", "data/regen/harj_deep/E1/x1.parquet", "data/fwd/models/k1.parquet", "data/fwd/models/k23.parquet",
         "data/regen/harj_struct/W1/A/W1-A1.parquet"]
SHA_TP = "09e01f40b0b7cad96605f3df411ccba151c7ecdaceac78b8b15114ea9523b5ca"
SHA_PAIRS = "eac29f43cafc1add278b50771182b8ec95eadc3dc81f90db7a2a92db562b776d"
PIT_DAYS = ("2019-01-03", "2022-06-01", "2025-01-03")


def _quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def _eq(a, b) -> bool:
    return np.array_equal(np.asarray(a, float), np.asarray(b, float), equal_nan=True)


def _snap() -> dict:
    from models_v2.s18 import w1_reg as REG
    ps = [R / "data/regen/harj_struct" / k for k in GUARD] + [R / p for p in OTHER] + [REG.CKPT, REG.TRIALS]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in ps}


def _iso(s) -> str:
    return "".join(pd.Timestamp(v).date().isoformat() + "\n" for v in s)


def check_inputs() -> list:
    b, r = WW.base(), pd.read_parquet(WW.RCK, columns=["d", "t_plus", "rv"])
    x, feat = b["x"], b["feat"]
    bad = [] if all((x[k].to_numpy() == r[k].to_numpy()).all() for k in ("d", "t_plus", "rv")) else ["окно M ≠ rck (d, t_plus, rv)"]
    tp = hashlib.sha256(_iso(x["t_plus"]).encode()).hexdigest()
    pr = hashlib.sha256("".join("%s,%s\n" % (pd.Timestamp(a).date(), pd.Timestamp(c).date()) for a, c in zip(x["d"], x["t_plus"])).encode()).hexdigest()
    bad += [] if (tp, pr, len(x)) == (SHA_TP, SHA_PAIRS, 2198) else ["даты D_M ≠ sha пакета"]
    i = feat.index.get_indexer(pd.DatetimeIndex(x["d"]))
    bad += [] if (i >= 0).all() else ["d D_M вне сетки сессий"]
    mem = WW.memory()
    pre = feat.index < B.CUT
    for k, s in mem.items():
        f, lx = s["f"], np.log(feat[k].to_numpy(float))
        nonfin = int((~np.isfinite(lx) & (feat.index >= pd.Timestamp("2014-08-27"))).sum())
        rows = f["nr"] > 0
        psum = np.abs(f["P"][rows].sum(axis=1) - 1.0).max()
        print("inputs %s: H = 1/%d (свидетельство до 2018: %s), v0 = %.4f; нефинитных x после 2014-08-27: %d; |ΣP − 1| ≤ %.1e; масса на R_MAX ≤ %.1e; E[r] по P̄ %.2f"
              % (k, round(1 / s["H"]), ", ".join("1/%d %.1f" % (round(1 / h), e) for h, e in s["evs"].items()), s["v0"], nonfin, psum, f["P"][:, -1].max(), float(s["pb"] @ np.arange(1, B.R_MAX + 1))))
        bad += [] if psum < 1e-9 and f["P"][:, -1].max() < 1e-12 and nonfin == 0 else ["%s: апостериор или отсечка" % k]
        kp, kc = np.nanmean(s["k_post"][pre & rows]), np.nanmean(s["k_const"][pre & rows])
        print("   скорость k до 2018: post %.4f, const %.4f (отн. %+.2f %%); на d D_M: %s; доля r̂ ≤ 5 на d D_M: %.3f"
              % (kp, kc, 100 * (kc / kp - 1), ", ".join("%s %.4f" % (m, np.mean(s["k_" + m][i])) for m in B.MODES), float(np.mean(f["rmap"][i] <= 5))))
        bad += [] if abs(kc / kp - 1) <= 0.02 else ["%s: средняя скорость const ≠ post до 2018 (> 2 %%)" % k]
        lrv = np.log(feat["rv"].to_numpy(float))
        zm = np.log(feat[k] / feat[k + "_m"]).to_numpy()
        m = pre & rows & np.isfinite(lrv) & np.isfinite(zm)
        print("   до 2018 (%d сессий): corr(E[r], ln RV_d) %+.3f; corr(энтропия, ln RV_d) %+.3f; corr(z_post, z по X_m) %+.3f"
              % (int(m.sum()), np.corrcoef(f["er"][m], lrv[m])[0, 1], np.corrcoef(f["ent"][m], lrv[m])[0, 1], np.corrcoef((lx - s["mu_post"])[m], zm[m])[0, 1]))
        zs = {mo: lx[i] - s["mu_" + mo][i] for mo in B.MODES}
        for mo, z in zs.items():
            bad += [] if np.isfinite(z).all() else ["%s %s: z нефинитен на d D_M" % (k, mo)]
        print("   на d D_M (вход, без целей): corr(z_post, z режима): %s; corr(z_post, z по X_m) %+.3f"
              % (", ".join("%s %+.3f" % (mo, np.corrcoef(zs["post"], zs[mo])[0, 1]) for mo in B.MODES[1:]), np.corrcoef(zs["post"], zm[i])[0, 1]))
    for mo in B.MODES:
        D = CM.build_data(x, WW.features(mo))
        bad += [] if np.array_equal(D.rv, r["rv"].to_numpy(float)) else ["%s: Data.rv ≠ rck.rv" % mo]
    print("inputs: даты = sha пакета, окно M = rck, гиперпараметры до 2018, z конечен: %s" % (not bad))
    return bad


def check_nest() -> list:
    b, f0 = WW.base(), pd.read_parquet(CF.FEAT_PATH)
    bad = [] if WW.features("orig").equals(f0) else ["features(orig) ≠ feat.parquet"]
    for mo in B.MODES:
        F = WW.features(mo)
        diff = [c for c in f0.columns if not _eq(F[c], f0[c])]
        bad += [] if set(diff) == {"c_m", "p_m"} else ["%s: меняются колонки %s" % (mo, diff)]
        D0, D1 = CM.build_data(b["x"], f0), CM.build_data(b["x"], F)
        dd = [k for k in CM.FIELDS if not np.array_equal(getattr(D0, k), getattr(D1, k))]
        bad += [] if set(dd) == {"zc", "zp"} else ["%s: Data меняет %s" % (mo, dd)]
    for k, s in WW.memory().items():
        f, dates = s["f"], b["feat"].index
        ok_c = _eq(B.level(f, B.weights(f, "post", dates, s["pb"], post=np.tile(s["pb"], (len(f["nr"]), 1)))), s["mu_const"])
        oh = np.zeros_like(f["P"])
        oh[np.arange(len(f["nr"])), np.argmax(f["P"], axis=1)] = 1.0
        ok_m = _eq(B.level(f, B.weights(f, "post", dates, s["pb"], post=oh)), s["mu_map"])
        print("nest %s: апостериор := P̄ ⇒ const побитно: %s; апостериор := argmax ⇒ map побитно: %s" % (k, ok_c, ok_m))
        bad += [] if ok_c and ok_m else ["%s: вложение режимов" % k]
    ctx = WW.ctx_of("orig")
    df = WW.assemble(ctx, _quiet(WW.walk, "nest", ctx))
    ok = W._same(df, pd.read_parquet(WW.RCK))
    print("nest: память X_m без изменений ⇒ проход = rck.parquet побитно: %s" % ok)
    print("nest: признаки отличаются только c_m, p_m; Data — только zc, zp: %s" % (not [m for m in bad if "колонки" in m or "Data" in m]))
    return bad + ([] if ok else ["nest проход ≠ rck"])


def _mem_rows(feat: pd.DataFrame, i0: int) -> np.ndarray:
    mem = WW.memory(feat)
    cols = [mem[k][q][:i0 + 1] for k in ("c", "p") for q in ["mu_" + m for m in B.MODES] + ["k_" + m for m in B.MODES]]
    return np.concatenate(cols + [np.array([mem[k]["H"], mem[k]["v0"]]) for k in ("c", "p")] + [mem[k]["pb"] for k in ("c", "p")])


def _pit_feat_once(i0: int) -> bool:
    f0 = WW.base()["feat"]
    f1 = f0.copy()
    rng = np.random.default_rng(i0)
    for k in ("c", "p"):
        v = f1[k].to_numpy(float).copy()
        v[i0 + 1:] = v[i0 + 1:] * rng.uniform(0.2, 5.0, len(v) - i0 - 1)
        f1[k] = v
    return _eq(_mem_rows(f0, i0), _mem_rows(f1, i0))


def _mut_smooth():
    f0 = B.filt

    def g(*a, **k):
        f = f0(*a, **k)
        for q in ("P", "MU"):
            f[q][:-1] = f[q][1:]                     # состояние сессии s — апостериор после s + 1 (сглаживание на шаг)
        f["nr"][:-1] = f["nr"][1:]
        return f
    B.filt = g


def _mut_v0_all():
    B.v0_of = lambda x, dates: 0.5 * float(np.var(np.diff(np.asarray(x, float)[np.isfinite(x)]), ddof=1))     # v0 по всей выборке


def _mut_pbar_all():
    B.pbar = lambda f, dates: f["P"][f["nr"] > 0].mean(axis=0)                                                 # P̄ по всей выборке


def check_pit_feat() -> list:
    idx, bad = WW.base()["feat"].index, []
    for day in PIT_DAYS:
        i0 = int(idx.get_loc(pd.Timestamp(day)))
        ok = _pit_feat_once(i0)
        print("pit_feat %s: порча c, p после d0 не меняет память ≤ d0 (4 режима, μ̂ и k), H, v0, P̄: %s" % (day, ok))
        bad += [] if ok else ["pit_feat " + day]
    i0 = int(idx.get_loc(pd.Timestamp(PIT_DAYS[0])))
    orig = (B.filt, B.v0_of, B.pbar)
    for name, m in (("сглаживание на шаг", _mut_smooth), ("v0 по всей выборке", _mut_v0_all), ("P̄ по всей выборке", _mut_pbar_all)):
        try:
            m()
            caught = not _pit_feat_once(i0)
        finally:
            B.filt, B.v0_of, B.pbar = orig
        print("pit_feat мутант «%s» пойман: %s" % (name, caught))
        bad += [] if caught else ["мутант не пойман: " + name]
    n, lag = 12, 3
    P = np.zeros((n, B.R_MAX))
    P[np.arange(n), np.arange(n) % 4] = 1.0
    nr, pb = np.full(n, 6), np.r_[0.5, 0.5, np.zeros(B.R_MAX - 2)]
    W0 = B.shift_rows(P, nr, lag, 0, pb)
    ok = np.array_equal(W0[:lag, :2], np.full((lag, 2), 0.5)) and np.array_equal(W0[lag:], P[:n - lag])
    roll = np.concatenate([P[-lag:], P[:-lag]])          # мутант: сдвиг с переносом конца в начало (как np.roll, № 173/181)
    print("pit_feat сдвиг L1c без переноса (известный ответ): %s; мутант «сдвиг с переносом» отличим: %s" % (ok, not np.array_equal(W0, roll)))
    bad += [] if ok and not np.array_equal(W0, roll) else ["сдвиг L1c"]
    return bad + ([] if (B.filt, B.v0_of, B.pbar) == orig else ["подмены не сняты"])


def _syn_x(seed: int = 20261116) -> pd.DataFrame:
    x = WW.base()["x"].copy()
    z = np.random.default_rng(seed).standard_normal(len(x))
    x["rv"] = x["C"].to_numpy(float) * np.exp(0.5 * z - 0.125)
    return x


def _month_res(row: str, x: pd.DataFrame, a: int) -> dict:
    ctx = WW.ctx_of(WW._mode(row), x=x)
    return _quiet(WW.walk, row, ctx, positions=[a])[0][2]


def _same_res(r0: dict, r1: dict) -> bool:
    return all(_eq(np.ravel(r0[k]), np.ravel(r1[k])) for k in ("lam", "w", "G", "c", "m", "theta", "C"))


def check_pit_walk() -> list:
    x = _syn_x()
    ctx = WW.ctx_of("post", x=x)
    act = [a for a, _ in W.month_bounds(ctx) if len(RL.pool_of("CK", ctx.D, x, a)) >= W.MIN_POOL][:3]
    calls, f_m, pool0 = [0], W.fit_month, RL.pool_of
    bad = []

    def cnt(*a, **k):
        calls[0] += 1
        return f_m(*a, **k)
    try:
        W.fit_month = cnt
        for row in ("W3-L1", "W3-L1c"):
            for a in act:
                D = pd.Timestamp(x["d"].iloc[a])
                x1 = x.copy()
                fut = pd.DatetimeIndex(x["t_plus"]) > D
                x1.loc[fut, "rv"] = x1.loc[fut, "rv"] * np.random.default_rng(a).uniform(0.2, 5.0, int(fut.sum()))
                ok = _same_res(_month_res(row, x, a), _month_res(row, x1, a))
                print("pit_walk %s %s: порча синтетических целей t⁺ > D не меняет месяц: %s" % (row, D.date(), ok))
                bad += [] if ok else ["pit_walk %s %s" % (row, D.date())]
        RL.pool_of = lambda arch, Dd, xx, a: np.append(pool0(arch, Dd, xx, a), np.flatnonzero(pd.DatetimeIndex(xx["t_plus"]) > pd.Timestamp(xx["d"].iloc[a]))[:1])
        a = act[0]
        x1 = x.copy()
        fut = pd.DatetimeIndex(x["t_plus"]) > pd.Timestamp(x["d"].iloc[a])
        x1.loc[fut, "rv"] = x1.loc[fut, "rv"] * 5.0
        caught = not _same_res(_month_res("W3-L1", x, a), _month_res("W3-L1", x1, a))
        print("pit_walk мутант «закрыто + 1» пойман: %s" % caught)
        bad += [] if caught else ["мутант «закрыто + 1» не пойман"]
    finally:
        W.fit_month, RL.pool_of = f_m, pool0
    ok = calls[0] > 0 and W.fit_month is f_m and RL.pool_of is pool0
    print("pit_walk: путь — боевой r_walk.fit_month (%d вызовов), подмены сняты: %s" % (calls[0], ok))
    return bad + ([] if ok else ["путь прохода"])


def _syn_dev(kind: str, H: float, reps: int = 100, n: int = 1200, t0: int = 1000) -> np.ndarray:
    """Среднее (по повторам) отклонение памяти от истинного уровня на j = 0, 1, 2, 5, 10 после события; строки — post, const, map; плюс медиана r̂."""
    dates = pd.bdate_range("2014-01-01", periods=n)
    hyp = dates[:t0].append(pd.DatetimeIndex([B.CUT] * (n - t0)))       # P̄ — только по сессиям до события
    seg, J, out = np.zeros(n, int), np.array([0, 1, 2, 5, 10]), []
    for r in range(reps):
        x = np.random.default_rng(1000 + r).standard_normal(n)
        true = np.zeros(n)
        if kind == "step":
            x[t0:] += 3.0
            true[t0:] = 3.0
        else:
            x[t0] += 6.0
        f = B.filt(x, seg, H, 1.0)
        pb = B.pbar(f, hyp)
        out.append([B.level(f, B.weights(f, m, dates, pb))[t0 + J] - true[t0 + J] for m in ("post", "const", "map")] + [f["rmap"][t0 + J]])
    a = np.array(out)
    return np.vstack([a[:, :3].mean(axis=0), np.median(a[:, 3], axis=0)[None, :]])


def check_known() -> list:
    bad = []
    for kind in ("step", "spike"):
        a = _syn_dev(kind, 0.1)
        print("known %s (H 1/10, σ 1, 100 повторов): отклонение памяти на j = 0,1,2,5,10 — post %s; const %s; map %s; медиана r̂ %s"
              % (kind, np.round(a[0], 3), np.round(a[1], 3), np.round(a[2], 3), a[3].astype(int)))
        ok = (np.abs(a[0, 3:]) < np.abs(a[1, 3:])).all()
        bad += [] if ok else ["%s: post не ближе к истинному уровню, чем const, на j ≥ 5" % kind]
        if kind == "step":
            bad += [] if 8 <= a[3, 4] <= 12 and a[3, 0] == 1 else ["ступень: r̂ не следует за режимом"]
    n = 1500
    x = np.random.default_rng(5).standard_normal(n)
    dates, seg = pd.bdate_range("2014-01-01", periods=n), np.zeros(n, int)
    f = B.filt(x, seg, 0.1, 1.0)
    pb = B.pbar(f, dates)
    sd = {m: float(np.std(B.level(f, B.weights(f, m, dates, pb))[300:])) for m in ("post", "const", "map")}
    print("known шум: СКО памяти post %.3f, const %.3f, map %.3f (цена адаптивности; post ≤ 1,5·const и < map)" % (sd["post"], sd["const"], sd["map"]))
    bad += [] if sd["post"] <= 1.5 * sd["const"] and sd["post"] < sd["map"] else ["шум: память post слишком шумная"]
    lv = np.random.default_rng(9).standard_normal(400)
    f1 = B.filt(lv, np.zeros(400, int), 0.1, 1.0)
    lv2 = lv.copy()
    lv2[200:] = lv2[200:] * 3.0 + 7.0
    f2 = B.filt(lv2, np.zeros(400, int), 0.1, 1.0)
    ok = all(_eq(f1[q][:200], f2[q][:200]) for q in ("P", "MU", "nr", "ev"))
    print("known: фильтр прямой — изменение x после s не меняет состояние ≤ s: %s" % ok)
    return bad + ([] if ok else ["фильтр смотрит вперёд"])


def check_code() -> list:
    src = inspect.getsource(WW.run)
    ok1 = 0 <= src.find("guard(row)") < src.find("to_parquet")
    gsrc = inspect.getsource(WW.guard)
    ok1 = ok1 and gsrc.find("use_wave(\"W3\")") < gsrc.find("REG.require")
    existed = WW.OUT_DIR.exists()
    rc0 = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.wl_walk"], cwd=R, capture_output=True).returncode
    outs = sorted(p.stem for p in WW.OUT_DIR.glob("*.parquet")) if WW.OUT_DIR.exists() else []
    from models_v2.s18 import w1_reg as REG
    REG.use_wave("W3")
    reg = set(pd.read_csv(REG.TRIALS, comment="#")["id"])
    pending = [r for r in WW.ROWS if r not in reg]
    rc1 = None
    if pending:
        rc1 = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.wl_walk", "--run", pending[0]], cwd=R, capture_output=True).returncode
    ok2 = set(outs) <= set(WW.ROWS) and all(o in reg for o in outs)
    ok3 = rc1 is None or (rc1 != 0 and WW.OUT_DIR.exists() == existed)
    print("code: guard (W3, реестр) до записи: %s; CLI без аргументов — отказ (rc %d): %s; --run незарегистрированного %s — отказ без каталога выходов: %s; выходы L (%d) — только зарегистрированные id: %s"
          % (ok1, rc0, rc0 != 0, pending[0] if pending else "—", ok3, len(outs), ok2))
    return [] if ok1 and rc0 != 0 and ok2 and ok3 else ["code"]


CHECKS = {"--inputs": check_inputs, "--nest": check_nest, "--pit-feat": check_pit_feat, "--pit-walk": check_pit_walk, "--known": check_known, "--code": check_code}


def main(argv) -> int:
    sel = list(CHECKS) if "--all" in argv else [a for a in argv if a in CHECKS]
    if not sel:
        print("укажите --all или один из %s" % ", ".join(CHECKS))
        return 2
    s0, bad = _snap(), []
    pre = [k for k, v in GUARD.items() if not s0[str(R / "data/regen/harj_struct" / k)].startswith(v)]
    bad += ["sha склада ≠ снимку W1_INFRA: " + ", ".join(pre)] if pre else []
    for a in sel:
        bad += CHECKS[a]()
    same = _snap() == s0
    print("archive: склады, контрольные ряды, файл ключей и реестр до/после равны (%d файлов), sha складов = снимок: %s" % (len(s0), same and not pre))
    bad += [] if same else ["файлы изменены во время проверки"]
    print("wl_chk %s: %s" % (" ".join(sel), "ok" if not bad else "FAIL " + "; ".join(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
