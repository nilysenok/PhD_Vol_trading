"""W1-E-CHK (Ж-274 п. 6, команда E): проверки до расчёта. Только чтение: в `data/regen/harj_struct/W1/E/` и в склад ничего не пишется (sha до/после).
До регистрации обучение δ идёт только на синтетической RV (`RL.ell` на реальных целях t⁺ D_M не считается).
Проверки (`--all` — все по порядку, rc 0 только если все ok):
- `dates` — даты, цель и масштаб: d, t_plus, rv окна M = rck побитно; sha t⁺ и пар = пакету (`w1_eval_cfg.T_SHA`, `P_SHA`); F_fr из ln_f(ln rck.C) = rck.F_fr (≤ 1e-12 отн.).
- `store` — склад: версия, sha кода и склада (`we_data.load`); sha входных баров и `feat.parquet` = манифесту.
- `screen` — экран дубля по входам (без цели): медиана R² PIT-ортогонализации на днях D_M ≤ 0,64, |corr(ρ, X)| ≤ 0,8 для u, avg, rs, ln c.
- `ctrl` — контроль W1-E1b: набор значений a каждой акции-дня побитно равен исходному (сортировка), смещение k ∈ [6, 46] и зависит только от (i, d) (префикс дат даёт те же k), поворот не тождественный.
- `pit_data` — PIT склада на реальном пути: порча баров 16 акций и c после d0 (3 даты d0 в D_M) не меняет строки ≤ d0.
- `nest` — вложение: δ = 0 ⇒ C, X1_R, F = rck побитно для трёх рядов (боевой `assemble`); ln(cfg8·𝓜_R) = ln rck.C на днях λ* > 0 (≤ 1e-12).
- `pos` — положительность и конечность C_E при случайных δ в границах на всех парах; градиент autograd = разностям (≤ 1e-6) на синтетической RV.
- `pit_walk` — PIT прохода на синтетической RV (боевой `walk_variant`): порча RV пар t⁺ > D, признаков / θ_R / C_R после месяца и RV пар V_b не меняет результат месяца.
- `known` — известный ответ под риск механизма: синтетическая RV с δ* = (0,25; 0,25) по s̃ W1-E1 ⇒ λ* > 0 и знаки δ̂ верны у W1-E1; у W1-E1b |δ̂| < |δ*|/2.
- `iso` — `w1_guard.team_scan("E")` чист; охраняемые файлы = снимку инженера (`w1_guard --compare`); в каталоге выходов команды нет файлов (до регистрации).
- `qlike` — `r_loss.ell` на известном ответе: ℓ(F, F) = 0, ℓ(2, 1) = 1 − ln 2.
Запуск: `python3 -W ignore -m models_v2.s18.we_chk --all | --<имя>` (тяжёлые — через `w1_queue`)."""
from __future__ import annotations

import torch  # noqa: I001  (класс № 152: torch первым, потоки = 1)
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import cm_feat as CF
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW
from models_v2.s18 import w1_eval_cfg as EC
from models_v2.s18 import w1_guard as G
from models_v2.s18 import we_data as WD
from models_v2.s18 import we_model as WM
from models_v2.s18 import we_walk as WW

torch.set_num_threads(1)
ACT = "2020-08-03"


def _tree(d: Path) -> dict:
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.rglob("*")) if p.is_file()} if d.is_dir() else {}


def _store_dir() -> Path:
    return WD.OUT_REG if (WD.OUT_REG / WD.STORE).exists() else WD.SCR


def check_dates() -> list:
    x, _, _, rck, lv, _ = WW.base_inputs()
    same = all(np.array_equal(x[k].to_numpy(), rck[k].to_numpy()) for k in ("d", "t_plus", "rv"))
    st, sp = EC.dates_sha(x["d"], x["t_plus"])
    V = RL.view(WW.make_ctx("we1").D, lv, np.arange(len(x)))
    ff = np.exp(RL.ln_f(torch.log(torch.as_tensor(rck["C"].to_numpy(float))), V).numpy())
    rel = float(np.max(np.abs(ff / rck["F_fr"].to_numpy(float) - 1.0)))
    print("dates: пар %d; d, t_plus, rv = rck побитно: %s; sha t⁺ = пакету: %s; sha пар = пакету: %s; F_fr из rck.C: max отн. %.1e" % (len(x), same, st == EC.T_SHA, sp == EC.P_SHA, rel))
    return ["dates: %s/%s/%s/%.1e" % (same, st == EC.T_SHA, sp == EC.P_SHA, rel)] * (not (same and st == EC.T_SHA and sp == EC.P_SHA and len(x) == EC.N_D and rel <= 1e-12))


def check_store() -> list:
    d = _store_dir()
    WD.load(d)
    man = json.loads((d / WD.MANIFEST).read_text())
    now = WD.input_shas(WD.Src())
    diff = sorted(k for k in set(now) | set(man["inputs"]) if now.get(k) != man["inputs"].get(k))
    print("store: %s, v %s, входов %d, расхождений sha входов %d %s" % (d, man["v"], len(now), len(diff), diff[:3]))
    return ["store: sha входов ≠ манифесту: %s" % diff[:5]] * bool(diff)


def check_screen() -> list:
    x, f = WW.base_inputs()[0], WD.load(_store_dir())
    g = f.reindex(pd.DatetimeIndex(x["d"]))
    r2 = float(np.nanmedian(g["r2"]))
    cs = {}
    for k in WD.XCOLS:
        m = np.isfinite(g["rho"]) & np.isfinite(g[k])
        cs[k] = float(np.corrcoef(g["rho"][m], g[k][m])[0, 1])
    mx = max(abs(v) for v in cs.values())
    print("screen (только входы, дни D_M): медиана R² ортогонализации %.4f (порог 0,64); corr(ρ, ·) %s; max |corr| %.4f (порог 0,8); s конечна %d из %d" % (r2, {k: round(v, 4) for k, v in cs.items()}, mx, int(np.isfinite(g["s"]).sum()), len(g)))
    return ["screen: дубль уровня (R² %.3f, |corr| %.3f)" % (r2, mx)] * (r2 > 0.64 or mx > 0.8)


def _arrays():
    feat = CF.load_feat()
    days, seg = pd.DatetimeIndex(feat.index), feat["seg"].to_numpy()
    bars = WD.read_bars()
    A, _ = WD.surprises([WD.stock_arrays(bars[t], days) for t in WD.POOL], seg)
    return A, days


def check_ctrl() -> list:
    A, days = _arrays()
    R = WD.rotate(A, days)
    sa, sr = np.sort(np.where(np.isfinite(A), A, np.inf), axis=2), np.sort(np.where(np.isfinite(R), R, np.inf), axis=2)
    same = bool(np.array_equal(sa, sr))
    ks = np.column_stack([WD.rot_offsets(days, i) for i in range(A.shape[1])])
    pre = np.column_stack([WD.rot_offsets(days[:500], i) for i in range(A.shape[1])])
    rng_ok = bool((ks >= WD.K_LO).all() and (ks <= WD.K_HI).all())
    moved = float(np.mean(~np.isclose(np.nan_to_num(A, nan=-99.0), np.nan_to_num(R, nan=-99.0)).all(axis=2)[np.isfinite(A).any(axis=2)]))
    f = WD.load(_store_dir())
    print("ctrl: набор a акции-дня у поворота = исходному побитно: %s; k ∈ [%d, %d]: %s (min %d, max %d); k по префиксу дат = k по всем: %s; доля повёрнутых строк с данными %.4f; средняя ρ %.4f, ρ поворота %.4f"
          % (same, WD.K_LO, WD.K_HI, rng_ok, ks.min(), ks.max(), np.array_equal(pre, ks[:500]), moved, np.nanmean(f["rho"]), np.nanmean(f["rho_rot"])))
    return ["ctrl: %s/%s/%s/%.3f" % (same, rng_ok, np.array_equal(pre, ks[:500]), moved)] * (not (same and rng_ok and np.array_equal(pre, ks[:500]) and moved > 0.99))


def _spoil_bars(bars: dict, d0, rng) -> dict:
    lim = pd.Timestamp(d0).normalize() + pd.Timedelta(hours=18, minutes=40)
    out = {}
    for t, b in bars.items():
        b = b.copy()
        late = (b["begin"] > lim).to_numpy()
        k = int(late.sum())
        for c in ("value", "volume", "close", "open", "high", "low"):
            b.loc[late, c] = b.loc[late, c].to_numpy(float) * rng.uniform(0.2, 5.0, k)
        out[t] = b[~(late & (rng.random(len(b)) < 0.2))].reset_index(drop=True)
    return out


def check_pit_data(n: int = 3, seed: int = 0) -> list:
    rng, feat, src = np.random.default_rng(seed), CF.load_feat(), WD.Src()
    bars = WD.read_bars(src=src)
    base = WD.build(src=src, feat=feat, bars=bars)
    dm = pd.DatetimeIndex(WW.base_inputs()[0]["d"])
    bad = []
    for d0 in sorted(rng.choice(dm[dm < dm[-30]], n, replace=False)):
        f2 = feat.copy()
        late = f2.index > d0
        f2.loc[late, "c"] = f2.loc[late, "c"].to_numpy(float) * rng.uniform(0.2, 5.0, int(late.sum()))
        sp = WD.build(src=src, feat=f2, bars=_spoil_bars(bars, d0, rng))
        early = base.index <= d0
        ok = all(np.array_equal(base.loc[early, k].to_numpy(float), sp.loc[early, k].to_numpy(float), equal_nan=True) for k in base.columns)
        ch = int(sum((~np.isclose(base.loc[~early, k].to_numpy(float), sp.loc[~early, k].to_numpy(float), equal_nan=True)).sum() for k in ("rho", "s", "u")))
        print("pit_data d0 = %s: строки ≤ d0 побитно равны: %s; ячеек после d0 изменилось (rho, s, u): %d" % (pd.Timestamp(d0).date(), ok, ch))
        bad += ["pit_data %s" % pd.Timestamp(d0).date()] * (not ok or ch == 0)
    return bad


def zero_parts(ctx: WW.WCtx) -> list:
    c0 = ctx.rck["C"].to_numpy(float)
    return [(a, b, WW.fit_month(ctx, np.arange(0), ctx.dp[a:b], c0[a:b])) for a, b in RW.month_bounds(ctx)]


def check_nest() -> list:
    x, _, _, rck, _, (mr, _) = WW.base_inputs()
    on, rc = rck["lam"].to_numpy(float) > 0, rck["C"].to_numpy(float)
    cr = x["C"].to_numpy(float) * mr
    rel = float(np.max(np.abs(cr[on] / rc[on] - 1.0)))
    print("nest: cfg8·𝓜_R из θ_R = rck.C на %d днях λ* > 0: max отн. %.1e" % (on.sum(), rel))
    bad = ["nest: 𝓜_R ≠ rck.C (%.1e)" % rel] * (rel > 1e-12)
    for var in WW.IDS:
        ctx = WW.make_ctx(var)
        V = ctx.view(np.arange(len(x)))
        r0 = float(np.max(np.abs(WM.predict_lnc([np.zeros(WM.NP)], V) - np.log(cr))))
        df = WW.assemble(var, ctx, zero_parts(ctx))
        r = {k: bool(np.array_equal(df[k].to_numpy(), rck[k].to_numpy())) for k in ("C", "X1_R", "F")}
        print("nest %s: δ ≡ 0 ⇒ C, X1_R, F = rck побитно: %s; lnc_of(0) − ln(cfg8·𝓜_R) max %.1e; s̃ ≠ 0 на %d днях" % (WW.IDS[var], r, r0, int((ctx.D.sl != 0).sum())))
        bad += ["nest %s: %s / %.1e" % (var, r, r0)] * (not all(r.values()) or r0 > 1e-12)
    return bad


def check_pos(seed: int = 0) -> list:
    rng, bad = np.random.default_rng(seed), []
    for var in WW.IDS:
        ctx = WW.make_ctx(var)
        V = ctx.view(np.arange(len(ctx.x)))
        worst = min(float(np.exp(WM.lnc_of(torch.as_tensor(rng.uniform(-1, 1, WM.NP)), V).numpy()).min()) for _ in range(20))
        fin = all(np.isfinite(WM.lnc_of(torch.as_tensor(rng.uniform(-1, 1, WM.NP)), V).numpy()).all() for _ in range(20))
        ctx = ctx.with_rv(np.exp(ctx.lnf0) * _noise(len(ctx.rv), rng))     # до регистрации — только синтетическая RV
        P = RL.pool_of("CK", ctx.D, ctx.x, len(ctx.x) - 1)[-900:]
        c, m = RL.clip_stats(ctx.x0, P)
        VP, errs = ctx.view(P), []
        for _ in range(5):
            v0 = rng.uniform(-0.5, 0.5, WM.NP)
            v = torch.as_tensor(v0).clone().requires_grad_(True)
            WM.loss(v, VP, 1e-2, c, m).backward()
            gn = np.array([(WM.loss(torch.as_tensor(v0 + e), VP, 1e-2, c, m) - WM.loss(torch.as_tensor(v0 - e), VP, 1e-2, c, m)).item() / 2e-6 for e in np.eye(WM.NP) * 1e-6])
            errs.append(float(np.linalg.norm(v.grad.numpy() - gn) / max(np.linalg.norm(v.grad.numpy()), 1e-12)))
        print("pos %s: min C_E при 20 случайных δ = %.3e, конечны: %s; градиент max отн. %.1e" % (WW.IDS[var], worst, fin, max(errs)))
        bad += ["pos %s" % var] * (not (worst > 0 and fin and max(errs) <= 1e-6))
    return bad


def _noise(n: int, rng, sd: float = 0.5) -> np.ndarray:
    z = np.exp(sd * rng.standard_normal(n) - sd * sd / 2)
    z = np.where(rng.random(n) < 0.01, z * 30.0, z)
    return z / z.mean()


def _spoil_ctx(ctx: WW.WCtx, D0, b: int, rng) -> tuple:
    x = ctx.x
    rv = np.where(np.asarray(x["t_plus"], "datetime64[ns]") > np.datetime64(D0), ctx.rv * rng.uniform(0.2, 5.0, len(ctx.rv)), ctx.rv)
    kw, later = {k: getattr(ctx.D, k).copy() for k in WM.FIELDS}, np.arange(len(x)) >= b
    k = int(later.sum())
    kw["mr"][later], kw["ec"][later], kw["cr"][later] = kw["mr"][later] * rng.uniform(0.5, 2.0, k), rng.normal(0, 1, k), kw["cr"][later] * 3.0
    kw["sl"][later], kw["zc"][later] = rng.normal(0, 3, k), rng.normal(0, 3, k)
    return ctx.with_rv(rv), WW.WCtx(x, ctx.rck, ctx.gap, ctx.lv, WM.WData(**kw))


def _same(r0: dict, r1: dict) -> bool:
    return all(np.array_equal(np.asarray(r0[k]), np.asarray(r1[k]), equal_nan=True) for k in ("lam", "w", "G", "c", "m", "theta", "C", "n_train"))


def check_pit_walk(n_months: int = 2, seed: int = 0) -> list:
    bad, rng = [], np.random.default_rng(seed)
    for var in WW.IDS:
        ctx0 = WW.make_ctx(var)
        ctx0 = ctx0.with_rv(np.exp(ctx0.lnf0) * _noise(len(ctx0.rv), rng))
        mb = [(a, b) for a, b in RW.month_bounds(ctx0) if pd.Timestamp(ctx0.x["d"].iloc[a]) >= pd.Timestamp(ACT) and b < len(ctx0.x)]
        for k in rng.choice(len(mb), n_months, replace=False):
            a, b = mb[int(k)]
            ca, cb = _spoil_ctx(ctx0, ctx0.x["d"].iloc[a], b, np.random.default_rng(int(rng.integers(1_000_000))))
            res = [WW.walk_variant(var, c, positions={a})[0][2] for c in (ctx0, ca, cb)]
            P = RL.pool_of("CK", ctx0.D, ctx0.x, a)
            T, Vb = RW.blocks(P)[-1]
            cm = RL.clip_stats(ctx0.x0, T)
            rv2 = ctx0.rv.copy()
            rv2[Vb] *= 7.0
            ok_v = all(np.array_equal(WM.fit(ctx0.view(T), lam, *cm)[0], WM.fit(ctx0.with_rv(rv2).view(T), lam, *cm)[0]) for lam in RL.GRID)
            ok_a, ok_b = _same(res[0], res[1]), _same(res[0], res[2])
            tp = np.asarray(ctx0.x["t_plus"], "datetime64[ns]")
            ok_p = bool((tp[P] <= np.datetime64(ctx0.x["d"].iloc[a])).all())
            print("pit_walk %s D = %s (синтетическая RV): пул t⁺ ≤ D: %s; порча RV t⁺ > D: %s; порча признаков/θ_R/C_R после месяца: %s; порча RV V_b не меняет δ̂ на T_b: %s; λ* %s"
                  % (WW.IDS[var], ctx0.x["d"].iloc[a].date(), ok_p, ok_a, ok_b, ok_v, res[0]["lam"]))
            bad += ["pit_walk %s %s" % (var, ctx0.x["d"].iloc[a].date())] * (not (ok_p and ok_a and ok_b and ok_v))
    return bad


def check_known(seed: int = 1) -> list:
    rng, dstar = np.random.default_rng(seed), np.array([0.25, 0.25])
    main = WW.make_ctx("we1")
    Vall = main.view(np.arange(len(main.x)))
    lnf = RL.ln_f(WM.lnc_of(torch.as_tensor(dstar), Vall), Vall).numpy()
    rv = np.exp(lnf) * _noise(len(lnf), rng, 0.3)
    a, b = RW.month_bounds(main)[-2]
    out, bad = {}, []
    for var in ("we1", "we1b"):
        ctx = WW.make_ctx(var).with_rv(rv)
        r = WW.fit_month(ctx, RL.pool_of("CK", ctx.D, ctx.x, a), ctx.dp[a:b], ctx.rck["C"].to_numpy(float)[a:b])
        out[var] = r
        print("known %s (δ* = %s, синтетика, пул %d): λ* %s, w %s, δ̂ %s" % (WW.IDS[var], dstar, r["n_train"], r["lam"], r["w"], np.round(r["theta"], 4)))
    m1, m2 = out["we1"], out["we1b"]
    ok1 = m1["lam"] > 0 and bool((np.sign(m1["theta"]) == np.sign(dstar)).all())
    ok2 = bool((np.abs(m2["theta"]) < np.abs(dstar) / 2).all())
    return ["known: W1-E1 не находит δ* (%s)" % ok1] * (not ok1) + ["known: контроль W1-E1b находит эффект (%s)" % ok2] * (not ok2)


def check_iso() -> list:
    scan = G.team_scan("E")
    snap = json.loads(G.SNAP.read_text()) if G.SNAP.exists() else None
    cmp_ = G.compare(snap, G.snapshot()) if snap is not None else ["нет снимка инженера %s" % G.SNAP]
    outs = sorted(p.name for p in WW.OUT.rglob("*") if p.is_file()) if WW.OUT.exists() else []
    hard = [c for c in cmp_ if not c.startswith("новый")]
    print("iso: скан команды E — нарушений %d; охраняемые файлы против снимка — изменённых/исчезнувших %d %s, новых (не команда E, справочно) %d; файлов в каталоге выходов команды: %d"
          % (len(scan), len(hard), hard[:3], len(cmp_) - len(hard), len(outs)))
    return scan + hard + (["в каталоге выходов до регистрации есть файлы: %s" % outs[:5]] if outs and not WD.registered() else [])


def check_qlike() -> list:
    e0, e1 = RL.ell(np.array([1.7]), np.log(np.array([1.7])))[0], RL.ell(np.array([2.0]), np.array([0.0]))[0]
    ok = abs(e0) < 1e-15 and abs(e1 - (1.0 - math.log(2.0))) < 1e-15
    print("qlike: ℓ(F, F) = %.1e; ℓ(2, 1) − (1 − ln 2) = %.1e" % (e0, e1 - (1.0 - math.log(2.0))))
    return ["qlike"] * (not ok)


CHECKS = {"dates": check_dates, "store": check_store, "screen": check_screen, "ctrl": check_ctrl, "pit_data": check_pit_data, "nest": check_nest,
          "pos": check_pos, "pit_walk": check_pit_walk, "known": check_known, "iso": check_iso, "qlike": check_qlike}


def main(argv) -> int:
    names = list(CHECKS) if "--all" in argv else [a[2:] for a in argv if a.startswith("--") and a[2:] in CHECKS]
    if not names:
        print("укажите --all или одну из проверок: " + ", ".join("--" + k for k in CHECKS))
        return 2
    h0 = (_tree(WW.OUT), _tree(_store_dir()))
    bad = []
    for k in names:
        b = CHECKS[k]()
        print("%s: %s" % (k, "ok" if not b else "FAIL " + "; ".join(b)), flush=True)
        bad += b
    same = h0 == (_tree(WW.OUT), _tree(_store_dir()))
    print("только чтение: sha каталога выходов и склада до/после равны: %s" % same)
    bad += [] if same else ["проверка изменила файлы"]
    print("we_chk: %s (%d проверок)" % ("ok" if not bad else "FAIL %d" % len(bad), len(names)))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
