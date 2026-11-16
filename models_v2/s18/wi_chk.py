"""W2-I: проверки до счёта (`--pre`, без целей t⁺ окна D_M: синтетическая RV над реальными входами) и после регистрации (`--post`, до основного счёта). Только чтение.
Статус: DEVELOPMENT / HISTORICAL. Гейты — `docs/otchety/harj_struct/W2/I/GATES.md`. Ничего не пишет: снимок sha выходов W2/I, CHECKPOINT, ALL_TRIALS до и после (№ 123).
--pre: P1 медленное состояние (тождество, PIT); P2 сдвиг s^L (без переноса, мутанты np.roll и «строки D_M»); P3 голова (вложение W1-A1 и S-RCK побитно, градиент);
P4 известный ответ (синтетика); P5 PIT прохода на синтетической цели и мутант «закрыто + 1»; P6 вариант d ≡ `wa_walk.fit_month` побитно на синтетике; P7 абляции при фиксированных;
P8 маска; P9 условие L-I; P10 sha архивов и «ничего не записано».
--post: Q1 W2-I1d = W1/A/W1-A1.parquet побитно (после `--run W2-I1d`); Q2 PIT одного месяца на реальном пути (порча целей t⁺ > D); Q3 повтор месяца побитно.
Запуск: python3 -W ignore -m models_v2.s18.wi_chk --pre | --post"""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s9 import hv2_dec as DC
from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW
from models_v2.s18 import r_walk_ctx as RC
from models_v2.s18 import wa_data as WD
from models_v2.s18 import wa_model as WAM
from models_v2.s18 import wa_walk as WAW
from models_v2.s18 import wi_feat as WF
from models_v2.s18 import wi_model as WM
from models_v2.s18 import wi_walk as WW

torch.set_num_threads(1)
ROOT = WD.ROOT
ARCH = [RW.R_DIR / "rck.parquet", ROOT / "data/regen/harj_struct/RD/rcd.parquet", RL.W5G, WD.OUT, WF.FEAT, ROOT / "data/regen/harj_struct/W1/A/W1-A1.parquet"]
WATCH = [ROOT / "docs/otchety/harj_x1/CHECKPOINT.json", ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv", WW.OUT_DIR, ROOT / "docs/otchety/harj_struct/W2/I"]
TH_TRUE, SIG, SYN_SEED, MONTH = np.r_[np.zeros(6), 0.05, 0.03, 0.15], 0.5, 0, pd.Timestamp("2021-03-01")


def _sha(p: Path) -> str:
    if p.is_dir():
        h = hashlib.sha256()
        for f in sorted(p.rglob("*")):
            if f.is_file():
                h.update(str(f.relative_to(p)).encode() + f.read_bytes())
        return h.hexdigest()
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


def _rel(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a / b - 1.0)))


def p1_slow(feat) -> list:
    bad, s = [], WF.slow(feat)
    seg = feat["seg"].to_numpy()
    tot = np.full(len(s), np.nan)
    c, p, u = (feat[k].to_numpy(float) for k in "cpu")
    for i in range(len(s)):       # независимо: среднее 22 строк своего сегмента, включая i
        lo = i - 21
        if lo >= 0 and (seg[lo:i + 1] == seg[i]).all():
            tot[i] = (c[lo:i + 1].mean() + p[lo:i + 1].mean() + u[lo:i + 1].mean())
    fin = np.isfinite(s)
    if not np.array_equal(fin, np.isfinite(tot)):
        bad.append("P1: конечность s ≠ независимому окну 22 строк сегмента")
    r = _rel(np.exp(s[fin]), tot[fin])
    bad += ["P1: s ≠ ln среднего 22 строк (отн. %.2e)" % r] * (r > 1e-12)
    i0 = int(np.flatnonzero(feat.index >= pd.Timestamp("2021-06-01"))[0])
    cc = c.copy()
    cc[i0 + 1:] *= 5.0                         # порча строк после d
    m0, m1 = DC.wmean(c, seg, 22), DC.wmean(cc, seg, 22)
    bad += ["P1: порча строк после d меняет c_m ≤ d"] * (not np.array_equal(m0[:i0 + 1], m1[:i0 + 1], equal_nan=True))
    bad += ["P1: мутант порчи не виден после d"] * np.array_equal(m0[i0 + 1:], m1[i0 + 1:], equal_nan=True)
    print("P1 s: конечных %d из %d, отн. расхождение %.2e; PIT wmean ok" % (fin.sum(), len(s), r))
    return bad


def p2_shift(feat, x) -> list:
    bad, s = [], WF.slow(feat)
    sl = WF.shift_finite(s)
    fin = np.flatnonzero(np.isfinite(s))
    bad += ["P2: первые 252 конечные сессии не NaN (перенос)"] * (not np.isnan(sl[fin[:252]]).all())
    pre = feat.index < pd.Timestamp("2022-01-01")
    plain = np.full(len(s), np.nan)
    plain[252:] = s[:-252]
    bad += ["P2: до 2022 ≠ простому сдвигу сетки"] * (not np.array_equal(sl[pre], plain[pre], equal_nan=True))
    roll = np.roll(s, 252)
    bad += ["P2: мутант np.roll не пойман"] * np.array_equal(sl, roll, equal_nan=True)
    j = feat.index.get_indexer(pd.DatetimeIndex(x["d"]))
    by_rows = np.full(len(j), np.nan)
    by_rows[252:] = s[j][:-252]
    bad += ["P2: мутант «сдвиг по строкам D_M» не пойман"] * np.array_equal(sl[j], by_rows, equal_nan=True)
    try:
        WF.shift_finite(s, 0)
        bad.append("P2: сдвиг 0 допущен")
    except ValueError:
        pass
    k = np.searchsorted(fin, j)
    bad += ["P2: s^L дня d не из сессии раньше d"] * (not (fin[k - 252] < j).all())
    print("P2 s^L: NaN на D_M %d; corr(s, s^L) на D_M %.3f" % (int(np.isnan(sl[j]).sum()), np.corrcoef(s[j], sl[j])[0, 1]))
    return bad


def p3_head(ctx, F) -> list:
    bad, rng = [], np.random.default_rng(1)
    P = np.arange(0, 1500)
    V = ctx.view(P)
    Y = 2021
    zt = WAM.ztil(F[Y]["y"], *WAM.std_stats(F[Y]["y"], P))
    Zd = WF.zmat(F, Y, P, WF.CELLS["d"])
    bad += ["P3: столбец y ≠ ztil W1-A побитно"] * (not np.array_equal(Zd[:, 0], zt, equal_nan=True))
    Zi = WF.zmat(F, Y, P, WF.CELLS["i"])
    for _ in range(5):
        v = np.r_[rng.normal(0, 0.1, 6), rng.normal(0, 0.1, 1)]
        v[:2] = np.clip(v[:2], 0, 1)
        a, b = WM.predict_lnc(v, V, Zd[P]), WAM.predict_lnc(v, V, zt[P])
        bad += ["P3: голова [ỹ] ≠ wa_model побитно"] * (not np.array_equal(a, b))
        vi = np.r_[v, 0.0, 0.0]
        bad += ["P3: голова i при θ_S = θ_I = 0 ≠ wa_model побитно"] * (not np.array_equal(WM.predict_lnc(vi, V, Zi[P]), b))
        v0 = np.r_[v[:6], 0.0, 0.0, 0.0]
        rck = RL.lnc_of(torch.as_tensor(v[:6]), V, "CK").numpy()
        bad += ["P3: θ_new = 0 ≠ r_loss.lnc_of CK побитно"] * (not np.array_equal(WM.predict_lnc(v0, V, Zi[P]), rck))
    Vs = _syn_ctx(ctx, F).view(P)
    v = torch.as_tensor(np.r_[np.full(6, 0.05), 0.1, -0.05, 0.08])
    g = torch.autograd.functional.jacobian(lambda t: WM.loss_i(t, Vs, Zi[P], 1e-2, 3.0, 0.9), v).numpy()
    num = np.array([(float(WM.loss_i(v + e, Vs, Zi[P], 1e-2, 3.0, 0.9)) - float(WM.loss_i(v - e, Vs, Zi[P], 1e-2, 3.0, 0.9))) / 2e-6 for e in torch.eye(9, dtype=torch.float64) * 1e-6])
    r = float(np.max(np.abs(g - num)) / np.max(np.abs(num)))
    bad += ["P3: градиент ≠ численному (%.2e)" % r] * (r > 1e-5)
    print("P3 голова: вложение W1-A1 и S-RCK побитно на 5 θ; градиент отн. %.1e" % r)
    return bad


def _syn_ctx(ctx, F, th=TH_TRUE, corrupt_after=None, seed=SYN_SEED, stat_rows=None, sig=SIG):
    """Синтетическая RV над реальными входами: RV = exp(ln F*)·ε, ln F* = ln_f(голова i с θ*, стандартизация по строкам stat_rows; по умолчанию — все), ε логнормальна, E ε = 1. Реальная RV t⁺ не используется."""
    n = len(ctx.x)
    allr = np.arange(n)
    Z = WF.zmat(F, 2021, allr if stat_rows is None else stat_rows, WF.CELLS["i"])
    V = ctx.view(allr)
    lnf = RL.ln_f(torch.as_tensor(WM.predict_lnc(th, V, np.nan_to_num(Z))), V).numpy()
    e = np.random.default_rng(seed).standard_normal(n)
    rv = np.exp(lnf + sig * e - sig ** 2 / 2)
    if corrupt_after is not None:
        rv = np.where(pd.DatetimeIndex(ctx.x["t_plus"]) > corrupt_after, rv * 3.0, rv)
    D = CM.Data(**{k: (rv if k == "rv" else getattr(ctx.D, k)) for k in CM.FIELDS})
    x = ctx.x.copy()
    x["rv"] = rv
    return RC.Ctx("CK", D, ctx.lv, x, ctx.gap)


KA_TH, KA_SIG, KA_SEEDS, KA_TOL = np.r_[np.zeros(6), 0.10, 0.05, 0.20], 0.25, (0, 1, 2), 0.05     # ↺ 16.11 до счёта: см. GATES.md G5


def p4_known(ctx, F) -> list:
    """Мир стандартизован по тем же строкам P, что оценка (одни координаты s̃); среднее по 3 seed; σ = 0,25."""
    bad, out = [], {}
    P = np.flatnonzero(pd.DatetimeIndex(ctx.x["t_plus"]) <= pd.Timestamp("2021-12-31"))
    Z = WF.zmat(F, 2021, P, WF.CELLS["i"])
    for name, th in (("взаимодействие", KA_TH), ("аддитивный", np.r_[KA_TH[:8], 0.0])):
        est = np.array([WM.fit_head(_syn_ctx(ctx, F, th, seed=sd, stat_rows=P, sig=KA_SIG).view(P), Z[P], 0.0, 1e6, 1.0)["theta"][6:] for sd in KA_SEEDS])
        out[name] = est
        err = np.abs(est.mean(0) - th[6:])
        bad += ["P4 %s: среднее θ̂_new %s далеко от истины %s" % (name, np.round(est.mean(0), 3), th[6:])] * (err.max() > KA_TOL)
    bad += ["P4: знак θ_I не восстановлен в каждом seed"] * (not (out["взаимодействие"][:, 2] > 0.05).all())
    print("P4 известный ответ (n = %d, σ %.2f, seed %s): θ̂_new взаимодействие среднее %s (разброс %s), аддитивный среднее %s" % (
        len(P), KA_SIG, KA_SEEDS, np.round(out["взаимодействие"].mean(0), 3), np.round(out["взаимодействие"].std(0), 3), np.round(out["аддитивный"].mean(0), 3)))
    return bad


def _month(ctx):
    xd = pd.DatetimeIndex(ctx.x["d"])
    for a, b in RW.month_bounds(ctx):
        if xd[a] >= MONTH:
            return a, b
    raise SystemExit("месяц не найден")


def _fm(S, F, cols, a, b, ref, P=None, fixed=False):
    P = RL.pool_of("CK", S.D, S.x, a) if P is None else P
    return WW.fit_month(S, F, pd.Timestamp(S.x["d"].iloc[a]).year, cols, P, S.dp[a:b], S.x["C"].to_numpy(float)[a:b], ref[a:b], fixed=fixed)


def p5_pit(ctx, F, ref) -> list:
    bad = []
    a, b = _month(ctx)
    D0 = pd.Timestamp(ctx.x["d"].iloc[a])
    S0, S1 = _syn_ctx(ctx, F), _syn_ctx(ctx, F, corrupt_after=D0)
    r0, r1 = _fm(S0, F, WF.CELLS["i"], a, b, ref), _fm(S1, F, WF.CELLS["i"], a, b, ref)
    bad += ["P5: месяц не активен на синтетике — проверка пуста"] * (not r0["active"] or r0["lam"] == 0.0)
    bad += ["P5: порча целей t⁺ > D меняет прогноз месяца"] * (not np.array_equal(r0["C"], r1["C"]))
    P = RL.pool_of("CK", S0.D, S0.x, a)
    tp = pd.DatetimeIndex(S0.x["t_plus"])
    nxt = np.flatnonzero(tp > D0)[:1]
    m0, m1 = _fm(S0, F, WF.CELLS["i"], a, b, ref, np.r_[P, nxt]), _fm(S1, F, WF.CELLS["i"], a, b, ref, np.r_[P, nxt])
    bad += ["P5: мутант «закрыто + 1» не пойман"] * np.array_equal(m0["C"], m1["C"])
    print("P5 PIT %s: λ* %s, пар %d; порча после D — без изменений; мутант «закрыто + 1» пойман: %s" % (D0.date(), r0["lam"], r0["n_train"], not np.array_equal(m0["C"], m1["C"])))
    return bad, (a, b, r0, S0)


def p6_nest(ctx, F, ref, a, b, S0) -> list:
    Y = pd.Timestamp(S0.x["d"].iloc[a]).year
    P = RL.pool_of("CK", S0.D, S0.x, a)
    mine = WW.fit_month(S0, F, Y, WF.CELLS["d"], P, S0.dp[a:b], S0.x["C"].to_numpy(float)[a:b], ref[a:b])
    yfa = {Y: {"y": F[Y]["y"], "ok": F[Y]["ok"]}}
    theirs = WAW.fit_month(S0, yfa[Y]["y"], yfa[Y]["ok"], P, S0.dp[a:b], S0.x["C"].to_numpy(float)[a:b], ref[a:b])
    same = np.array_equal(mine["C"], theirs["C"]) and mine["lam"] == theirs["lam"] and np.array_equal(mine["G"], theirs["G"], equal_nan=True)
    print("P6 вариант d ≡ wa_walk.fit_month (синтетика, %s): C, λ*, G побитно — %s" % (pd.Timestamp(S0.x["d"].iloc[a]).date(), same))
    return [] if same else ["P6: вариант d ≠ wa_walk.fit_month побитно"]


def p7_fixed(F, a, b, r0, S0, ref) -> list:
    bad = []
    rf = _fm(S0, F, WF.CELLS["i"], a, b, ref, fixed=True)
    bad += ["P7: fixed=True меняет основной C"] * (not np.array_equal(rf["C"], r0["C"]))
    th, Y = np.r_[rf["theta"], rf["th_new"]], pd.Timestamp(S0.x["d"].iloc[a]).year
    P = RL.pool_of("CK", S0.D, S0.x, a)
    Vd, days = S0.view(S0.dp[a:b]), S0.dp[a:b]
    Z = np.where(F[Y]["ok"][days][:, None], WF.zmat(F, Y, P[F[Y]["ok"][P]], WF.CELLS["i"])[days], 0.0)
    for rid, idx in WW.FIXED.items():
        t = th.copy()
        t[[6 + j for j in idx]] = 0.0
        want = np.exp(WM.predict_lnc(t, Vd, Z))
        bad += ["P7: %s ≠ прогнозу с обнулёнными θ %s" % (rid, idx)] * (not np.array_equal(rf["C_fixed"][rid], want))
        bad += ["P7: %s совпал с основным C (абляция пуста)" % rid] * np.array_equal(rf["C_fixed"][rid], rf["C"])
    print("P7 абляции при фиксированных: θ̂_new %s; три ряда = прогноз с обнулёнными θ, отличны от C" % np.round(rf["th_new"], 3))
    return bad


def p8_mask(ctx, F) -> list:
    st, _ = WD.load(WD.OUT)
    wa = WAW.feats(st, ctx.x)
    extra = {Y: int((wa[Y]["ok"] & ~F[Y]["ok"]).sum()) for Y in WD.YEARS}
    nok = {Y: int((~F[Y]["ok"]).sum()) for Y in WD.YEARS}
    same_y = all(np.array_equal(wa[Y]["dyn"], F[Y]["y"], equal_nan=True) for Y in WD.YEARS)
    print("P8 маска: доп. исключений s/s^L по годам %s; вне маски W1-A %s; y = W1-A dyn: %s" % (extra, nok, same_y))
    return ["P8: s/s^L исключают пары сверх маски W1-A"] * (sum(extra.values()) > 0) + ["P8: y ≠ W1-A"] * (not same_y)


def p9_li(ctx, F) -> list:
    yr = pd.DatetimeIndex(ctx.x["d"]).year.to_numpy()
    y = np.array([F[Y]["y"][i] for i, Y in enumerate(yr)])
    s, sl = F["s"], F["sL"]
    z = lambda v: np.clip((v - v.mean()) / v.std(), -3, 3)
    zy, zs, zl = z(y), z(s), z(sl)
    c1, c2, c3, c4 = (np.corrcoef(*p)[0, 1] for p in ((y, s), (zy * zs, zy), (zy * zs, zs), (zy * zs, zy * zl)))
    ok = abs(c1) < 0.9 and abs(c2) < 0.95 and abs(c3) < 0.95 and c4 < 0.95
    print("P9 L-I: corr(y, s) %.3f; corr(ỹs̃, ỹ) %.3f; corr(ỹs̃, s̃) %.3f; corr(ỹs̃, ỹs̃^L) %.3f → %s" % (c1, c2, c3, c4, "истинно" if ok else "ЛОЖНО"))
    return [] if ok else ["P9: условие запуска L-I ложно"]


def pre() -> list:
    watch0, arch0 = {str(p): _sha(p) for p in WATCH}, {str(p): _sha(p) for p in ARCH}
    feat = pd.read_parquet(WF.FEAT)
    ctx, F, ref = WW.inputs()
    bad = p1_slow(feat) + p2_shift(feat, ctx.x) + p3_head(ctx, F) + p4_known(ctx, F)
    b5, (a, b, r0, S0) = p5_pit(ctx, F, ref)
    bad += b5 + p6_nest(ctx, F, ref, a, b, S0) + p7_fixed(F, a, b, r0, S0, ref) + p8_mask(ctx, F) + p9_li(ctx, F)
    s00 = WW.set_frame("W2-I1p00")      # набор «до слоёв», клетка 00: только чтение сохранённого F_fr S-RCK
    eq = np.array_equal(s00["F"].to_numpy(float), pd.read_parquet(ARCH[0])["F_fr"].to_numpy(float))
    bad += ["P11: набор «до слоёв» 00 ≠ F_fr S-RCK"] * (not eq or len(s00) != 2198)
    print("P11 набор «до слоёв» 00: %d строк, = F_fr rck: %s" % (len(s00), eq))
    bad += ["P10: архив изменён: %s" % k for k, v in arch0.items() if _sha(Path(k)) != v]
    bad += ["P10: --pre записал: %s" % k for k, v in watch0.items() if _sha(Path(k)) != v]
    print("P10 sha архивов: %s" % {Path(k).name: v[:12] for k, v in arch0.items()})
    return bad


def post() -> list:
    watch0 = {str(p): _sha(p) for p in WATCH[:2]}
    bad = []
    p = WW.OUT_DIR / "W2-I1d.parquet"
    if not p.exists():
        return ["Q1: нет W2-I1d.parquet — сначала --run W2-I1d"]
    mine, wa = pd.read_parquet(p), pd.read_parquet(ARCH[-1])
    for k in ("d", "t_plus", "rv", "C", "F", "lam"):
        eq = np.array_equal(mine[k].to_numpy(), wa[k].to_numpy()) if k in ("d", "t_plus") else np.array_equal(mine[k].to_numpy(float), wa[k].to_numpy(float), equal_nan=True)
        if not eq:
            bad.append("Q1: W2-I1d.%s ≠ W1-A1 побитно (отн. %s)" % (k, _rel(mine[k], wa[k]) if k not in ("d", "t_plus") else "дата"))
    print("Q1 W2-I1d = W1-A1: %s" % ("побитно" if not bad else bad))
    ctx, F, ref = WW.inputs()
    a, b = _month(ctx)
    D0 = pd.Timestamp(ctx.x["d"].iloc[a])
    r0 = _fm(ctx, F, WF.CELLS["i"], a, b, ref)
    rv = ctx.x["rv"].to_numpy(float).copy()
    rv = np.where(pd.DatetimeIndex(ctx.x["t_plus"]) > D0, rv * 3.0, rv)
    D = CM.Data(**{k: (rv if k == "rv" else getattr(ctx.D, k)) for k in CM.FIELDS})
    x = ctx.x.copy()
    x["rv"] = rv
    r1 = _fm(RC.Ctx("CK", D, ctx.lv, x, ctx.gap), F, WF.CELLS["i"], a, b, ref)
    bad += ["Q2: порча реальных целей t⁺ > D меняет прогноз месяца"] * (not np.array_equal(r0["C"], r1["C"]))
    r2 = _fm(ctx, F, WF.CELLS["i"], a, b, ref)
    bad += ["Q3: повтор месяца не побитно"] * (not np.array_equal(r0["C"], r2["C"]))
    print("Q2/Q3 %s: λ* %s; PIT реального пути и повтор — %s" % (D0.date(), r0["lam"], "ok" if not bad[-2:] else bad[-2:]))
    bad += ["Q: --post записал: %s" % k for k, v in watch0.items() if _sha(Path(k)) != v]
    return bad


if __name__ == "__main__":
    if "--pre" in sys.argv:
        b = pre()
    elif "--post" in sys.argv:
        b = post()
    else:
        raise SystemExit("укажите --pre или --post")
    print("ИТОГ: %s" % ("ok" if not b else "FAIL\n- " + "\n- ".join(b)))
    sys.exit(1 if b else 0)
