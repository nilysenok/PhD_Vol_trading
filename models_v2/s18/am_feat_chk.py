"""Проверки AM-FEAT (`am_feat`): --check-nest (F.G1), --check-window (F.G2), --check-pit (F.G3), --write, --report. Только чтение, кроме --write.
Мутации подкладываются через `am_feat.build(..., mean_fn=…)` — боевой путь признаков (№ 182 в)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.s17.fwd_src import Src
from models_v2.s18 import am_data as AD
from models_v2.s18 import am_feat as F
from models_v2.s18 import cm_feat as CF
from models_v2.s18 import cm_feat_chk as CK

NEST = ["c_w", "c_m", "p_w", "p_m", "u_m", "sc", "sp", "su", "Hc", "Hp"]
EXACT = ["c", "p", "u", "rv", "seg", "j"]


def ref_mut(mut):
    """Копия окна с подложенной ошибкой: glue (склейка через сегмент) или edge (граница L − τ − 1)."""
    def fn(x, a, seg, L):
        x, a, seg = (np.asarray(v, float) for v in (x, a, seg))
        X, sp = np.full(len(x), np.nan), np.zeros(len(x))
        for i in np.flatnonzero(np.isfinite(CF.DC.wmean(x, seg, L))):
            s, tau, num, den, k = i, 0.0, 0.0, 0.0, 0
            while s >= 0 and (mut == "glue" or seg[s] == seg[i]) and np.isfinite(x[s]):
                w = min(1.0, max(0.0, L - tau - (1.0 if mut == "edge" else 0.0)))
                if w <= 0:
                    break
                num, den, k, tau, s = num + w * x[s], den + w, k + 1, tau + a[s], s - 1
            X[i], sp[i] = num / den, k
        return X, sp, np.zeros(len(x), bool)
    return fn


def rel(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.max(np.abs(a[m] / b[m] - 1.0))) if m.any() else 0.0


def sample_rows(n=60):
    dm = CF.dm_dates()
    f = CF.load_feat().index
    pos = f.get_indexer(dm)
    return pos[:: max(1, len(pos) // n)]


def check_nest() -> list:
    h0, bad, ref = CK.dir_hash(AD.AM_DIR), [], CF.load_feat()
    src = Src()
    bars = src.bars("SBER", CF.LAST_SESSION)
    act = AD.activity(bars=bars)
    t = F.build("AMT", src=src, act=act, bars=bars)
    one = F.build("AM", src=src, act=act, bars=bars, a=np.ones(len(act)))
    print("AMT против feat.parquet, %d сессий:" % len(t))
    mx = 0.0
    for c in NEST:
        r = rel(t[c].to_numpy(), ref[c].to_numpy())
        mx = max(mx, r)
        bad += [] if np.array_equal(np.isfinite(t[c]), np.isfinite(ref[c])) else ["маска NaN: " + c]
    print("  max отн. по %s = %.2e" % (",".join(NEST), mx))
    bad += [] if mx <= 1e-13 else ["AMT ≠ feat.parquet: %.2e" % mx]
    bad += [] if all(np.array_equal(t[c].to_numpy(), ref[c].to_numpy(), equal_nan=True) for c in EXACT) else ["c/p/u/rv/seg/j ≠ feat"]
    print("  build(AM, a := 1) побитно = build(AMT):", t.equals(one))
    bad += [] if t.equals(one) else ["AM(a ≡ 1) ≠ AMT"]
    rows = sample_rows()
    mut = F.build("AMT", src=src, act=act, bars=bars, rows=rows, mean_fn=ref_mut("edge"))
    ok = F.build("AMT", src=src, act=act, bars=bars, rows=rows)
    for name, z in (("граница L − τ − 1", mut), ("штатный", ok)):
        r = max(rel(z[c].to_numpy()[rows], ref[c].to_numpy()[rows]) for c in ["c_w", "c_m", "p_m", "sc"])
        caught = r > 1e-13
        print("  мутант «%s»: отн. %.2e → %s" % (name, r, "ЛОВИТСЯ" if caught else "не отличается"))
        bad += [] if caught == (name != "штатный") else ["мутация nest: " + name]
    bad += [] if CK.dir_hash(AD.AM_DIR) == h0 else ["выходы изменены --check-nest"]
    return bad


def check_window() -> list:
    h0, bad = CK.dir_hash(AD.AM_DIR), []
    # известный ответ, ручной расчёт: a = (2; 0,5; 1; 2; 0,5; 1; 1; 1), L = 4
    x, a, seg = np.arange(1.0, 9.0), np.array([2, .5, 1, 2, .5, 1, 1, 1]), np.zeros(8, int)
    X, sp, tr = F.amean(x, a, seg, 4)
    hand = [(3, 9.5 / 3.5, 4, True), (7, 28 / 4.5, 5, False)]   # d = 3: первая строка входит с весом 0,5 (τ = 3,5 < 4) — окно упирается в начало
    bad += [] if all(abs(X[d] - v) <= 1e-15 and sp[d] == s and bool(tr[d]) == t for d, v, s, t in hand) else ["ручной расчёт"]
    X2, sp2, tr2 = F.amean(x, np.full(8, .5), seg, 4)
    bad += [] if abs(X2[3] - 2.5) <= 1e-15 and sp2[3] == 4 and tr2[3] else ["усечение началом ряда (ручной)"]
    print("синтетика: X^A(d=3) = %.12f (9,5/3,5), X^A(d=7) = %.12f (28/4,5)" % (X[3], X[7]))
    src = Src()
    bars = src.bars("SBER", CF.LAST_SESSION)
    act = AD.activity(bars=bars)
    tab = CF.load_c()
    k, dm = CF.components(tab), CF.dm_dates()
    seg = act["seg"].to_numpy()
    ix = act.index.get_indexer(dm)
    a_real = F.hours("AM", act)
    X22, s22, t22 = F.amean(k["c"], a_real, seg, 22)
    X5, s5, t5 = F.amean(k["c"], a_real, seg, 5)
    tr_d = dm[t22[ix]]
    print("D_M: усечённое окно 22 — %d дат (%s…%s); окно 5 — %d; медиана span22 = %g, span5 = %g"
          % (len(tr_d), tr_d.min().date(), tr_d.max().date(), t5[ix].sum(), np.median(s22[ix]), np.median(s5[ix])))
    print("даты:", " ".join(str(d.date()) for d in tr_d))
    bad += [] if len(tr_d) == 34 and str(tr_d.min().date()) == "2022-04-29" and str(tr_d.max().date()) == "2022-06-22" else ["34 даты 2022-04-29…2022-06-22"]
    bad += [] if t5[ix].sum() == 0 and np.median(s22[ix]) == 24 else ["окно 5 / медиана span22 = 24"]
    for mut in ("glue", "tau_self", "edge"):
        Xm = _tau_self(k["c"], a_real, seg, 22) if mut == "tau_self" else ref_mut(mut)(k["c"], a_real, seg, 22)[0]
        r = rel(Xm[ix], X22[ix])
        print("мутант %-9s: отн. %.2e → %s" % (mut, r, "ЛОВИТСЯ" if r > 1e-9 else "НЕ ЛОВИТСЯ"))
        bad += [] if r > 1e-9 else ["мутант не ловится: " + mut]
    bad += [] if CK.dir_hash(AD.AM_DIR) == h0 else ["выходы изменены --check-window"]
    return bad


def _tau_self(x, a, seg, L):
    """AM-M10: возраст включает оборот самой сессии s (τ = Σ_{i=s..d})."""
    out = np.full(len(x), np.nan)
    for i in np.flatnonzero(np.isfinite(CF.DC.wmean(x, seg, L))):
        s, tau, num, den = i, 0.0, 0.0, 0.0
        while s >= 0 and seg[s] == seg[i] and np.isfinite(x[s]):
            tau += a[s]
            w = min(1.0, max(0.0, L - tau))
            if w <= 0:
                break
            num, den, s = num + w * x[s], den + w, s - 1
        out[i] = num / den
    return out


def corrupt_world(d, bars, tab):
    cut = pd.Timestamp(d).normalize() + pd.Timedelta(hours=18, minutes=40)
    b = bars.copy()
    m = (b["begin"] > cut).to_numpy()
    for c in ("value", "volume"):
        b.loc[m, c] = b.loc[m, c] * 3.0
    t = tab.copy()
    later = t.index > pd.Timestamp(d)
    for c in ("rv", "rv_common", "rv_specific", "rv_uncovered"):
        t.loc[later, c] = t.loc[later, c] * 3.0
    return b, t


def check_pit() -> list:
    h0, bad = CK.dir_hash(AD.AM_DIR), []
    src, tab = Src(), CF.load_c()
    bars = src.bars("SBER", CF.LAST_SESSION)
    dm = CF.dm_dates()
    days = np.random.default_rng(0).choice(len(dm), 5, replace=False)
    lead = lambda x, a, seg, L: F.amean(x, np.append(np.asarray(a)[1:], a[-1]), seg, L)   # AM-M1: a_{d+1} в окне дня d
    for kind in ("AM", "AMP"):
        for n in days:
            d = dm[n]
            i = tab.index.get_loc(d)
            b2, t2 = corrupt_world(d, bars, tab)
            f1 = F.build(kind, src=src, bars=bars, tab=tab, rows=[i]).iloc[i]
            f2 = F.build(kind, src=src, bars=b2, tab=t2, rows=[i]).iloc[i]
            same = np.array_equal(f1.to_numpy(float), f2.to_numpy(float), equal_nan=True)
            # мутант берёт часы без сдвига (у AMP сдвиг 252 сам закрывает будущее — утечка возможна только через a_{r+1} несдвинутого ряда)
            m1 = F.build("AM", src=src, bars=bars, tab=tab, rows=[i], mean_fn=lead).iloc[i]
            m2 = F.build("AM", src=src, bars=b2, tab=t2, rows=[i], mean_fn=lead).iloc[i]
            caught = not np.array_equal(m1.to_numpy(float), m2.to_numpy(float), equal_nan=True)
            print("%-3s d=%s: порча после d → признаки %s; мутант a_{d+1}: %s" % (kind, d.date(), "те же" if same else "ИЗМЕНИЛИСЬ", "ЛОВИТСЯ" if caught else "НЕ ЛОВИТСЯ"))
            bad += [] if same else ["PIT %s %s" % (kind, d.date())]
            bad += [] if caught else ["мутант M1 не ловится %s %s" % (kind, d.date())]
    bad += [] if CK.dir_hash(AD.AM_DIR) == h0 else ["выходы изменены --check-pit"]
    return bad


def report(fr: dict) -> None:
    dm = CF.dm_dates()
    am, t = fr["AM"].loc[dm], fr["AMT"].loc[dm]
    print("D_M: %d дат; усечённое окно 22: %d; span22 медиана %g (5–95 %%: %g…%g); span5 медиана %g"
          % (len(dm), am["trunc22"].sum(), am["span22"].median(), *am["span22"].quantile([.05, .95]), am["span5"].median()))
    print("даты с усечённым окном 22:", " ".join(str(d.date()) for d in dm[am["trunc22"].to_numpy(bool)]))
    print("изменение признаков S-AM против S-AMT на D_M (входы, не цель; u = 0 на D_M, u_m и su не меняются):")
    for name, v in [(c, np.abs(np.log(am[c] / t[c]))) for c in ("c_w", "c_m", "p_w", "p_m", "Hc", "Hp")] + \
                   [("z_c=ln(c/c_m)", np.abs(np.log(t["c_m"] / am["c_m"]))), ("z_p=ln(p/p_m)", np.abs(np.log(t["p_m"] / am["p_m"])))] + \
                   [(c, np.abs(am[c] - t[c])) for c in ("sc", "sp", "su")]:
        q = np.quantile(v, [.5, .95, .99])
        print("  |Δ| %-14s медиана %.4f  95%% %.4f  99%% %.4f  max %.4f" % (name, *q, v.max()))


def main(argv) -> int:
    mode = argv[0] if argv else "--check-nest"
    if mode == "--write":
        fr = {k: F.write(k) for k in F.KINDS}
        print("записано:", ", ".join(str(p) for p in F.FEAT_PATHS.values()))
        report(fr)
        return 0
    if mode == "--report":
        report({k: pd.read_parquet(p) for k, p in F.FEAT_PATHS.items()})
        return 0
    bad = {"--check-nest": check_nest, "--check-window": check_window, "--check-pit": check_pit}[mode]()
    print("ОК" if not bad else "FAIL: " + "; ".join(bad))
    return 1 if bad else 0
