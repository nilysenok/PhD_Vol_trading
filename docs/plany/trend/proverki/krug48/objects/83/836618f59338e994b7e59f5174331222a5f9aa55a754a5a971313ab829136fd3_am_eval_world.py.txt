"""Мир подставных рядов для тестов оценки S-AM (AM-EVAL, не тест): 2198 дат D_M, ряды S-AM/AMT/AMX/AMP = rck.F · exp(известный сдвиг), всё в tmp (боевые данные, CHECKPOINT, реестр не читаются и не пишутся).
Здесь же — НЕЗАВИСИМЫЙ счёт тестировщика (QLIKE, Холм, периоды, срез, DX-LVL, набор защиты, AM-DEC по разд. 6.6) и `mutate` (мутант = копия исходника модуля с заменой, подключается через monkeypatch)."""
import torch  # noqa: F401  (первым, класс № 152)
import hashlib
import importlib
import json
import os
import types
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import am_eval_cfg as C

ACT = pd.Timestamp("2020-08-03")
EPS = dict(am=0.02, amt=0.005, amx=0.01, amp=-0.01)
REG = dict(n=877, n_base=873, n_wide=3459, n_wide_base=3451, registered_at="01.01.2026 00:00:00", rows=4, syn=True)


SEG = (("2018-01-04", "2018-12-31", 253), ("2019-01-02", "2019-12-31", 247), ("2020-01-03", "2020-07-31", 148), ("2020-08-03", "2020-08-03", 1), ("2020-08-04", "2020-12-31", 100), ("2021-01-04", "2021-12-31", 261),
       ("2022-01-04", "2022-12-30", 236), ("2023-01-03", "2023-12-29", 248), ("2024-01-03", "2024-12-27", 250), ("2025-01-03", "2025-12-30", 250), ("2026-01-05", "2026-11-10", 204))


def calendar(n=2198):
    """Как D_M: 2198 пар t⁺ 2018-01-04…2026-11-10; 2018 — 253; h1 (≤ 2021) — 1010, h2 — 1188; активных (d ≥ 2020-08-03) — 1549 (месяц август 2020 целиком активный); есть 2022-02-24."""
    out = []
    for a, b, k in SEG:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        out += list(a + pd.to_timedelta(np.unique(np.round(np.linspace(0, (b - a).days, k)).astype(int)), "D"))
    tp = pd.DatetimeIndex(out)
    i = int(np.argmin(np.abs((tp - pd.Timestamp("2022-02-24")).days)))
    tp = tp.delete(i).insert(i, pd.Timestamp("2022-02-24"))
    assert len(tp) == n and tp.is_monotonic_increasing and tp.is_unique and (tp.year <= 2021).sum() == 1010 and (tp.year == 2018).sum() == 253
    return (tp[:1] - pd.Timedelta(days=1)).append(tp[:-1]), tp


def build(tmp, mp, eps=None, lay=None, level=None, seed=7):
    """eps[k] — число или массив: ln(F_k/F_rck) = eps·s, s = sign(ln(RV/F)) на активных днях (шаг к цели); lay — то же для X1_R; level[k] — массив, прибавляемый к ln F."""
    n, (eps, lay, level) = 2198, (eps or EPS, lay, level or {})
    d, tp = calendar(n)
    r = np.random.default_rng(seed)
    rv = np.exp(r.normal(-0.5, 0.5, n))
    F0 = rv * np.exp(r.normal(0.05, 0.4, n))
    act = np.asarray(d >= ACT)
    s = np.sign(np.log(rv / F0)) * act
    mon = d.to_period("M").to_timestamp()
    base = pd.DataFrame(dict(d=d, t_plus=tp, rv=rv, cfg8=F0 * 1.03, C=F0 * np.exp(r.normal(0, 0.1, n)), F=F0, X1_R=F0 * np.exp(r.normal(0, 0.1, n)), pi=r.uniform(size=n), active=act, lam=np.where(mon.month % 3 == 0, 0.0, 0.1),
                            refit_R=mon, refit_date=mon, n_train=250.0, gam_c=0.5, gam_p=0.5, th_c0=0.1, th_p0=0.1, th_c1=0.1, th_p1=0.1, F_fr=F0, beta_gap=0.0))
    base.to_parquet(tmp / "rck.parquet")
    rcd = base.copy()
    rcd["F"] = F0 * 1.001
    rcd.to_parquet(tmp / "rcd.parquet")
    (tmp / "AM").mkdir()
    val = lambda v: np.asarray(v(d, tp, rv, F0, act) if callable(v) else v)      # число / массив / функция мира
    for k, name in (("am", "am"), ("amt", "amt"), ("amx", "amx"), ("amp", "amp")):
        a, e = base.copy(), val(eps[k]) * s + val(level.get(k, 0.0))
        le = val((lay or eps)[k]) * s
        a["F"], a["C"], a["X1_R"], a["pi"] = F0 * np.exp(e), base["C"] * np.exp(e), base["X1_R"] * np.exp(le), np.clip(base["pi"] + 0.01 * act, 0, 1)
        if k == "amx":
            a["theta_q"] = 0.1
        a.to_parquet(tmp / "AM" / (name + ".parquet"))
    jit = lambda sd, sg: F0 * np.exp(np.random.default_rng(sd).normal(0, sg, n))
    x = pd.DataFrame(dict(d=d, t_plus=tp, rv=rv, K1=jit(1, .2), K2=jit(2, .2), K3=jit(3, .2), F=jit(4, .15), W5G=jit(5, .15)))
    mp.setattr(C.K, "load", lambda: x)
    feat = pd.DataFrame(dict(span5=np.full(n, 5.0), span22=np.linspace(13, 49, n), trunc22=np.isin(np.arange(n), np.arange(1000, 1034))), index=d)
    feat.to_parquet(tmp / "feat_am.parquet")
    cp = tmp / "CHECKPOINT.json"
    cp.write_text(json.dumps({"S.AM.registered": REG, "S.IV.registered": dict(n=900, n_wide=3500, n_base=890, n_wide_base=3490)}, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    (tmp / "rep").mkdir()
    return dict(tmp=tmp, cp=cp, amdir=tmp / "AM", rck=tmp / "rck.parquet", rcd=tmp / "rcd.parquet", feat=tmp / "feat_am.parquet", rep=tmp / "rep", rv=rv, d=d, tp=tp, F0=F0, s=s, act=act, x=x)


def kw(w) -> dict:
    return dict(ckpt=w["cp"], amdir=w["amdir"], rck=w["rck"], rcd=w["rcd"], feat=w["feat"])


def activate(w, mp) -> None:
    mp.setattr(C.K, "load", lambda: w["x"])


# ---------------- независимый счёт ----------------
def ql(rv, F):
    u = np.log(rv / F)
    return np.exp(u) - u - 1.0


def holm(p, N):
    o, out, run = np.argsort(p, kind="stable"), np.empty(len(p)), 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (N - r) * p[i]))
        out[i] = run
    return out


def periods(tp):
    y = tp.year.to_numpy()
    p = {str(k): y == k for k in range(2018, 2026)}
    p["2026_до_27.02"], p["2026_F"] = (y == 2026) & (tp <= pd.Timestamp("2026-02-27")), tp > pd.Timestamp("2026-02-27")
    return p


def trim(lz, lb, k=22):
    d = lz - lb
    o = np.argsort(d, kind="stable")
    keep = np.ones(len(d), bool)
    keep[o[:k]] = keep[o[len(d) - k:]] = False
    return 100.0 * d[keep].sum() / lb[keep].sum()


def lvl(d, Fa, Fr):
    out, mo = np.array(Fr, float), np.asarray(d.year * 100 + d.month)
    for k in np.unique(mo):
        m = mo == k
        out[m] = Fr[m] * np.exp(np.log(Fa[m] / Fr[m]).mean())
    return out


def set_ok(rv, tp, F, b, lay):
    lz, lb, y, pm = ql(rv, F["S-AM"]), ql(rv, F[b]), tp.year.to_numpy(), periods(tp)
    dl = lambda m: 100.0 * (lz[m].mean() - lb[m].mean()) / lb[m].mean()
    best = min(pm, key=lambda p: (lz[pm[p]] - lb[pm[p]]).sum())
    k = ~pm[best]
    return bool(dl(y <= 2021) <= .415 and dl(y >= 2022) <= .50 and dl(y == 2018) <= 1.0 and 100 * (lz[k] - lb[k]).sum() / lb[k].sum() <= 0 and trim(lz, lb) < 0 and trim(ql(rv, F["X1_R(S-AM)"]), ql(rv, F[lay])) < 0)


def own_code(rv, tp, F):
    q = {k: ql(rv, v).mean() for k, v in F.items()}
    h = [q["S-AM"] < q[b] for b in ("S-RCK", "S-AMT", "S-AMX", "S-AMP")]
    lv = q["S-AM"] < q["DX-LVL"]
    ok = set_ok(rv, tp, F, "W5-G", "X1") and set_ok(rv, tp, F, "S-RCK", "X1_R(S-RCK)")
    return "5" if not h[0] else "3" if not (h[1] and h[2] and lv) else "4" if not h[3] else "1" if ok else "2"


def own_problems(t, inp) -> list:
    """Независимая сверка таблиц `compute` (QLIKE, Δ, DX-LVL, Холм N, формулировки, вклады лет, AM-DEC) — свой счёт, код автора не вызывается."""
    rv, tp, d, bad = inp["rv"], inp["tp"], inp["d"], []
    F = dict(inp["F"])
    F["DX-LVL"] = lvl(d, F["S-AM"], F["S-RCK"])
    bad += ["DX-LVL ≠ независимому (помесячный)"] * (not np.allclose(inp["F"]["DX-LVL"], F["DX-LVL"], rtol=1e-12, atol=0))
    q = {k: ql(rv, v).mean() for k, v in F.items()}
    tb = t["table"].set_index("series")
    for k in C.SHOWN:
        bad += ["qlike %s" % k] * bool(abs(tb.at[k, "qlike"] / q[k] - 1) > 1e-12)
        bad += ["Δ %s к %s: знак/база" % (k, b) for b in C.FAM if abs(tb.at[k, "d_%s_pct" % b] - 100 * (q[k] - q[b]) / q[b]) > 1e-9]
    m = t["stats"][t["stats"]["kind"] == "main"]
    bad += ["main: n ≠ 2198 (обрезка дат)"] * (not (m["n"] == 2198).all())
    for col, N in (("p_holm_N", 877), ("p_holm_Nwide", 3459), ("p_holm_m", 10)):
        bad += ["Холм %s ≠ независимому (N = %d)" % (col, N)] * (not np.allclose(m[col], holm(m["p_dm"].to_numpy(), N), rtol=1e-9, atol=0))
    ph = holm(m["p_dm"].to_numpy(), 877)
    for (_, r), p in zip(m.iterrows(), ph):
        b = r["base"]
        bad += ["Δ main %s: знак/база" % b] * bool(abs(r["delta_pct"] - 100 * (q["S-AM"] - q[b]) / q[b]) > 1e-9)
        want = "численно не лучше" if not r["delta_pct"] < 0 else "лучше" if (p < .05 and r["p_spa_c"] < .05) else "численно лучше"
        bad += ["формулировка %s: %r ≠ %r" % (b, r["verdict"][:20], want)] * (not r["verdict"].startswith(want))
    y, n = t["years"], len(rv)
    for (s, b, kd), g in y[(y["base"] != "-") & y["kind"].isin(("period", "half"))].groupby(["series", "base", "kind"]):
        own = 100 * (q[s] - q[b]) / q[b]
        bad += ["Σ вкладов %s|%s|%s ≠ Δ" % (s, b, kd)] * bool(abs(g["contrib_pct"].sum() - own) > 1e-12)
        bad += ["вклад %s|%s %s" % (s, b, p) for p, c in zip(g["period"], g["contrib_pct"]) if kd == "period" and abs(c - 100 * (ql(rv, F[s]) - ql(rv, F[b]))[periods(tp)[p]].sum() / (n * q[b])) > 1e-12]
    dd = t["dec"].set_index("id")
    code = own_code(rv, tp, F)
    bad += ["AM-DEC %s ≠ AM-DEC-%s" % (dd.at["AM-DEC", "value"], code)] * (dd.at["AM-DEC", "value"] != "AM-DEC-" + code)
    bad += ["ответ Ж-268 ≠ да только при AM-DEC-1"] * (dd.at["ответ Ж-268", "value"] != ("да" if code == "1" else "нет"))
    bad += ["%s ≠ независимому" % h for h, b in (("H-AM1", "S-RCK"), ("H-AM2", "S-AMT"), ("H-AM3", "S-AMX"), ("H-AM4", "S-AMP"), ("LVL", "DX-LVL")) if bool(dd.at[h, "passed"]) != bool(q["S-AM"] < q[b])]
    bad += ["Δ %s в DEC: база" % h for h, b in (("H-AM1", "S-RCK"), ("LVL", "DX-LVL")) if abs(dd.at[h, "value"] - 100 * (q["S-AM"] - q[b]) / q[b]) > 1e-9]
    return bad


# ---------------- мутанты ----------------
def mutate(mp, mod: str, pairs, outdir=None):
    """Копия исходника `models_v2.s18.<mod>` с заменами (каждая `old` встречается ровно один раз) → в `AM_MUT_DIR`/outdir; атрибуты мутанта подставляются в живой модуль (monkeypatch)."""
    m = importlib.import_module("models_v2.s18." + mod)
    src = Path(m.__file__).read_text(encoding="utf-8")
    for old, new in pairs:
        assert src.count(old) == 1, (mod, old)
        src = src.replace(old, new)
    d = Path(os.environ.get("AM_MUT_DIR") or outdir)
    d.mkdir(parents=True, exist_ok=True)
    f = d / ("%s_mut_%s.py" % (mod, hashlib.sha256(repr(pairs).encode()).hexdigest()[:8]))
    f.write_text(src, encoding="utf-8")
    ns = types.ModuleType(m.__name__)
    ns.__file__ = str(f)
    exec(compile(src, str(f), "exec"), ns.__dict__)
    for k, v in vars(ns).items():
        if not k.startswith("__"):
            mp.setattr(m, k, v, raising=False)
