"""Мир подставных рядов для тестов оценки S-TA (TA-EVAL, не тест): 2198 дат D_M; M, C, s, β, gap — синтетические; ряды S-TA/TAC/TAX/TAP построены ПО ФОРМУЛАМ разд. 2 (π → X1 = combine → F = X1·e^β при on) с известными сдвигами логита π;
всё в tmp (боевые данные, CHECKPOINT, реестр не читаются и не пишутся). Здесь же — НЕЗАВИСИМЫЙ счёт тестировщика (QLIKE, Холм, периоды, срез, DX-LVL разд. 6.1, набор защиты, TA-DEC по порядку 6.6) и `mutate`."""
import torch  # noqa: F401  (первым, класс № 152)
import hashlib
import importlib
import json
import os
import types
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

import am_eval_world as AW
from models_v2.s11.v4_ntp_state import combine
from models_v2.s18 import ta_core as CORE
from models_v2.s18 import ta_eval_cfg as C

REG = dict(n=877, n_base=873, n_wide=3459, n_wide_base=3451, registered_at="01.01.2026 00:00:00", rows=4, syn=True)
LAYER_TA = "X1(S-TA)"
NOISE = 0.5
SH = dict(ta=0.8, tac=0.3, tax=0.2, tap=-0.5)           # сдвиг логита π на (2h − 1): h = 1 в дни, где C лучше M
ql, holm, periods, trim, calendar = AW.ql, AW.holm, AW.periods, AW.trim, AW.calendar


def real_state():
    """Что тест мог бы испортить в боевом: таблицы S_TA_* (имена и sha) и ключи S.TA.eval / S.TA.SYN в CHECKPOINT. Остальные ключи пишут параллельные листы — их не сравниваем."""
    cp = json.loads(C.CKPT.read_text(encoding="utf-8")) if C.CKPT.exists() else {}
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(C.REP.glob("S_TA_*"))}, cp.get("S.TA.eval"), cp.get("S.TA.SYN")


def final(M, C_, pi, on, beta):
    x1 = combine(M, C_, pi)
    return np.where(on, x1 * np.exp(beta), x1)


def build(tmp, mp, sh=None, seed=11, noise=None):
    """sh[kind] — число или функция (d, tp, h) -> массив: сдвиг логита π относительно π S-RCK. Возвращает мир (пути, массивы, inp для ta_core.inputs)."""
    sh, n = {**SH, **(sh or {})}, 2198
    d, tp = calendar(n)
    r = np.random.default_rng(seed)
    rv = np.exp(r.normal(-0.5, 0.5, n))
    Cc, Mm = rv * np.exp(r.normal(0.0, 0.15, n)), rv * np.exp(0.4 + r.normal(0.0, 0.3, n))
    h = (np.abs(np.log(rv / Cc)) < np.abs(np.log(rv / Mm))).astype(float)
    mon = d.to_period("M").to_timestamp()
    on, beta, pi0 = np.asarray(mon.month % 2 == 0), np.where(mon.month % 2 == 0, 0.01, 0.0), r.uniform(0.3, 0.6, n)
    F0 = final(Mm, Cc, pi0, on, beta)
    base = pd.DataFrame(dict(d=d, t_plus=tp, rv=rv, cfg8=F0 * 1.03, C=Cc, F=F0, X1_R=combine(Mm, Cc, pi0), pi=pi0, beta_gap=beta, refit_date=mon, active=True))
    base.to_parquet(tmp / "rck.parquet")
    rcd = base.copy()
    rcd["F"] = F0 * 1.001
    rcd.to_parquet(tmp / "rcd.parquet")
    (tmp / "TA").mkdir()
    fr = {}
    for k, name in (("ta", "S-TA"), ("tac", "S-TAC"), ("tax", "S-TAX"), ("tap", "S-TAP")):
        v = sh[k](d, tp, h) if callable(sh[k]) else sh[k] * (2 * h - 1)
        v = v + (NOISE if noise is None else noise) * np.random.default_rng(100 + len(fr)).normal(size=n)          # шум каждого ряда свой: p-значения не вырождены в 0 (нужны для N = 10^120)
        pi =expit(logit(pi0) + v)
        x1 = combine(Mm, Cc, pi)
        a = pd.DataFrame(dict(d=d, t_plus=tp, rv=rv, C=Cc, pi=pi, X1=x1, F=final(Mm, Cc, pi, on, beta), alpha_N=0.02, alpha_E=0.02, alpha_eff_mean=0.02, b=0.0, abar_N=1.0, abar_E=1.0))
        a.to_parquet(tmp / "TA" / (k + ".parquet"))
        fr[name] = a
    jit = lambda sd, sg: F0 * np.exp(np.random.default_rng(sd).normal(0, sg, n))
    x = pd.DataFrame(dict(d=d, t_plus=tp, rv=rv, M=Mm, s=r.integers(0, 2, n), K1=jit(1, .2), K2=jit(2, .2), K3=jit(3, .2), F=jit(4, .15), W5G=jit(5, .15)))
    inp = CORE.make_inp(d.values, tp.values, Mm, Cc, x["s"], beta, on, np.ones(n), np.ones(n), np.zeros(n))
    cp = tmp / "CHECKPOINT.json"
    cp.write_text(json.dumps({"S.TA.registered": REG, "S.TA.SYN": dict(admitted=True), "S.AM.registered": dict(n=873, n_wide=3451, n_base=868, n_wide_base=3441), "S.IV.registered": dict(n=900, n_wide=3500, n_base=890, n_wide_base=3490)}, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    (tmp / "rep").mkdir()
    return dict(tmp=tmp, cp=cp, tadir=tmp / "TA", rck=tmp / "rck.parquet", rcd=tmp / "rcd.parquet", rep=tmp / "rep", rv=rv, d=d, tp=tp, M=Mm, C=Cc, h=h, on=on, beta=beta, pi0=pi0, x=x, core=inp, F0=F0, frames=fr)


def activate(w, mp) -> None:
    mp.setattr(C.K, "load", lambda: w["x"])
    mp.setattr(CORE, "inputs", lambda rv=None: w["core"])


def kw(w) -> dict:
    return dict(ckpt=w["cp"], tadir=w["tadir"], rck=w["rck"], rcd=w["rcd"])


# ---------------- независимый счёт ----------------
def lvl(w, pi_ta, pi_rck):
    """DX-LVL разд. 6.1: π_lvl = σ(logit π_RCK + ℓ̄_месяца), ℓ̄ — среднее (logit π_TA − logit π_RCK) по дням месяца выпуска; X1, β — как у S-TA."""
    dl, mo = logit(pi_ta) - logit(pi_rck), np.asarray(w["d"].year * 100 + w["d"].month)
    lb = pd.Series(dl).groupby(mo).transform("mean").to_numpy()
    return final(w["M"], w["C"], expit(logit(pi_rck) + lb), w["on"], w["beta"])


def series(w, inp):
    F = dict(inp["F"])
    F["DX-LVL"] = lvl(w, w["frames"]["S-TA"]["pi"].to_numpy(), w["pi0"])
    return F


def set_ok(rv, tp, F, b, lay):
    lz, lb, y, pm = ql(rv, F["S-TA"]), ql(rv, F[b]), tp.year.to_numpy(), periods(tp)
    dl = lambda m: 100.0 * (lz[m].mean() - lb[m].mean()) / lb[m].mean()
    best = min(pm, key=lambda p: (lz[pm[p]] - lb[pm[p]]).sum())
    k = ~pm[best]
    return bool(dl(y <= 2021) <= .415 and dl(y >= 2022) <= .50 and dl(y == 2018) <= 1.0 and 100 * (lz[k] - lb[k]).sum() / lb[k].sum() <= 0 and trim(lz, lb) < 0 and trim(ql(rv, F[LAYER_TA]), ql(rv, F[lay])) < 0)


def own_code(rv, tp, F):
    q = {k: ql(rv, v).mean() for k, v in F.items()}
    h = [q["S-TA"] < q[b] for b in ("S-RCK", "S-TAC", "S-TAX", "S-TAP")]
    lv = q["S-TA"] < q["DX-LVL"]
    ok = set_ok(rv, tp, F, "W5-G", "X1") and set_ok(rv, tp, F, "S-RCK", "X1_R(S-RCK)")
    return "5" if not h[0] else "3" if not (h[1] and h[2] and lv) else "4" if not h[3] else "1" if ok else "2"


def own_problems(t, inp, w) -> list:
    """Независимая сверка таблиц `compute` (QLIKE, Δ, DX-LVL, Холм N, формулировки, вклады лет, TA-DEC) — свой счёт, код автора не вызывается."""
    rv, tp, bad = inp["rv"], inp["tp"], []
    F = series(w, inp)
    bad += ["DX-LVL ≠ независимому (π сдвинут на среднее логит-разности месяца)"] * (not np.allclose(inp["F"]["DX-LVL"], F["DX-LVL"], rtol=1e-12, atol=0))
    q = {k: ql(rv, v).mean() for k, v in F.items()}
    tb = t["table"].set_index("series")
    for k in C.SHOWN:
        bad += ["qlike %s" % k] * bool(abs(tb.at[k, "qlike"] / q[k] - 1) > 1e-12)
        bad += ["Δ %s к %s: знак/база" % (k, b) for b in C.FAM if abs(tb.at[k, "d_%s_pct" % b] - 100 * (q[k] - q[b]) / q[b]) > 1e-9]
    m = t["stats"][t["stats"]["kind"] == "main"]
    bad += ["main: n ≠ 2198 (обрезка дат)"] * (not (m["n"] == 2198).all())
    for col, N in (("p_holm_N", 877), ("p_holm_Nwide", 3459), ("p_holm_m", 10)):
        bad += ["Холм %s ≠ независимому (N = %d)" % (col, N)] * (not np.allclose(m[col], holm(m["p_dm"].to_numpy(), N), rtol=1e-9, atol=0))
    for (_, r), p in zip(m.iterrows(), holm(m["p_dm"].to_numpy(), 877)):
        b = r["base"]
        bad += ["Δ main %s: знак/база" % b] * bool(abs(r["delta_pct"] - 100 * (q["S-TA"] - q[b]) / q[b]) > 1e-9)
        want = "численно не лучше" if not r["delta_pct"] < 0 else "лучше" if (p < .05 and r["p_spa_c"] < .05) else "численно лучше"
        bad += ["формулировка %s: %r ≠ %r" % (b, r["verdict"][:20], want)] * (not r["verdict"].startswith(want))
    y, n = t["years"], len(rv)
    for (s, b, kd), g in y[(y["base"] != "-") & y["kind"].isin(("period", "half"))].groupby(["series", "base", "kind"]):
        own = 100 * (q[s] - q[b]) / q[b]
        bad += ["Σ вкладов %s|%s|%s ≠ Δ" % (s, b, kd)] * bool(abs(g["contrib_pct"].sum() - own) > 1e-12)
        bad += ["вклад %s|%s %s" % (s, b, p) for p, c in zip(g["period"], g["contrib_pct"]) if kd == "period" and abs(c - 100 * (ql(rv, F[s]) - ql(rv, F[b]))[periods(tp)[p]].sum() / (n * q[b])) > 1e-12]
    dd = t["dec"].set_index("id")
    code = own_code(rv, tp, F)
    bad += ["TA-DEC %s ≠ TA-DEC-%s" % (dd.at["TA-DEC", "value"], code)] * (dd.at["TA-DEC", "value"] != "TA-DEC-" + code)
    bad += ["ответ Ж-269 ≠ да только при TA-DEC-1"] * (dd.at["ответ Ж-269", "value"] != ("да" if code == "1" else "нет"))
    bad += ["%s ≠ независимому" % h for h, b in (("H-TA1", "S-RCK"), ("H-TA2", "S-TAC"), ("H-TA3", "S-TAX"), ("H-TA4", "S-TAP"), ("LVL", "DX-LVL")) if bool(dd.at[h, "passed"]) != bool(q["S-TA"] < q[b])]
    bad += ["Δ %s в DEC: база" % h for h, b in (("H-TA1", "S-RCK"), ("H-TA2", "S-TAC"), ("H-TA3", "S-TAX"), ("H-TA4", "S-TAP"), ("LVL", "DX-LVL")) if abs(dd.at[h, "value"] - 100 * (q["S-TA"] - q[b]) / q[b]) > 1e-9]
    return bad


# ---------------- мутанты ----------------
def mutate(mp, mod: str, pairs, outdir=None):
    """Копия исходника `models_v2.s18.<mod>` с заменами (каждая `old` ровно один раз) → в `TA_MUT_DIR`/outdir; атрибуты мутанта подставляются в живой модуль (monkeypatch)."""
    m = importlib.import_module("models_v2.s18." + mod)
    src = Path(m.__file__).read_text(encoding="utf-8")
    for old, new in pairs:
        assert src.count(old) == 1, (mod, old)
        src = src.replace(old, new)
    d = Path(os.environ.get("TA_MUT_DIR") or outdir)
    d.mkdir(parents=True, exist_ok=True)
    f = d / ("%s_mut_%s.py" % (mod, hashlib.sha256(repr(pairs).encode()).hexdigest()[:8]))
    f.write_text(src, encoding="utf-8")
    ns = types.ModuleType(m.__name__)
    ns.__file__ = str(f)
    exec(compile(src, str(f), "exec"), ns.__dict__)
    for k, v in vars(ns).items():
        if not k.startswith("__"):
            mp.setattr(m, k, v, raising=False)
