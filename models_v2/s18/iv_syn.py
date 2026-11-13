"""S-IV, лист IV-SYN (`docs/otchety/harj_struct/S_IV_SPEC.md`, разд. 6): синтетический допуск на реальных φ (`iv_data.phi_iv`) и F0 (`iv_data.f0`); Y синтетическая.
Статус: DEVELOPMENT. Реальная RV t⁺ не читается (`iv_data.y_f0` не вызывается); реестр и `IV/*.parquet` не пишутся.
Постановка: y = Z/u*(φ), Y = F0·y, u* = 1,03 + θ*ᵀ clip(φ̃_full, −4, 4), φ̃_full — по всем 2198 датам (только для истины); θ* ∝ (1; −0,5; 0,5; 0), с. о. θ*ᵀφ̃_full = 0,10 («сильный») / 0,05 («реальный») / 0 («нулевой»);
min u* < 0,3 — стоп (θ* не перемасштабируется). Z: «калиброванный» (↺ в шапке спецификации) и «стресс» (W.G6); 8 повторов, seed SeedSequence([20261113, r]).
Допуск (а) — сильный: share(S-IV) ≥ 0,15 ∧ Δ(IV − IVC) < 0 ∧ Δ(IV − IVP) < 0; (в) — нулевой: Δ(IV − IVC) ≥ −0,15 % ∧ Δ(IVP − IVC) ≥ −0,15 % (средние по повторам, шум «cal»).
Выход: `S_IV_SYN.csv` (key, value, status) и ключ `S.IV.SYN` в CHECKPOINT слиянием ключей. Допуск не пройден — результат, порог не меняется.
Запуск: `python3 -W ignore -m models_v2.s18.iv_syn --write | --check | --print` (проверка — `iv_syn_chk.py`)."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
import sys

import numpy as np
import pandas as pd

from models_v2.s16 import x1_ya_walk as YA
from models_v2.s18 import iv_data as DT
from models_v2.s18 import iv_model as M
from models_v2.s18 import iv_walk as W
from models_v2.s18 import r_loss as RL

ROOT, CSV = DT.ROOT, DT.ROOT / "docs/otchety/harj_struct/S_IV_SYN.csv"
SPEC = DT.ROOT / "docs/otchety/harj_struct/S_IV_SPEC.md"
KEY, REPS, SEED = "S.IV.SYN", 8, W.SEED
SHARE_MIN, NULL_MIN, UMIN_STOP = 0.15, -0.15, 0.3
NOISE = {"cal": (0.62, 0.003, 15.0), "stress": (0.5, 0.01, 30.0)}
DIR = np.array([1.0, -0.5, 0.5, 0.0])
VARIANTS = {"IV": ("IV", {}), "IVC": ("IVC", {}), "IVL": ("IVL", {}), "IVP": ("IVP", {}), "IVF": ("IVF", {}), "IVnoA": ("IV", dict(free_a=False)),
            "IVl0": ("IVF", dict(fixlam=0.0)), "IVfix": ("IVF", {}), "IVmean": ("IV", dict(rule="mean"))}
ALL, STRESS = ("IV", "IVC", "IVL", "IVP", "IVnoA", "IVl0", "IVfix", "IVmean"), ("IV", "IVC", "IVP")
SCEN = (("null", 0.0, "cal", ALL), ("strong", 0.10, "cal", ALL), ("real", 0.05, "cal", ALL), ("null_stress", 0.0, "stress", STRESS), ("strong_stress", 0.10, "stress", STRESS))


def noise(rng, n: int, kind: str = "cal") -> np.ndarray:
    sig, pj, J = NOISE[kind]
    z = np.exp(rng.normal(-sig ** 2 / 2, sig, n)) * np.where(rng.random(n) < pj, J, 1.0)
    return z / (1.0 + pj * (J - 1.0))


def inputs() -> tuple:
    """(d, Phi, F0, t_plus): сохранённые φ, F0 и календарь пар; колонки RV не читаются."""
    d, Phi = DT.phi_iv()
    df, F0 = pd.read_parquet(ROOT / DT.RCK, columns=["d", "t_plus"]), DT.f0()[1]
    if not d.equals(pd.DatetimeIndex(df["d"])):
        raise SystemExit("rck: d ≠ φ.d")
    return d, Phi, F0, np.asarray(df["t_plus"], "datetime64[ns]")


def phi_full(Phi) -> np.ndarray:
    return (Phi - Phi.mean(0)) / Phi.std(0, ddof=1)


def theta_star(Phi, sd: float) -> np.ndarray:
    s = np.clip(phi_full(Phi), -4.0, 4.0) @ DIR
    return DIR * (sd / s.std(ddof=1)) if sd else np.zeros(len(DIR))


def ustar(Phi, sd: float) -> np.ndarray:
    return 1.03 + np.clip(phi_full(Phi), -4.0, 4.0) @ theta_star(Phi, sd)


def coverage(yP, XP, w, lam, th_tilde) -> float:
    """Доля координат θ*, покрытых 90 % сэндвич-интервалом (H — с тем же штрафом); последний месяц."""
    n, X1 = len(yP), np.column_stack([np.ones(len(yP)), XP])
    u = 1.0 + X1 @ w
    pen = np.full(X1.shape[1], 2 * lam)
    pen[0] = 0.0
    Hi = np.linalg.inv((X1.T / u ** 2) @ X1 / n + np.diag(pen))
    S = (X1.T * (yP - 1.0 / u) ** 2) @ X1 / n
    se = np.sqrt(np.diag(Hi @ S @ Hi) / n)[1:]
    return float(np.mean(np.abs(w[1:] - th_tilde) <= 1.645 * se))


def _param(df, y, Phi, d, tp, th) -> tuple:
    a = YA.month_starts(d)[-1]
    row = df.iloc[a]
    t = row[[c for c in df.columns if c.startswith("theta_")]].to_numpy(float)
    if not row["active"] or not np.isfinite(t).all() or not t.any():
        return None
    P = W.default_pool(tp, d, d[a])
    XP = M.prep(Phi, P)(P)
    w = np.concatenate([[row["a"]], t])
    tt = th * Phi[P].std(0, ddof=1) / Phi.std(0, ddof=1)
    return float(np.linalg.norm(t - tt) / np.linalg.norm(tt)), coverage(y[P], XP, w, row["lam"], tt)


def one_rep(args) -> dict:
    """Один повтор сценария: Q по видам (на днях активных месяцев общей маски), оракул, guard, параметры."""
    name, sd, nk, kinds, r, Phi, d, F0, tp = args
    us = ustar(Phi, sd)
    y = (F0 * (noise(np.random.default_rng(np.random.SeedSequence([SEED, r])), len(F0), nk) / us)) / F0     # Y = F0·y, y = Y/F0
    out, act = dict(Q={}, adm={}, guard=0, par={}), None
    for k in kinds:
        kind, kw = VARIANTS[k]
        df = W.walk(y, Phi, kind, d, tp, **kw)
        m = df["active"].to_numpy()
        act = m if act is None else act
        out["Q"][k] = float(RL.ell(y[m], df["lnr"].to_numpy()[m]).mean())
        mo = df[df["active"]].groupby("refit")[[c for c in df.columns if c.startswith("theta_")]].first()
        out["adm"][k] = float((mo.abs().sum(axis=1) > 0).mean())     # доля активных месяцев с θ ≠ 0
        if k == "IV":
            out["guard"] = int(df["guard"].sum())
        if sd and k in ("IV", "IVl0"):
            out["par"][k] = _param(df, y, Phi, d, tp, theta_star(Phi, sd))
    out["Qo"] = float(RL.ell(y[act], -np.log(us)[act]).mean())
    return out


def rows_of(name, sd, nk, kinds, reps: list) -> list:
    q = {k: np.array([r["Q"][k] for r in reps]) for k in kinds}
    qo, qc = np.array([r["Qo"] for r in reps]).mean(), q["IVC"].mean()
    rows = [("S.%s.%s.dq_pct" % (name, k), 100 * (q[k].mean() - qc) / qc, "допуск" if (name, k) in (("strong", "IV"), ("strong", "IVP"), ("null", "IV"), ("null", "IVP")) else "диагностика") for k in kinds]
    rows += [("S.%s.%s.adm" % (name, k), float(np.mean([r["adm"][k] for r in reps])), "диагностика") for k in kinds if k != "IVC"]
    if sd:
        rows += [("S.%s.%s.share" % (name, k), (qc - q[k].mean()) / (qc - qo), "допуск" if (name, k) == ("strong", "IV") else "диагностика") for k in kinds]
    dl = 100 * (q["IV"] - q["IVC"]) / q["IVC"]
    rows += [("S.%s.oracle_dq_pct" % name, 100 * (qo - qc) / qc, "диагностика"), ("S.%s.IV.guard" % name, float(sum(r["guard"] for r in reps)), "диагностика"),
             ("S.%s.IV.dq_sd_rep" % name, float(dl.std(ddof=1)), "диагностика")]
    for k in ("IV", "IVl0"):
        pr = [r["par"][k] for r in reps if r["par"].get(k)]
        if pr:
            rows += [("S.%s.%s.param_relerr" % (name, k), float(np.mean([p[0] for p in pr])), "диагностика (б)"),
                     ("S.%s.%s.cover90" % (name, k), float(np.mean([p[1] for p in pr])), "диагностика (б)"), ("S.%s.%s.n_param" % (name, k), float(len(pr)), "диагностика (б)")]
    return rows


def admission(v: dict) -> dict:
    """Допуск (а), (в) по таблице значений (ключ → число) с константами спецификации."""
    a = dict(share=v["S.strong.IV.share"], d_ivc=v["S.strong.IV.dq_pct"], d_ivp=v["S.strong.IV.dq_pct"] - v["S.strong.IVP.dq_pct"])
    c = dict(d_ivc=v["S.null.IV.dq_pct"], d_ivp=v["S.null.IVP.dq_pct"])
    pa = a["share"] >= SHARE_MIN and a["d_ivc"] < 0 and a["d_ivp"] < 0
    pv = c["d_ivc"] >= NULL_MIN and c["d_ivp"] >= NULL_MIN
    return dict(a=bool(pa), v=bool(pv), admitted=bool(pa and pv), a_vals=a, v_vals=c, share_min=SHARE_MIN, null_min_pct=NULL_MIN)


def run(reps: int = REPS) -> list:
    d, Phi, F0, tp = inputs()
    rows = []
    for nk in NOISE:
        zb = noise(np.random.default_rng(7), 2_000_000, nk)
        rows.append(("A.%s.qlike_oracle" % ("cal" if nk == "cal" else "stress"), float(np.mean(zb - np.log(zb) - 1)), "справочно"))
    for name, sd, nk, kinds in SCEN:
        us = ustar(Phi, sd)
        rows.append(("S.%s.umin" % name, float(us.min()), "допуск" if us.min() >= UMIN_STOP else "СТОП"))
        if us.min() < UMIN_STOP:
            raise SystemExit("IV-SYN: min u* = %.3f < 0,3 в сценарии %s — стоп листа, θ* не перемасштабируется" % (us.min(), name))
        if sd and nk == "cal":
            rows.append(("A.%s.gap" % name,float(np.mean(np.log(us)) + np.log(np.mean(1.0 / us))), "справочно"))
        res = [one_rep((name, sd, nk, kinds, r, Phi, d, F0, tp)) for r in range(reps)]
        rows += rows_of(name, sd, nk, kinds, res)
        print("%s: %d повторов готово" % (name, reps), flush=True)
    return rows


def _num(x) -> str:
    return repr(float(x))


def write(reps: int = REPS) -> dict:
    import hashlib
    import json
    from models_v2.s18 import r_reg as RR
    rows = run(reps)
    v = {k: x for k, x, _ in rows}
    adm = admission(v)
    pd.DataFrame([(k, _num(x), s) for k, x, s in rows], columns=["key", "value", "status"]).to_csv(CSV, index=False, lineterminator="\n")
    raw = RR.CKPT.read_text(encoding="utf-8")
    cp = json.loads(raw)
    if RR._dump(cp) != raw:
        raise SystemExit("CHECKPOINT.json: формат не совпадает с indent 1 / sorted keys")
    cp = json.loads(RR.CKPT.read_text(encoding="utf-8"))      # слияние по свежему содержимому
    cp[KEY] = dict(adm, csv_sha256=hashlib.sha256(CSV.read_bytes()).hexdigest(), spec_sha256=hashlib.sha256(SPEC.read_bytes()).hexdigest(), reps=reps,
                   written_at=RR.now_text(), umin_strong=v["S.strong.umin"], umin_real=v["S.real.umin"])
    tmp = RR.CKPT.with_suffix(".json.tmp")
    tmp.write_text(RR._dump(cp), encoding="utf-8")
    tmp.replace(RR.CKPT)
    return adm


def main(argv=None) -> int:
    from models_v2.s18 import iv_syn_chk as chk
    a = list(sys.argv[1:] if argv is None else argv)
    if a == ["--write"]:
        adm = write()
        print("S.IV.SYN:", adm)
        return 0
    if a == ["--print"]:
        for k, x, s in run():
            print("| `%s` | %.6g | %s |" % (k, x, s))
        return 0
    if a == ["--check"]:
        return chk.run(chk.check_syn, "--check")
    print("usage: python3 -W ignore -m models_v2.s18.iv_syn --write | --check | --print")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
