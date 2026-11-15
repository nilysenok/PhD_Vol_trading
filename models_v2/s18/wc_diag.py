"""W1-C, диагностики карточки (разд. 6): I1 скачок переоценки и R_J, I2 разброс членов, I3 доля членов с λ*_b > 0, уровень и форма x_t = ln(F^C1 / F^S-RCK); правило ответа «уровень или стабилизация».
Только чтение: выходы `wc_walk` (`data/regen/harj_struct/W1/C/*.parquet`, кэш месяцев в scratchpad `w1/c/_part/`), `R/rck.parquet`, таблица оценщика `EVAL_TABLE.csv`; RV в I1–I3 не используется.
Пишет `docs/otchety/harj_struct/W1/C/WC_DIAG.csv` (`--write`); `--check` пересчитывает и сверяет с файлом, ничего не пишет.
J_d = |ln C^(D)(x_d) − ln C^(D−1)(x_d)| на днях месяца D, если D и D−1 активны; C^(D−1)(x_d) — параметры прошлой переоценки на признаках дня d (у бэггинга — среднее ln по 25 членам прошлого месяца).
Правило (карточка, до счёта): «преимущественно сдвиг уровня», если |Δ(C1b)| ≥ ½|Δ(C1)| и знаки равны; иначе «преимущественно форма/стабилизация», если |Δ(C1a)| ≥ ½|Δ(C1)| и знаки равны; иначе «не разделяется».
R_J ≤ 0,5 — «нестабильность заметно уменьшена», 0,5 < R_J < 1 — «слабо уменьшена», R_J ≥ 1 — «не уменьшена».
Запуск: python3 -W ignore -m models_v2.s18.wc_diag --write | --check"""
from __future__ import annotations

import torch  # noqa: F401  (первым: класс № 152)

import pickle
import sys

import numpy as np
import pandas as pd

from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as W
from models_v2.s18 import wc_walk as WC

torch.set_num_threads(1)
DOC = WC.ROOT / "docs/otchety/harj_struct/W1/C"
OUTF = DOC / "WC_DIAG.csv"


def _lnc(theta, lam, V) -> np.ndarray:
    lc8 = np.log(V.c8.numpy())
    return lc8 if not (lam > 0.0) else RL.lnc_of(torch.as_tensor(np.asarray(theta, float)), V, "CK").numpy()


def parts() -> tuple:
    ctx = W.make_ctx("CK")
    key = "%s_%s" % (WC.code_key(), "-".join(map(str, range(1, WC.B + 1))))
    return ctx, [(a, b, pickle.loads((WC.SP / "_part" / key / ("m%03d.pkl" % a)).read_bytes())) for a, b in W.month_bounds(ctx)]


def compute() -> pd.DataFrame:
    ctx, ps = parts()
    rk, c1 = pd.read_parquet(WC.RCK), pd.read_parquet(WC.OUT / "W1-C1.parquet")
    names, rows = WC.NAMES, []
    J = {"S-RCK": [], "W1-C1": []}
    cbag_ok = all(np.array_equal(r["C"], c1["C"].to_numpy()[a:b]) for a, b, r in ps)
    for (a0, b0, r0), (a, b, r) in zip(ps, ps[1:]):
        if not (r0["active"] and r["active"]):
            continue
        V = ctx.view(ctx.dp[a:b])
        th, th0 = rk[names].to_numpy(float), rk["lam"].to_numpy(float)
        J["S-RCK"] += list(np.abs(_lnc(th[a], th0[a], V) - _lnc(th[a0], th0[a0], V)))
        now = np.mean([_lnc(m["theta"], m["lam"], V) for m in r["res"]], axis=0)
        prev = np.mean([_lnc(m["theta"], m["lam"], V) for m in r0["res"]], axis=0)
        J["W1-C1"] += list(np.abs(now - prev))
    for k, v in J.items():
        v = np.asarray(v)
        rows += [("I1", k, "J_mean", float(v.mean())), ("I1", k, "J_q90", float(np.quantile(v, 0.9))), ("I1", k, "J_max", float(v.max())), ("I1", k, "n_days", float(len(v)))]
    rj = float(np.mean(J["W1-C1"]) / np.mean(J["S-RCK"]))
    rows.append(("I1", "W1-C1/S-RCK", "R_J", rj))
    act = [(a, b, r) for a, b, r in ps if r["active"]]
    lam_rck = np.array([rk["lam"].iloc[a] for a, _, _ in act])
    share = np.array([np.mean([m["lam"] > 0.0 for m in r["res"]]) for _, _, r in act])
    sd = np.concatenate([np.std([np.log(m["C"]) for m in r["res"]], axis=0) for _, _, r in act])
    rows += [("I2", "W1-C1", "sd_members_lnC_mean", float(sd.mean())), ("I2", "W1-C1", "sd_members_lnC_q90", float(np.quantile(sd, 0.9))), ("I2", "W1-C1", "mc_se_mean", float(sd.mean() / np.sqrt(WC.B)))]
    rows += [("I3", "S-RCK", "months_active", float(len(act))), ("I3", "S-RCK", "months_theta0", float((lam_rck == 0).sum())), ("I3", "S-RCK", "switches_lam", float((np.diff(lam_rck) != 0).sum())),
             ("I3", "W1-C1", "share_adm_mean", float(share.mean())), ("I3", "W1-C1", "share_adm_in_rck_theta0_months", float(share[lam_rck == 0].mean())), ("I3", "W1-C1", "share_adm_in_rck_active_months", float(share[lam_rck > 0].mean())),
             ("I3", "W1-C1", "months_all_members_theta0", float((share == 0).sum())), ("I3", "W1-C1", "months_all_members_adm", float((share == 1).sum()))]
    x = np.log(c1["F"].to_numpy() / rk["F"].to_numpy())
    on = c1["active"].to_numpy(bool)
    mon = pd.Series(x[on]).groupby(c1["refit_R"].to_numpy()[on]).transform("mean").to_numpy()
    rows += [("lev", "W1-C1/S-RCK", "mean_x_active_pct", float(100 * x[on].mean())), ("lev", "W1-C1/S-RCK", "sd_x_active_pct", float(100 * x[on].std())),
             ("lev", "W1-C1/S-RCK", "share_var_month_mean", float(np.var(mon) / np.var(x[on]))), ("lev", "W1-C1", "s_D_mean_pct", float(100 * c1.loc[on, "s_D"].mean()))]
    tab = pd.read_csv(DOC / "EVAL_TABLE.csv", comment="#").set_index("series")["d_S-RCK_pct"]
    d, da, db = tab["W1-C1"], tab["W1-C1a"], tab["W1-C1b"]
    same = lambda u: np.sign(u) == np.sign(d) and abs(u) >= 0.5 * abs(d)
    verdict = "преимущественно сдвиг уровня" if same(db) else "преимущественно форма/стабилизация" if same(da) else "не разделяется"
    inst = "нестабильность заметно уменьшена" if rj <= 0.5 else "нестабильность слабо уменьшена" if rj < 1 else "нестабильность не уменьшена"
    rows += [("rule", "W1-C1", "level_or_shape", verdict), ("rule", "W1-C1", "instability", inst), ("check", "W1-C1", "C_cache_equals_parquet", str(cbag_ok))]
    return pd.DataFrame(rows, columns=["block", "series", "key", "value"])


def text(df: pd.DataFrame) -> str:
    head = "# W1-C диагностики (wc_diag) · посчитано, предварительно · DEVELOPMENT / HISTORICAL WALK-FORWARD, на изученной истории; D_M 2198 дат; RV в I1–I3 не используется\n"
    return head + df.to_csv(index=False, float_format="%.10g")


def main(argv) -> int:
    df = compute()
    t = text(df)
    if "--write" in argv:
        OUTF.write_text(t, encoding="utf-8")
        print(t)
        return 0
    if "--check" in argv:
        ok = OUTF.exists() and OUTF.read_text(encoding="utf-8") == t
        print("wc_diag --check: %s" % ("ok, файл = пересчёту" if ok else "FAIL"))
        return 0 if ok else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
