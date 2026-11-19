"""W15-BR, синтетика условий допуска и диагностика без цели (карточка `docs/otchety/harj_struct/W15/BR/CARD.md`, разд. 7, 8, 10). Вызывается из `wbr_chk`.
Синтетика — только над W9: реальные календарь, W9-U1n (F0), признаки склада; RV_syn = W9·exp(ε); реальная RV t⁺ — NaN (`wbr_walk.syn_frame`).
- `syn(cfg, D)`: нулевой мир (A-B8 по первым 5, A-B8w по всем) и миры эффекта по x_b (A-NZ, A-SH) и по x_w (справочно); три ряда на тех же реализациях.
  База — W9; оракул — W9·e^{g}; знаменатель q̄_W9 − q̄_orc — средние по реализациям сценария (№ 198); доля = (q̄_W9 − q̄)/(q̄_W9 − q̄_orc); порог 0,40.
- `diag()`: правило «дубля по информации» с C (CARD разд. 10, перенос `N15_AUDIT.md:16-18`) и корреляции x_b с обычной широтой, C, W8-G, N1.5, N1.6, DX m_brd — только признаки дня d.
API: `B8_MAX`, `NZ_MIN`, `SH_MIN`, `SD_MIN`, `N_B8`; `run_var(D, var)`; `syn(cfg, D) -> (bad, res)`; `auc(score, label)`; `logit_fit(X, y)`; `diag() -> list`."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2 import daily as DY
from models_v2.s17.fwd_src import LAST_SESSION, Src
from models_v2.s18 import wbr_data as WBD
from models_v2.s18 import wbr_walk as BW
from models_v2.s18 import wf_data as WFD
from models_v2.s18 import wk_syn as KS

B8_MAX, NZ_MIN, SH_MIN, SD_MIN, N_B8 = 0.50, 0.40, 0.50, 0.25, 5
AUC_DUP = 0.85
WIN_A, WIN_B = (pd.Timestamp("2015-01-01"), pd.Timestamp("2017-12-29")), (pd.Timestamp("2018-01-03"), pd.Timestamp("2026-11-10"))


def run_var(D: dict, var: str, pool=None, th_of=None) -> pd.DataFrame:
    return BW.assemble(D, var, BW.walk(D, var, pool, th_of))


def _cost(Ds: dict, df: pd.DataFrame) -> tuple:
    a, F = (df["active"] & ~df["masked"]).to_numpy(), df["F"].to_numpy()       # активные даты вне маски
    fin = bool(np.isfinite(F).all() and (F > 0).all())
    return 100.0 * (KS.qlike(Ds["rv"][a], F[a]) / KS.qlike(Ds["rv"][a], Ds["F0"][a]) - 1.0), fin, a


def _null(cfg: dict, D: dict, res: dict) -> list:
    bad, cost = [], {v: [] for v in BW.VARS}
    for sd in cfg["null"]:
        Ds = KS.with_rv(D, KS.null(D, sd))
        for v in cost:
            c, fin, _ = _cost(Ds, run_var(Ds, v))
            cost[v].append(c)
            bad += [] if fin else ["%s: F не конечен или ≤ 0 (нуль, seed %d)" % (v, sd)]
    for v, c in cost.items():
        c = np.array(c)
        nb = min(N_B8, len(c))
        g = c[: len(c) // nb * nb].reshape(-1, nb).mean(1)
        r = dict(b8=float(c[:nb].mean()), b8_seeds=list(cfg["null"][:nb]), mean_all=float(c.mean()), n_all=len(c), sd=float(c.std(ddof=1)) if len(c) > 1 else 0.0,
                 groups_over=int((g > B8_MAX).sum()), groups=len(g), group_min=float(g.min()), group_max=float(g.max()), per_seed=[round(float(x), 6) for x in c])
        res["null_" + v] = r
        cond = v == "wbr1"
        print("%s %s: B8 (seeds %d…%d) = %.3f %% (≤ %.2f); среднее по %d = %.3f %%; sd %.3f; групп по 5 с B8 > %.2f — %d из %d [min %.3f; max %.3f]"
              % ("A-B8/A-B8w" if cond else "справочно", BW.VARS[v]["id"], cfg["null"][0], cfg["null"][nb - 1], r["b8"], B8_MAX, r["n_all"], r["mean_all"], r["sd"], B8_MAX,
                 r["groups_over"], r["groups"], r["group_min"], r["group_max"]))
        if cond:
            bad += [] if r["b8"] <= B8_MAX else ["A-B8 W15-BR1: %.3f %% > %.2f %%" % (r["b8"], B8_MAX)]
            bad += [] if r["mean_all"] <= B8_MAX else ["A-B8w W15-BR1: %.3f %% > %.2f %%" % (r["mean_all"], B8_MAX)]
    return bad


def _world(cfg: dict, D: dict, wn: str, key: str, res: dict) -> list:
    """Мир эффекта по key: база W9, оракул W9·e^{g} (над поправкой BR слоёв нет — истина = неподвижная точка пути выпуска), знаменатель по сценарию, доля и порог — до запуска."""
    bad = []
    go = np.log(BW.oracle(D, key) / D["F0"])
    q, sh, sdr, lev = ({v: [] for v in BW.VARS} for _ in range(4))
    q0, qo = [], []
    for sd in cfg[wn]:
        Ds = KS.with_rv(D, BW.eff(D, sd, key))
        for v in BW.VARS:
            df = run_var(Ds, v)
            _, fin, a = _cost(Ds, df)
            la, o = df["lnA"].to_numpy()[a], go[a]
            q[v].append(KS.qlike(Ds["rv"][a], df["F"].to_numpy()[a]))
            sh[v].append(1.0 - float(np.var(la - o)) / float(np.var(o)))
            sdr[v].append(float(np.std(la)) / float(np.std(o)))
            lev[v].append(float(np.mean(la - o)))
            bad += [] if fin else ["%s: F не конечен или ≤ 0 (%s, seed %d)" % (v, wn, sd)]
        q0.append(KS.qlike(Ds["rv"][a], Ds["F0"][a]))
        qo.append(KS.qlike(Ds["rv"][a], (D["F0"] * np.exp(go))[a]))
    m0, mo = float(np.mean(q0)), float(np.mean(qo))
    for v in BW.VARS:
        mv = float(np.mean(q[v]))
        r = dict(seeds=[cfg[wn][0], cfg[wn][-1]], key=key, q_W9=m0, q_orc=mo, q=mv, share_oracle=(m0 - mv) / (m0 - mo),
                 share_sd=float(np.std([(a0 - x) / (m0 - mo) for a0, x in zip(q0, q[v])], ddof=1)) if len(q0) > 1 else 0.0,
                 r2_shape=float(np.mean(sh[v])), r2_shape_min=float(np.min(sh[v])), sd_ratio_mean=float(np.mean(sdr[v])), sd_ratio_min=float(np.min(sdr[v])),
                 level_err=float(np.mean(lev[v])), vs_W9_pct=100 * (mv / m0 - 1), denom_pct=100 * (m0 - mo) / m0)
        res["%s_%s" % (wn, v)] = r
        cond = wn == "eff" and v == "wbr1"
        print("%s [мир %s, %d реализ.] %s: доля оракула %.3f (sd по реализациям %.3f); R²_shape %.3f (min %.3f); sd(ln A)/sd(g) %.3f (min %.3f); ошибка уровня %+.4f; к W9 %.3f %%; знаменатель %.3f %%"
              % ("A-NZ/A-SH" if cond else "справочно", key, len(cfg[wn]), BW.VARS[v]["id"], r["share_oracle"], r["share_sd"], r["r2_shape"], r["r2_shape_min"], r["sd_ratio_mean"],
                 r["sd_ratio_min"], r["level_err"], r["vs_W9_pct"], r["denom_pct"]))
        if cond:
            bad += [] if r["share_oracle"] >= NZ_MIN and mv < m0 else ["A-NZ W15-BR1: доля %.3f < %.2f или не лучше W9" % (r["share_oracle"], NZ_MIN)]
            bad += [] if r["r2_shape"] >= SH_MIN and r["sd_ratio_min"] >= SD_MIN else ["A-SH W15-BR1: R²_shape %.3f < %.2f или min sd-доля %.3f < %.2f" % (r["r2_shape"], SH_MIN, r["sd_ratio_min"], SD_MIN)]
    return bad


def syn(cfg: dict, D: dict) -> tuple:
    res = {}
    bad = _null(cfg, D, res) + _world(cfg, D, "eff", "b", res) + _world(cfg, D, "effw", "w", res)
    return bad, res


def auc(score: np.ndarray, y: np.ndarray) -> float:
    """AUC (Манн — Уитни, средние ранги при равенствах)."""
    r = pd.Series(score).rank().to_numpy()
    n1, n0 = int(y.sum()), int((~y).sum())
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def logit_fit(X: np.ndarray, y: np.ndarray, it: int = 100) -> np.ndarray:
    """Логистическая регрессия с intercept (Ньютон, без штрафа) — как в N15_AUDIT."""
    X1, b = np.column_stack([np.ones(len(X)), X]), np.zeros(X.shape[1] + 1)
    for _ in range(it):
        p = 1.0 / (1.0 + np.exp(-(X1 @ b)))
        step = np.linalg.solve(X1.T @ (X1 * (p * (1 - p))[:, None]), X1.T @ (y - p))
        b += step
        if np.max(np.abs(step)) < 1e-12:
            break
    return b


def _corr(a: np.ndarray, b: np.ndarray) -> str:
    ok = np.isfinite(a) & np.isfinite(b)
    return "%.3f/%.3f (n %d)" % (float(np.corrcoef(a[ok], b[ok])[0, 1]), float(pd.Series(a[ok]).rank().corr(pd.Series(b[ok]).rank())), int(ok.sum()))


def _n15_ext(src: Src, days: pd.DatetimeIndex) -> np.ndarray:
    """e_d (N1.5): max |r_k| бара SBER дня d > Q0,99 |r| баров всех сессий < d (≥ 1000 баров); доходности — `daily.intraday_returns`."""
    rr = DY.intraday_returns(DY.main_session(src.bars("SBER", LAST_SESSION)))
    i = days.get_indexer(rr["date"])
    a, i = np.abs(rr["r"].to_numpy(float))[i >= 0], i[i >= 0]
    st = np.searchsorted(i, np.arange(len(days) + 1))
    out = np.full(len(days), np.nan)
    for s in range(len(days)):
        if st[s] >= 1000 and st[s + 1] > st[s]:
            out[s] = float(a[st[s]: st[s + 1]].max() > np.quantile(a[: st[s]], 0.99))
    return out


def _by_day(path, cols: list, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Колонки склада по сессиям (индекс d — индекс parquet или колонка), выровненные на дни склада BR; только названные колонки дня d."""
    f = pd.read_parquet(path, columns=cols)
    if f.index.name != "d":
        raise SystemExit("%s: индекс ≠ d — отказ" % path)
    return f.reindex(pd.DatetimeIndex(days))


def diag() -> list:
    """Только входы дня d (цель t⁺ не читается). Правило «дубля по информации» с C и корреляции x_b с прежними механизмами."""
    st = WBD.get()
    days = pd.DatetimeIndex(st["dates"])
    cm = _by_day(WFD.H / "CM/feat.parquet", ["c", "c_m", "p", "p_m"], days)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = (cm["c"] / (cm["c"] + cm["p"])).to_numpy(float)
        Xc = np.column_stack([np.log(q / (1 - q)), np.log(cm["c"] / cm["c_m"]).to_numpy(float), np.log(cm["p"] / cm["p_m"]).to_numpy(float)])
    xb = np.asarray(st["xb"], float)
    lab = xb > 0
    out, bad = {}, []
    for nm, (lo, hi) in (("2015–2017", WIN_A), ("2018–2026", WIN_B)):
        w = (days >= lo) & (days <= hi) & np.isfinite(xb) & np.isfinite(q)
        out[nm] = auc(q[w], lab[w])
        print("diag C: окно %s — дней %d, доля L = 1 %.3f; AUC(q_d → L) = %.3f" % (nm, int(w.sum()), float(lab[w].mean()), out[nm]))
    wa = (days >= WIN_A[0]) & (days <= WIN_A[1]) & np.isfinite(xb) & np.isfinite(Xc).all(1)
    wb = (days >= WIN_B[0]) & (days <= WIN_B[1]) & np.isfinite(xb) & np.isfinite(Xc).all(1)
    b = logit_fit(Xc[wa], lab[wa].astype(float))
    al = auc(np.column_stack([np.ones(wb.sum()), Xc[wb]]) @ b, lab[wb])
    dup1 = all(v >= AUC_DUP or v <= 1 - AUC_DUP for v in out.values())
    dup = dup1 or al >= AUC_DUP
    print("diag C: логистика L ~ [logit q, ln(c/c_m), ln(p/p_m)] на 2015–2017 (дней %d) → 2018–2026 (дней %d): AUC = %.3f; правило (AUC ≥ %.2f в обоих окнах или логистика ≥ %.2f): %s"
          % (int(wa.sum()), int(wb.sum()), al, AUC_DUP, AUC_DUP, "ДУБЛЬ ПО ИНФОРМАЦИИ" if dup else "не дубль — информация сверх C частично есть"))
    src = Src()
    from models_v2.s18 import w12dx_feat as DX
    rv = DY.build_daily(src.bars("SBER", LAST_SESSION), index_days=src.index_days(LAST_SESSION))[0]["rv"].to_numpy(float)
    g, _ = DX.market(src, LAST_SESSION, days, rv)
    dI, _ = DY.build_daily(src.bars("IMOEX", LAST_SESSION), None)
    lrvI = pd.Series(np.log(dI["rv"].to_numpy(float)), index=pd.DatetimeIndex(dI.index)).reindex(days).to_numpy(float)
    tt = _by_day(WFD.H / "T/feat_t.parquet", ["sL"], days)["sL"].to_numpy(float)
    x = pd.read_parquet(WFD.RCK, columns=["d"])
    pos = days.get_indexer(pd.DatetimeIndex(x["d"]))
    other = {"w (обычная широта)": st["w"], "x_w": st["xw"], "x_p": st["xp"], "b": st["b"], "q_d (C)": q, "ln(c/c_m) (C)": Xc[:, 1], "ln RV IMOEX (W8-G)": lrvI,
             "|r_d| IMOEX (W8D7)": np.abs(g["m_ret"]), "m_brd (DX G4)": g["m_brd"], "m_imx (DX G4)": g["m_imx"], "sL (N1.6)": tt, "e_d (N1.5)": _n15_ext(src, days),
             "α_E": st["aE"]}
    for nm, o in other.items():
        print("diag corr x_b (Пирсон/Спирмен) на днях d D_M с %s: %s" % (nm, _corr(xb[pos], np.asarray(o, float)[pos])))
    return bad
