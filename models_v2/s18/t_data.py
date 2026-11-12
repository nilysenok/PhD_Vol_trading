"""S-T-DATA (Ж-262, Ж-263; `docs/otchety/harj_struct/S_T_SPEC.md` разд. 2, 3, 6, 11.1): метки лаговой передачи ℓ, признаки ŝ_L, z_L. Прогнозов нет.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Входы только импортируются (c_data, c_factor, c_decomp, cm_feat); сохранённые ряды не меняются.
Публичное API:
- `factor(inp, s)`: фактор сессии s (k = 1, PIT-нагрузки `c_factor`), NaN — бар не покрыт.
- `lag_gain(r, f, g)`: P0 = `c_decomp.parts` (побитно), P1 на [f_k, g_{k−1}, g_{k−2}]; -> c, p, u, ell = ‖P1 r‖² − ‖P0 r‖², pprime = ‖(I − P1) r‖², ncov, nlag0 (r²-единицы). g NaN — лаг отсутствует (0 в регрессоре).
- `perm_source(f, s)` (А1, SeedSequence([20261112, s])), `shift_source(f_ref, n)` (А1b, без переноса), `rev_gain(r, f)` (А4).
- `build_labels(inp) -> DataFrame` (индекс сессий; d, n_cov, rv, c, p, u, ell, pprime, ell_p, ell_s, ell_rev, n_lag0, ident_err, f2), `build_feat(lab, cm) -> DataFrame` (разд. 3).
Запуск: `python3 -W ignore -m models_v2.s18.t_data [--check | --check-pit | --check-ctl | --check-c0 | --write]` (проверки — `t_data_chk`, только читают)."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from models_v2.s18 import a_eval_stat as AS
from models_v2.s18 import c_decomp as CD
from models_v2.s18 import c_factor as CF
from models_v2.s18 import cm_feat as CMF
from models_v2.s17.fwd_src import ROOT

T_DIR = ROOT / "data/regen/harj_struct/T"
LABELS, FEAT = T_DIR / "labels.parquet", T_DIR / "feat_t.parquet"
SEED0, SHIFT, FLOOR, SC = 20261112, 252, 1e-6, CD.SC
LO, HI = pd.Timestamp("2015-01-05"), pd.Timestamp("2017-12-29")        # выборка S0 (разд. 6)
CONST = dict(const_zero=0.0, const_corr=0.8, const_block=20, const_B=10000, const_seed=0)


def factor(inp, s: int) -> np.ndarray:
    a, e = int(inp.off[s]), int(inp.off[s + 1])
    lo, hi, nh = CF.window(inp.off, s)
    ld = CF.loadings(inp.R[lo:hi], 2) if nh >= CF.MIN_HIST else None
    return np.full(e - a, np.nan) if ld is None else CF.scores(inp.R[a:e], ld[0], ld[1][:, :1])[:, 0]


def lag_cols(g: np.ndarray) -> np.ndarray:
    """(n, 2): g_{k−1}, g_{k−2} по номеру бара; NaN — лага нет (k < j или g не определён); ночь и прошлая сессия не используются."""
    G = np.full((len(g), 2), np.nan)
    for j in (1, 2):
        G[j:, j - 1] = g[: len(g) - j]
    return G


def _fit(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    return X @ np.linalg.lstsq(X, y, rcond=None)[0]


def lag_gain(r: np.ndarray, f: np.ndarray, g: np.ndarray) -> dict:
    pt = CD.parts(r, f[:, None])
    out = dict(c=pt["common"], p=pt["specific"], u=pt["unc"], ncov=pt["n_cov"], ell=0.0, pprime=0.0, nlag0=0)
    if pt["n_cov"] < CD.MIN_COV:
        return out
    cov = np.isfinite(f)
    G = lag_cols(g)[cov]
    fit = _fit(r[cov], np.column_stack([f[cov], np.where(np.isfinite(G), G, 0.0)]))
    out.update(nlag0=int((~np.isfinite(G)).sum()), ell=float(fit @ fit) - pt["common"], pprime=float(np.square(r[cov] - fit).sum()))
    return out


def perm_source(f: np.ndarray, s: int) -> np.ndarray:
    """А1: покрытые значения f_s переставлены по позициям покрытых баров той же сессии; непокрытые позиции — NaN (лага нет)."""
    idx = np.flatnonzero(np.isfinite(f))
    g = np.full(len(f), np.nan)
    g[idx] = f[idx][np.random.default_rng(np.random.SeedSequence([SEED0, s])).permutation(len(idx))]
    return g


def shift_source(f_ref: np.ndarray, n: int) -> np.ndarray:
    """А1b: g_k = f_{s−252, k} для k < n_{s−252}, иначе NaN; без переноса через границы сессий (np.roll запрещён)."""
    g = np.full(n, np.nan)
    m = min(n, len(f_ref))
    g[:m] = f_ref[:m]
    return g


def rev_gain(r: np.ndarray, f: np.ndarray) -> tuple:
    """А4: f проецируется на [r_k] и на [r_k, r_{k−1}, r_{k−2}]; -> (ℓ^rev в f²-единицах, Σ f² по покрытым)."""
    cov = np.isfinite(f)
    if cov.sum() < CD.MIN_COV:
        return 0.0, 0.0
    G = np.nan_to_num(lag_cols(r)[cov])
    f1, f0 = _fit(f[cov], np.column_stack([r[cov], G])), _fit(f[cov], r[cov][:, None])
    return float(f1 @ f1 - f0 @ f0), float(np.square(f[cov]).sum())


def label_row(inp, s: int, f: np.ndarray, f_ref, first: int | None) -> dict:
    """Строка меток сессии s; f_ref — фактор сессии s − 252 (None — её нет); first — номер первой покрытой сессии."""
    a, e = int(inp.off[s]), int(inp.off[s + 1])
    r, rv = inp.r[a:e], float(inp.rv[s])
    x = lag_gain(r, f, f)
    ep = lag_gain(r, f, perm_source(f, s))["ell"]
    ok = f_ref is not None and first is not None and s - SHIFT >= first
    es = lag_gain(r, f, shift_source(f_ref, e - a))["ell"] if ok else np.nan
    er, f2 = rev_gain(r, f)
    row = dict(d=inp.days[s], n_cov=x["ncov"], rv=rv, c=SC * x["c"], p=SC * x["p"], u=SC * x["u"], ell=SC * x["ell"], pprime=SC * x["pprime"],
               ell_p=SC * ep, ell_s=SC * es, ell_rev=er, n_lag0=x["nlag0"], f2=f2)
    row["ident_err"] = (row["c"] + row["ell"] + row["pprime"] + row["u"] - rv) / rv
    return row


def build_labels(inp) -> pd.DataFrame:
    F, rows, first = [], [], None
    for s in range(len(inp.days)):
        F.append(factor(inp, s))
        rows.append(label_row(inp, s, F[s], F[s - SHIFT] if s >= SHIFT else None, first))
        first = s if first is None and rows[-1]["n_cov"] > 0 else first
    return pd.DataFrame(rows).set_index("d")


def _mem(x, seg, tot):
    Lm = CMF.DC.wmean(x, seg, 22)
    with np.errstate(divide="ignore", invalid="ignore"):
        fl = np.isfinite(Lm) & (Lm > 0) & (x == 0)
        z = np.where(fl, np.log(FLOOR), np.log(x / Lm))
    z = np.where(Lm == 0, 0.0, z)
    return Lm, np.where(Lm == 0, 0.0, Lm / tot), z, fl


def build_feat(lab: pd.DataFrame, cm: pd.DataFrame) -> pd.DataFrame:
    """Признаки разд. 3: wmean по 22 строкам сегмента, ŝ_L = L_m/(c_m + p_m + u_m) (знаменатель ŝ_p), z_L; ell < 0 (шум 1e-12) обрезается в 0."""
    n, seg, j = len(lab), cm["seg"].to_numpy(), cm["j"].to_numpy(float)
    pre = np.arange(n) < int(np.argmax(lab["n_cov"].to_numpy() > 0))
    g = lambda k: np.where(pre, np.nan, lab[k].to_numpy(float))
    m = CMF.memory(g("c"), g("p"), g("u"), seg, j, rows=[])
    tot, o, nfl = (m["c_m"] + m["p_m"] + m["u_m"]).to_numpy(), {}, np.zeros(n, int)
    for k, sfx in (("ell", ""), ("ell_p", "_p"), ("ell_s", "_s")):
        x = np.maximum(g(k), 0.0)
        Lm, sL, zL, fl = _mem(x, seg, tot)
        o.update({k: lab[k].to_numpy(), "L_m" + sfx: Lm, "sL" + sfx: sL, "zL" + sfx: zL})
        nfl += fl
    sl = o["sL"]
    cnt = np.cumsum(np.isfinite(sl))
    o["sL_bar"] = np.where(cnt > 0, np.cumsum(np.nan_to_num(sl)) / np.maximum(cnt, 1), np.nan)
    o.update(ell_rev=lab["ell_rev"].to_numpy(), pprime=lab["pprime"].to_numpy(), n_lag0=lab["n_lag0"].to_numpy(), n_floor=nfl)
    cols = "ell ell_p ell_s ell_rev pprime L_m sL zL L_m_p sL_p zL_p L_m_s sL_s zL_s sL_bar n_lag0 n_floor".split()
    return pd.DataFrame({k: o[k] for k in cols}, index=lab.index)


def verdict(t: pd.DataFrame) -> tuple:
    """C0-a, C0-b, C0 — только из таблицы с константами этой же таблицы (разд. 6)."""
    v = dict(zip(t["item"], t["value"]))
    a = bool(v["a_bar"] > v["const_zero"] and v["a_lo90"] > v["const_zero"])
    b = bool(abs(v["corr_q_qp"]) < v["const_corr"] and abs(v["corr_q_cshare"]) < v["const_corr"])
    return a, b, a and b


def _boot(a: np.ndarray) -> tuple:
    bm = a[AS.stat_idx(len(a), CONST["const_B"], CONST["const_block"], CONST["const_seed"])].mean(axis=1)
    return float(a.mean()), float(np.percentile(bm, 5)), float(np.percentile(bm, 95))


def _corr(x, y) -> tuple:
    m = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    return float(np.corrcoef(np.log(x[m]), np.log(y[m]))[0, 1]), int(m.sum())


def c0_rows(lab: pd.DataFrame, feat: pd.DataFrame, cm: pd.DataFrame) -> pd.DataFrame:
    """C0 и диагностика А1b, А4 по S0. Первое действие — обрезка всех входов по 2017-12-29 (даты ≥ 2018 не читаются)."""
    lab, feat, cm = (t[t.index <= HI] for t in (lab, feat, cm))
    m0 = (lab.index >= LO) & (lab["n_cov"].to_numpy() >= 10)
    rvm = CMF.DC.wmean(lab["rv"].to_numpy(float), cm["seg"].to_numpy(), 22)
    pm, cs = cm["p_m"].to_numpy(float), cm["c_m"].to_numpy(float) / rvm
    q, qp, qs = (feat[k].to_numpy(float)[m0] / pm[m0] for k in ("L_m", "L_m_p", "L_m_s"))
    a = ((lab["ell"] - lab["ell_p"]) / lab["rv"]).to_numpy()[m0]
    sh = ((lab["ell"] - lab["ell_s"]) / lab["rv"]).to_numpy()[m0]
    sh = sh[np.isfinite(sh)]
    (ab, lo, hi), (bs, ls, hs) = _boot(a), _boot(sh)
    (c1, n1), (c2, n2), (c3, _) = _corr(q, qp), _corr(q, cs[m0]), _corr(q, qs)
    items = list(CONST.items()) + [("n_S0", int(m0.sum())), ("a_bar", ab), ("a_lo90", lo), ("a_hi90", hi), ("corr_q_qp", c1), ("n_corr_qp", n1),
             ("corr_q_cshare", c2), ("n_corr_cshare", n2), ("diag_a1b_bar", bs), ("diag_a1b_lo90", ls), ("diag_a1b_hi90", hs), ("diag_a1b_n", len(sh)),
             ("diag_corr_q_qs", c3), ("diag_a4_share_rev_f2", float((lab["ell_rev"] / lab["f2"]).to_numpy()[m0].mean())),
             ("diag_ell_share_of_cp", float((lab["ell"] / (lab["c"] + lab["p"])).to_numpy()[m0].mean()))]
    t = pd.DataFrame(items, columns=["item", "value"])
    t["threshold"] = t["item"].map({"a_bar": 0, "a_lo90": 0, "corr_q_qp": 0.8, "corr_q_cshare": 0.8})
    ver = pd.DataFrame([(k, float(x), None) for k, x in zip(("C0a", "C0b", "C0"), verdict(t))], columns=["item", "value", "threshold"])
    return pd.concat([t, ver], ignore_index=True)


def year_rows(lab: pd.DataFrame) -> pd.DataFrame:
    """Диагностика без условия: доли по годам 2015–2026 (метки разложения, не прогнозы)."""
    rows, lab = [], lab[lab.index.year >= 2015]
    for y, d in lab.groupby(lab.index.year):
        rows += [("year_%d_%s" % (y, k), d[x].sum() / d[w].sum()) for k, x, w in (("ell_over_rv", "ell", "rv"), ("ellp_over_rv", "ell_p", "rv"), ("rev_over_f2", "ell_rev", "f2"))]
    return pd.DataFrame(rows, columns=["item", "value"]).assign(threshold=np.nan)


def save(df: pd.DataFrame, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp)
    tmp.replace(path)


if __name__ == "__main__":
    from models_v2.s18 import t_data_chk
    sys.exit(t_data_chk.main(sys.argv[1:]))
