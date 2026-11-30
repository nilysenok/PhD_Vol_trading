"""K3-0: таблица исследовательского сравнения (F3, MON, HS22, HS22′, M22, F3L, HS22L), окна карточки разд. 2.3 и гипотезы H-K3.1, H-K3.2.

Метрики — проектные: QLIKE = r − ln r − 1 (r = RV/F); М17 = равновзвешенное среднее по 17 бумагам среднего QLIKE бумаги (одно определение, Д7); Δ % = (1 − М17_alt / М17_base)·100 (плюс — alt лучше);
DM — STAT_CARD (`stat.core.dm_from_d`): D_t = Σ_i (потеря_base − потеря_alt)/(N·n_i), лаг h − 1 + ⌈4(T/100)^{2/9}⌉, Бартлетт, HLN, односторонний «alt лучше»; SE = √(T·lrv)/М17_base, MDE = 2,123·SE;
блочный бутстрап — `common.stats.boot_ci` (циркулярный, блок max(h, 10) = 22, B = 2000, seed 0, пул строк). DM печатается при T ≥ 2h дат (иначе «—»: не тест). Ничего не пишет.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from models_v2.gl3v.common import stats
from models_v2.gl3v.stat import core
from models_v2.gl3v.t4k3 import reg as R

H = R.H
T_MIN = 2 * H
PAIRS = [("F3", "MON", "MON против F3 (LightGBM h22: монотонность против действующей)"),
         ("HS22", "HS22p", "HS22′ против HS22 (гибрид: канал L → MON)"),
         ("F3", "HS22", "HS22 против F3 (действующий гибрид против действующего LightGBM)"),
         ("MON", "HS22", "HS22 против MON (действующий гибрид против MON)"),
         ("MON", "HS22p", "HS22′ против MON"),
         ("M22", "HS22", "HS22 против M22 (B0)"),
         ("F3L", "MON", "MON против F3L (тот же уровень: F3 + PIT-среднее ln MON − ln F3 за 252 прошлые строки) — форма сверх уровня"),
         ("F3", "F3L", "F3L против F3 — вклад одного уровня"),
         ("HS22L", "HS22p", "HS22′ против HS22L (HS22 + ⅓ того же уровня) — форма сверх уровня"),
         ("HS22", "HS22L", "HS22L против HS22 — вклад одного уровня")]
HYP_PAIRS = {"H-K3.1": ("F3", "MON"), "H-K3.2": ("HS22", "HS22p")}
W2022 = "2022–2025, t⁺ ≥ 2022-01-01 (H-K3.1, H-K3.2)"
COLS = ["window", "base", "alt", "title", "n_rows", "n_dates", "m17_base", "m17_alt", "adv_pct", "p_dm", "T", "se_pct", "mde_pct", "tickers", "years_d", "hyp",
        "p_holm_m2", "p_holm_N", "boot_lo90", "boot_hi90", "years_tp", "status"]


def qlike(y, lnf) -> np.ndarray:
    r = np.asarray(y, float) / np.exp(np.asarray(lnf, float))
    return r - np.log(r) - 1.0


def m17(tk: np.ndarray, loss: np.ndarray) -> float:
    s = pd.Series(loss).groupby(tk).mean()
    if len(s) != 17:
        raise ValueError(f"бумаг {len(s)} из 17")
    return float(s.mean())


def windows(h: pd.DataFrame) -> dict:
    """Окна карточки разд. 2.3 (маски по строкам ключа). dev — t⁺ ≤ 2021-12-31 (№ 218 а), окно 2022–2025 — t⁺ ≥ 2022-01-01."""
    d, tp = h["date"], h["tp"]
    st = (d >= "2020-02-01") & (d <= "2020-04-30")
    return {
        "dev (t⁺ ≤ 2021)": h["dev"].to_numpy(),
        "стресс 2020-02…04 по d (историческая стресс-проверка, изученный период)": st.to_numpy(),
        "стресс 2020-02…04 по t⁺ (историческая стресс-проверка, изученный период)": ((tp >= "2020-02-01") & (tp <= "2020-04-30")).to_numpy(),
        "dev без d в 2020-02…04": (h["dev"] & ~st).to_numpy(),
        "эпизод 2018-04 по d (2018-04-11…04-16, фальсификация)": ((d >= "2018-04-11") & (d <= "2018-04-16")).to_numpy(),
        "full 2017–2025 (просмотр)": np.ones(len(h), bool),
        W2022: (tp >= "2022-01-01").to_numpy(),
        "кризис 2022-02…03 по d (просмотр)": ((d >= "2022-02-01") & (d <= "2022-03-31")).to_numpy(),
    }


def d_series(dates, tk, lb, la) -> np.ndarray:
    """D_t по STAT_CARD: Σ_i (lb − la)/(N·n_i) по датам по возрастанию."""
    tk = np.asarray(tk)
    n = pd.Series(tk).map(pd.Series(tk).value_counts()).to_numpy(float)
    z = (np.asarray(lb) - np.asarray(la)) / (len(np.unique(tk)) * n)
    return pd.Series(z, index=np.asarray(dates)).groupby(level=0).sum().sort_index().to_numpy()


def pair(k: pd.DataFrame, base: str, alt: str, years_by: str = "date", boot: bool = False) -> dict | None:
    """alt против base на строках k. None — у одной из сторон нет ряда в окне."""
    if len(k) == 0 or k[[base, alt]].isna().any().any():
        return None
    y, tk = k["y"].to_numpy(), k["ticker"].to_numpy()
    lb, la = qlike(y, k[base].to_numpy()), qlike(y, k[alt].to_numpy())
    mb, ma = m17(tk, lb), m17(tk, la)
    D = d_series(k["date"].to_numpy(), tk, lb, la)
    T = len(D)
    out = dict(n_rows=len(k), n_dates=int(k["date"].nunique()), m17_base=mb, m17_alt=ma, adv_pct=100 * (1 - ma / mb), T=T, p_dm=float("nan"), se_pct=float("nan"), mde_pct=float("nan"))
    if T >= T_MIN:
        dm = core.dm_from_d(D, H)
        out["p_dm"] = float(dm["p1"])
        if dm["lrv"] > 0:
            out["se_pct"] = 100 * math.sqrt(T * dm["lrv"]) / mb
            out["mde_pct"] = 2.123 * out["se_pct"]
    yrs = (k["tp"] if years_by == "tp" else k["date"]).dt.year.to_numpy()
    out["years"] = {int(v): 100 * (1 - m17(tk[yrs == v], la[yrs == v]) / m17(tk[yrs == v], lb[yrs == v])) for v in sorted(set(yrs))}
    out["tickers"] = int(sum(la[tk == t].mean() < lb[tk == t].mean() for t in np.unique(tk)))
    if boot:
        L = pd.DataFrame({"date": k["date"].to_numpy(), "a": la, "b": lb})
        b = stats.boot_ci(L, "a", "b", H)
        out["boot_lo90"], out["boot_hi90"] = float(b["rel_lo90"]), float(b["rel_hi90"])
    return out


def fmt_years(d: dict | None) -> str:
    return "; ".join(f"{y}: {v:+.2f}" for y, v in d.items()) if d else ""


def verdict(adv: float, p_holm_m2: float) -> str:
    """Исход гипотезы по числам, без слов вне таблицы: подтверждена, если Δ > 0 и p Холма (m = 2) < α."""
    return "подтверждена" if adv > 0 and p_holm_m2 < R.ALPHA else "не подтверждена"


def build_table(h: pd.DataFrame, n_program: int) -> pd.DataFrame:
    """Все окна × 10 пар; в окне 2022–2025 для двух пар гипотез — Холм m = 2 и с N программы (из ключа регистрации), бутстрап, годы по t⁺."""
    rows = []
    wins = windows(h)
    hyp_res = {}
    for wn, mask in wins.items():
        k = h.loc[mask].reset_index(drop=True)
        for b, a, title in PAIRS:
            hid = next((i for i, (hb, ha) in HYP_PAIRS.items() if (hb, ha) == (b, a)), "") if wn == W2022 else ""
            r = pair(k, b, a, "tp" if hid else "date", boot=bool(hid))
            row = dict.fromkeys(COLS, "")
            row.update(window=wn, base=b, alt=a, title=title, hyp=hid)
            if r is None:
                row["status"] = "нет ряда в окне"
            else:
                row.update(n_rows=r["n_rows"], n_dates=r["n_dates"], m17_base=r["m17_base"], m17_alt=r["m17_alt"], adv_pct=r["adv_pct"], p_dm=r["p_dm"], T=r["T"],
                           se_pct=r["se_pct"], mde_pct=r["mde_pct"], tickers=r["tickers"], status="ok" if r["T"] >= T_MIN else f"DM не определён (T = {r['T']} < {T_MIN})")
                if hid:
                    row.update(years_tp=fmt_years(r["years"]), boot_lo90=r["boot_lo90"], boot_hi90=r["boot_hi90"])
                    hyp_res[hid] = row
                else:
                    row["years_d"] = fmt_years(r["years"])
            rows.append(row)
    if hyp_res:
        ids = sorted(hyp_res)
        ph = stats.holm(np.array([hyp_res[i]["p_dm"] for i in ids], float), R.M_FAMILY)
        pn = stats.holm(np.array([hyp_res[i]["p_dm"] for i in ids], float), n_program)
        for i, a, b in zip(ids, ph, pn):
            hyp_res[i]["p_holm_m2"], hyp_res[i]["p_holm_N"] = float(a), float(b)
    return pd.DataFrame(rows, columns=COLS)
