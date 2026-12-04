"""В1-H1: диагностика-ожидание на dev без обучения бустинга. ДИАГНОСТИКА, НЕ ВЫБОР.

Запуск из корня копии:  python3 -W ignore docs/plany/lgbm/gipotezy_h1/diag/h1_diag.py --write | --check
Остаток: e = ln(RV_{t+1}) − ln F2f, F2f на dev = геом. среднее трёх зёрен `T3c2.RG4` (K1p в ряду).
Только строки t⁺ ≤ 2021-12-31; бары — строго < 2022-01-01; файлов full / fwd не читает (сторож `_guard`).
Линейная PIT-поправка: для года Y (2018…2021) OLS e ~ 1 + z по парам с t⁺ ≤ 31.12.(Y−1); ln F' = ln F + b·(z − z̄_обуч) + ln m;
свободный член регрессии не применяется; m — множитель с обучения, сохраняющий среднее RV/F (уровень в смысле QLIKE не трогается);
2017 — без поправки (нет закрытых остатков). Ряды моделей (m_*) центрируются внутри года расширяющимся средним по прошлым датам.
"""
from __future__ import annotations

import io
import sys
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]  # docs/plany/lgbm/gipotezy_h1/diag -> корень копии
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import h1_ens as HE  # noqa: E402
import h1_feats as HF  # noqa: E402
from models_v2.gl3v.common import data  # noqa: E402

EXT = HF.EXT
G = EXT / "data/regen/gl3v"
DEV_END = pd.Timestamp("2021-12-31")
YEARS = (2017, 2018, 2019, 2020, 2021)
SEEDS = (42, 43, 44)
OUTS = ("single.csv", "groups.csv", "fresh.csv", "offset.csv", "ens.csv", "extrap.csv", "cover.csv", "sanity.csv", "TABLES.md")

SERIES = {  # ряды dev для смешивания (z = ln S − ln F2f)
    "m_tr": [f"T3/T3c10.TR.h1.s{s}.parquet" for s in SEEDS],
    "m_rg1": [f"T3/T3c2.RG1.h1.s{s}.parquet" for s in SEEDS],
    "m_rg2": [f"T3/T3c2.RG2.h1.s{s}.parquet" for s in SEEDS],
    "m_rg3": [f"T3/T3c2.RG3.h1.s{s}.parquet" for s in SEEDS],
    "m_m1": [f"T3/T3c2.M1.h1.s{s}.parquet" for s in SEEDS],
    "m_y1": [f"T3/T3c2.Y1.h1.s{s}.parquet" for s in SEEDS],
    "m_harj": ["KAL/KAL.HARJ.KL1.dev.h1.parquet"],
    "m_xgb": ["KAL/KAL.XGB.KL1.dev.h1.parquet"],
}
EXTRA_INFO = {
    "f_wk": ("календарь", "cal", "1, если до следующей сессии ≥ 3 календарных дней (выходные, праздники)"),
    "f_gapd": ("календарь", "cal", "ln(число календарных дней до следующей сессии)"),
    "x_vol": ("действующие входы", "day", "ln volume − среднее ln volume 20 прошлых строк бумаги (из входа `volume`)"),
    "x_sj": ("действующие входы", "day", "(rsv_pos − rsv_neg)/rv — из 234 входов"),
    "x_kurt": ("действующие входы", "day", "ln rkurt — из 234 входов"),
    "x_dev": ("действующие входы", "day", "ln(rv/rv_w0) — из 234 входов"),
    "x_jr": ("действующие входы", "day", "jump/rv — из 234 входов"),
    "m_tr": ("ряды моделей", "day", "ln TR − ln F2f (TR: год Y−1 в обучении, C10)"),
    "m_rg1": ("ряды моделей", "day", "ln RG1 − ln F2f"),
    "m_rg2": ("ряды моделей", "day", "ln RG2 − ln F2f"),
    "m_rg3": ("ряды моделей", "day", "ln RG3 − ln F2f"),
    "m_m1": ("ряды моделей", "day", "ln M1 − ln F2f (до RG4)"),
    "m_y1": ("ряды моделей", "day", "ln Y1 − ln F2f (цель ln(RV/rv_m))"),
    "m_harj": ("ряды моделей", "day", "ln HAR-J(КЛ1) − ln F2f"),
    "m_xgb": ("ряды моделей", "day", "ln XGBoost(КЛ1) − ln F2f"),
}
INFO = {**HF.INFO, **EXTRA_INFO}
GROUPS = {  # состав назван ПОСЛЕ просмотра одиночных строк (раскрыто в H1_DIAG.md): первая цифра — потолок
    "RX: f_xd (карточка C9)": ["f_xd"],
    "RNG: f_pk + f_rr + f_rs (без перестановок)": ["f_pk", "f_rr", "f_rs"],
    "VOL: x_vol (из действующего входа volume)": ["x_vol"],
    "VOLB: f_rvol + f_rvol5 + f_rvol60 + f_liq": ["f_rvol", "f_rvol5", "f_rvol60", "f_liq"],
    "RX + VOL: f_xd + x_vol": ["f_xd", "x_vol"],
    "PK + VOL: f_pk + x_vol": ["f_pk", "x_vol"],
    "RX + VOL + LVL: f_xd + x_vol + f_rrl": ["f_xd", "x_vol", "f_rrl"],
    "DEC: f_tot + f_gap + f_eve": ["f_tot", "f_gap", "f_eve"],
    "CAL: f_wk + f_gapd": ["f_wk", "f_gapd"],
    "Q: f_rq + f_hq": ["f_rq", "f_hq"],
    "LEV: f_retd + f_sj": ["f_retd", "f_sj"],
    "PROF: f_fh + f_lh + f_vfh + f_vlh": ["f_fh", "f_lh", "f_vfh", "f_vlh"],
    "NOISE: f_30 + f_ac1 + f_zero": ["f_30", "f_ac1", "f_zero"],
    "входы: x_sj + x_kurt + x_dev + x_jr": ["x_sj", "x_kurt", "x_dev", "x_jr"],
    "всё: f_xd x_vol f_rrl f_retd f_rq f_30 f_ac1 f_zero f_gap (9)": ["f_xd", "x_vol", "f_rrl", "f_retd", "f_rq", "f_30", "f_ac1", "f_zero", "f_gap"],
    "STACK: m_harj": ["m_harj"],
    "TR: m_tr": ["m_tr"],
    "ENS: m_rg1 + m_rg2 + m_rg3 + m_m1": ["m_rg1", "m_rg2", "m_rg3", "m_m1"],
    "TR + RX + VOL: m_tr + f_xd + x_vol": ["m_tr", "f_xd", "x_vol"],
}


def _guard(p: Path) -> Path:
    s = str(p)
    if any(k in s for k in ("fwd", "OTL", "PROTOKOL_OTLOZH", ".full.", "_full_")):
        raise RuntimeError(f"запрещённый файл: {s}")
    return p


def _series(files: list) -> pd.DataFrame:
    """ln прогноза (среднее ln по зёрнам/столбцам f*) -> date, ticker, rv, lf."""
    out, k = None, 0
    for f in files:
        d = pd.read_parquet(_guard(G / f))
        d["date"] = pd.to_datetime(d["date"])
        fc = [c for c in d.columns if c == "f" or c.startswith("f_s")]
        d = d.sort_values(["ticker", "date"]).reset_index(drop=True)
        cur = d[["date", "ticker", "rv"]].assign(lf=np.mean([np.log(d[c].to_numpy(float)) for c in fc], axis=0))
        if out is None:
            out = cur
        else:
            if not (out["date"].equals(cur["date"]) and out["ticker"].equals(cur["ticker"])):
                raise RuntimeError(f"{f}: ключи зёрен расходятся")
            out["lf"] = out["lf"] + cur["lf"]
        k += 1
    out["lf"] = out["lf"] / k
    if out["date"].max() > DEV_END:
        raise RuntimeError("ряд содержит даты > 2021-12-31")
    return out


def frame() -> pd.DataFrame:
    """Кадр dev: date, ticker, tp, rv (цель), lf (ln F2f), e, признаки-кандидаты."""
    fr = _series([f"T3/T3c2.RG4.h1.s{s}.parquet" for s in SEEDS])
    pn = data.pairs(data.load("dev", "diss"), 1)
    own = ["rv_d0", "rv_w0", "rv_m0", "rsv_pos", "rsv_neg", "rkurt", "jump", "volume"]
    pn = pn[["date", "ticker", "y", "tp"] + own].copy()
    pn["x_vol"] = np.log(pn["volume"].where(pn["volume"] > 0))
    pn["x_vol"] = pn["x_vol"] - pn.groupby("ticker")["x_vol"].transform(lambda s: s.rolling(20, min_periods=10).mean().shift(1))
    df = fr.merge(pn, on=["date", "ticker"], how="left", validate="one_to_one")
    if df["y"].isna().any() or not np.allclose(df["y"], df["rv"], rtol=1e-9, atol=0):
        raise RuntimeError("цель ряда F2f не совпадает с панелью")
    if df["tp"].max() > DEV_END or df["date"].max() > DEV_END:
        raise RuntimeError("t⁺ > 2021-12-31")
    df = df[df["rv"] > 0].reset_index(drop=True)
    df["e"] = np.log(df["rv"]) - df["lf"]
    df["year"] = df["date"].dt.year
    gd = (df["tp"] - df["date"]).dt.days
    df["f_wk"], df["f_gapd"] = (gd >= 3).astype(float), np.log(gd.astype(float))
    with np.errstate(divide="ignore", invalid="ignore"):
        df["x_sj"] = (df["rsv_pos"] - df["rsv_neg"]) / df["rv_d0"]
        df["x_kurt"] = np.log(df["rkurt"].where(df["rkurt"] > 0))
        df["x_dev"] = np.log(df["rv_d0"] / df["rv_w0"])
        df["x_jr"] = df["jump"] / df["rv_d0"]
    for name, files in SERIES.items():
        s = _series(files).rename(columns={"lf": name})
        df = df.merge(s[["date", "ticker", name]], on=["date", "ticker"], how="left", validate="one_to_one")
        df[name] = center_year(df, (df[name] - df["lf"]).to_numpy(float))
    return df.replace([np.inf, -np.inf], np.nan)


def center_year(df: pd.DataFrame, z: np.ndarray) -> np.ndarray:
    """z минус расширяющееся среднее z по ПРОШЛЫМ датам того же года (все бумаги; < 5 прошлых дат — NaN): снимает разницу уровней рядов, PIT."""
    d = pd.DataFrame({"date": df["date"].to_numpy(), "year": df["date"].dt.year.to_numpy(), "z": z})
    dm = d.groupby(["year", "date"])["z"].mean().reset_index()
    g = dm.groupby("year")["z"]
    dm["c"] = g.transform(lambda s: s.expanding().mean().shift(1))
    dm.loc[g.cumcount() < 5, "c"] = np.nan
    return z - d[["date"]].merge(dm[["date", "c"]], on="date", how="left")["c"].to_numpy()


def add_m10(df: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    st = pd.read_parquet(_guard(G / "T4/C1_m10_tables.r2.parquet"), columns=["date", "ticker", "xD", "xDr", "z2", "z3"])
    if st["date"].max() > DEV_END:
        raise RuntimeError("склад c1_m10 содержит даты > 2021-12-31")
    st = st.assign(f_xd=np.log(st["xD"]), f_xdr=np.log(st["xDr"]), f_z2=st["z2"], f_z3=st["z3"])[["date", "ticker", "f_xd", "f_xdr", "f_z2", "f_z3"]]
    fc = ["date", "ticker", "rv_all", "rvc"] + [c for c in feats.columns if c.startswith("f_")]
    out = df.merge(feats[fc], on=["date", "ticker"], how="left", validate="one_to_one").merge(st, on=["date", "ticker"], how="left", validate="one_to_one")
    return out.replace([np.inf, -np.inf], np.nan)


def qlike_e(e: np.ndarray) -> np.ndarray:
    return np.exp(e) - e - 1.0


def m17(df: pd.DataFrame, loss: np.ndarray, years=YEARS) -> float:
    m = df["year"].isin(years).to_numpy()
    t = pd.Series(loss[m]).groupby(df["ticker"].to_numpy()[m]).mean()
    if len(t) != 17:
        raise RuntimeError("не 17 бумаг")
    return float(t.mean())


def _resid(v: np.ndarray, C: np.ndarray) -> np.ndarray:
    return v - C @ np.linalg.lstsq(C, v, rcond=None)[0]


def pcorr(df: pd.DataFrame, z: np.ndarray, mask: np.ndarray, by: str) -> float:
    """Частная корреляция e и z при контроле ln F, ln RV_d и фиктивных `by` (бумага×год / бумага / год)."""
    m = mask & np.isfinite(z)
    if m.sum() < 60:
        return float("nan")
    d = df[m]
    key = {"ty": d["ticker"] + d["year"].astype(str), "t": d["ticker"], "y": d["year"].astype(str)}[by]
    D = pd.get_dummies(key).to_numpy(float)
    C = np.column_stack([D, d["lf"].to_numpy(), np.log(d["rv_d0"].to_numpy(float))])
    a, b = _resid(d["e"].to_numpy(), C), _resid(z[m], C)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")


def pit_adjust(df: pd.DataFrame, Z: np.ndarray, renorm: bool = True) -> tuple:
    """PIT-линейная поправка по столбцам Z (n, k): -> (adj, b последнего шага). Выбросы режутся по квантилям 1/99 % обучения."""
    adj = np.zeros(len(df))
    tp, yr, e, dt = df["tp"].to_numpy(), df["year"].to_numpy(), df["e"].to_numpy(), df["date"].to_numpy()
    ok = np.isfinite(Z).all(1)
    b_last = np.full(Z.shape[1], np.nan)
    for Y in YEARS[1:]:
        tr = ok & (tp <= np.datetime64(f"{Y - 1}-12-31"))
        te = ok & (yr == Y)
        if tr.sum() < 200:
            continue
        if not (tp[tr].max() < np.datetime64(f"{Y}-01-01") and dt[te].min() >= np.datetime64(f"{Y}-01-01")):
            raise RuntimeError("обучение поправки пересекается с тестом")
        lo, hi = np.quantile(Z[tr], 0.01, axis=0), np.quantile(Z[tr], 0.99, axis=0)
        W = np.clip(Z, lo, hi)
        mu, sd = W[tr].mean(0), W[tr].std(0)
        sd = np.where(sd > 0, sd, 1.0)
        S = (W - mu) / sd
        coef = np.linalg.lstsq(np.column_stack([np.ones(tr.sum()), S[tr]]), e[tr], rcond=None)[0]
        a_tr = S[tr] @ coef[1:]
        k = float(np.log(np.exp(e[tr] - a_tr).mean() / np.exp(e[tr]).mean())) if renorm else 0.0
        adj[te] = S[te] @ coef[1:] + k
        b_last = coef[1:] / sd
    return adj, b_last


def nw_p(df: pd.DataFrame, dl: np.ndarray) -> float:
    """Односторонний p (новый лучше): ряд по датам s_t = Σ_i Δ_it/(17·n_i), Ньюи–Уэст, лаг 5."""
    n_i = df.groupby("ticker")["e"].transform("size").to_numpy(float)
    s = pd.Series(dl / (17 * n_i)).groupby(df["date"].to_numpy()).sum().to_numpy()
    x = s - s.mean()
    T = len(x)
    v = (x @ x) / T
    for k in range(1, 6):
        v += 2 * (1 - k / 6) * (x[k:] @ x[:-k]) / T
    if v <= 0:
        return float("nan")
    return float(0.5 * (1 - erf(s.mean() / sqrt(v / T) / sqrt(2))))


def effect(df: pd.DataFrame, adj: np.ndarray) -> dict:
    e = df["e"].to_numpy()
    l0, l1 = qlike_e(e), qlike_e(e - adj)
    base, new = m17(df, l0), m17(df, l1)
    by = {Y: (1 - m17(df, l1, [Y]) / m17(df, l0, [Y])) * 100 for Y in YEARS}
    t0 = pd.Series(l0).groupby(df["ticker"].to_numpy()).mean()
    t1 = pd.Series(l1).groupby(df["ticker"].to_numpy()).mean()
    m = (df["year"] >= 2018).to_numpy()
    c = e[m] - e[m].mean()
    c1 = (e - adj)[m] - (e - adj)[m].mean()
    return {"gain_m17_dev_pct": (1 - new / base) * 100, "gain_2018_2021_pct": (1 - m17(df, l1, YEARS[1:]) / m17(df, l0, YEARS[1:])) * 100,
            **{f"gain_{Y}_pct": by[Y] for Y in YEARS[1:]}, "years_better_of4": int(sum(by[Y] > 0 for Y in YEARS[1:])),
            "worst_year_pct": min(by[Y] for Y in YEARS[1:]), "tickers_better": int((t1 < t0).sum()),
            "oos_dR2_pct": (1 - float(c1 @ c1) / float(c @ c)) * 100, "p_nw": nw_p(df, l0 - l1)}


def shift_within(df: pd.DataFrame, z: np.ndarray, lag: int = 252) -> np.ndarray:
    """Контроль: циклический сдвиг признака внутри бумаги на `lag` строк (привязка ко времени разрушена)."""
    out = np.empty(len(z))
    for _, ix in df.groupby("ticker").indices.items():
        out[ix] = np.roll(z[ix], lag)
    return out


def single(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    allm = np.ones(len(df), bool)
    for name, (grp, when, formula) in INFO.items():
        z = df[name].to_numpy(float)
        adj, b = pit_adjust(df, z[:, None])
        r = {"feature": name, "group": grp, "info": when, "formula": formula, "n": int(np.isfinite(z).sum()),
             "cover_pct": float(np.isfinite(z).mean() * 100), "pcorr": pcorr(df, z, allm, "ty")}
        pcy = {Y: pcorr(df, z, (df["year"] == Y).to_numpy(), "t") for Y in YEARS}
        r.update({f"pcorr_{Y}": v for Y, v in pcy.items()})
        r["years_same_sign"] = int(sum(np.sign(v) == np.sign(r["pcorr"]) for v in pcy.values()))
        pct = [pcorr(df, z, (df["ticker"] == t).to_numpy(), "y") for t in HF.TICKERS]
        r["tickers_same_sign"] = int(sum(np.sign(v) == np.sign(r["pcorr"]) for v in pct))
        r["b_2021"] = float(b[0])
        r.update(effect(df, adj))
        r["gain_norenorm_pct"] = effect(df, pit_adjust(df, z[:, None], renorm=False)[0])["gain_m17_dev_pct"]
        r["shift252_gain_pct"] = effect(df, pit_adjust(df, shift_within(df, z)[:, None])[0])["gain_m17_dev_pct"]
        rows.append(r)
    return pd.DataFrame(rows)


def groups(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    crisis = ((df["date"] >= "2020-02-01") & (df["date"] <= "2020-04-30")).to_numpy()
    e = df["e"].to_numpy()
    for name, cols in GROUPS.items():
        adj, _ = pit_adjust(df, df[cols].to_numpy(float))
        l0, l1 = qlike_e(e), qlike_e(e - adj)
        rows.append({"group": name, "k": len(cols), "features": " ".join(cols), **effect(df, adj),
                     "gain_crisis_2020_02_04_pct": (1 - l1[crisis].mean() / l0[crisis].mean()) * 100})
    return pd.DataFrame(rows)


def fresh() -> tuple:
    """Линейный аналог «свежести»: ln RV_{t+1} ~ 1 + ln rv_d0 + ln rv_w0 + ln rv_m0 (пул бумаг), разные границы и окна обучения; таблица смещений цели."""
    pn = data.pairs(data.load("dev", "diss"), 1)
    pn = pn[(pn["y"] > 0) & (pn[["rv_d0", "rv_w0", "rv_m0", "rv_m"]] > 0).all(1)].reset_index(drop=True)
    if pn["tp"].max() > DEV_END:
        raise RuntimeError("t⁺ > 2021-12-31")
    X = np.column_stack([np.ones(len(pn)), np.log(pn[["rv_d0", "rv_w0", "rv_m0"]].to_numpy(float))])
    y, tp, dt = np.log(pn["y"].to_numpy(float)), pn["tp"].to_numpy(), pn["date"].to_numpy()
    test = (pn["date"].dt.year >= 2017).to_numpy()
    pn["year"] = pn["date"].dt.year

    def run(edge_of, win_years=None):
        lf = np.full(len(pn), np.nan)
        for s in pd.date_range("2017-01-01", "2021-12-01", freq="MS"):
            te = (dt >= np.datetime64(s)) & (dt < np.datetime64(s + pd.DateOffset(months=1)))
            edge = edge_of(s)
            tr = tp <= np.datetime64(edge)
            if win_years:
                tr &= dt > np.datetime64(edge - pd.DateOffset(years=win_years))
            if not tp[tr].max() < np.datetime64(s):
                raise RuntimeError("обучение пересекается с тестом")
            coef = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
            lf[te] = X[te] @ coef + float(np.var(y[tr] - X[tr] @ coef, ddof=4)) / 2
        return lf
    year_end = lambda k: (lambda s: pd.Timestamp(s.year - k, 12, 31))
    month = lambda s: s - pd.Timedelta(days=1)
    quarter = lambda s: pd.Timestamp(s.year, 3 * ((s.month - 1) // 3) + 1, 1) - pd.Timedelta(days=1)
    A, B = "A: t+ <= 31.12.(Y-2), расширяющееся (как fit у F2f)", "B: t+ <= 31.12.(Y-1), расширяющееся (аналог TR)"
    var = {A: run(year_end(2)), B: run(year_end(1)), "Q: переоценка раз в квартал": run(quarter), "M: переоценка раз в месяц": run(month),
           "B3: t+ <= 31.12.(Y-1), окно 3 года": run(year_end(1), 3), "M3: раз в месяц, окно 3 года": run(month, 3),
           "M1y: раз в месяц, окно 1 год": run(month, 1)}
    var["B+B3: геом. среднее (ансамбль окон)"] = 0.5 * (var[B] + var["B3: t+ <= 31.12.(Y-1), окно 3 года"])
    var["M+M3: геом. среднее (ансамбль окон)"] = 0.5 * (var["M: переоценка раз в месяц"] + var["M3: раз в месяц, окно 3 года"])
    d = pn[test].reset_index(drop=True)
    d["e"] = 0.0
    rows = []
    for name, lf in var.items():
        loss = qlike_e(y[test] - lf[test])
        rows.append({"variant": name, "m17_dev": m17(d, loss), **{f"m17_{Y}": m17(d, loss, [Y]) for Y in YEARS}})
    out = pd.DataFrame(rows)
    out["vs_A_pct"] = (1 - out["m17_dev"] / float(out.loc[0, "m17_dev"])) * 100
    out["vs_B_pct"] = (1 - out["m17_dev"] / float(out.loc[1, "m17_dev"])) * 100
    yt = y[test]
    offs = {"нет (цель ln RV, как у F2f)": np.full(test.sum(), yt.mean()), "ln rv_m (окно 22 до t−1; ступень Y1)": np.log(pn["rv_m"].to_numpy(float))[test],
            "ln rv_m0 (окно 22 до t)": X[test, 3], "ln rv_w0 (окно 5 до t)": X[test, 2], "ln rv_d0 (RV дня t)": X[test, 1],
            "линейный HAR, PIT (вариант B)": var[B][test]}
    v0 = float(np.var(yt))
    off = pd.DataFrame([{"offset": k, "sd_target": float(np.std(yt - v)), "var_removed_pct": (1 - float(np.var(yt - v)) / v0) * 100,
                         "corr_target_offset": float(np.corrcoef(yt - v, v)[0, 1]) if np.std(v) > 0 else float("nan")} for k, v in offs.items()])
    return out, off


def cover(feats: pd.DataFrame) -> pd.DataFrame:
    f = feats.assign(year=feats["date"].dt.year)
    g = f.groupby("year")
    return pd.DataFrame({"days_ticker": g.size(), "main_ok_pct": g["rvc"].apply(lambda s: s.notna().mean() * 100),
                         "bars_main_median": g["K"].median(), "evening_days_pct": g["f_eve"].apply(lambda s: (s > 0).mean() * 100),
                         "rv_non_main_share_median": g["f_tot"].apply(lambda s: float(1 - np.exp(-s.median())))}).reset_index()


def sanity(df: pd.DataFrame) -> pd.DataFrame:
    e = df["e"].to_numpy()
    ok = df["rv_all"].notna()
    rel = (df.loc[ok, "rv_all"] / df.loc[ok, "rv_d0"] - 1).abs()
    rows = [("строк dev", float(len(df))), ("max t+ (ггггммдд)", float(df["tp"].max().strftime("%Y%m%d"))),
            ("max дата бара/признака (ггггммдд)", float(df["date"].max().strftime("%Y%m%d"))),
            ("М17 dev F2f (геом. среднее зёрен RG4)", m17(df, qlike_e(e))),
            ("sd остатка e", float(e.std())), ("среднее e", float(e.mean())),
            ("доля строк, где сумма r^2 всех баров дня = rv панели (отн. 1e-6)", float((rel <= 1e-6).mean())),
            ("доля строк с признаками основной сессии", float(df["f_rr"].notna().mean())),
            ("корреляция x_vol (вход volume) и f_rvol (бары)", float(df[["x_vol", "f_rvol"]].corr().iloc[0, 1])),
            ("корреляция f_xd и x_vol", float(df[["f_xd", "x_vol"]].corr().iloc[0, 1])),
            ("корреляция f_xd и f_pk", float(df[["f_xd", "f_pk"]].corr().iloc[0, 1])),
            ("проба PIT (0 — расхождений нет)", float(len(HF.pit_probe()))),
            ("проба-мутант lead=1 (число пойманных дат из 6)", float(len(HF.pit_probe(lead=1)))),
            ("порча баров после d не меняет признаки <= d (1 — да)", float(HF.corrupt_probe()))]
    return pd.DataFrame(rows, columns=["what", "value"])


def _md(d: pd.DataFrame, nd: int = 3) -> str:
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "—" if not np.isfinite(v) else (f"{v:.4f}" if abs(v) < 1 and nd >= 4 else f"{v:.{nd}f}")
        return str(v)
    head = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns)
    return head + "\n" + "\n".join("| " + " | ".join(fmt(v) for v in r) + " |" for r in d.itertuples(index=False))


def tables_md(res: dict) -> str:
    s = res["single.csv"].sort_values("gain_m17_dev_pct", ascending=False)
    cols = ["feature", "group", "info", "cover_pct", "pcorr", "years_same_sign", "tickers_same_sign", "gain_m17_dev_pct", "gain_2018_2021_pct",
            "years_better_of4", "worst_year_pct", "tickers_better", "oos_dR2_pct", "p_nw", "gain_norenorm_pct", "shift252_gain_pct"]
    parts = ["# TABLES — В1-H1, диагностика dev (сгенерировано `h1_diag.py --write`; диагностика, не выбор; окно dev, t⁺ ≤ 31.12.2021)\n",
             "## 1. Сверки\n", _md(res["sanity.csv"], 4), "\n## 2. Покрытие баров M10 (17 бумаг, до 2022 года)\n", _md(res["cover.csv"], 2),
             "\n## 3. Одиночные признаки (сортировка по эффекту PIT-линейной поправки, % М17 dev; плюс — лучше F2f)\n", _md(s[cols], 3),
             "\n## 4. Формулы признаков\n", _md(res["single.csv"][["feature", "group", "info", "formula"]]),
             "\n## 5. Группы признаков (совместная PIT-линейная поправка)\n", _md(res["groups.csv"].drop(columns=["features"]), 3),
             "\n## 6. Линейный аналог свежести обучения (HAR по ln, пул бумаг)\n", _md(res["fresh.csv"], 4),
             "\n## 7. Смещения цели (dev, пары 2017–2021)\n", _md(res["offset.csv"], 3),
             "\n## 8. Ансамбль F2f × TR по сохранённым рядам dev (обучений 0)\n", _md(res["ens.csv"], 4),
             "\n## 9. Строки вне диапазона обучения (dev): F2f против HAR-J\n", _md(res["extrap.csv"], 4), ""]
    return "\n".join(parts)


def compute() -> dict:
    feats = HF.build()
    df = add_m10(frame(), feats)
    if df["tp"].max() > DEV_END:
        raise RuntimeError("t⁺ > 2021-12-31")
    fr, off = fresh()
    me = sys.modules[__name__]
    res = {"single.csv": single(df), "groups.csv": groups(df), "fresh.csv": fr, "offset.csv": off, "ens.csv": HE.ens(me, df),
           "extrap.csv": HE.extrap(me, df), "cover.csv": cover(feats), "sanity.csv": sanity(df)}
    return {k: pd.read_csv(io.StringIO(v.to_csv(index=False, float_format="%.10g"))) for k, v in res.items()}


def main(mode: str) -> int:
    res = compute()
    md = tables_md(res)
    if mode == "--write":
        for k, v in res.items():
            v.to_csv(HERE / k, index=False, float_format="%.10g")
        (HERE / "TABLES.md").write_text(md)
        print("записано:", ", ".join(OUTS))
        return 0
    bad = []
    for k, new in res.items():
        old = pd.read_csv(HERE / k)
        if list(old.columns) != list(new.columns) or len(old) != len(new):
            bad.append(k + ": форма")
            continue
        for c in old.columns:
            if old[c].dtype.kind in "fi" and new[c].dtype.kind in "fi":
                if not np.allclose(old[c].to_numpy(float), new[c].to_numpy(float), rtol=1e-9, atol=1e-9, equal_nan=True):
                    bad.append(f"{k}: {c}")
            elif not old[c].astype(str).equals(new[c].astype(str)):
                bad.append(f"{k}: {c}")
    if (HERE / "TABLES.md").read_text() != md:
        bad.append("TABLES.md отличается от пересборки")
    s = res["sanity.csv"].set_index("what")["value"]
    if s["max t+ (ггггммдд)"] > 20211231 or s["max дата бара/признака (ггггммдд)"] > 20211231:
        bad.append("даты > 2021-12-31")
    if s["проба PIT (0 — расхождений нет)"] != 0 or s["порча баров после d не меняет признаки <= d (1 — да)"] != 1:
        bad.append("проба PIT")
    nm = int(s["проба-мутант lead=1 (число пойманных дат из 6)"])
    if nm < 1:
        bad.append("мутант lead=1 не пойман")
    if bad:
        print("G3 ОТКАЗ:", bad)
        return 1
    print(f"G3 ok: таблиц {len(res)} + TABLES.md совпали с пересчётом (1e-9); max t+ {int(s['max t+ (ггггммдд)'])}; "
          f"max бар {int(s['max дата бара/признака (ггггммдд)'])}; PIT-проба: 0 расхождений; порча баров d+1 не меняет d; мутант lead=1 пойман на {nm} датах из 6")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("--write", "--check"):
        print("usage: h1_diag.py --write | --check")
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
