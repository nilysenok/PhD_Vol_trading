"""Диагностика листа В1-H22 (LightGBM h22): только сохранённые ряды dev, только строки с t⁺ ≤ 31.12.2021. Обучения нет.

Запуск из корня копии:  python3 docs/plany/lgbm/gipotezy_h22/diag/diag_h22.py --write | --check
--write пишет csv рядом со скриптом; --check пересчитывает и сверяет с записанными csv (ничего не пишет).
Все числа — «потолок / диагностика» (подбор и счёт на одном dev); кандидатом ни одна строка не является.
Отказ (SystemExit), если путь входа содержит full / fwd / OTL / PROTOKOL_OTLOZH или в кадре есть t⁺ > 31.12.2021.
Ряды читаются из этой копии; если файла нет (ряды вне git) — тот же относительный путь в EXT (только чтение); источник пишется в READ_FILES.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
EXT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")
sys.path.insert(0, str(ROOT))
from models_v2.gl3v.common import stats  # noqa: E402  (DM Ньюи–Уэста — тот же код, что у правила R2)

CUT = pd.Timestamp("2021-12-31")
H = 22
SEEDS = (42, 43, 44)
TICKERS = ("AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR", "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR")
M17_F3_DEV = 0.526468  # FIX/FIX_h22.json, COVERAGE/TSELI_12.csv
MINP = 60  # меньше закрытых пар — слой не применяется (как MIN_PAIRS у kal.pit)
BAN = ("full", "fwd", "OTL", "PROTOKOL_OTLOZH")
READ: list = []
GK = (0.0, 0.25, 0.5, 0.625, 0.75, 0.875, 1.0, 1.25, 1.5, 2.0)  # сетка κ пола
GW = (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 1.0)  # сетка веса среза


def src(rel: str) -> Path:
    if any(b in rel for b in BAN):
        raise SystemExit(f"отказ: запрещённый вход {rel}")
    p = ROOT / rel
    where = "копия lgbm"
    if not p.exists():
        p, where = EXT / rel, "PhD_Vol_trading_gl3v (только чтение)"
    if not p.exists():
        raise SystemExit(f"нет входа {rel}")
    READ.append({"file": rel, "source": where})
    return p


def ql(y, f):
    r = np.asarray(y, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0


def panel() -> pd.DataFrame:
    """RV 17 бумаг, даты ≤ 31.12.2021 (фильтр при чтении); t⁺ и якоря долгой памяти — только по строкам до d включительно."""
    t = ds.dataset(src("moex_volatility/data/features/features_all.parquet")).to_table(
        columns=["date", "ticker", "rv"], filter=(ds.field("date") <= CUT.to_pydatetime())).to_pandas()
    t["date"] = pd.to_datetime(t["date"])
    P = t[t["ticker"].isin(TICKERS)].sort_values(["ticker", "date"]).reset_index(drop=True)
    if P["date"].max() > CUT:
        raise SystemExit("отказ: в панели дата > 31.12.2021")
    g = P.groupby("ticker", sort=False)
    P["tp"] = g["date"].shift(-H)
    P["y"] = g["rv"].shift(-H)
    lr = np.log(P["rv"].where(P["rv"] > 0))
    P["_lr"] = lr
    g = P.groupby("ticker", sort=False)
    for L in (252, 378, 504, 630, 756):
        P[f"m{L}"] = g["rv"].transform(lambda s, L=L: s.rolling(L, min_periods=126).mean())  # арифметическое среднее RV
        P[f"g{L}"] = np.exp(g["_lr"].transform(lambda s, L=L: s.rolling(L, min_periods=126).mean()))  # геометрическое
        P[f"q{L}"] = g["rv"].transform(lambda s, L=L: s.rolling(L, min_periods=126).median())  # медиана
    P["a22"] = g["rv"].transform(lambda s: s.rolling(22).mean())
    P["a66"] = g["rv"].transform(lambda s: s.rolling(66).mean())
    return P.drop(columns="_lr")


def geo(rels: list, keys: pd.DataFrame) -> np.ndarray:
    idx = pd.MultiIndex.from_frame(keys[["date", "ticker"]])
    lf = np.mean([np.log(pd.read_parquet(src(r)).set_index(["date", "ticker"])["f"].reindex(idx).to_numpy()) for r in rels], axis=0)
    assert np.isfinite(lf).all(), "ключи рядов не совпали"
    return np.exp(lf)


def frame() -> pd.DataFrame:
    T3 = "data/regen/gl3v/T3/"
    P = panel()
    D = pd.read_parquet(src(T3 + "T3c3.F3.h22.s0.parquet"))
    D = D.merge(P.drop(columns="rv"), on=["date", "ticker"], how="left", validate="one_to_one")
    assert np.allclose(D["rv"], D["y"], rtol=1e-12), "факт ряда ≠ RV панели дня t+22"
    if D["tp"].isna().any() or D["tp"].max() > CUT or D["date"].max() > CUT:
        raise SystemExit("отказ: строка с t⁺ > 31.12.2021 или без t⁺")
    D = D[D["rv"] > 0].sort_values(["date", "ticker"]).reset_index(drop=True)
    for s in SEEDS:
        D[f"s{s}"] = geo([T3 + f"T3c3.NOES.h22.s{s}.parquet"], D)
    D["y1"] = geo([T3 + f"T3c10H22.Y1.h22.s{s}.parquet" for s in SEEDS], D)
    D["mon"] = geo([T3 + f"T3c11.M22.h22.s{s}.parquet" for s in SEEDS], D)
    D["gru"] = geo(["data/regen/gl3v/M7/M7-GRU-dev_h22.parquet"], D)
    k = pd.read_parquet(src("data/regen/gl3v/KAL/KAL.HARJ.KL1.dev.h22.parquet")).set_index(["date", "ticker"])
    D["harj"] = (k["f_s0"] / k["c_s0"]).reindex(pd.MultiIndex.from_frame(D[["date", "ticker"]])).to_numpy()  # сырой HAR-J: f/c
    assert D[["y1", "mon", "gru", "harj"]].notna().all().all()
    D["yr"] = D["date"].dt.year
    return D


class Ctx:
    """Кадр dev и счётчики закрытых пар: пара закрыта для даты d, если её t⁺ ≤ d (как kal.pit)."""

    def __init__(self, D: pd.DataFrame):
        self.D = D
        d, tp = D["date"].to_numpy("datetime64[ns]"), D["tp"].to_numpy("datetime64[ns]")
        self.o = np.argsort(tp, kind="stable")
        self.n = np.searchsorted(tp[self.o], d, side="right")
        assert (tp[self.o][np.maximum(self.n, 1) - 1][self.n > 0] <= d[self.n > 0]).all()  # ни одной пары с t⁺ > d

    def csum(self, x):
        return np.concatenate([[0.0], np.cumsum(np.asarray(x, float)[self.o])])[self.n]

    def pit(self, make, grid, default=0.0):
        """Параметр из сетки по минимуму среднего QLIKE закрытых пар; < MINP пар — default."""
        C = np.column_stack([self.csum(ql(self.D["rv"], make(v))) for v in grid])
        return np.where(self.n >= MINP, np.array(grid)[np.argmin(C, axis=1)], default)

    def row(self, name, f, kind, base="f", note=""):
        D = self.D
        b = D[base].to_numpy() if isinstance(base, str) else np.asarray(base)
        L = D[["date", "ticker", "rv"]].copy()
        L["year"], L["_b"], L["_c"] = D["yr"], ql(D["rv"], b), ql(D["rv"], f)
        mb, mc = L.groupby("ticker")["_b"].mean(), L.groupby("ticker")["_c"].mean()
        assert len(mb) == 17
        by = (1 - L.groupby("year")["_c"].mean() / L.groupby("year")["_b"].mean()) * 100
        same = np.allclose(b, f)
        p = float("nan") if same else float(stats.dm(L, "_b", "_c", H)["nw"]["p1"])
        out = {"ряд": name, "вид": kind, "база": base if isinstance(base, str) else "см. имя", "M17_dev": mc.mean(), "эффект_%": 100 * (1 - mc.mean() / mb.mean())}
        out.update({f"эфф_{y}_%": float(by[y]) for y in range(2017, 2022)})
        out.update({"лет_лучше": int((by > 0).sum()), "худший_год_%": float(by.min()), "бумаг_лучше": int((mc < mb).sum()), "DM_NW_p1": p,
                    "bias_ln(RV/F)": float(np.log(D["rv"] / f).mean()), "примечание": note})
        return out


def t_bias(D: pd.DataFrame, P: pd.DataFrame) -> pd.DataFrame:
    """П. 2: смещение и разброс ln(RV/F) по годам dev (год = шаг модели) и уровень обучающих пар шага."""
    pr = P[P["y"].notna() & (P["y"] > 0)].assign(ly=lambda x: np.log(x["y"]))
    rows = []
    for Y in range(2017, 2022):
        tr = pr[pr["tp"] <= pd.Timestamp(Y - 2, 12, 31)]
        te = D[D["yr"] == Y]
        r = {"шаг_год": Y, "строк_обучения": len(tr), "обучение_с": str(tr["date"].min().date()), "обучение_t+_по": str(tr["tp"].max().date()),
             "ср_lnRV_обучение": tr["ly"].mean(), "ср_lnRV_тест": np.log(te["rv"]).mean(), "ср_lnF3_тест": np.log(te["f"]).mean()}
        r["сдвиг_уровня_тест−обучение"] = r["ср_lnRV_тест"] - r["ср_lnRV_обучение"]
        for c, nm in (("f", "F3"), ("s42", "NOES_s42"), ("gru", "GRU"), ("harj", "HARJ"), ("y1", "Y1")):
            e = np.log(te["rv"] / te[c])
            r[f"bias_{nm}"], r[f"sd_{nm}"], r[f"QLIKE_{nm}"] = e.mean(), e.std(), ql(te["rv"], te[c]).mean()
        e = np.log(te["rv"] / te["f"])
        r["F3_нужный_сдвиг_Йенсена_s2/2"] = e.var() / 2
        r["F3_QLIKE_если_ln-несмещён_(оракул_года)"] = ql(te["rv"], te["f"] * np.exp(e.mean())).mean()
        r["F3_QLIKE_ln-несмещён+exp(s2/2)_(оракул_года)"] = ql(te["rv"], te["f"] * np.exp(e.mean() + e.var() / 2)).mean()
        r["F3_QLIKE_c=mean(RV/F)_(оракул_года)"] = ql(te["rv"], te["f"] * (te["rv"] / te["f"]).mean()).mean()
        rows.append(r)
    return pd.DataFrame(rows)


def regime(P: pd.DataFrame) -> pd.Series:
    """Терциль ln rv_m0 бумаги по строго прошлым датам (≥ 250 дат истории) — как в M7/GRU_H22/PRICHINY.md."""
    def one(s):
        v, out = s.to_numpy(), np.full(len(s), np.nan)
        for i in range(250, len(v)):
            h = v[:i]
            h = h[np.isfinite(h)]
            if len(h) >= 250 and np.isfinite(v[i]):
                q1, q2 = np.quantile(h, [1 / 3, 2 / 3])
                out[i] = 0 if v[i] <= q1 else (1 if v[i] <= q2 else 2)
        return pd.Series(out, index=s.index)
    return np.log(P["a22"]).groupby(P["ticker"], group_keys=False).apply(one)


def by_group_pit(C: Ctx, grp: np.ndarray, kind: str) -> np.ndarray:
    """Множитель по закрытым парам своей группы: KL1 exp(s²/2); LN exp(m + s²/2); KL3 mean(RV/F). < MINP пар в группе — общий по пулу."""
    D = C.D
    e, r = np.log(D["rv"] / D["f"]).to_numpy(), (D["rv"] / D["f"]).to_numpy()
    d, tp = D["date"].to_numpy("datetime64[ns]"), D["tp"].to_numpy("datetime64[ns]")

    def mult(n, a1, a2, a3):
        k = np.maximum(n, 2).astype(float)
        v = np.maximum((a2 - a1 ** 2 / k) / (k - 1), 0)
        return {"KL1": np.exp(v / 2), "LN": np.exp(a1 / k + v / 2), "KL3": a3 / k}[kind]
    c = np.where(C.n >= MINP, mult(C.n, C.csum(e), C.csum(e * e), C.csum(r)), 1.0)
    if grp is None:
        return c
    for gv in np.unique(grp[np.isfinite(grp)]):
        m = grp == gv
        o = np.argsort(tp[m], kind="stable")
        n = np.searchsorted(tp[m][o], d, side="right")
        cs = lambda x: np.concatenate([[0.0], np.cumsum(x[m][o])])[n]  # noqa: E731
        use = m & (n >= MINP)
        c[use] = mult(n, cs(e), cs(e * e), cs(r))[use]
    return c


def xs(D, anchor: np.ndarray, w, base="f") -> np.ndarray:
    """Срез: рыночная часть ln F (среднее по бумагам даты) сохраняется; относительная часть = (1−w)·своя + w·относительный долгий уровень."""
    lf = np.log(D[base])
    mk = lf.groupby(D["date"]).transform("mean")
    la = pd.Series(np.log(anchor), index=D.index)
    ia = (la - la.groupby(D["date"]).transform("mean")).fillna(lf - mk)
    return np.exp(mk + (1 - w) * (lf - mk) + w * ia).to_numpy()


def perm_tickers(D: pd.DataFrame, col: str) -> np.ndarray:
    """Контроль: якорь соседней бумаги (циклический сдвиг списка бумаг на 1) той же даты."""
    nxt = dict(zip(TICKERS, TICKERS[1:] + TICKERS[:1]))
    w = D.pivot(index="date", columns="ticker", values=col)
    return np.array([w.at[d, nxt[t]] for d, t in zip(D["date"], D["ticker"])], float)


def t_layers(C: Ctx, reg: np.ndarray) -> pd.DataFrame:  # xtask: длинная — линейный перечень строк таблицы
    D, R = C.D, []
    f = D["f"].to_numpy()
    add = lambda *a, **k: R.append(C.row(*a, **k))  # noqa: E731
    add("F3 (база)", f, "база")
    for c, nm in (("y1", "T3c10H22.Y1 (год Y−1 в обучении), геом. ср. зёрен"), ("mon", "T3c11.M22 (MON), геом. ср. зёрен"), ("gru", "GRU сырой"), ("harj", "HAR-J FINAL сырой")):
        add(nm, D[c].to_numpy(), "сохранённый ряд")
    # (в) устранение ln-смещения
    e = np.log(D["rv"] / D["f"])
    by, s2 = e.groupby(D["yr"]).transform("mean").to_numpy(), e.groupby(D["yr"]).transform("var").to_numpy()
    add("F3·exp(bias_года): ln-несмещённый", f * np.exp(by), "оракул", note="п. 5 (в)")
    add("F3·exp(bias_года + s²_года/2)", f * np.exp(by + s2 / 2), "оракул", note="п. 5 (в)")
    add("F3·mean(RV/F)_года", f * (D["rv"] / D["f"]).groupby(D["yr"]).transform("mean").to_numpy(), "оракул", note="п. 5 (в)")
    # (а) постоянная и условная поправка Йенсена
    add("КЛ1 постоянная exp(s²/2)", f * by_group_pit(C, None, "KL1"), "PIT", note="п. 5 (а); повтор L1")
    add("КЛ1 по терцилям σ exp(s²_reg/2)", f * by_group_pit(C, reg, "KL1"), "PIT", note="п. 5 (а)")
    add("LN постоянная exp(m + s²/2)", f * by_group_pit(C, None, "LN"), "PIT", note="п. 5 (а)")
    add("LN по терцилям σ exp(m_reg + s²_reg/2)", f * by_group_pit(C, reg, "LN"), "PIT", note="п. 5 (а)")
    add("КЛ3 по терцилям σ mean(RV/F)_reg", f * by_group_pit(C, reg, "KL3"), "PIT", note="п. 5 (а)")
    rg = pd.Series(reg).fillna(-1).to_numpy()
    add("c = mean(RV/F) по терцилям σ", f * (D["rv"] / D["f"]).groupby(rg).transform("mean").to_numpy(), "оракул", note="п. 5 (а)")
    add("c = mean(RV/F) общий", f * (D["rv"] / D["f"]).mean(), "оракул", note="п. 5 (а)")
    k1 = C.csum(e)
    var = np.maximum((C.csum(e * e) - k1 ** 2 / np.maximum(C.n, 2)) / (np.maximum(C.n, 2) - 1), 0)
    for a in (0.25, 0.5, 0.75):
        add(f"частичная поправка exp({a}·s²/2)", f * np.where(C.n >= MINP, np.exp(a * var / 2), 1.0), "PIT s², доля фикс.", note="доля выбрана по dev — потолок")
    # (б) смесь с длинным средним и пол
    for A in ("m252", "m504", "g504"):
        a = D[A].to_numpy()
        w = C.pit(lambda ww: (1 - ww) * f + ww * np.where(np.isfinite(a), a, f), (0, .1, .2, .3, .4, .5, .6, .8, 1.0))
        add(f"смесь (1−w)·F3 + w·{A}, w PIT", (1 - w) * f + w * np.where(np.isfinite(a), a, f), "PIT", note=f"п. 5 (б); w по годам {_by(w, D)}")
        add(f"смесь w = 0,25 {A}", 0.75 * f + 0.25 * np.where(np.isfinite(a), a, f), "фикс.", note="п. 5 (б)")
    for A in ("m252", "m378", "m504", "m630", "m756", "g252", "g378", "g504", "g630", "g756", "q504", "q756"):
        a = np.nan_to_num(D[A].to_numpy(), nan=0.0)
        k = C.pit(lambda kk: np.maximum(f, kk * a), GK)
        add(f"пол max(F3, κ·{A}), κ PIT", np.maximum(f, k * a), "PIT", note=f"κ по годам {_by(k, D)}; доля строк на полу {float((k * a > f).mean()):.3f}")
        for kk in (0.5, 0.75, 1.0, 1.25):
            add(f"пол max(F3, {kk}·{A})", np.maximum(f, kk * a), "фикс.")
    g5 = np.nan_to_num(D["g504"].to_numpy(), nan=0.0)
    kg = C.pit(lambda kk: np.maximum(f, kk * g5), GK)
    for s in SEEDS:  # условие (д) R2: на каждом зерне
        fs = D[f"s{s}"].to_numpy()
        ks = C.pit(lambda kk: np.maximum(fs, kk * g5), GK)
        add(f"пол g504, κ PIT, зерно {s} против NOES s{s}", np.maximum(fs, ks * g5), "PIT", base=f"s{s}")
    # контроли пола
    gp = np.nan_to_num(perm_tickers(D, "g504"), nan=0.0)
    kp = C.pit(lambda kk: np.maximum(f, kk * gp), GK)
    add("контроль пола: якорь соседней бумаги, κ PIT", np.maximum(f, kp * gp), "PIT контроль")
    gm = np.exp(np.log(D["g504"]).groupby(D["date"]).transform("mean")).fillna(0).to_numpy()
    km = C.pit(lambda kk: np.maximum(f, kk * gm), GK)
    add("контроль пола: общий (рыночный) якорь, κ PIT", np.maximum(f, km * gm), "PIT контроль")
    # срез
    for A in ("m252", "m504", "g504", "a66"):
        a = D[A].to_numpy()
        w = C.pit(lambda ww: xs(D, a, ww), GW)
        add(f"срез: рынок F3 + отн. часть к {A}, w PIT", xs(D, a, w), "PIT", note=f"w по годам {_by(w, D)}")
        for ww in (0.25, 0.5, 0.75, 1.0):
            add(f"срез w = {ww} {A}", xs(D, a, ww), "фикс.")
    a2 = D["m252"].to_numpy()
    wx = C.pit(lambda ww: xs(D, a2, ww), GW)
    fx = xs(D, a2, wx)
    for s in SEEDS:
        ws = C.pit(lambda ww: xs(D, a2, ww, f"s{s}"), GW)
        add(f"срез m252, w PIT, зерно {s} против NOES s{s}", xs(D, a2, ws, f"s{s}"), "PIT", base=f"s{s}")
    ap = perm_tickers(D, "m252")
    wp = C.pit(lambda ww: xs(D, ap, ww), GW)
    add("контроль среза: якорь соседней бумаги, w PIT", xs(D, ap, wp), "PIT контроль", note=f"w по годам {_by(wp, D)}")
    for b in (0.9, 0.8):
        add(f"сжатие отн. части ×{b} без якоря", xs(D, np.exp(np.log(D['f']).groupby(D['date']).transform('mean')).to_numpy(), 1 - b), "фикс.")
    # срез → пол
    kc = C.pit(lambda kk: np.maximum(fx, kk * g5), GK)
    add("срез m252 (w PIT) → пол g504 (κ PIT)", np.maximum(fx, kc * g5), "PIT", note=f"κ по годам {_by(kc, D)}")
    add("срез m252 w = 0,5 → пол 1,0·g504", np.maximum(xs(D, a2, 0.5), g5), "фикс.")
    for s in SEEDS:
        ws = C.pit(lambda ww: xs(D, a2, ww, f"s{s}"), GW)
        fxs = xs(D, a2, ws, f"s{s}")
        ks = C.pit(lambda kk: np.maximum(fxs, kk * g5), GK)
        add(f"срез → пол, PIT, зерно {s} против NOES s{s}", np.maximum(fxs, ks * g5), "PIT", base=f"s{s}")
    # храповик и сглаживание собственного прогноза
    Ds = D.sort_values(["ticker", "date"])
    gt = Ds.groupby("ticker", sort=False)["f"]
    for hl in (22, 66, 126):
        sm = np.exp(gt.transform(lambda s: np.log(s).ewm(halflife=hl).mean())).reindex(D.index).to_numpy()
        sa = gt.transform(lambda s: s.ewm(halflife=hl).mean()).reindex(D.index).to_numpy()
        add(f"сглаживание EWMA ln F3, полураспад {hl}", sm, "фикс.")
        add(f"храповик max(F3, EWMA F3 hl {hl})", np.maximum(f, sa), "фикс.")
        add(f"храповик max(F3, 0,75·EWMA F3 hl {hl})", np.maximum(f, 0.75 * sa), "фикс.")
    lf = np.log(D["f"])
    add("плоский: среднее ln F3 бумага × год (без цели, но с будущими прогнозами)", np.exp(lf.groupby([D["ticker"], D["yr"]]).transform("mean")).to_numpy(), "оракул")
    # бэггинг по времени: F3 (t⁺ ≤ Y−2) и Y1 (t⁺ ≤ Y−1)
    y1 = D["y1"].to_numpy()
    add("бэггинг окон: геом. среднее F3 и Y1", np.sqrt(f * y1), "сохранённые ряды")
    add("бэггинг окон: арифм. среднее F3 и Y1", (f + y1) / 2, "сохранённые ряды")
    add("бэггинг окон: max(F3, Y1)", np.maximum(f, y1), "сохранённые ряды")
    add("арифм. среднее 3 зёрен NOES (вместо геом.)", D[[f"s{s}" for s in SEEDS]].mean(axis=1).to_numpy(), "сохранённые ряды")
    # пол на других рядах (общность механизма) и MON
    for c, nm in (("harj", "HAR-J"), ("gru", "GRU"), ("y1", "Y1"), ("mon", "MON")):
        v = D[c].to_numpy()
        kv = C.pit(lambda kk: np.maximum(v, kk * g5), GK)
        add(f"пол g504 κ PIT на {nm} против {nm}", np.maximum(v, kv * g5), "PIT", base=c)
    mon = D["mon"].to_numpy()
    kv = C.pit(lambda kk: np.maximum(mon, kk * g5), GK)
    add("MON + пол g504 (κ PIT) против F3", np.maximum(mon, kv * g5), "PIT", note="full MON просмотрен ранее (T4/K3/K3_CMP.md)")
    # якоря сами по себе
    for A in ("a22", "a66", "m252", "m504", "g504", "q504"):
        add(f"якорь {A} как прогноз", D[A].fillna(D["f"]).to_numpy(), "без модели")
    # калибровка по состоянию r = ln(F3/g504): квинтили r по прошлым датам, c = mean(RV/F) закрытых пар своей ячейки
    add("калибровка по квинтилям r = ln(F3/g504), КЛ3 в ячейке", f * by_group_pit(C, rbins(D), "KL3"), "PIT")
    _ = kg
    return pd.DataFrame(R)


def _by(v, D) -> str:
    return " ".join(f"{y}:{x:.2f}" for y, x in pd.Series(v).groupby(D["yr"].to_numpy()).mean().items())


def rbins(D: pd.DataFrame) -> np.ndarray:
    """Квинтиль r = ln(F3/g504) по r строк с датой строго раньше начала месяца строки (границы заморожены на месяц); < 500 прошлых строк — NaN."""
    r = np.log(D["f"] / D["g504"]).to_numpy()
    out = np.full(len(D), np.nan)
    mon = D["date"].dt.to_period("M")
    for m in mon.unique():
        cur = (mon == m).to_numpy()
        past = (D["date"] < m.start_time).to_numpy() & np.isfinite(r)
        if past.sum() >= 500:
            edges = np.quantile(r[past], [0.2, 0.4, 0.6, 0.8])
            out[cur] = np.searchsorted(edges, r[cur])
    out[~np.isfinite(r)] = np.nan
    return out


def t_cond(D: pd.DataFrame, reg: np.ndarray) -> pd.DataFrame:
    """Смещение, дисперсия и нужный множитель по состояниям (квинтили по всему dev — описание, не прогноз)."""
    e, q, c = np.log(D["rv"] / D["f"]), pd.Series(ql(D["rv"], D["f"]), index=D.index), D["rv"] / D["f"]
    rows = []
    for nm, v in (("терциль σ (PIT, ln rv_m0)", pd.Series(reg, index=D.index)), ("квинтиль r = ln(F3/g504)", pd.qcut(np.log(D["f"] / D["g504"]), 5, labels=False)),
                  ("квинтиль разрыва ln(a22/g504)", pd.qcut(np.log(D["a22"] / D["g504"]), 5, labels=False))):
        for gv, ix in v.dropna().groupby(v.dropna()).groups.items():
            rows.append({"состояние": nm, "группа": int(gv), "строк": len(ix), "bias": e[ix].mean(), "var": e[ix].var(), "exp(bias+var/2)": float(np.exp(e[ix].mean() + e[ix].var() / 2)),
                         "нужный_c=mean(RV/F)": c[ix].mean(), "QLIKE": q[ix].mean(), "доля_потерь": q[ix].sum() / q.sum()})
    return pd.DataFrame(rows)


def t_dyn(D: pd.DataFrame) -> pd.DataFrame:
    """Информативность динамики: корреляция и наклон после вычета среднего бумага × год; рынок (среднее по бумагам даты) и относительная часть."""
    ly = np.log(D["rv"])
    rows = []
    key = [D["ticker"], D["yr"]]
    yd = ly - ly.groupby(key).transform("mean")
    my = ly.groupby(D["date"]).transform("mean")
    Md = D.groupby("date").agg(yr=("yr", "first"))
    Md["my"] = ly.groupby(D["date"]).mean()
    for c, nm in (("f", "F3"), ("y1", "Y1"), ("mon", "MON"), ("gru", "GRU"), ("harj", "HAR-J"), ("a22", "якорь a22"), ("a66", "якорь a66"), ("m252", "якорь m252"), ("g504", "якорь g504")):
        x = np.log(D[c])
        ok = x.notna()
        xd = x - x.groupby(key).transform("mean")
        mx = x.groupby(D["date"]).mean()
        mxd, myd = mx - mx.groupby(Md["yr"]).transform("mean"), Md["my"] - Md["my"].groupby(Md["yr"]).transform("mean")
        okm = mx.notna()
        ix, iy = (x - x.groupby(D["date"]).transform("mean"))[ok], (ly - my)[ok]
        rows.append({"ряд": nm, "corr_сырой": np.corrcoef(x[ok], ly[ok])[0, 1], "corr_внутри_бумага×год": np.corrcoef(xd[ok], yd[ok])[0, 1],
                     "наклон_внутри_бумага×год": float((xd[ok] * yd[ok]).sum() / (xd[ok] ** 2).sum()), "var_ln_ряда_внутри_бумага×год": float(xd[ok].var()),
                     "рынок_corr_внутри_года": np.corrcoef(mxd[okm], myd[okm])[0, 1], "рынок_RMSE_ln": float(np.sqrt(((mx - Md["my"])[okm] ** 2).mean())),
                     "отн_часть_corr": np.corrcoef(ix, iy)[0, 1], "отн_часть_наклон": float((ix * iy).sum() / (ix ** 2).sum())})
    e = np.log(D["rv"] / D["f"])
    em = e.groupby(D["date"]).transform("mean")
    rows.append({"ряд": "F3: дисперсия ошибки ln(RV/F): вся / общая по дате / относительная", "corr_сырой": e.var(), "corr_внутри_бумага×год": em.var(), "наклон_внутри_бумага×год": (e - em).var(),
                 "var_ln_ряда_внутри_бумага×год": em.var() / e.var()})
    rows.append({"ряд": "ln RV цели: дисперсия вся / внутри бумага×год / рынок по дате / рынок внутри года", "corr_сырой": ly.var(), "corr_внутри_бумага×год": yd.var(),
                 "наклон_внутри_бумага×год": Md["my"].var(), "var_ln_ряда_внутри_бумага×год": (Md["my"] - Md["my"].groupby(Md["yr"]).transform("mean")).var()})
    return pd.DataFrame(rows)


def t_quarter(D: pd.DataFrame) -> pd.DataFrame:
    """F3 против Y1 (год Y−1 в обучении) по кварталам: где свежая модель проигрывает."""
    per = D["date"].dt.to_period("Q").astype(str)
    g = lambda v: pd.Series(np.asarray(v), index=D.index).groupby(per).mean()  # noqa: E731
    return pd.DataFrame({"QLIKE_F3": g(ql(D["rv"], D["f"])), "QLIKE_Y1": g(ql(D["rv"], D["y1"])), "bias_F3": g(np.log(D["rv"] / D["f"])), "bias_Y1": g(np.log(D["rv"] / D["y1"])),
                         "доля_строк_F3<g504": g((D["f"] < D["g504"]).astype(float))}).reset_index(names="квартал")


def build() -> dict:
    D = frame()
    P = panel()
    READ.pop()  # панель прочитана дважды — одна запись
    C = Ctx(D)
    m17 = pd.Series(ql(D["rv"], D["f"]), index=D.index).groupby(D["ticker"]).mean().mean()
    if abs(m17 - M17_F3_DEV) > 5e-7:
        raise SystemExit(f"М17 dev F3 {m17:.6f} ≠ {M17_F3_DEV}")
    P["reg"] = regime(P)
    reg = D.merge(P[["date", "ticker", "reg"]], on=["date", "ticker"], how="left")["reg"].to_numpy()
    out = {"D1_bias_po_godam.csv": t_bias(D, P), "D2_sloi.csv": t_layers(C, reg), "D3_sostoyaniya.csv": t_cond(D, reg), "D4_dinamika.csv": t_dyn(D),
           "D5_Y1_kvartaly.csv": t_quarter(D)}
    meta = pd.DataFrame([{"строк_dev": len(D), "бумаг": D["ticker"].nunique(), "дата_с": str(D["date"].min().date()), "дата_по": str(D["date"].max().date()),
                          "max_t+": str(D["tp"].max().date()), "M17_dev_F3": round(m17, 6), "bias_F3": np.log(D["rv"] / D["f"]).mean(), "var_e_F3": np.log(D["rv"] / D["f"]).var()}])
    out["D0_meta.csv"] = meta
    out["READ_FILES.csv"] = pd.DataFrame(READ).drop_duplicates().sort_values("file").reset_index(drop=True)
    return out


def main(a: list) -> int:
    if a not in (["--write"], ["--check"]):
        print("использование: diag_h22.py --write | --check")
        return 2
    out = build()
    bad = []
    for name, df in out.items():
        p = HERE / name
        if a == ["--write"]:
            df.to_csv(p, index=False, float_format="%.6f")
            continue
        if not p.exists():
            bad.append(f"{name}: нет файла")
            continue
        old = pd.read_csv(p)
        new = pd.read_csv(pd.io.common.StringIO(df.to_csv(index=False, float_format="%.6f")))
        if list(old.columns) != list(new.columns) or len(old) != len(new):
            bad.append(f"{name}: форма")
            continue
        for c in old.columns:
            if pd.api.types.is_numeric_dtype(new[c]) and pd.api.types.is_numeric_dtype(old[c]):
                if not np.allclose(old[c].to_numpy(float), new[c].to_numpy(float), rtol=0, atol=2e-6, equal_nan=True):
                    bad.append(f"{name}:{c}")
            elif not (old[c].fillna("").astype(str) == new[c].fillna("").astype(str)).all():
                bad.append(f"{name}:{c}")
    m = out["D0_meta.csv"].iloc[0]
    print(f"строк dev {m['строк_dev']}, max t⁺ {m['max_t+']}, М17 dev F3 {m['M17_dev_F3']}; входов {len(out['READ_FILES.csv'])}")
    if a == ["--check"]:
        print("check: OK" if not bad else f"check: РАСХОЖДЕНИЕ {bad}")
        return 1 if bad else 0
    print("write: OK, файлов", len(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
