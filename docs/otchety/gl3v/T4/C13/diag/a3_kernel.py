"""C13 a3: эскизы новых ядер h5 на dev (потолок, y видна) и их передача в P5½ и F5c.

Цикл обучения — как `t1c3b.cb_engine.base_forecast` (панель `t1.engine.panel("dev")`, het = fe, МНК, правило diss, шаги 2016–2021);
меняется только матрица X (вложение: X = HAR-C ⇒ ряд HAR-C побитно, проверяется ниже). КЛ1 — `kal.calc.calibrate` (как у HAR-C в KAL).
Варианты:
  K0   HAR-C: ln C_d, ln C_w, ln C_m (сверка с сохранённым рядом);
  KM   + рыночный блок: среднее по 17 бумагам ln C_d, ln C_w, ln C_m дня d (все известны на закрытии d);
  KI   + индекс: ln RV IMOEX (d, 5, 22) и ln RVI дня d;
  KL   + долгая память: ln C_66, ln C_250 (свойство GRU/LSTM — память прогноза);
  KML  KM + KL;
  KT   кусочно-линейное ядро: наклоны HAR-C свои в листьях дерева глубины 2 по безразмерным состояниям (внутренняя ML-компонента);
  KMT  KM + KT.
Пишет только stdout.
"""
from __future__ import annotations

import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "2"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import c13_common as K  # noqa: E402
from models_v2.gl3v.common import data, wf  # noqa: E402
from models_v2.gl3v.kal import calc as kcalc, spec as kspec  # noqa: E402
from models_v2.gl3v.t1 import engine, fit  # noqa: E402
from models_v2.gl3v.t1c3 import c3_feat  # noqa: E402

H = int(sys.argv[1]) if len(sys.argv) > 1 else 5
ONLY = sys.argv[2].split(",") if len(sys.argv) > 2 else None
p = engine.panel("dev")
if pd.to_datetime(p["date"]).max() > K.DEV_END:
    raise SystemExit("панель за dev")
tk = p["ticker"].to_numpy()
C3, ok, _ = c3_feat.harc_block(p)


def roll(s: pd.Series, w: int) -> np.ndarray:
    return s.groupby(p["ticker"], sort=False).transform(lambda x: x.rolling(w, min_periods=w).mean()).to_numpy()


rv = p["rv"].where(p["rv"] > 0).groupby(p["ticker"], sort=False).ffill()
J = p["jump"].fillna(0.0)
Cc = (rv - J)
lg = lambda a: np.log(np.clip(np.asarray(a, float), 1e-10, None))  # noqa: E731
lC66, lC250 = lg(roll(Cc, 66)), lg(roll(Cc, 250))
# рынок: среднее по бумагам дня d (строки ok)
dfm = pd.DataFrame(C3, columns=["d", "w", "m"]).assign(date=p["date"].to_numpy(), ok=ok)
mk = dfm[dfm["ok"]].groupby("date")[["d", "w", "m"]].mean()
MK = p[["date"]].merge(mk, left_on="date", right_index=True, how="left")[["d", "w", "m"]].to_numpy()
im = p.groupby("date")[["rv_IMOEX", "rv_RVI"]].first()
im_d = lg(im["rv_IMOEX"].where(im["rv_IMOEX"] > 0).ffill())
imx = pd.DataFrame({"d": im_d, "w": pd.Series(im_d).rolling(5).mean().to_numpy(), "m": pd.Series(im_d).rolling(22).mean().to_numpy(),
                    "r": lg(im["rv_RVI"].where(im["rv_RVI"] > 0).ffill())}, index=im.index)
IM = p[["date"]].merge(imx, left_on="date", right_index=True, how="left")[["d", "w", "m", "r"]].to_numpy()
js = (J.groupby(p["ticker"], sort=False).transform(lambda x: x.rolling(22).sum()) / rv.groupby(p["ticker"], sort=False).transform(lambda x: x.rolling(22).sum())).to_numpy()
# безразмерные состояния дерева (известны на d)
ST = np.column_stack([C3[:, 0] - C3[:, 2], C3[:, 1] - C3[:, 2], js, MK[:, 1] - MK[:, 2], C3[:, 2] - lC250, MK[:, 2] - C3[:, 2]])
ST_NAMES = ["lCd−lCm", "lCw−lCm", "доля J 22", "рынок w−m", "lCm−lC250", "рынок m − свой m"]

VAR = {
    "K0": (C3, ok),
    "KM": (np.hstack([C3, MK]), ok & np.isfinite(MK).all(1)),
    "KI": (np.hstack([C3, IM]), ok & np.isfinite(IM).all(1)),
    "KL": (np.hstack([C3, np.column_stack([lC66, lC250])]), ok & np.isfinite(lC250)),
    "KML": (np.hstack([C3, MK, np.column_stack([lC66, lC250])]), ok & np.isfinite(lC250) & np.isfinite(MK).all(1)),
    "KT": (C3, ok & np.isfinite(ST).all(1)),
    "KMT": (np.hstack([C3, MK]), ok & np.isfinite(MK).all(1) & np.isfinite(ST).all(1)),
}
_ud = np.sort(mk.index.unique())
_sh = pd.Series(_ud[:-252], index=_ud[252:])  # контроль (б): рыночный блок дня, отстоящего на 252 сессии назад (без переноса)
mkp = mk.reindex(_sh.to_numpy()).set_axis(_sh.index)
MKp = p[["date"]].merge(mkp, left_on="date", right_index=True, how="left")[["d", "w", "m"]].to_numpy()
VAR["KMp"] = (np.hstack([C3, MKp]), ok)
TD = (tk[:, None] == np.unique(tk)[None, :]).astype(float)
VAR.update({
    "KMI": (np.hstack([C3, MK, IM]), ok),  # рынок по бумагам + индекс и RVI
    "KMr": (np.hstack([C3, (MK[:, :2] - MK[:, 2:3])]), ok),  # только рыночный импульс (d − m, w − m), без уровня
    "KMb": (np.hstack([C3, MK, TD * (MK[:, 2:3] - np.nanmean(MK[:, 2]))]), ok),  # свои нагрузки бумаг на рыночный уровень месяца
})
VAR = {k_: (X_, o_ & np.isfinite(X_).all(1)) for k_, (X_, o_) in VAR.items()}


def _design(X, tkr, leaf, ts, L):
    Z = [X * (leaf == j)[:, None] for j in range(L)]
    return np.hstack(Z + [(tkr[:, None] == ts[None, :]).astype(float)])


def tree_fit(X, y, tkr, S, nC=3, min_frac=0.15, depth=2):
    """Жадное дерево глубины ≤ 2 по S: в листе свои наклоны первых nC столбцов X; прочие столбцы и свободные члены бумаг — общие."""
    ts = np.unique(tkr)
    n = len(y)
    leaf = np.zeros(n, int)
    rules = [[]]  # путь каждого листа: список (j, порог, сторона)

    def sse(lf, L):
        Xa = np.hstack([X[:, :nC]] if X.shape[1] == nC else [X[:, :nC]])
        Z = _design(Xa, tkr, lf, ts, L)
        if X.shape[1] > nC:
            Z = np.hstack([Z, X[:, nC:]])
        b, *_ = np.linalg.lstsq(Z, y, rcond=None)
        r = y - Z @ b
        return float(r @ r), b

    base, _ = sse(leaf, 1)
    for _ in range(depth):
        best = None
        L = leaf.max() + 1
        for li in range(L):
            m = leaf == li
            if m.sum() < 2 * min_frac * n:
                continue
            for j in range(S.shape[1]):
                for q in np.quantile(S[m, j], np.linspace(0.2, 0.8, 7)):
                    new = leaf.copy()
                    new[m & (S[:, j] > q)] = L
                    if min((new == li).sum(), (new == L).sum()) < min_frac * n:
                        continue
                    v, _ = sse(new, L + 1)
                    if best is None or v < best[0]:
                        best = (v, li, j, q, new)
        if best is None or best[0] > base * (1 - 0.002):
            break
        base, li, j, q, leaf = best[0], best[1], best[2], best[3], best[4]
        rules.append(rules[li] + [(j, q, ">")])
        rules[li] = rules[li] + [(j, q, "<=")]
    _, b = sse(leaf, leaf.max() + 1)
    return {"rules": rules, "b": b, "ts": ts, "nC": nC, "L": leaf.max() + 1}


def tree_route(mod, S):
    leaf = np.zeros(len(S), int)
    for i, path in enumerate(mod["rules"]):
        m = np.ones(len(S), bool)
        for j, q, side in path:
            m &= (S[:, j] > q) if side == ">" else (S[:, j] <= q)
        leaf[m] = i
    return leaf


def tree_pred(mod, X, tkr, S):
    leaf = tree_route(mod, S)
    Z = _design(X[:, :mod["nC"]], tkr, leaf, mod["ts"], mod["L"])
    if X.shape[1] > mod["nC"]:
        Z = np.hstack([Z, X[:, mod["nC"]:]])
    return Z @ mod["b"]


def walk(name: str) -> pd.DataFrame:
    pr = data.pairs(p, H)
    rows = []
    for y in [2016] + list(wf.STEPS["dev"]):
        X, okv = VAR[name]
        st = wf.split(pr, y, 0, "diss", "Y", None, 0)
        if not len(st.test):
            continue
        tr = st.train[ok[st.train]]
        tr = tr[okv[tr]]
        yt = np.log(pr.loc[tr, "y"].to_numpy() + 1e-10)
        te = st.test
        fb = len(tr) < 2000  # шаг без пула варианта (прогрев 2016 у окна 250) — ядро HAR-C
        if fb:
            X, okv = C3, ok
            tr = st.train[ok[st.train]]
            yt = np.log(pr.loc[tr, "y"].to_numpy() + 1e-10)
        else:
            X, okv = VAR[name]
        if name in ("KT", "KMT") and not fb:
            mod = tree_fit(X[tr], yt, tk[tr], ST[tr])
            good = okv[te]
            lnf = np.full(len(te), np.nan)
            lnf[good] = tree_pred(mod, X[te][good], tk[te][good], ST[te][good])
            if y >= 2017:
                print(f"   {name} {y}: листьев {mod['L']}, правила " + "; ".join(
                    " & ".join(f"{ST_NAMES[j]} {s} {q:.3f}" for j, q, s in path) or "—" for path in mod["rules"]))
        else:
            mod = fit.fit(X[tr], yt, tk[tr], "fe", None)
            good = okv[te]
            lnf = np.full(len(te), np.nan)
            lnf[good] = fit.predict(mod, X[te][good], tk[te][good])
            if y == 2021:
                print(f"   {name} 2021: наклоны {np.round(list(mod['t'].values())[0][0], 3).tolist()}")
        # строки без признака варианта — прогноз HAR-C (откат на ядро, как у отсутствующего входа)
        if (~good).any():
            m0 = fit.fit(C3[tr], yt, tk[tr], "fe", None)
            lnf[~good] = fit.predict(m0, C3[te][~good], tk[te][~good])
        rows.append(pd.DataFrame({"date": pr.loc[te, "date"].to_numpy(), "ticker": tk[te], "tp": pr.loc[te, "tp"].to_numpy(),
                                  "rv": pr.loc[te, "y"].to_numpy(), "lnf": lnf}))
    d = pd.concat(rows, ignore_index=True)
    d = d[pd.to_datetime(d["date"]).dt.year >= 2017].sort_values(["date", "ticker"]).reset_index(drop=True)
    cell = kspec.Cell("BASE", "BASE", H, "BASE", False, kspec.NO5, ())
    cal = kcalc.calibrate(d.assign(f=np.exp(d["lnf"]))[["date", "ticker", "rv", "f", "tp"]], "KL1", cell)
    d["lk"] = np.log(cal["f"].to_numpy())
    return d


k = K.frame(H)
k = k[k["tp"] <= K.DEV_END].reset_index(drop=True)
y = k["y"].to_numpy(float)
res = {}
names = ONLY or list(VAR)
for nm in names:
    d = walk(nm)
    m = k[["date", "ticker"]].merge(d[["date", "ticker", "lnf", "lk", "rv"]], on=["date", "ticker"], how="left", validate="one_to_one")
    if m["lk"].isna().any() or not np.allclose(m["rv"], y, rtol=1e-9):
        raise SystemExit(f"{nm}: ключ/факт")
    res[nm] = m["lk"].to_numpy()
    if nm == "K0":
        sv = pd.read_parquet(K.G / "T1/T1-C3B-HARC-F_h5.parquet", columns=["date", "ticker", "lnf"], filters=[("date", "<=", K.DEV_END)]) if H == 5 else None
        if sv is not None:
            sv["date"] = pd.to_datetime(sv["date"])
            mm = m.merge(sv.rename(columns={"lnf": "sv"}), on=["date", "ticker"], how="left")
            print(f"K0 сверка с T1-C3B-HARC-F (ln F сырой): max |Δ| {np.nanmax(np.abs(mm['lnf'] - mm['sv'])):.2e}; с KAL КЛ1 (F⁰): max |Δ| {np.abs(res['K0'] - k['F0'].to_numpy()).max():.2e}")

ref = k["F0"].to_numpy() if H == 5 else res["K0"]  # h22: своя реплика HAR-C h22 по правилу diss с КЛ1 (не T1c9.HARC22)
print(f"\nh{H} dev: ядро (КЛ1) и передача в P5½ = ½ ядро + ½ L и F5c = ⅔ P5½ + ⅓ HH½(d); Δ к HAR-C и к F5c, %; DM p к F5c")
for nm in names:
    lk = res[nm]
    a = K.m17(k, K.qlike(y, lk))
    line = f"{nm:4s} ядро {a:.5f} Δ {K.pct(a, K.m17(k, K.qlike(y, ref))):+.2f}"
    if H == 5:
        P5 = 0.5 * lk + 0.5 * k["L"].to_numpy()
        F = 2 / 3 * P5 + 1 / 3 * k["HHd"].to_numpy()
        mP, mF, mb = K.m17(k, K.qlike(y, P5)), K.m17(k, K.qlike(y, F)), K.m17(k, K.qlike(y, k["F5c"].to_numpy()))
        r = K.dm(k, K.qlike(y, F), K.qlike(y, k["F5c"].to_numpy()), 5)
        yrs = k["tp"].dt.year.to_numpy()
        yd = [K.pct(K.m17(k, K.qlike(y, F), yrs == Y), K.m17(k, K.qlike(y, k["F5c"].to_numpy()), yrs == Y)) for Y in range(2017, 2022)]
        nt = sum(K.qlike(y, F)[k["ticker"] == t].mean() < K.qlike(y, k["F5c"].to_numpy())[k["ticker"] == t].mean() for t in k["ticker"].unique())
        if nm in ("KM", "KMI", "KMb"):  # межгоризонтная передача: то же ядро h5 дня d в P5½(d) внутри HS22
            k22 = K.frame(22)
            k22 = k22[k22["tp"] <= K.DEV_END].reset_index(drop=True)
            pp = k[["date", "ticker"]].assign(P5n=P5)
            j = k22[["date", "ticker"]].merge(pp, on=["date", "ticker"], how="left")["P5n"].to_numpy()
            j = np.where(np.isfinite(j), j, k22["P5d"].to_numpy())
            y22 = k22["y"].to_numpy(float)
            H22 = 2 / 3 * k22["M22"].to_numpy() + 1 / 3 * j
            a22, b22 = K.m17(k22, K.qlike(y22, H22)), K.m17(k22, K.qlike(y22, k22["HS22"].to_numpy()))
            r22 = K.dm(k22, K.qlike(y22, H22), K.qlike(y22, k22["HS22"].to_numpy()), 22)
            yr22 = k22["tp"].dt.year.to_numpy()
            yd22 = [K.pct(K.m17(k22, K.qlike(y22, H22), yr22 == Y), K.m17(k22, K.qlike(y22, k22["HS22"].to_numpy()), yr22 == Y)) for Y in range(2017, 2022)]
            print(f"   {nm} → HS22 через P5½(d): {a22:.5f} Δ {K.pct(a22, b22):+.2f} % p {r22['p']} SE {r22['se_pct']} годы {yd22} (строк P5½(d) из ядра {int(np.isfinite(k22[['date','ticker']].merge(pp, on=['date','ticker'], how='left')['P5n']).sum())} из {len(k22)})")
        line += f" | P5½' {mP:.5f} ({K.pct(mP, K.m17(k, K.qlike(y, k['P5'].to_numpy()))):+.2f}) | F5c' {mF:.5f} Δ {K.pct(mF, mb):+.2f} p {r['p']} SE {r['se_pct']} MDE {r['mde_pct']} | годы {yd} | бумаг {nt}"
    print(line)
