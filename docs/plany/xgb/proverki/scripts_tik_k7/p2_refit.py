"""Пункт 2: пересчёт с нуля ячеек своим кодом.
(а) T12_20v100: на каждый (h, якорь) — одна модель на 17 бумаг (ω = 1, вес 1, base_margin — опора ЕЁ бумаги, строки пула: у каждой бумаги t⁺ < 1.01.Y), точка 32 сетки Т5, n и cols — из json ячейки;
    проверяются все 17 ячеек каждого (h, якорь): ŷ, s²-обуч, s²-вал, коэффициенты опоры, пол, границы v0 (итог и настройка). Якоря h5: 2017, 2018, 2020, 2022, 2025; h22: 2020, 2022.
(б) T19u25: деревья источника T12_18gp12 (точка, n и 12+2 признаков — из json источника), ŷ = опора + 0,25·(ŷ деревьев − опора), s²-обуч по fin, s²-вал по модели настройки; 8 ячеек h22 + 2 ячейки h5.
Допуск: |Δŷ| ≤ 1e-5 (ŷ в паркете float32, абсолютно ~1e-6), |Δs²| ≤ 1e-9 -> VK7_REFIT.csv. Запуск: python3 -W ignore p2_refit.py"""
from libk7 import *

df = panel(cols=OWN23)
grid = setka()
rows = []


def cmp_cell(stage, t, h, Y, mine, js, q):
    """Сравнение моей ячейки с сохранённой: mine = dict(yhat, s2_tr, s2_val, mf, mt)."""
    r = dict(stage=stage, ticker=t, h=h, Y=Y, n_te=len(q))
    r["max_dyhat"] = float(np.abs(mine["yhat"] - q["yhat"].to_numpy(float)).max())
    r["d_s2_tr"] = abs(mine["s2_tr"] - js["s2_tr"])
    r["d_s2_val"] = abs(mine["s2_val"] - js["s2_val"])
    if "har_final" in js:
        r["d_coef_fin"] = float(np.abs(mine["mf"]["coef"] - np.array(js["har_final"])).max())
        r["d_coef_tune"] = float(np.abs(mine["mt"]["coef"] - np.array(js["har_tune"])).max())
        r["d_floor"] = max(abs(mine["mf"]["floor"] - js["floor_final"]), abs(mine["mt"]["floor"] - js["floor_tune"]))
        r["d_bounds"] = float(np.abs(np.array(mine["mf"]["bounds"]) - np.array(js["v0_bounds_final"])).max())
    rows.append(r)


def pooled(h, Y, stage="T12_20v100"):
    P = pool_rows(df, h, Y)
    js0 = json.loads((CELLS / stage / f"AFLT_h{h}_{Y}.json").read_text())
    cols, n, pt = js0["cols"], int(js0["n_estimators"]), js0["params"]
    assert pt == grid[32], (pt, grid[32])
    out = {}
    Xf, yf, bf, owf = make_pool(P, cols, "fin")
    Xt, yt, bt, owt = make_pool(P, cols, "tune")
    mf = train_pool(pt, Xf, yf, bf, np.ones(len(yf)), n)
    mv = train_pool(pt, Xt, yt, bt, np.ones(len(yt)), n)
    for t, c in P.items():
        d = c["d"]
        X = lambda m: d.loc[m, cols].to_numpy(np.float32)
        yte = mf.predict(dmat(X(c["te"]), bm=c["b_fin"][c["te"]]))
        yfin = mf.predict(dmat(X(c["fin"]), bm=c["b_fin"][c["fin"]]))
        yva = mv.predict(dmat(X(c["va"]), bm=c["b_tr"][c["va"]]))
        out[t] = dict(yhat=yte.astype(float), s2_tr=var1(c["rv"][c["fin"]], c["y"][c["fin"]], yfin), s2_val=var1(c["rv"][c["va"]], c["y"][c["va"]], yva), mf=c["mf"], mt=c["mt"],
                      n_pool_fin=len(yf), n_pool_tune=len(yt))
    return out, cols, n


for h, Ys in ((5, (2017, 2018, 2020, 2022, 2025)), (22, (2020, 2022))):
    for Y in Ys:
        out, cols, n = pooled(h, Y)
        for t in TK:
            q, js = stored("T12_20v100", t, h, Y)
            assert js["n_pool_final"] == out[t]["n_pool_fin"] and js["n_pool_tune"] == out[t]["n_pool_tune"], (t, h, Y)
            cmp_cell("T12_20v100", t, h, Y, out[t], js, q)
        print("T12_20v100", h, Y, "n", n, "cols", len(cols), "пул fin/tune", out["AFLT"]["n_pool_fin"], out["AFLT"]["n_pool_tune"], flush=True)

# (б) T19u25
SRC = "T12_18gp12"
CASES = [("SBER", 22, 2020), ("LSRG", 22, 2022), ("AFLT", 22, 2018), ("IRAO", 22, 2025), ("MOEX", 22, 2019), ("PHOR", 22, 2024), ("VTBR", 22, 2017), ("NVTK", 22, 2021),
         ("SBER", 5, 2020), ("MTSS", 5, 2022)]
for t, h, Y in CASES:
    qs, jss = stored(SRC, t, h, Y)
    cols, n, pt = jss["cols"], int(jss["n_estimators"]), jss["point"]
    assert jss["params"] == grid[pt]
    d, rv, y = prep(df, t, h)
    tr, va, fin, te = windows(d, h, Y)
    b_fin, mf = my_base(d, y, fin, None)
    b_tr, mt = my_base(d, y, tr, None)
    X = lambda m: d.loc[m, cols].to_numpy(np.float32)
    mdl = fit_xgb(grid[pt], dmat(X(fin), y[fin], b_fin[fin]), n)
    mv = fit_xgb(grid[pt], dmat(X(tr), y[tr], b_tr[tr]), n)
    sh = lambda b, tree, w=0.25: b + w * (tree - b)
    yte = sh(b_fin[te], mdl.predict(dmat(X(te), bm=b_fin[te])))
    yfin = sh(b_fin[fin], mdl.predict(dmat(X(fin), bm=b_fin[fin])))
    yva = sh(b_tr[va], mv.predict(dmat(X(va), bm=b_tr[va])))
    mine = dict(yhat=yte, s2_tr=var1(rv[fin], y[fin], yfin), s2_val=var1(rv[va], y[va], yva), mf=mf, mt=mt)
    q, js = stored("T19u25", t, h, Y)
    assert js["point"] == pt and js["n_estimators"] == n and js["source_key"] == jss["key"]
    cmp_cell("T19u25", t, h, Y, mine, js, q)
    # справка: w = 0 даёт опору (T18gp_0)
    q0, _ = stored("T18gp_0", t, h, Y)
    rows[-1]["d_w0_vs_T18gp_0"] = float(np.abs(b_fin[te] - q0["yhat"].to_numpy(float)).max())
    rows[-1]["n_source"] = n
    print("T19u25", t, h, Y, {k: v for k, v in rows[-1].items() if k.startswith(("max", "d_"))}, flush=True)

V = pd.DataFrame(rows)
V.to_csv(OUT / "VK7_REFIT.csv", index=False)
for st in ("T12_20v100", "T19u25"):
    S = V[V["stage"] == st]
    print(st, "ячеек", len(S), "max|dŷ|", S["max_dyhat"].max(), "max d_s2_tr", S["d_s2_tr"].max(), "max d_s2_val", S["d_s2_val"].max(),
          *(f"{c} {S[c].max():.3g}" for c in ("d_coef_fin", "d_coef_tune", "d_floor", "d_bounds") if c in S))
