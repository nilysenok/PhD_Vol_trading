"""Р8c-VK1, G2–G5: события и PIT, слой своим кодом против сохранённых рядов, М17, R1, DM, семейства full (+ недостающее «гибрид + K1 против модели + K1»).

Запуск: `python3 -W ignore docs/otchety/gl3v/T4/K1/verify/vk1_core.py`. Пишет только `verify/out/core_*.csv`. Кода автора не импортирует.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vk1_lib as V  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
K1D = V.ROOT / "docs/otchety/gl3v/T4/K1"
BASE = {1: "T4C12H1.F.full_h1.parquet", 5: "T4C9H5.F.full_h5.parquet", 22: "T4C9H22.F.full_h22.parquet"}
DEV_Y, FULL_Y, PART_Y = range(2017, 2022), range(2017, 2026), range(2022, 2026)
AGG7 = {("HYDR", "2018-07-07"), ("HYDR", "2020-10-10"), ("IRAO", "2018-06-01"), ("LSRG", "2018-07-10"), ("MTSS", "2018-10-09"), ("OGKB", "2018-07-10"), ("RTKM", "2018-07-08")}
FAILS: list = []


def ok(cond: bool, msg: str) -> None:
    print(("  ок  " if cond else "  НЕТ ") + msg)
    if not cond:
        FAILS.append(msg)


def base_key(h: int, scope: str) -> pd.DataFrame:
    d = pd.read_parquet(V.T4 / BASE[h], columns=["date", "ticker", "tp", "y", "lnf"])
    d["date"], d["tp"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tp"])
    d = d[d["y"] > 0]
    if scope == "dev":
        d = d[(d["tp"] <= "2021-12-31") & (d["date"] <= "2021-12-31")]
    return d.rename(columns={"lnf": "lb0"}).reset_index(drop=True)


def saved(h: int, i: str, scope: str) -> pd.DataFrame:
    d = pd.read_parquet(V.T4 / f"T4K1H{h}.{i}.{scope}_h{h}.parquet")
    d["date"], d["tp"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tp"])
    return d


def bitwise(a, b) -> bool:
    return bool(np.array_equal(np.asarray(a, float).view(np.int64), np.asarray(b, float).view(np.int64)))


# ---------------- G2 ----------------
def g2_events() -> dict:
    print("G2: события, Д8, единицы, PIT")
    ea, es = V.events(strict=False), V.events(strict=True)
    cal = {s: V.calendar(s) for s in ("dev", "full")}
    wa, ws = V.with_gap(ea, cal["dev"]), V.with_gap(es, cal["dev"])
    na = int((wa["gap"] <= "2021-12-31").sum())
    ns = int((ws["gap"] <= "2021-12-31").sum())
    excl = set(map(tuple, ea.merge(es, how="left", indicator=True).query("_merge == 'left_only'")[["ticker", "record"]].astype(str).to_numpy()))
    excl_dev = {(t, r) for t, r in excl if r < "2022"}
    print(f"  событий годных: {len(ea)}, строгих: {len(es)}; с гэпом ≤ 2021 по календарю dev: {na} / {ns}; исключены (все годы): {sorted(excl)}")
    ok(na == 171 and ns == 164, "dev: 171 событие свода как есть, 164 строгих (карточка)")
    ok(excl_dev == AGG7, "исключены ровно 7 агрегаторных (132)")
    sv = V.sverka_rows()
    print("  типы источника сверки:", sorted(sv["tip"].unique()))
    # VTBR: цены приведены поставщиком (×5000) — проверка по барам
    cf = V.closes("full")
    v = cf.loc["VTBR"]
    pre, post = v[v.index < "2024-07-15"].tail(1), v[v.index >= "2024-07-15"].head(1)
    jump = float(np.log(post.iloc[0] / pre.iloc[0]))
    print(f"  VTBR закрытие 2018-05-31 {v.loc['2018-05-31']:.4f}; {pre.index[0].date()} {pre.iloc[0]:.4f} → {post.index[0].date()} {post.iloc[0]:.4f} (ln-скачок {jump:+.4f})")
    ok(100 < v.loc["2018-05-31"] < 500 and abs(jump) < 0.1, "VTBR: цены баров до 2024-07-15 в единицах после консолидации (≈250 руб. в 2018, без скачка ×5000 на дате)")
    vt = es[(es["ticker"] == "VTBR") & (es["record"] == "2018-06-04")]
    g = float(np.log(1 - vt["dps"].iloc[0] / v.loc["2018-05-31"]))
    ok(abs(vt["dps"].iloc[0] - 17.27) < 1e-9 and abs(g - np.log(1 - 17.27 / 249.45)) < 2e-4, f"VTBR 2018-06-04: DPS ×5000 = {vt['dps'].iloc[0]:.4f}, g = {g:.5f} (карточка ln(1 − 17,27/249,45) = {np.log(1 - 17.27 / 249.45):.5f})")
    # провал цены против g по каждому событию dev (единицы по всем бумагам)
    rows = []
    print(f"  бумаги свода вне 17: {sorted(set(ea['ticker']) - set(V.TICK))}")
    for r in V.with_gap(V.events(strict=False), cal["full"]).itertuples(index=False):
        if r.ticker not in V.TICK:
            continue
        c = cf.loc[r.ticker]
        prev = c.index[c.index < r.gap]
        if not len(prev) or r.gap not in c.index:
            continue
        rows.append(dict(ticker=r.ticker, record=r.record.date(), gap=r.gap.date(), ann=r.ann.date(), dps=r.dps, p_prev=c.loc[prev[-1]], g=np.log(1 - r.dps / c.loc[prev[-1]])))
    gr = pd.DataFrame(rows)
    gr.to_csv(OUT / "core_events_full.csv", index=False)
    return dict(ea=ea, es=es, cal=cal, cf=cf)


def pit_rows(h: int, scope: str, E: dict, key: pd.DataFrame, cl) -> pd.DataFrame:
    """Строки слоя с событием: d, t⁺, реестр, объявление, лаг (сессии) объявление → d."""
    ev = V.with_gap(E["es"], E["cal"][scope])
    m = key[["date", "ticker", "tp"]].merge(ev, left_on=["ticker", "tp"], right_on=["ticker", "gap"])
    cal = E["cal"][scope]
    m["lag_ann_d"] = np.searchsorted(cal, m["date"].to_numpy("datetime64[ns]")) - np.searchsorted(cal, m["ann"].to_numpy("datetime64[ns]"))
    m["rec_minus_d_days"] = (m["record"] - m["date"]).dt.days
    m["h"], m["scope"] = h, scope
    m["p_d"] = [cl.get((t, d), np.nan) for t, d in zip(m["ticker"], m["date"])]
    m["used"] = (m["ann"] <= m["date"]) & np.isfinite(m["p_d"])
    return m


# ---------------- G3 + G4 ----------------
def series_check(E: dict) -> dict:
    print("G3: g² и ln F своим кодом против сохранённых рядов; G4: М17")
    out, pit = {}, []
    for scope in ("dev", "full"):
        cl = V.closes(scope)
        evs = V.with_gap(E["es"], E["cal"][scope])
        for h in (1, 5, 22):
            key = base_key(h, scope)
            s = saved(h, "K1", scope)
            ok(len(s) == len(key) and bool((s[["date", "ticker"]].values == key[["date", "ticker"]].values).all()), f"h{h} {scope}: ключ = база (y > 0{', окно dev' if scope == 'dev' else ''}), строк {len(key)}")
            ok(bitwise(s["lb0"], key["lb0"]) and bitwise(s["y"], key["y"]), f"h{h} {scope}: lb0 и y файла = ряд базы FIX побитно")
            g2 = V.g2_rows(key, evs, cl)
            g2b = V.g2_rows(key, evs, cl, log1p=True)
            sg = s["g2"].to_numpy(float)
            rel = float(np.max(np.abs(g2 - sg) / np.where(sg > 0, sg, 1.0)))
            ok(bitwise(g2b, sg) and rel < 1e-12 and bool(((g2 > 0) == (sg > 0)).all()), f"h{h} {scope}: g² своим кодом = файлу (запись log1p — побитно; ln(1 − x) — отн. {rel:.1e}); строк слоя {int((g2 > 0).sum())}")
            g2_nopit = V.g2_rows(key, evs, cl, pit=False)
            dif = np.flatnonzero(g2_nopit != g2)
            print(f"    строк без условия PIT: {int((g2_nopit > 0).sum())}, отсечены PIT: {key.iloc[dif][['date', 'ticker', 'tp']].astype(str).values.tolist()}")
            lnf = V.layer(key["lb0"].to_numpy(float), g2)
            lnfb = V.layer(key["lb0"].to_numpy(float), g2b)
            ok(bitwise(lnfb, s["lnf"]) and float(np.max(np.abs(lnf - s["lnf"].to_numpy(float)))) < 1e-12, f"h{h} {scope}: ln F своим кодом = файлу (max |Δ| {float(np.max(np.abs(lnf - s['lnf'].to_numpy(float)))):.1e})")
            ok(bitwise(V.layer(key["lb0"].to_numpy(float), np.zeros(len(key))), key["lb0"]) and bitwise(lnf[g2 == 0], key["lb0"].to_numpy(float)[g2 == 0]), f"h{h} {scope}: вложение (пустой набор и строки без события) побитно")
            pit.append(pit_rows(h, scope, E, key, cl))
            out[(h, scope)] = dict(key=key, g2=g2, lnf=lnf, cl=cl, evs=evs, g2s=sg)
    P = pd.concat(pit, ignore_index=True)
    P.to_csv(OUT / "core_pit_rows.csv", index=False)
    U = P[P["used"]]
    dup = U[U.duplicated(["scope", "h", "date", "ticker"], keep=False)][["scope", "h", "ticker", "tp", "record", "dps"]].astype(str).values.tolist()
    print(f"    строк с двумя событиями в один день гэпа (ΣDPS): {dup}")
    ok(bool((U["ann"] <= U["date"]).all()) and len(U.drop_duplicates(["scope", "h", "date", "ticker"])) == sum(int((v["g2"] > 0).sum()) for v in out.values()), f"PIT: у всех {len(U)} строк слоя (dev+full, 3 h) announce_pit ≤ d; строк с событием, но без слоя: {P[~P['used']][['scope', 'h', 'date', 'ticker', 'tp', 'ann', 'p_d']].astype(str).values.tolist()}")
    for (h, sc), g in U.groupby(["h", "scope"]):
        print(f"    h{h} {sc}: строк {len(g)}, лаг объявление → d (сессии) min {g['lag_ann_d'].min()}, q10 {g['lag_ann_d'].quantile(.1):.0f}; реестр − d (дни) median {g['rec_minus_d_days'].median():.0f}, max {g['rec_minus_d_days'].max()}; строк с реестр − d > 20 дн. {int((g['rec_minus_d_days'] > 20).sum())}")
    # MGNT 2021-12-29: dev против full
    for h in (1, 5, 22):
        dv, fu = out[(h, "dev")], out[(h, "full")]
        kf = fu["key"]
        m = (kf["tp"] <= "2021-12-31") & (kf["date"] <= "2021-12-31")
        sub = kf[m].reset_index(drop=True)
        same = (sub[["date", "ticker"]].values == dv["key"][["date", "ticker"]].values).all()
        diff = np.flatnonzero(fu["g2"][m.to_numpy()] != dv["g2"]) if same else []
        rows = sub.iloc[diff][["date", "ticker", "tp"]].astype(str).values.tolist() if same else "ключи dev-части не совпали"
        print(f"    h{h}: строки dev-части full с g² ≠ dev: {rows}")
        mg = V.gap_date(pd.Timestamp("2021-12-31"), E["cal"]["dev"], edge_nat=False)
        ke, ye = dv["key"], dv["key"]["y"].to_numpy(float)
        g2e = V.g2_rows(ke, V.with_gap(E["es"][E["es"]["record"] <= "2021-12-31"], E["cal"]["dev"], edge_nat=False), dv["cl"])   # реестр 2022 — сессии 2022 в dev неизвестны
        m_k1 = V.m17(ke, V.qlike(ye, np.exp(dv["lnf"])), DEV_Y)
        m_e = V.m17(ke, V.qlike(ye, np.exp(V.layer(ke["lb0"].to_numpy(float), g2e))), DEV_Y)
        m_b = V.m17(ke, V.qlike(ye, np.exp(ke["lb0"].to_numpy(float))), DEV_Y)
        print(f"    h{h} dev с MGNT 2021-12-29 (гэп по сессиям ≤ реестра): строк {int((g2e > 0).sum())}, М17 {m_e:.5f} против {m_k1:.5f}; Δ к базе {100 * (1 - m_e / m_b):.2f} % против {100 * (1 - m_k1 / m_b):.2f} %")
        ok(same and len(diff) == 1 and rows[0][1] == "MGNT" and rows[0][2] == "2021-12-29" and str(mg.date()) == "2021-12-29",
           f"h{h}: dev ≠ full ровно на MGNT t⁺ 2021-12-29; по сессиям dev ≤ реестра гэп = {mg.date()} (правило края календаря отбрасывает без нужды)")
    return out


def m17_r1(S: dict, E: dict) -> pd.DataFrame:
    r1 = pd.read_csv(K1D / "K1_R1.csv")
    rows = []
    for h in (1, 5, 22):
        u = S[(h, "dev")]
        key, y = u["key"], u["key"]["y"].to_numpy(float)
        lb0 = key["lb0"].to_numpy(float)
        q0, q1 = V.qlike(y, np.exp(lb0)), V.qlike(y, np.exp(u["lnf"]))
        mb, mk = V.m17(key, q0, DEV_Y), V.m17(key, q1, DEV_Y)
        d = V.dm(V.d_series(key, q0, q1, DEV_Y), h)
        yb = [V.m17(key, q0, [yy]) for yy in DEV_Y]
        yk = [V.m17(key, q1, [yy]) for yy in DEV_Y]
        tb = pd.Series(q0).groupby(key["ticker"].to_numpy()).mean()
        tk = pd.Series(q1).groupby(key["ticker"].to_numpy()).mean()
        cal, cal_t = E["cal"]["dev"], V.cal_ticker("dev")
        ev = u["evs"]
        j = np.searchsorted(cal, ev["gap"].to_numpy("datetime64[ns]"))
        ctl = {}
        for nm, k in (("K1m1", -1), ("K1p1", +1)):
            jj = j + k
            okk = (jj >= 0) & (jj < len(cal))
            ctl[nm] = ev[okk].assign(gap=pd.DatetimeIndex(cal[jj[okk]]))
        pr = []
        for r in ev.itertuples(index=False):
            c = cal_t[r.ticker]
            i = int(np.searchsorted(c, np.datetime64(r.gap)))
            if i < len(c) and c[i] == np.datetime64(r.gap) and i + 10 < len(c):
                ng = pd.Timestamp(c[i + 10])
                pr.append((r.ticker, r.record, r.dps, r.ann + (ng - r.gap), ng))
        ctl["K1p"] = pd.DataFrame(pr, columns=["ticker", "record", "dps", "ann", "gap"])
        cm = {}
        for nm, evc in ctl.items():
            qc = V.qlike(y, np.exp(V.layer(lb0, V.g2_rows(key, evc, u["cl"]))))
            cm[nm] = (V.m17(key, qc, DEV_Y), V.dm(V.d_series(key, qc, q1, DEV_Y), h)["p"])
        R = r1[r1["h"] == h].iloc[0]
        row = dict(h=h, m17_base=mb, m17_k1=mk, adv_pct=100 * (1 - mk / mb), p_dm=d["p"], T=d["T"], lag=d["lag"], years_better=int(sum(a < b for a, b in zip(yk, yb))),
                   worst_year_pct=100 * max(a / b - 1 for a, b in zip(yk, yb)), tickers_better=int((tk < tb).sum()), n_rows=int((u["g2"] > 0).sum()),
                   **{f"m17_{k}": v[0] for k, v in cm.items()}, **{f"p_{k}": v[1] for k, v in cm.items()})
        row["a"], row["b"] = row["adv_pct"] >= 0.5, row["years_better"] >= 3 and row["worst_year_pct"] <= 5
        row["c"], row["d"], row["e42"] = row["tickers_better"] >= 10, row["p_dm"] < 0.10, mk <= mb
        row["f"] = all(mk <= cm[k][0] and cm[k][1] < 0.10 for k in cm)
        row["pass"] = all(row[x] for x in "abcd") and row["e42"] and row["f"] and row["n_rows"] >= 100
        rows.append(row)
        same = (abs(mb - R["m17_base"]) < 1e-9 and abs(mk - R["m17_k1"]) < 1e-9 and abs(d["p"] / R["p_dm"] - 1) < 1e-6 and row["years_better"] == R["years_better"]
                and abs(row["worst_year_pct"] - R["worst_year_pct"]) < 1e-6 and row["tickers_better"] == R["tickers_better"] and row["n_rows"] == R["n_rows_gap"]
                and all(abs(cm[k][0] - R[f"m17_{k}"]) < 1e-9 and abs(cm[k][1] / R[f"p_dm_{k}"] - 1) < 1e-6 for k in cm) and bool(row["pass"]) == bool(R["pass_card"]))
        ok(same, f"h{h} dev: М17 {mb:.5f} → {mk:.5f} (Δ {row['adv_pct']:.2f} %), p {d['p']:.2e}, лет {row['years_better']}, худший {row['worst_year_pct']:.2f} %, бумаг {row['tickers_better']}, "
                 f"контроли {', '.join(f'{k} {v[0]:.5f}/p {v[1]:.1e}' for k, v in cm.items())}; принято {row['pass']} = K1_R1.csv")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "core_r1.csv", index=False)
    return df


def dev_refs(S: dict) -> None:
    """Справочно «модель + K1» на dev (K1_DEV.md, разд. 4): М17 зёрен (потери усреднены по зёрнам) из файлов X.*, слой проверен своим кодом."""
    want = {(1, "HARJ"): (0.28361, 0.24944), (1, "XGB"): (0.27918, 0.24776), (1, "LGBM"): (0.27814, 0.24719), (5, "HARJ"): (0.37389, 0.35169), (5, "HARC"): (0.37079, 0.34824),
            (5, "XGB"): (0.37742, 0.35540), (5, "LGBM"): (0.36801, 0.34703), (22, "HARJ"): (0.53232, 0.50636), (22, "XGB"): (0.53489, 0.51659), (22, "LGBM"): (0.52647, 0.50347)}
    for (h, n), (w0, w1) in want.items():
        u = S[(h, "dev")]
        x, lb, lk = model_frames(h, "dev", n)
        y = u["key"]["y"].to_numpy(float)
        same_key = bool((x[["date", "ticker"]].values == u["key"][["date", "ticker"]].values).all())
        lay = all(bitwise(V.layer(a, u["g2s"]), b) for a, b in zip(lb, lk))
        m0 = V.m17(u["key"], np.mean([V.qlike(y, np.exp(a)) for a in lb], axis=0), DEV_Y)
        m1 = V.m17(u["key"], np.mean([V.qlike(y, np.exp(a)) for a in lk], axis=0), DEV_Y)
        ok(same_key and lay and abs(m0 - w0) < 6e-6 and abs(m1 - w1) < 6e-6, f"h{h} dev: {n} + K1 ({len(lb)} зёрен) {m0:.5f} → {m1:.5f} = K1_DEV.md разд. 4 (Δ {100 * (1 - m1 / m0):.2f} %)")


def dev_e(S: dict) -> pd.DataFrame:
    """Dev: доля строк гэпа в М17; «гибрид против LightGBM» без K1 (B) и оба с K1 (E), DM — отделение K1 на dev."""
    rows = []
    for h in (1, 5, 22):
        u = S[(h, "dev")]
        key, y = u["key"], u["key"]["y"].to_numpy(float)
        _, lb, lk = model_frames(h, "dev")
        q = {"B0": V.qlike(y, np.exp(key["lb0"].to_numpy(float))), "K1": V.qlike(y, np.exp(u["lnf"])),
             "M": np.mean([V.qlike(y, np.exp(a)) for a in lb], axis=0), "MK": np.mean([V.qlike(y, np.exp(a)) for a in lk], axis=0)}
        gap = (u["g2"] > 0).astype(float)
        tk = key["ticker"].to_numpy()
        share = {k: float((pd.Series(q[k] * gap).groupby(tk).mean().mean()) / V.m17(key, q[k], DEV_Y)) for k in ("B0", "K1", "M")}
        for fam, (a, b) in {"B": ("B0", "M"), "E": ("K1", "MK")}.items():
            d = V.dm(V.d_series(key, q[b], q[a], DEV_Y), h)
            ma, mb = V.m17(key, q[a], DEV_Y), V.m17(key, q[b], DEV_Y)
            rows.append(dict(h=h, family=fam, m17_new=ma, m17_base=mb, delta_pct=100 * (1 - ma / mb), p1=d["p"], share_gap_rows_B0=share["B0"], share_gap_rows_K1=share["K1"], share_gap_rows_LGBM=share["M"], gap_rows_pct=100 * gap.mean()))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "core_dev_e.csv", index=False)
    for r in df.itertuples():
        print(f"    dev h{r.h} {r.family}: {r.m17_new:.5f} против {r.m17_base:.5f}, Δ {r.delta_pct:.2f} %, p {r.p1:.2e}; доля строк гэпа ({r.gap_rows_pct:.2f} % строк) в М17: база {100 * r.share_gap_rows_B0:.1f} %, K1 {100 * r.share_gap_rows_K1:.1f} %, LightGBM {100 * r.share_gap_rows_LGBM:.1f} %")
    return df


def model_frames(h: int, scope: str, name: str = "LGBM") -> tuple:
    """Сильнейшая точная LightGBM: зёрна lb_s*, lnf_s* (файл X.LGBM)."""
    x = saved(h, f"X.{name}", scope)
    js = sorted(int(c[4:]) for c in x.columns if c.startswith("lb_s"))
    return x, [x[f"lb_s{j}"].to_numpy(float) for j in js], [x[f"lnf_s{j}"].to_numpy(float) for j in js]


def families(S: dict) -> pd.DataFrame:
    print("G5: семейства full и 2022–2025 своим кодом; E — «гибрид + K1» против «LightGBM + K1» (отделение K1)")
    rep = pd.read_csv(K1D / "K1_FULL.csv")
    rows = []
    for h in (1, 5, 22):
        u = S[(h, "full")]
        key, y = u["key"], u["key"]["y"].to_numpy(float)
        x, lb, lk = model_frames(h, "full")
        ok(bool((x[["date", "ticker"]].values == key[["date", "ticker"]].values).all()) and bitwise(x["g2"], u["g2s"]), f"h{h} full: ключ и g² справочного LightGBM = K1")
        ok(all(bitwise(V.layer(a, u["g2s"]), b) for a, b in zip(lb, lk)), f"h{h} full: LightGBM + K1 = слой над каждым зерном побитно ({len(lb)} зёрен)")
        q = {"B0": V.qlike(y, np.exp(key["lb0"].to_numpy(float))), "K1": V.qlike(y, np.exp(u["lnf"])),
             "M": np.mean([V.qlike(y, np.exp(a)) for a in lb], axis=0), "MK": np.mean([V.qlike(y, np.exp(a)) for a in lk], axis=0)}
        gap = u["g2"] > 0
        for fam, (a, b) in {"A": ("K1", "B0"), "B": ("B0", "M"), "C": ("K1", "M"), "D": ("MK", "M"), "E": ("K1", "MK")}.items():
            for w, yrs in (("full", FULL_Y), ("2022-2025", PART_Y)):
                D = V.d_series(key, q[b], q[a], yrs)
                d = V.dm(D, h)
                ma, mb = V.m17(key, q[a], yrs), V.m17(key, q[b], yrs)
                pb = V.block_boot_p(D, d["lag"], B=9999)
                # без строк t⁺ = гэп (диагностика: там, где K1 не действует)
                kk = key[~gap].reset_index(drop=True)
                mna, mnb = V.m17(kk, q[a][~gap], yrs), V.m17(kk, q[b][~gap], yrs)
                rows.append(dict(family=fam, h=h, window=w, T=d["T"], m17_new=ma, m17_base=mb, delta_pct=100 * (1 - ma / mb), p1=d["p"], p_boot_own=pb,
                                 delta_nogap_pct=100 * (1 - mna / mnb), share_gap_rows_pct=100 * float(gap[np.isin(key["date"].dt.year, list(yrs))].mean())))
    df = pd.DataFrame(rows)
    for fam in "ABCDE":
        for w in ("full", "2022-2025"):
            ix = df.index[(df["family"] == fam) & (df["window"] == w)]
            df.loc[ix, "p_holm"] = V.holm(df.loc[ix, "p1"].tolist(), 3)
            df.loc[ix, "p_boot_holm"] = V.holm(df.loc[ix, "p_boot_own"].tolist(), 3)
    df.to_csv(OUT / "core_families.csv", index=False)
    for r in df.itertuples():
        if r.family == "E":
            print(f"    E h{r.h} {r.window}: гибрид+K1 {r.m17_new:.5f} против LightGBM+K1 {r.m17_base:.5f}: Δ {r.delta_pct:.2f} %, p {r.p1:.2e}, p Холма {r.p_holm:.2e}, бутстрап {r.p_boot_own:.1e}; без строк гэпа Δ {r.delta_nogap_pct:.2f} %")
            continue
        R = rep[(rep["family"] == r.family) & (rep["h"] == r.h) & (rep["window"] == r.window)].iloc[0]
        same = abs(r.m17_new - R["m17_new"]) < 1e-9 and abs(r.m17_base - R["m17_base"]) < 1e-9 and abs(r.p1 / R["p1"] - 1) < 1e-6 and abs(r.p_holm / R["p_holm"] - 1) < 1e-6 and r.T == R["T"]
        ok(same, f"{r.family} h{r.h} {r.window}: М17 {r.m17_new:.5f} / {r.m17_base:.5f}, Δ {r.delta_pct:.2f} %, p {r.p1:.2e} (Холм {r.p_holm:.2e}) = K1_FULL.csv; бутстрап свой {r.p_boot_own:.1e} / автора {R['p_boot']:.1e}")
    return df


def main() -> int:
    OUT.mkdir(exist_ok=True)
    E = g2_events()
    S = series_check(E)
    print("G4: М17, R1, DM dev")
    m17_r1(S, E)
    dev_refs(S)
    dev_e(S)
    families(S)
    print("G2 OK" if not [f for f in FAILS if "PIT" in f or "событ" in f or "VTBR" in f or "агрег" in f] else "G2 FAIL")
    print("G3 OK" if not [f for f in FAILS if "g²" in f or "ln F" in f or "вложение" in f or "lb0" in f or "ключ" in f] else "G3 FAIL")
    print("G4 OK" if not [f for f in FAILS if "dev:" in f or "= K1_FULL" in f] else "G4 FAIL")
    print("G5 OK" if not [f for f in FAILS if "LightGBM" in f] else "G5 FAIL")
    print(f"провалов: {len(FAILS)}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
