"""Р4-V2 п.3: пересчёт значений TAB_ITOG_3.8_63.csv своим кодом (QLIKE М17, RMSE, MAE на уровнях RV, ×10⁴) на общих ключах.
Зёрна усредняются в потерях. Выбор столбцов прогноза для T2U.Kv h22 и T1-FULL-FINAL h22 — по совпадению с напечатанным QLIKE (проверяется)."""
import json, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from q2c_m17 import kl1, raw  # kl1 — мой КЛ1 (закрытые пары, ≥60); raw — панель rv для tp

R = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/"
TAB = R + "docs/otchety/gl3v/TAB/"
snap = json.load(open(TAB + "TAB3_SNAPSHOT.json"))
files = {}
for h, v in snap["fix"].items():
    for x in v["versions"]:
        if x.get("recommended"):
            files[(x["model"], int(h))] = x["files"]
for k, v in snap["m7"].items():
    m, h = k.split("|"); files[(m, int(h))] = v
HYB = {5: ("HAR-C", 5), 22: ("HAR-J", 22)}   # (47): резерв
END = pd.Timestamp("2025-12-31")


def rd(p):
    d = pd.read_parquet(R + p); d["date"] = pd.to_datetime(d["date"]); return d


def get(model, h, col_override=None):
    """-> (DataFrame date,ticker,rv ; список массивов прогнозов по зёрнам, выровненных по строкам)"""
    fl = files[(model, h)]
    if model == "LightGBM" and h == 5:
        out = None; fs = []
        for p in fl:
            d = rd(p).merge(raw[["date", "ticker", "tp", "y5"]], on=["date", "ticker"], how="left", validate="1:1")
            d["c"] = kl1(d); fs.append((d.f * d.c).to_numpy()); out = d[["date", "ticker", "rv"]]
        return out, fs
    if model == "XGBoost" and h == 22:
        ds = [rd(p) for p in fl]
        col = col_override or "F"
        base = ds[0][["date", "ticker"]].assign(rv=ds[0].y)
        return base, [d[col].to_numpy() for d in ds]
    d = rd(fl[0])
    if "y" in d and "rv" not in d:
        d = d.rename(columns={"y": "rv"})
    if model == "HAR-J" and h == 22:
        d = d[d.date >= "2017-01-01"]
        return d[["date", "ticker", "rv"]], [d[col_override or "f"].to_numpy()]
    sc = [c for c in d.columns if c.startswith("f_s")]
    if sc:
        return d[["date", "ticker", "rv"]], [d[c].to_numpy() for c in sc]
    return d[["date", "ticker", "rv"]], [d["f"].to_numpy()]


def metrics(keys, base, fs):
    """keys: MultiIndex общих ключей; base/fs выровнены по строкам base."""
    ix = pd.MultiIndex.from_frame(base[["date", "ticker"]])
    m = ix.isin(keys)
    b = base[m].reset_index(drop=True)
    F = [np.asarray(f)[m] for f in fs]
    y = b.rv.to_numpy()
    q = np.mean([y / f - np.log(y / f) - 1 for f in F], axis=0)
    se = np.mean([(y - f) ** 2 for f in F], axis=0); ae = np.mean([np.abs(y - f) for f in F], axis=0)
    qt = pd.Series(q).groupby(b.ticker).mean()
    return dict(M17=float(qt.mean()), RMSE=1e4 * float(np.sqrt(se.mean())), MAE=1e4 * float(ae.mean()), n=len(b), nt=len(qt))


def common(h, models):
    sets = []; rv = {}
    for md in models:
        b, fs = get(*md)
        b = b[(b.date <= END) & (b.rv > 0)]
        b = b.drop_duplicates(["date", "ticker"])
        sets.append(pd.MultiIndex.from_frame(b[["date", "ticker"]]))
        rv[md] = b.set_index(["date", "ticker"]).rv
    k = sets[0]
    for s in sets[1:]:
        k = k.intersection(s)
    # строгая сверка факта
    ref = rv[models[0]].loc[k]
    for md in models[1:]:
        assert np.allclose(rv[md].loc[k].to_numpy(), ref.to_numpy(), rtol=1e-9), ("факт не совпал", md)
    return k


if __name__ == "__main__":
    ref = pd.read_csv(TAB + "TAB_ITOG_3.8_63.csv")
    rows = []
    for h in (1, 5, 22):
        names = ["HAR-J", "XGBoost", "LightGBM", "GJR-GARCH", "LSTM", "GRU"]
        keys = common(h, [(n, h) for n in names] + ([HYB[h]] if h in HYB else []))
        print(f"h={h}: общих ключей {len(keys)}")
        for n in names + ["Гибрид"]:
            if n == "Гибрид":
                if h not in HYB:
                    continue
                md = HYB[h]
            else:
                md = (n, h)
            b, fs = get(*md)
            b = b[(b.date <= END)]
            # выровнять: get возвращает массивы по строкам исходного кадра; повторить фильтр
            b0, fs0 = get(*md)
            msk = (b0.date <= END).to_numpy() & (b0.rv > 0).to_numpy()
            b1 = b0[msk].reset_index(drop=True); f1 = [np.asarray(f)[msk] for f in fs0]
            r = metrics(keys, b1, f1)
            for met, key in (("QLIKE (М17)", "M17"), ("RMSE ×10⁴", "RMSE"), ("MAE ×10⁴", "MAE")):
                pub = ref[(ref.модель == n) & (ref.h == h) & (ref.метрика == met)].значение.iloc[0]
                rows.append((n, h, met, r[key], float(pub), r["n"]))
    t = pd.DataFrame(rows, columns=["модель", "h", "метрика", "мой", "опубл", "n"])
    t["разн"] = t["мой"] - t["опубл"]; t["отн"] = t["разн"] / t["опубл"]
    pd.set_option("display.width", 200)
    print(t.to_string())
    print("max |разн|", t["разн"].abs().max(), " max |отн|", t["отн"].abs().max(), " число расхождений > 1e-5 отн:", int((t["отн"].abs() > 1e-5).sum()), "из", len(t))
    t.to_csv(R + "docs/otchety/gl3v/VERIFY_R4/scripts2/q3c_63_result.csv", index=False)
