"""G3b: данные после 18:50 дня d внутри признака на d («вечерняя сессия»): (а) индексы — строки rv_moex, не пересчитанные срезом (n баров после среза < 10 либо источник 'patched'),
(б) собственные признаки features_all против среза 18:50 (features_pit_v3), (в) пропуски внешних и заполнение медианой ≤ 2017-12-31. Только dev."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prizn_lib as L  # noqa: E402

DERIV_CONTAM = ("", "ret1", "ret5", "ret22", "ma5", "ma22", "vol22")  # производные, которые в день d используют значение d (lag1 — нет: значение d−1 известно в d)


def indices() -> pd.DataFrame:
    cal, raw = L.calendar(), L.load_raw()
    cols = [f"close_{t}" for t in L.INDICES]
    M = L.matrix_ext(cols).reindex(cal)
    rv = L.read_dev(L.DISC / "dataset_final/02_external/rv_moex.parquet", "date").set_index(["ticker", "date"])
    iss = L.csv_dev(L.VNESH / "iss_RVI_history.csv", "tradedate").set_index("tradedate")
    rows = []
    for t in L.INDICES:
        b = raw["bars"][t]
        full = L.idx_daily(b).reindex(cal)
        for d in cal:
            mat = float(M.loc[d, f"close_{t}"])
            bb = b[b["date"] == d]
            cut = bb[bb["tod"] <= L.CLOSE_T]
            src = rv.loc[(t, d), "source"] if (t, d) in rv.index else "нет строки"
            c_cut = float(cut["close"].iloc[-1]) if len(cut) else np.nan
            c_all = float(bb["close"].iloc[-1]) if len(bb) else np.nan
            n_all, n_cut = len(bb), len(cut)
            if n_cut >= 10 and not np.isnan(full.loc[d, "close"]):
                continue  # пересчитано срезом 18:50 проекта — совпадение проверено T1
            if src == "filled":
                kind = "ffill (прошлое)"
            elif src == "patched":
                kind = "patched: ISS, весь день (вечер включён)"
            elif n_all > n_cut and abs(mat - c_all) <= 1e-9 * (1 + abs(mat)) and abs(mat - c_cut) > 1e-9 * (1 + abs(mat)):
                kind = "ВЕЧЕР в матрице (значение по всем барам дня)"
            elif abs(mat - c_cut) <= 1e-9 * (1 + abs(mat)) or n_all == n_cut:
                kind = "неполный день: все бары ≤ 18:50 (раньше закрытия)"
            else:
                kind = "прочее"
            ev = {"index": t, "date": d, "source": src, "n_all": n_all, "n_cut": n_cut, "mat_close": mat, "close_cut": c_cut, "close_all": c_all, "kind": kind}
            if t == "RVI" and d in iss.index:
                ev["iss_close_d"], ev["iss_low"], ev["iss_high"] = iss.loc[d, "close"], iss.loc[d, "low"], iss.loc[d, "high"]
            rows.append(ev)
    return pd.DataFrame(rows)


def own() -> pd.DataFrame:
    fc = L.feature_cols()[:23]
    a = L.read_dev(L.R / "moex_volatility/data/features/features_all.parquet", "date", ["date", "ticker"] + fc)
    p = L.read_dev(L.R / "data/regen/features_pit_v3.parquet", "date", ["date", "ticker"] + fc)
    m = a.merge(p, on=["date", "ticker"], suffixes=("_a", "_p"))
    out = []
    for c in fc:
        bad = ~np.isclose(m[c + "_a"], m[c + "_p"], rtol=1e-9, atol=1e-14, equal_nan=True)
        post = m["date"] >= "2020-06-22"
        out.append({"признак": c, "строк": len(m), "различий_всего": int(bad.sum()), "первая_дата_различия_с_2019": str(m.loc[bad & (m["date"] >= "2019-01-01"), "date"].min().date()),
                    "доля_различий_до_2020-06-22": round(float(bad[~post].mean()), 4), "доля_различий_с_2020-06-22": round(float(bad[post].mean()), 4),
                    "различий_2020-01…03": int((bad & (m["date"] >= "2020-01-01") & (m["date"] <= "2020-03-31")).sum())})
    return pd.DataFrame(out)


def nans() -> pd.DataFrame:
    cols = [c for c in L.feature_cols() if c not in L.OWN]
    pit = L.read_dev(L.R / "data/regen/features_pit_v3.parquet", "date", ["date", "ticker"] + cols)
    pit["y"] = pit["date"].dt.year
    rows = []
    for c in cols:
        n = pit[c].isna()
        if n.any():
            tr = pit.loc[pit["date"] <= "2017-12-31", c]
            rows.append({"признак": c, "пропусков_dev": int(n.sum()), "доля": round(float(n.mean()), 4), "последняя_дата_пропуска": str(pit.loc[n, "date"].max().date()),
                         "медиана_≤2017": float(tr.median()) if tr.notna().any() else 0.0, "пропусков_до_2017-12-31": int((n & (pit["date"] <= "2017-12-31")).sum())})
    return pd.DataFrame(rows)


def main() -> None:
    L.OUT.mkdir(parents=True, exist_ok=True)
    ix = indices()
    ix.to_csv(L.OUT / "VECHER_indeksy_daty.csv", index=False, encoding="utf-8")
    ix["год"] = ix["date"].dt.year
    s = ix.groupby(["index", "kind"]).agg(дат=("date", "size"), в_2020_Q1=("date", lambda x: int(((x >= "2020-01-01") & (x <= "2020-03-31")).sum()))).reset_index()
    s.to_csv(L.OUT / "VECHER_indeksy_svodka.csv", index=False, encoding="utf-8")
    print(s.to_string(index=False))
    rv = ix[(ix["index"] == "RVI") & ix["kind"].str.startswith("patched")]
    inr = ((rv["mat_close"] >= rv["iss_low"] - 1e-9) & (rv["mat_close"] <= rv["iss_high"] + 1e-9))
    print(f"RVI patched: {len(rv)} дат; значение в матрице вне диапазона [low, high] основной сессии ISS: {int((~inr).sum())} ({(~inr).mean():.1%})")
    o = own()
    o.to_csv(L.OUT / "VECHER_sobstvennye.csv", index=False, encoding="utf-8")
    print(o.to_string(index=False))
    n = nans()
    n.to_csv(L.OUT / "NAN_zapolnenie.csv", index=False, encoding="utf-8")
    print(f"внешних признаков с пропусками в dev: {len(n)}; макс. доля {n['доля'].max() if len(n) else 0}")
    print(n.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
