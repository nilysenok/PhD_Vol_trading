"""К11-П п. 2: общие деревья своим кодом (xgboost) для якорей 2019, 2022, 2025 на каждый горизонт и сверка с ячейками версии (T28lxc62gv100 h1, T28lxc62gv25 h5/h22).
Вход: матрица признаков (matrica_234.parquet), ряд опоры - СВОЙ (k11_opora_svoya), параметры и число деревьев - из json ячеек версии (params, n_estimators), список входов - cols из json;
постоянные параметры - как в consts.FIXED (objective squarederror, hist, max_bin 256, gamma 0, seed 42, base_score 0, 1 поток).
Маски (окна карточки): обучение итога - цель t+ раньше 01.01.Y; обучение настройки - цель раньше 01.01.(Y-1); валидация - дата в году Y-1 с целью раньше 01.01.Y; прогноз - дата в году Y. Только строки с опорой.
Прогноз доли w: (1-w)*опора + w*деревья, на субботу/воскресенье даты прогноза - ровно опора.
Запуск: OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 docs/plany/xgb/proverki/k11/k11_p2_derevya.py"""
import json
import sys

import numpy as np
import pandas as pd
import xgboost as xgb

sys.dont_write_bytecode = True
sys.path.insert(0, "docs/plany/xgb/proverki/k11")
import k11_opora_svoya as S  # noqa: E402

MATRIX = "data/regen/gl3v/XGBTIK/matrica_234.parquet"
CELLS = "data/regen/gl3v/XGBTIK/cells"
TICKERS = ("AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR", "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR")
FIXED = {"objective": "reg:squarederror", "gamma": 0.0, "max_bin": 256, "tree_method": "hist", "seed": 42}
EPS = 1e-10
VERSION = {1: "T28lxc62gv100", 5: "T28lxc62gv25", 22: "T28lxc62gv25"}
SOURCE = "T12_28lxc62gvt"


def jan1(y: int) -> np.datetime64:
    return np.datetime64(pd.Timestamp(y, 1, 1))


def extras(df: pd.DataFrame) -> pd.DataFrame:
    """w0, m0 (среднее rv за 5 и 22 строки бумаги, min_periods=1, кончается днём t) и j0, j5.. (скачок и лаги в уровнях; пропуск остаётся пропуском)."""
    g = df.groupby("ticker", sort=False)
    out = pd.DataFrame({"w0": g["rv"].transform(lambda s: s.rolling(5, min_periods=1).mean()), "m0": g["rv"].transform(lambda s: s.rolling(22, min_periods=1).mean()),
                        "j0": df["jump"].to_numpy(float)}, index=df.index)
    for k in (5, 6, 8, 10, 12):
        out[f"j{k}"] = g["jump"].shift(k)
    return out


def meta_of(stage: str, t: str, h: int, y: int) -> dict:
    return json.load(open(f"{CELLS}/{stage}/{t}_h{h}_{y}.json"))


def setup(df_all: pd.DataFrame, op: pd.DataFrame, t: str, h: int, y: int) -> dict:
    d = df_all[df_all["ticker"] == t].reset_index(drop=True)
    d = d.merge(op[["ticker", "date", "opora"]], on=["ticker", "date"], how="left")
    rv = d[f"y{h}"].to_numpy(float)
    yln = np.log(rv + EPS)
    date, tp = d["date"].to_numpy("datetime64[ns]"), d[f"tp{h}"].to_numpy("datetime64[ns]")
    has = d["opora"].notna().to_numpy()
    tr = (tp < jan1(y - 1)) & has
    va = (date >= jan1(y - 1)) & (date < jan1(y)) & (tp < jan1(y)) & has
    fin = (tp < jan1(y)) & has
    te = (date >= jan1(y)) & (date < jan1(y + 1)) & has
    return dict(d=d, rv=rv, y=yln, tr=tr, va=va, fin=fin, te=te, bm=d["opora"].to_numpy(float), wk=pd.DatetimeIndex(date).weekday.to_numpy() >= 5)


def pool(cs: dict, which: str, cols: list):
    X = np.vstack([c["d"].loc[c[which], cols].to_numpy(dtype=np.float32) for c in cs.values()])
    y = np.concatenate([c["y"][c[which]] for c in cs.values()])
    b = np.concatenate([c["bm"][c[which]] for c in cs.values()])
    return xgb.DMatrix(X, label=y, base_margin=b, missing=np.nan)


def dm(c: dict, mask: np.ndarray, cols: list):
    return xgb.DMatrix(c["d"].loc[mask, cols].to_numpy(dtype=np.float32), base_margin=c["bm"][mask], missing=np.nan)


def var_ddof1(rv, y, yhat):
    ok = rv > 0
    return float(np.var((y - yhat)[ok], ddof=1))


def shrink(bm, tree, w, wk):
    return np.where(wk, bm, (1.0 - w) * bm + w * tree)


def check(h: int, y: int, full: pd.DataFrame, op: pd.DataFrame) -> dict:
    st = VERSION[h]
    m0 = meta_of(st, "SBER", h, y)
    cols, params, n, w = m0["cols"], m0["params"], int(m0["n_estimators"]), m0["w"]
    p = {**FIXED, **params, "max_depth": int(params["max_depth"]), "base_score": 0.0, "nthread": 1}
    cs = {t: setup(full, op, t, h, y) for t in TICKERS}
    assert all(meta_of(st, t, h, y)["cols"] == cols and meta_of(st, t, h, y)["params"] == params and meta_of(st, t, h, y)["n_estimators"] == n for t in TICKERS)
    mf = xgb.train(p, pool(cs, "fin", cols), num_boost_round=n)
    mv = xgb.train(p, pool(cs, "tr", cols), num_boost_round=n)
    out = {"n_pool_fin": int(sum(c["fin"].sum() for c in cs.values())), "n_pool_tr": int(sum(c["tr"].sum() for c in cs.values())), "w": w, "n": n}
    dmax, smax2, smax3, nrows, nbit, nwk = 0.0, 0.0, 0.0, 0, 0, 0
    dsrc = 0.0
    for t, c in cs.items():
        tree_te = mf.predict(dm(c, c["te"], cols), output_margin=True)
        tree_fin = mf.predict(dm(c, c["fin"], cols), output_margin=True)
        tree_va = mv.predict(dm(c, c["va"], cols), output_margin=True)
        yte = shrink(c["bm"][c["te"]], tree_te, w, c["wk"][c["te"]])
        yfin = shrink(c["bm"][c["fin"]], tree_fin, w, c["wk"][c["fin"]])
        yva = shrink(c["bm"][c["va"]], tree_va, w, c["wk"][c["va"]])
        s2tr, s2va = var_ddof1(c["rv"][c["fin"]], c["y"][c["fin"]], yfin), var_ddof1(c["rv"][c["va"]], c["y"][c["va"]], yva)
        ref = pd.read_parquet(f"{CELLS}/{st}/{t}_h{h}_{y}.parquet")
        mine = pd.DataFrame({"date": c["d"].loc[c["te"], "date"].to_numpy(), "yhat_m": yte})
        j = ref.merge(mine, on="date", how="outer", indicator=True)
        assert (j["_merge"] == "both").all(), f"{t}: наборы строк не совпали"
        dmax = max(dmax, float(np.max(np.abs(j["yhat"] - j["yhat_m"]))))
        nbit += int((j["yhat"].to_numpy() == j["yhat_m"].to_numpy()).sum())
        nrows += len(j)
        nwk += int(c["wk"][c["te"]].sum())
        smax2 = max(smax2, abs(ref["s2_tr"].iloc[0] - s2tr))
        smax3 = max(smax3, abs(ref["s2_val"].iloc[0] - s2va))
        src = pd.read_parquet(f"{CELLS}/{SOURCE}/{t}_h{h}_{y}.parquet") if h == 1 else None
        if src is not None:  # v100: ячейка версии = ячейка источника (деревья полностью), кроме выходных
            s = src.merge(mine, on="date")
            ok = ~pd.DatetimeIndex(s["date"]).weekday.isin([5, 6])
            dsrc = max(dsrc, float(np.max(np.abs(s.loc[ok, "yhat"] - s.loc[ok, "yhat_m"]))))
    out.update(rows=nrows, rows_weekend=nwk, max_abs_yhat=dmax, n_bitwise=nbit, max_abs_s2_tr=smax2, max_abs_s2_val=smax3, v100_vs_source_max_abs=dsrc)
    return out


if __name__ == "__main__":
    full = pd.read_parquet(MATRIX)
    full = pd.concat([full, extras(full)], axis=1)
    panel = S.load_panel()
    for h in (1, 5, 22):
        op = S.opora_lxc62g(panel, h, years=range(2014, 2026))
        op["opora"] = op["opora"]
        for y in (2019, 2022, 2025):
            r = check(h, y, full, op)
            print(f"h{h} якорь {y} {VERSION[h]}:", r, flush=True)
