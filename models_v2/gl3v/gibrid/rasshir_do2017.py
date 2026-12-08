"""Z04: `PANEL_R_PRED2017_h*` — прогнозы с датой до 2017 года (2015–2016). Ключ (ticker, date) — строки панели с 01.01.2015; цель и rv — из файла опоры LightGBM.

Честные по дате (оценка по парам с целью раньше якоря): `f_harj` (HAR-J K14, квартальные якоря с 01.10.2015, флаг `harj_rannij` = 1: лаг оценки 0–3 месяца вместо 12–24),
`f_xgb_opora_exp`, `f_st_exp` (опоры XGBoost, годовой якорь 2015 / 2016, форма exp(ŷ) — поправки s² для якорей до 2017 в файлах нет), `f_harc_syroj` (HAR-C h5, шаг 2016, ряд без КЛ1).
Не чистые, отдельными столбцами: `f_xgb_tree_val_nechisto` (прогноз деревьев версии на валидационном году 2016 из `ostatki`; итоговая модель якоря 2017 обучена и на этом году, форма exp(ŷ)),
`f_lgbm_blok_nechisto` (h1: прогноз блока остановки обучения LightGBM по 2016 году, среднее трёх зёрен; по этим строкам выбрано число деревьев).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import puti, rasshir_ryady as R, rasshir_sbor as B, rasshir_sostoyanie as S

LGB = puti.UP / "PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/nh"
STAGE = {1: "T28lxc62gv100", 5: "T28lxc62gv25", 22: "T28lxc62gv25"}
NECHISTO = ["f_xgb_tree_val_nechisto", "f_lgbm_blok_nechisto"]
CHISTYE = ["f_harj", "f_xgb_opora_exp", "f_st_exp", "f_harc_syroj"]
GRAN = pd.Timestamp("2017-01-01")


def kljuchi(h: int) -> pd.DataFrame:
    o = R.chitat(LGB / f"opora/OPORA_h{h}.parquet")
    o = o[(o["date"] >= "2015-01-01") & (o["date"] < GRAN)]
    p = o[["ticker", "date", "tp", "rv"]].copy()
    p["god"] = p["date"].dt.year
    p["f_harj"] = o["f"].to_numpy()
    p["harj_rannij"] = o["rannij"].to_numpy()
    return p.reset_index(drop=True)


def derevya_val(h: int, tickers) -> pd.DataFrame:
    """Валидационные прогнозы деревьев версии на 2016 год (якорь 2017): exp(ŷ)."""
    rows = [R.chitat(R.XB / f"ostatki/{STAGE[h]}/{t}_h{h}_2017.parquet")[["ticker", "date", "yhat"]] for t in tickers]
    d = pd.concat(rows)
    return d.assign(f=np.exp(d["yhat"].to_numpy(float)))[["ticker", "date", "f"]]


def lgbm_blok() -> pd.DataFrame:
    d = R.chitat(LGB / "h1/N.dev.parquet")
    d = d[(d["part"] == "tr_es") & (d["date"] < GRAN)]
    return d.groupby(["ticker", "date"], as_index=False)["f_es"].mean().rename(columns={"f_es": "f"})


def postroit(h: int, hist: pd.DataFrame) -> pd.DataFrame:
    p = kljuchi(h)
    t = p["ticker"].unique()
    for col, d in (("f_xgb_opora_exp", R.ryad("f_xgb_opora_exp", "full", h)), ("f_st_exp", R.opora_st(h, False)),
                   ("f_xgb_tree_val_nechisto", derevya_val(h, t)), ("f_lgbm_blok_nechisto", lgbm_blok() if h == 1 else None)):
        if d is None:
            p[col] = np.nan
        else:
            p = B.prisoedinit(p, d[d["date"] < GRAN], col)
    if h == 5:
        c = R.chitat(R.GL / "T1/T1-C3B-HARC-F_h5.parquet")
        p = B.prisoedinit(p, c[c["date"] < GRAN], "f_harc_syroj")
    else:
        p["f_harc_syroj"] = np.nan
    return B.svedeniya(p, hist).sort_values(["ticker", "date"]).reset_index(drop=True)


def fajl(h: int):
    return B.OUT / f"PANEL_R_PRED2017_h{h}.parquet"


def zapisat(hist: pd.DataFrame) -> list:
    B.OUT.mkdir(parents=True, exist_ok=True)
    out = []
    for h in puti.HORIZONTY:
        p = postroit(h, hist)
        p.to_parquet(fajl(h), index=False)
        out.append(("PRED2017", h, len(p), int(p["f_harj"].notna().sum()), puti.sha256(fajl(h))))
    return out
