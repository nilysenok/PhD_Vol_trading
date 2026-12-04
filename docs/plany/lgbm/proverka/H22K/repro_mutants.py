"""G6 (часть 2): мутанты в МОЁМ коде — сдвиг чисел на dev. Тесты автора под мутантами — `mutplug_k.py` (см. VERIFY)."""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22K")
import h22k_own as K  # noqa: E402

C = K.C


def run(D, fb, g2):
    m = C.metrics(D, fb, K.layer(fb, g2))
    return int((g2 > 0).sum()), m["m17"], m["eff"], m["p"]


def main():
    S, D, days, cal, px = K.setup()
    fb = pd.read_parquet(K.LGB + "data/regen/gl3v_lgbm/h22c/MON_ALL.h22.dev.parquet").sort_values(["date", "ticker"])["f"].to_numpy()
    ev0, al = K.events(with_unfit=True)
    ev = K.with_gap(ev0, cal)
    sv = K.read_sverka()
    print("база ENS: строк, M17, эффект, p")
    print("  чисто          ", run(D, fb, K.g2_rows(D, None, ev, px)[0]))
    ann0 = pd.Series(pd.Timestamp("2000-01-01"), index=ev.index)
    print("  M1 без announce≤d", run(D, fb, K.g2_rows(D, None, ev, px, ann=ann0)[0]))
    # M1': объявление сдвинуто на +40 сессий (позже d у ближних строк) — условие обязано отсекать строки
    for k in (40,):
        i = np.searchsorted(cal, ev["announce_pit"].to_numpy("datetime64[ns]")) + k
        ann = pd.Series(pd.DatetimeIndex(cal[np.clip(i, 0, len(cal) - 1)]), index=ev.index)
        print(f"  объявление +{k} сессий, условие включено", run(D, fb, K.g2_rows(D, None, ev, px, ann=ann)[0]))
        print(f"  объявление +{k} сессий, M1 (без условия)  ", run(D, fb, K.g2_rows(D, None, ev, px, ann=ann0)[0]))
    for k in (-1, 1):
        e2 = ev.copy()
        i = np.searchsorted(cal, ev["gap"].to_numpy("datetime64[ns]")) + k
        e2["gap"] = pd.DatetimeIndex(cal[i])
        print(f"  M2 гэп {k:+d} сессия", run(D, fb, K.g2_rows(D, None, e2, px)[0]))
    d2 = [pd.to_numeric(sv.get((r.ticker, r.record_date.strftime("%Y-%m-%d")), {}).get("dps_rub_2"), errors="coerce") for r in ev.itertuples()]
    e3 = ev.copy()
    e3["dps_b"] = np.where(pd.isna(d2), ev["dps_b"], np.where(ev["ticker"] == "VTBR", 5000.0, 1.0) * np.array(d2, float))
    print("  M3 DPS из второго источника (dps_rub_2)", run(D, fb, K.g2_rows(D, None, e3, px)[0]), "макс отн. расхождение", float((np.abs(e3["dps_b"] - ev["dps_b"]) / ev["dps_b"]).max()))
    e3b = ev.copy()
    e3b["dps_b"] = ev["dps_b"] * 1.005
    print("  M3' DPS × 1,005", run(D, fb, K.g2_rows(D, None, e3b, px)[0]))
    e4 = K.with_gap(K.events(strict=False), cal)
    print("  M4 агрегаторы допущены (событий %d)" % len(e4), run(D, fb, K.g2_rows(D, None, e4, px)[0]))
    e5 = ev.copy()
    e5["dps_b"] = np.where(ev["ticker"] == "VTBR", ev["dps_b"] / 5000.0, ev["dps_b"])
    print("  M5 VTBR без ×5000", run(D, fb, K.g2_rows(D, None, e5, px)[0]))
    # цена d+1 вместо d
    px2 = px.copy()
    px2["date"] = px2.groupby("ticker")["date"].shift(1)
    px2 = px2.dropna(subset=["date"])
    print("  M6 P_d := закрытие предыдущей сессии (контроль: цена дня d−1)", run(D, fb, K.g2_rows(D, None, ev, px2)[0]))
    px3 = px.copy()
    px3["date"] = px3.groupby("ticker")["date"].shift(-1)
    px3 = px3.dropna(subset=["date"])
    print("  M7 P_d := закрытие d+1 (цена будущего)", run(D, fb, K.g2_rows(D, None, ev, px3)[0]))


if __name__ == "__main__":
    main()
