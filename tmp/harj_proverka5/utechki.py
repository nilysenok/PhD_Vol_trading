"""П5, G10: утечки в счёте окон — по рядам пакета всех семи окон, без пересчёта прогнозов (считаются только числа обучающих пар).
(1) число пар `n_train` каждой (бумага, якорь, окно, h) в рядах пакета равно моему подсчёту пар при границе «дата < 01.01.(Y−1)», то есть до конца Y−2;
(2) чувствительность: при подложенной границе «дата < 01.01.Y» (обучение видит год Y−1) мой подсчёт отличается от пакета в каждой регрессии;
(3) наибольшая дата цели моего обучения раньше 01.01.Y; (4) тест 2019: дата и цель обучения не позже 31.12.2017 (файлы info.json) и моё число пар равно пакету.
Запуск из корня копии: python3 tmp/harj_proverka5/utechki.py"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "tmp/harj_proverka3")
import plib as L  # noqa: E402

SER = "data/regen/gl3v/HARJ/OKNO2"
LAM, LAGS = 0.625, (5, 6, 8, 10, 12)
WIN = {"O2.W12": 12, "O2.W18": 18, "O2.W24": 24, "O2.W36": 36, "O2.W48": 48, "O2.W62": 62, "O2.RAS": 2000}
panel = L.read_panel()
assert max(g["date"].max() for g in panel.values()) <= L.LIMIT
PT = {t: L.prep_ticker(panel[t], LAGS, LAM) for t in L.TICKERS}
bad, n_reg, n_mut_same, n_t = [], 0, 0, 0
for h in L.H:
    PR = {t: L.pairs(PT[t], h, LAM, LAGS) for t in L.TICKERS}
    for wid, okno in WIN.items():
        pk = pd.concat([pd.read_parquet(f"{SER}/{wid}.h{h}.{k}.parquet") for k in ("full", "y2026")], ignore_index=True)
        assert pd.to_datetime(pk["date"]).max() <= L.LIMIT and pd.to_datetime(pk["tp"]).max() <= L.LIMIT
        an = pk[["ticker", "step", "anchor", "n_train"]].drop_duplicates()
        assert len(an) == 17 * 10 and (an["anchor"].astype(str).str[:10] == an["step"].astype(str) + "-01-01").all(), (wid, h, len(an))
        assert (pd.to_datetime(pk["date"]).dt.year == pk["step"]).all()
        for t, Y, n in an[["ticker", "step", "n_train"]].itertuples(index=False):
            date, base, tp = PT[t]["date"], PR[t]["base"], PR[t]["tp"]
            m = base & (date < np.datetime64(f"{Y - 1}-01-01")) & (date >= L.month_start(Y - 1, 1, okno))
            mut = base & (date < np.datetime64(f"{Y}-01-01")) & (date >= L.month_start(Y, 1, okno))
            n_reg += 1
            if int(m.sum()) != int(n):
                bad.append(f"{wid} h{h} {t} {Y}: пар в пакете {n}, при обучении до конца Y−2 — {int(m.sum())}")
            if not (pd.Timestamp(date[m].max()) <= pd.Timestamp(Y - 2, 12, 31) and pd.Timestamp(tp[m].max()) < pd.Timestamp(Y, 1, 1)):
                bad.append(f"{wid} h{h} {t} {Y}: дата обучения {date[m].max()} или цель {tp[m].max()} за границей")
            n_mut_same += int(mut.sum()) == int(n)
        # тест 2019
        info = json.load(open(f"{SER}/{wid}.T2019_h{h}.info.json", encoding="utf-8"))
        if not (info["max_date"] <= "2017-12-31" and info["max_tp"] <= "2017-12-31" and info["min_date"] >= "2014-01-01"):
            bad.append(f"{wid} h{h} тест 2019: границы обучения {info}")
        tf = pd.read_parquet(f"{SER}/{wid}.T2019_h{h}.parquet")
        assert set(pd.to_datetime(tf["date"]).dt.year) == {2018, 2019}
        for t, n in tf[["ticker", "n_train"]].drop_duplicates().itertuples(index=False):
            date, base, tp = PT[t]["date"], PR[t]["base"], PR[t]["tp"]
            m = base & (date < np.datetime64("2018-01-01")) & (date >= L.month_start(2018, 1, okno)) & (date >= np.datetime64("2014-01-01")) & (tp <= np.datetime64("2017-12-31"))
            n_t += 1
            if int(m.sum()) != int(n):
                bad.append(f"{wid} h{h} {t} тест 2019: пар в пакете {n}, моих {int(m.sum())}")
print(f"регрессий full и якоря 2026 (7 окон × 3 h × 17 бумаг × 10 якорей): {n_reg}; число пар пакета = числу пар при обучении до конца Y−2, цель обучения раньше 01.01.Y: расхождений {len([x for x in bad if 'тест' not in x])}")
print(f"подложенная граница «обучение до конца Y−1»: число пар совпало бы с пакетом в {n_mut_same} из {n_reg} регрессий (проверка чувствительна, если здесь 0 или близко к 0)")
print(f"тест 2019: регрессий {n_t}; границы info.json не позже 31.12.2017 и число пар равно моему: расхождений {len([x for x in bad if 'тест' in x])}")
if bad:
    print(f"РАСХОЖДЕНИЯ ({len(bad)}):")
    for x in bad[:40]:
        print("  ", x)
    raise SystemExit(1)
print("G10 OK")
