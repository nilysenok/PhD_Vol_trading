"""П5, к G12: фраза отчёта владельцу (ITOG2/OTCHET_BLOK11.md, строка 69) «окна 3 и 4 года на h1 выше на 57–73 % из-за одного дня (LKOH, 09.01.2026)» — по рядам пакета
якоря 2026 (без пересчёта): вклад одной строки в М17 января–февраля 2026. Запуск из корня копии: python3 tmp/harj_proverka5/lkoh.py"""
import numpy as np
import pandas as pd

SER = "data/regen/gl3v/HARJ/OKNO2"
LIMIT = pd.Timestamp("2026-02-03")


def m17(d):
    d = d[d["rv"] > 0]
    r = d["rv"] / d["f"]
    return float((r - np.log(r) - 1).groupby(d["ticker"]).mean().mean())


base = pd.read_parquet(f"{SER}/O2.W62.h1.y2026.parquet")
assert pd.to_datetime(base["tp"]).max() <= LIMIT
for w in ("O2.W36", "O2.W48"):
    d = pd.read_parquet(f"{SER}/{w}.h1.y2026.parquet")
    assert pd.to_datetime(d["tp"]).max() <= LIMIT and pd.to_datetime(d["date"]).max() <= LIMIT
    r = d["rv"] / d["f"]
    q = (r - np.log(r) - 1).where(d["rv"] > 0)
    i = q.idxmax()
    one = (d["ticker"] == "LKOH") & (pd.to_datetime(d["date"]) == pd.Timestamp("2026-01-09"))
    full, wo = m17(d), m17(d[~one])
    print(f"{w}: М17 янв–фев 2026 {full:.4f} ({100 * (full / m17(base) - 1):+.1f} % к базовой {m17(base):.4f}); наибольшая потеря — {d.loc[i, 'ticker']} {pd.Timestamp(d.loc[i, 'date']).date()} ({q[i]:.1f}, замена фильтром: {bool(d.loc[i, 'repl'])});"
          f" без строки LKOH 09.01.2026 — {wo:.4f} ({100 * (wo / m17(base[~((base['ticker'] == 'LKOH') & (pd.to_datetime(base['date']) == pd.Timestamp('2026-01-09')))]) - 1):+.1f} % к базовой без той же строки)")
