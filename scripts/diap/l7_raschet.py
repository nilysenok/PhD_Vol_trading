"""L7: расчёт позиций вариантов V0–V3 по 17 бумагам (параллельно по бумагам). Хэш этого файла входит в манифест позиций."""
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import l3_proverka as pr  # noqa: E402

POZ_KOLONKI = ["variant", "strategy", "ticker", "test_year", "date", "position", "daily_gross_return"]
SORT = ["variant", "strategy", "ticker", "test_year", "date"]
_G = {}


def proverit_daty(d, imya, kolonka="date"):
    """Строка после 03.02.2026 во входе — отказ (OtkazVhoda), не молчаливая обрезка."""
    dates = d[kolonka] if kolonka in d.columns else d.index
    if len(d) and pd.Timestamp(dates.max()) > pr.POSLEDNYAYA_DATA:
        raise pr.OtkazVhoda(f"{imya}: есть даты после {pr.POSLEDNYAYA_DATA.date()} "
                            f"(макс. {pd.Timestamp(dates.max()).date()}); отложенная выборка не открывается")
    return d


def chitat_ohlcv():
    return proverit_daty(pd.read_parquet(pr.OHLCV), "цены OHLCV")


def _init():
    import l7_varianty as L
    _G["L"] = L
    _G["daily"] = chitat_ohlcv()
    L.dv.warmup()


def _rabotnik(ticker):
    t0 = time.time()
    rows, prm = _G["L"].pozicii_tikera_A(ticker, _G["daily"])
    return ticker, rows, prm, time.time() - t0


def zhurnal(vyhod, text):
    print(text, flush=True)
    with open(vyhod / "progon.log", "a") as f:
        f.write(text + "\n")


def schitat(vyhod, processy):
    """Полный прогон: позиции и параметры всех вариантов → файлы в vyhod."""
    import l7_varianty as L
    chitat_ohlcv()  # отказ до запуска процессов
    vyhod.mkdir(parents=True, exist_ok=True)
    rows, prm, vremya = [], [], {}
    with mp.get_context("spawn").Pool(processy, _init) as pool:
        for ticker, r, p, dt in pool.imap_unordered(_rabotnik, L.dv.tickers()):
            rows += r
            prm += p
            vremya[ticker] = round(dt, 1)
            zhurnal(vyhod, f"  {ticker}: {dt:.0f} с")
    pos = pd.DataFrame(rows, columns=POZ_KOLONKI).sort_values(SORT).reset_index(drop=True)
    parametry = pd.DataFrame(prm, columns=L.KOLONKI_PARAM).sort_values(SORT[:4]).reset_index(drop=True)
    pos.to_parquet(vyhod / "pozicii_A_varianty.parquet", index=False)
    parametry.to_csv(vyhod / "parametry_A_varianty.csv", index=False)
    return pos, parametry, vremya
