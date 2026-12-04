"""L7: подход A (S5, S6), четыре справочных варианта отбора параметров. Исходный код — legacy_c22a4b3/, без правок.

Подмены только в памяти (на время вызова), каждая — к строке исходного кода:
  1. Окно отбора года Y «до 1 января Y» (V1, V3): вместо A_TEST_YEARS=[Y] вызывается A_TEST_YEARS=[Y-1].
     V41:206 `for test_year in A_TEST_YEARS`, V41:207 `_, train_end = _year_bounds(dates, test_year)` —
     у года Y-1 это 1 января Y; V41:211-212 `train_mask[WARMUP:train_end]` — отбор по данным строго до 1 января Y.
     Позиции берутся на датах года Y из ансамбля года Y-1: V41:355-366 `_run_s5_bt(..., test_end)` прогоняет
     тестовый ход с начала ряда (WARMUP) до test_end = 1 января Y+1 — непрерывно, ничего не обнуляется.
  2. Комиссия отбора 0,05 % (V2, V3): v41.COMM_DAILY (V41:183, 404 `commission = ... COMM_DAILY`), для хвоста 2026 —
     v4.COMM_DAILY (V4:475). Исходное значение — V4:115 `COMM_DAILY = 0.0040`.
  3. Хвост 2026: как в l3_dvizhok._pozicii_2026 (V4 с годом 2025, v4.A_TEST_YEARS=[2025]), только подход A.
     Параметры хвоста выбраны по данным до 1 января 2026, поэтому V1 = V0 и V3 = V2 (один счёт на пару).
"""
import contextlib

import l3_dvizhok as dv

v41, v4, np, pd = dv.v41, dv.v4, dv.np, dv.pd

COMM_ISHODNAYA = 0.0040  # V4:115
COMM_SNIZHENNAYA = 0.0005
# вариант: (сдвиг окна отбора в годах, комиссия отбора)
VARIANTY = {"V0": (0, COMM_ISHODNAYA), "V1": (1, COMM_ISHODNAYA),
            "V2": (0, COMM_SNIZHENNAYA), "V3": (1, COMM_SNIZHENNAYA)}
GODA = [2022, 2023, 2024, 2025]
STRAT = (("S5", "S5_PivotPoints"), ("S6", "S6_VWAP"))
KOLONKI_PARAM = ["variant", "strategy", "ticker", "test_year", "parametry_json", "status"]


def god_otbora(god, sdvig):
    """Год, который подставляется в A_TEST_YEARS: окно отбора заканчивается 1 января (год + 1 - сдвиг)."""
    return god - sdvig


@contextlib.contextmanager
def podmena(years, komissiya):
    """Подмена A_TEST_YEARS и COMM_DAILY на время вызова (V41:206, 183, 404)."""
    saved = (v41.A_TEST_YEARS, v41.COMM_DAILY)
    v41.A_TEST_YEARS = list(years)
    v41.COMM_DAILY = komissiya
    try:
        yield
    finally:
        v41.A_TEST_YEARS, v41.COMM_DAILY = saved


def podgotovka(ticker, daily_df):
    """Массивы, индикаторы и кэши бумаги — как в l3_dvizhok.pozicii_tikera (V41:1145-1200)."""
    tdf = daily_df[daily_df["ticker"] == ticker].sort_values("date").reset_index(drop=True)
    close = tdf["close"].values.astype(np.float64)
    high = tdf["high"].values.astype(np.float64)
    low = tdf["low"].values.astype(np.float64)
    open_arr = tdf["open"].values.astype(np.float64)
    volume = tdf["volume"].values.astype(np.float64)
    dates = pd.to_datetime(tdf["date"].values)
    n = len(close)
    log_ret = np.zeros(n)
    log_ret[:-1] = np.log(close[1:] / np.maximum(close[:-1], 1e-12))
    ind = dv.compute_base(close, high, low, open_arr, volume, False)
    pc = v41.prepare_pivot_cache(daily_df, ticker, dates, False, tdf)
    vc, sv, db = v41.prepare_vwap_cache_ext(close, high, low, volume, False, tdf, daily_df, ticker)
    return dict(close=close, high=high, low=low, open_arr=open_arr, volume=volume, ind=ind, dates=dates,
                n=n, log_ret=log_ret, pc=pc, vc=vc, sv=sv, db=db)


def zapusk_A(sid, d, years, komissiya):
    """Одна выборка параметров A по годам `years` (подход A V41, как в l3_dvizhok.pozicii_tikera)."""
    a = (dv.TF, d["close"], d["high"], d["low"], d["open_arr"], d["volume"], d["ind"], d["dates"], False,
         d["log_ret"])
    with podmena(years, komissiya):
        if sid == "S5":
            res, par, _, _ = v41.approach_a_s5_v41(*a, d["pc"])
        else:
            res, par, _, _ = v41.approach_a_s6_v41(*a, d["vc"], d["sv"], d["db"])
    return res, par


def zapusk_hvosta_2026(sid, d, komissiya):
    """Хвост 2026 подходом A V4 с годом 2025 (l3_dvizhok._pozicii_2026, V4:A_TEST_YEARS=[2025])."""
    close, high, low, volume = d["close"], d["high"], d["low"], d["volume"]
    sg = dv.SIGNAL_GRIDS
    sma = dv.precompute_sma_cache(close, sorted(set(sg["S1"].get("ma_window", []) + sg["S2"].get("bb_window", []))))
    dc = dv.precompute_donchian_cache(high, low, sg["S3"].get("dc_window", []))
    st = dv.precompute_supertrend_cache(high, low, close, sg["S4"].get("atr_period", []),
                                        sg["S4"].get("multiplier", []))
    vc = dv.precompute_vwap_cache(close, high, low, volume, sg["S6"].get("vwap_window", []))
    P, S1, R1 = dv.calc_pivot_daily(high, low, close, "classic")
    saved = (v4.A_TEST_YEARS, v4.COMM_DAILY)
    v4.A_TEST_YEARS, v4.COMM_DAILY = [2025], komissiya
    try:
        res, par, _, _ = v4.approach_a_v4(sid, dv.TF, close, high, low, volume, d["open_arr"], d["ind"], sma, dc,
                                          st, vc, {"classic": (P, S1, R1)}, None, d["dates"], False, d["log_ret"])
    finally:
        v4.A_TEST_YEARS, v4.COMM_DAILY = saved
    return res, par


def _sobrat(rows, variant, sname, ticker, god, arr, d):
    tmp = []
    v41._collect_positions(tmp, {god: arr}, sname, dv.TF, ticker, "A", [god], d["dates"], d["log_ret"], d["n"])
    rows += [(variant, sname, ticker, god, r[0], r[6], r[7]) for r in tmp]


def pozicii_tikera_A(ticker, daily_df, varianty=None, hvost=True):
    """(строки позиций, строки параметров) по бумаге для вариантов `varianty` (по умолчанию все четыре)."""
    varianty = VARIANTY if varianty is None else varianty
    d = podgotovka(ticker, daily_df)
    rows, prm = [], []
    for v, (sdvig, komissiya) in varianty.items():
        for sid, sname in STRAT:
            res, par = zapusk_A(sid, d, [god_otbora(g, sdvig) for g in GODA], komissiya)
            for g in GODA:
                src = god_otbora(g, sdvig)
                if src not in res:  # код отбора пропустил год: train_end <= WARMUP или >= n (V41:208-209)
                    prm.append((v, sname, ticker, g, "", "net_vybora"))
                    continue
                _sobrat(rows, v, sname, ticker, g, res[src], d)
                prm.append((v, sname, ticker, g, dv._jsonable(par[src]), "ok"))
    if hvost:
        for komissiya in sorted({k for _, k in varianty.values()}):
            for sid, sname in STRAT:
                res, par = zapusk_hvosta_2026(sid, d, komissiya)
                for v in [v for v, (_, k) in varianty.items() if k == komissiya]:
                    _sobrat(rows, v, sname, ticker, 2026, res[2025], d)
                    prm.append((v, sname, ticker, 2026, dv._jsonable(par[2025]), "ok"))
    return rows, prm
