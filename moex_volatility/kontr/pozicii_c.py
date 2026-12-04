"""Общий контекст бумаги и позиции подхода C (S1, S2, дневной ТФ) кодом коммита c22a4b367.

Вызовы — как в `process_ticker_v4`: прогноз σ привязывается к бару `searchsorted(side="right") − 1`
(последняя строка прогноза с датой <= даты бара; нет строки — молча переносится последняя), подход A —
`approach_a_v4`, затем `approach_c_v4(sid, "daily", dates, a_results, sigma_dict, False, log_ret, n)`.
Параметров стратегий здесь нет: сетки живут в `v4_c22a/`.
"""
import sys

import numpy as np
import pandas as pd

from . import dannye, pozicii_a

COLS = ["date", "ticker", "strategy", "year", "position", "daily_gross_return"]


def sigma_na_bary(prog_bumagi, dates):
    """σ по горизонтам на бары: последняя строка прогноза с датой <= даты бара; до первой строки — NaN."""
    vp = prog_bumagi.sort_values("date")
    vd = pd.to_datetime(vp["date"].values)
    idx = np.searchsorted(vd, pd.to_datetime(dates), side="right") - 1
    out = {}
    for h in ("h1", "h5", "h22"):
        arr = np.full(len(dates), np.nan)
        ok = idx >= 0
        arr[ok] = vp[f"sigma_{h}"].values[idx[ok]]
        out[h] = arr
    return out


def kontekst_bumagi(ticker, ceny, prog):
    """Массивы бумаги, σ на барах и подход A (S1, S2) — один раз на бумагу для B, C, D."""
    swf, v4 = pozicii_a.zagruzit_kod()
    tdf = ceny[ceny["ticker"] == ticker].sort_values("date").reset_index(drop=True)
    c = {k: tdf[k].values.astype(np.float64) for k in ("close", "high", "low", "open", "volume")}
    dates = pd.to_datetime(tdf["date"].values)
    n = len(tdf)
    lr = np.zeros(n)
    lr[:-1] = np.log(c["close"][1:] / np.maximum(c["close"][:-1], 1e-12))
    ind = swf.compute_base(c["close"], c["high"], c["low"], c["open"], c["volume"], False)
    sma = swf.precompute_sma_cache(c["close"], sorted(set(swf.SIGNAL_GRIDS["S1"]["ma_window"]
                                                         + swf.SIGNAL_GRIDS["S2"]["bb_window"])))
    ctx = {"ticker": ticker, "n": n, "dates": dates, "lr": lr, "ind": ind, "sma": sma, **c,
           "sigma": sigma_na_bary(prog[prog["ticker"] == ticker], dates), "A": {}}
    for sid, sname in pozicii_a.STRATEGII:
        ctx["A"][sid] = v4.approach_a_v4(sid, "daily", c["close"], c["high"], c["low"], c["volume"], c["open"],
                                         ind, sma, {}, {}, {}, {}, None, dates, False, lr)
    return ctx


def stroki(res, ctx, sname):
    """Строки позиций по годам теста (формат wf_positions_*: позиция до 6 знаков, доходность до 8)."""
    swf, _ = pozicii_a.zagruzit_kod()
    rows = []
    for year in dannye.GODA:
        pos = res.get(year)
        if pos is None:
            continue
        ys = swf._year_bounds(ctx["dates"], year)[0]
        ye = swf._year_bounds(ctx["dates"], year + 1)[0]
        for bar in range(ys, ye):
            rows.append((ctx["dates"][bar], ctx["ticker"], sname, year,
                         round(float(pos[bar]), 6), round(float(pos[bar] * ctx["lr"][bar]), 8)))
    return rows


def vybor_gorizonta(params, ctx, sname, podhod):
    """Строки выбранных горизонтов (как в v4_horizon_selections.csv); нет горизонта (fallback) — пусто."""
    return [{"strategy": sname, "approach": podhod, "ticker": ctx["ticker"], "test_year": y,
             "horizon": (p or {}).get("horizon", "")} for y, p in sorted(params.items())]


KOD_V41 = pozicii_a.KOD.parent / "v41_c22a"


def zagruzit_v41():
    """Код V4.1 (коммит c22a4b367): C для S1, S2 в файле позиций взят из него (`approach_c_v41`), не из V4:
    V4 даёт строгие ограничения отбора (экспозиция >= 5 %, сделок >= 10 в год) и почти всегда откат к A."""
    pozicii_a.zagruzit_kod()
    if str(KOD_V41) not in sys.path:
        sys.path.insert(0, str(KOD_V41))
    import strategies_walkforward_v4_1 as v41
    return v41


def a_tolko_testovogo_goda(a_res, ctx):
    """Позиции A, обнулённые вне своего тестового года. V4.1 читает A из сохранённого файла позиций
    (`_load_v4_positions`: в массиве года — только строки этого года), поэтому валидация C идёт по нулям,
    а не по внутривыборочным позициям A; V4 (`process_ticker_v4`) передаёт массивы целиком."""
    swf, _ = pozicii_a.zagruzit_kod()
    out = {}
    for year, pos in a_res.items():
        ys = swf._year_bounds(ctx["dates"], year)[0]
        ye = swf._year_bounds(ctx["dates"], year + 1)[0]
        arr = np.zeros(ctx["n"])
        arr[ys:ye] = np.round(pos[ys:ye], 6)
        out[year] = arr
    return out


def pozicii_c(ctx, vetka="v41", a_polnyj=False):
    """C для S1, S2: (кадр позиций, выбранные горизонты).

    vetka: "v41" (даёт эталон позиций) или "v4" (справочно). a_polnyj=True — передать массивы A целиком (как в
    `process_ticker_v4`); для эталона нужен False (A только в своём тестовом году, как читает V4.1)."""
    _, v4 = pozicii_a.zagruzit_kod()
    funkciya = zagruzit_v41().approach_c_v41 if vetka == "v41" else v4.approach_c_v4
    rows, vybor = [], []
    for sid, sname in pozicii_a.STRATEGII:
        a_res = ctx["A"][sid][0] if a_polnyj else a_tolko_testovogo_goda(ctx["A"][sid][0], ctx)
        res, params, _ = funkciya(sid, "daily", ctx["dates"], a_res, ctx["sigma"], False, ctx["lr"], ctx["n"])
        rows += stroki(res, ctx, sname)
        vybor += vybor_gorizonta(params, ctx, v4.STRATEGY_NAMES[sid], "C")
    return pd.DataFrame(rows, columns=COLS), pd.DataFrame(vybor)


# ── диагностика: какой вариант запуска C объясняет таблицу горизонтов v4_horizon_selections.csv ──
_G = {}


def _gorizonty_bumagi(tk):
    ctx = kontekst_bumagi(tk, _G["ceny"], _G["prog"])
    r = {"god": pozicii_c(ctx)[1], "polnyj": pozicii_c(ctx, a_polnyj=True)[1],
         "v4_polnyj": pozicii_c(ctx, vetka="v4", a_polnyj=True)[1]}
    return {k: v.assign(variant=k) for k, v in r.items()}


def diagnostika_gorizontov(processy=6):
    """python3 -m moex_volatility.kontr.pozicii_c — совпадение горизонтов C с таблицей по трём вариантам запуска."""
    import multiprocessing as mp
    from . import pereschet_vyvod as V, prognozy
    _G["ceny"] = dannye.zagruzit_ceny()
    _G["prog"], _ = prognozy.chitat(dannye.DATA / "data" / "vpred_aligned.parquet", pozicii_a.spisok_bumag())
    with mp.get_context("fork").Pool(min(int(processy), 8)) as pool:
        chasti = pool.map(_gorizonty_bumagi, pozicii_a.spisok_bumag())
    for k in ("god", "polnyj", "v4_polnyj"):
        g = V.sverka_gorizontov(pd.concat([c[k] for c in chasti]))
        print(f"C, вариант {k}: сравнимо {int(g['sravnimo'].sum())}, совпало {int(g['sovpalo'].sum())}")


if __name__ == "__main__":
    diagnostika_gorizontov()
