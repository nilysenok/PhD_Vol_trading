"""Л9: подход A (S3, S4, daily) — выбранные параметры и справочные перезапуски.

Код диссертации — коммит c22a4b367; варианты — заплаты копии файла strategies_walkforward_v4.py
(moex_volatility не правится). Здесь: заплаты с проверкой, счёт A одной бумаги, сравнение параметров, метрики.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a_itog_lib as AI  # noqa: E402
import metriki_lib as ML  # noqa: E402
import perezapusk_lib as PL  # noqa: E402
import sharpe_pech_lib as SL  # noqa: E402

ROOT = PL.ROOT
COMMIT = "c22a4b367"
V4_REL = "moex_volatility/scripts/strategies_walkforward_v4.py"
OUT = ROOT / "docs" / "plany" / "trend" / "a_sprav"
DATA = PL.MV / "results" / "final" / "strategies" / "data"
YEARS = PL.YEARS
STRATS = ML.STRATS
TICKERS = ["AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR",
           "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR"]
_TOP10 = "        top10 = sorted(best_combos, key=lambda x: x[3], reverse=True)[:10]\n"
_REC = ("        CAPTURE.append(dict(year=test_year, reserve=_fb, train_end=int(train_end), "
        "top10=[(dict(sp), dict(rm), dict(ep), float(sh)) for sp, rm, ep, sh in top10]))  # Л9\n")
PATCHES = {
    "capture_decl": ("N_WORKERS = min(cpu_count(), 8)\n",
                     "N_WORKERS = min(cpu_count(), 8)\nCAPTURE = []  # Л9: запись выбранных параметров A, счёт не меняет\n"),
    "capture_pass": ("        if not passing:\n            passing = sorted(",
                     "        _fb = not passing  # Л9\n        if not passing:\n            passing = sorted("),
    "capture_top10": (_TOP10, _TOP10 + _REC),
    "train_before_Y": ("        _, train_end = _year_bounds(dates, test_year)\n",
                       "        train_end, _ = _year_bounds(dates, test_year)  # Л9: отбор только по данным до 1 января года Y\n"),
    "comm_005": ("COMM_DAILY  = 0.0040   # 0.40% per side\n", "COMM_DAILY  = 0.0005   # Л9: 0.05% при отборе\n"),
}
CAP = ("capture_decl", "capture_pass", "capture_top10")
VARIANTS = {"baza": CAP, "do_goda_Y": CAP + ("train_before_Y",), "kom_005": CAP + ("comm_005",),
            "do_goda_Y_kom_005": CAP + ("train_before_Y", "comm_005")}
COMM_SEL = {"baza": 0.0040, "do_goda_Y": 0.0040, "kom_005": 0.0005, "do_goda_Y_kom_005": 0.0005}


def source_at_commit():
    p = subprocess.run(["git", "show", f"{COMMIT}:{V4_REL}"], cwd=ROOT, capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(f"git show {COMMIT}: {p.stderr}")
    return p.stdout


def apply_patches(src, names):
    """Каждая заплата — ровно одно вхождение; иначе отказ."""
    for nm in names:
        old, new = PATCHES[nm]
        c = src.count(old)
        if c != 1:
            raise SystemExit(f"заплата {nm}: {c} вхождений вместо 1")
        src = src.replace(old, new)
    return src


def comm_value(src):
    return float(re.findall(r"^COMM_DAILY\s*=\s*([0-9.]+)", src, re.M)[-1])      # действует последнее присваивание


def verify_variant(src, variant):
    """Вариант назван применённым только если в тексте ровно его заплаты и комиссия отбора как заявлено."""
    for nm, (_, new) in PATCHES.items():
        if (new in src) != (nm in VARIANTS[variant]):
            raise SystemExit(f"вариант {variant}: заплата {nm} {'не применена' if nm in VARIANTS[variant] else 'лишняя'}")
    if comm_value(src) != COMM_SEL[variant]:
        raise SystemExit(f"вариант {variant}: комиссия отбора {comm_value(src)} вместо {COMM_SEL[variant]}")
    return src


def patched_source(variant):
    return verify_variant(apply_patches(source_at_commit(), VARIANTS[variant]), variant)


def make_diff(variant):
    a = source_at_commit()
    b = patched_source(variant)
    return "".join(difflib.unified_diff(a.splitlines(True), b.splitlines(True),
                                        fromfile=f"a/{V4_REL}@{COMMIT}", tofile=f"b/{V4_REL}[{variant}]"))


def scripts_dir(variant):
    """Копия scripts/ коммита во временном каталоге с заплатой файла v4."""
    d = Path(tempfile.mkdtemp(prefix=f"a_sprav_{variant}_"))
    p = subprocess.run(f"git archive {COMMIT} moex_volatility/scripts | tar -x -C {d}", shell=True,
                       cwd=ROOT, capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(f"git archive: {p.stderr}")
    s = d / "moex_volatility" / "scripts"
    (s / "strategies_walkforward_v4.py").write_text(patched_source(variant))
    return s


def load_daily():
    d = pd.read_parquet(DATA / "ohlcv_daily_full.parquet", filters=[("date", "<=", PL.CUTOFF)])
    d["date"] = pd.to_datetime(d["date"])
    return d


def run_a(swf, v4, daily, ticker, years=YEARS):
    """A (S3, S4) одной бумаги: позиции (формат daily_positions) и записи отбора. Логика — PL.run_ticker, без B, C, D."""
    tdf = daily[daily["ticker"] == ticker].sort_values("date").reset_index(drop=True)
    close, high, low, open_arr = (tdf[c].values.astype(np.float64) for c in ("close", "high", "low", "open"))
    volume = tdf["volume"].values.astype(np.float64)
    dates = pd.to_datetime(tdf["date"].values)
    n = len(close)
    log_ret = np.zeros(n)
    log_ret[:-1] = np.log(close[1:] / np.maximum(close[:-1], 1e-12))
    ind = swf.compute_base(close, high, low, open_arr, volume, False)
    sg = swf.SIGNAL_GRIDS
    sma = swf.precompute_sma_cache(close, sorted(set(sg["S1"].get("ma_window", []) + sg["S2"].get("bb_window", []))))
    dc = swf.precompute_donchian_cache(high, low, sg["S3"].get("dc_window", []))
    st = swf.precompute_supertrend_cache(high, low, close, sg["S4"].get("atr_period", []), sg["S4"].get("multiplier", []))
    vw = swf.precompute_vwap_cache(close, high, low, volume, sg["S6"].get("vwap_window", []))
    pivot = {"classic": swf.calc_pivot_daily(high, low, close, "classic")}
    v4.A_TEST_YEARS = list(years)
    ys26, rows, params = swf._year_bounds(dates, 2026)[0], [], []
    for sid in PL.STRATS:
        sname = swf.STRATEGY_NAMES[sid]
        v4.CAPTURE.clear()
        a, _, _, _ = v4.approach_a_v4(sid, "daily", close, high, low, volume, open_arr, ind, sma, dc, st, vw,
                                      pivot, None, dates, False, log_ret)
        for r in v4.CAPTURE:
            params.append((sname, ticker, r["year"], r["reserve"], str(dates[r["train_end"] - 1].date()), r["top10"]))
        for year in years:
            arr = a.get(year)
            if arr is not None:
                s, e = swf._year_bounds(dates, year)[0], swf._year_bounds(dates, year + 1)[0]
                rows.extend(PL._rows(dates, sname, ticker, "A", year, arr, log_ret, s, e))
        arr25 = a.get(2025)
        if arr25 is not None and ys26 < n:
            rows.extend(PL._rows(dates, sname, ticker, "A", 2026, arr25, log_ret, ys26, n))
    return rows, params


_G = {}


def _init(sd):
    _G["swf"], _G["v4"] = PL.load_modules(sd)
    _G["daily"] = load_daily()


def make_pool(variant, workers):
    """Пул из не более 2 процессов; в каждом — модули варианта (копия кода коммита с заплатой) и цены ≤ 2026-02-27."""
    import multiprocessing as mp
    if workers > 2:
        raise SystemExit("не более 2 процессов счёта")
    return mp.get_context("fork").Pool(workers, initializer=_init, initargs=(scripts_dir(variant),))


SP_COLS = ["dc_window", "atr_period", "multiplier"]
RM_COLS = ["initial_sl_mult", "trail_type", "trail_n", "trail_atr_mult", "breakeven_thresh", "cooldown_bars",
           "parabolic_step", "parabolic_max"]
EP_COLS = ["consec_entry", "min_hold", "cooldown_bars", "min_strength"]
PARAM_COLS = (["strategy", "ticker", "test_year", "rank", "criterion_train", "selection_pass", "train_last_date"]
              + ["sp_" + c for c in SP_COLS] + ["rm_" + c for c in RM_COLS] + ["ep_" + c for c in EP_COLS])


def params_frame(params):
    out = []
    for sname, ticker, year, reserve, last, top in params:
        for k, (sp, rm, ep, sh) in enumerate(top, 1):
            row = {"strategy": sname, "ticker": ticker, "test_year": year, "rank": k, "criterion_train": sh,
                   "selection_pass": "reserve" if reserve else "main", "train_last_date": last}
            for pre, d in (("sp_", sp), ("rm_", rm), ("ep_", ep)):
                row.update({pre + c: (np.nan if v is None else v) for c, v in d.items()})
            out.append(row)
    return pd.DataFrame(out).reindex(columns=PARAM_COLS)


def rec_key(top10):
    """Канонический вид набора параметров записи отбора (без критерия): список по рангу."""
    return [tuple(tuple(sorted(d.items(), key=lambda kv: kv[0])) for d in (sp, rm, ep)) for sp, rm, ep, _ in top10]


def compare_recs(base, other):
    """Записи отбора одного года: параметры (список по рангу), множество параметров, критерий."""
    kb, ko = rec_key(base), rec_key(other)
    return {"params_changed": kb != ko, "set_changed": sorted(map(repr, kb)) != sorted(map(repr, ko)),
            "criterion_changed": [t[3] for t in base] != [t[3] for t in other]}


def param_changes(base, var):
    """По (strategy, ticker, test_year) из params.csv: сменился ли набор из 10 параметров; сменился ли ранг 1."""
    cols = [c for c in PARAM_COLS if c.startswith(("sp_", "rm_", "ep_"))]
    key = ["strategy", "ticker", "test_year"]

    def sets(df):
        return {k: frozenset(map(tuple, g[cols].astype(str).values)) for k, g in df.groupby(key)}

    def top1(df):
        return {k: tuple(g.sort_values("rank")[cols].astype(str).values[0]) for k, g in df.groupby(key)}
    sb, sv, tb, tv = sets(base), sets(var), top1(base), top1(var)
    rows = [{"strategy": k[0], "ticker": k[1], "test_year": k[2], "set_changed": sb[k] != sv.get(k),
             "top1_changed": tb[k] != tv.get(k)} for k in sb]
    return pd.DataFrame(rows)


def pos_share_same(base, var):
    """Доля строк (strategy, ticker, date), где позиция варианта равна базе (2022–2025)."""
    k = ["strategy", "ticker", "date"]
    b = base[base["test_year"] <= 2025][k + ["position"]]
    v = var[var["test_year"] <= 2025][k + ["position"]]
    m = b.merge(v, on=k, how="outer", suffixes=("_b", "_v"), indicator=True)
    both = m[m["_merge"] == "both"]
    return float((both["position_b"] == both["position_v"]).mean()), int((m["_merge"] != "both").sum())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _excess(gross, pos, idx, kr):
    cal = np.r_[1.0, np.diff(idx.values).astype("timedelta64[D]").astype(float)]
    rf = kr.reindex(idx).ffill().bfill().to_numpy(float)
    return cal, rf


def metrics(pos, strat, kr, comm=ML.COMM):
    """ALL/EW по 17 бумагам, 2022–2025, A. Торговый Шарп — metriki_lib.sharpe_plain; избыточный — pech_excess_sharpe."""
    ser = ML.per_ticker(pos, strat, "A", pd.Timestamp("2025-12-31"))
    fr = ML.ew_frame(ser, comm)
    net = fr["net"].mean(axis=1).to_numpy()
    idx = fr["net"].index
    w = np.full(fr["net"].shape[1], 1.0 / fr["net"].shape[1])
    cal, rf = _excess(None, None, idx, kr)
    g, p = fr["gross"].to_numpy(), fr["pos"].to_numpy()

    dpf = np.abs(np.diff(p, axis=0, prepend=0.0))

    def exc(sl):
        # |Δпозиции| считается по всей истории, а не заново на срезе года: gross поправлен так, чтобы net среза = net полного ряда
        dps = np.abs(np.diff(p[sl], axis=0, prepend=0.0))
        return SL.pech_excess_sharpe(g[sl] - (dpf[sl] - dps) * comm, p[sl], w, rf[sl], cal[sl], comm)
    by_year = {}
    for y in YEARS:
        sl = np.asarray(idx.year == y)
        by_year[y] = (ML.sharpe_plain(net[sl]), exc(sl))
    pd_ = pos[(pos["strategy"] == strat) & (pos["approach"] == "A") & (pos["test_year"] <= 2025)]
    pd_ = pd_.assign(year=pd_["test_year"])
    tr = SL.trade_stats(pd_, comm)
    dd = [ML.max_dd_cumsum(ML.net_returns(x, comm)) * 100 for x in ser.values()]
    # сделок/год — одно определение с A_ITOG (compute_per_ticker_stats: вход из нуля, со 2-й строки, округление 0,1 по бумаге, среднее по бумагам)
    tpy_code = float(np.mean([AI.ticker_stats(x["position"].to_numpy(float), x["daily_gross_return"].to_numpy(float), comm)["trades_yr"]
                              for x in ser.values()]))
    return {"sharpe_trading": ML.sharpe_plain(net), "sharpe_trading_gross": ML.sharpe_plain(fr["gross"].mean(axis=1).to_numpy()),
            "sharpe_excess": exc(slice(None)),
            "ret_pct": float(net.mean() * ML.BPY * 100), "expo_pct": float(fr["expo"].mean(axis=1).mean() * 100),
            "trades_per_year": tpy_code, "trades_per_year_cells": float(tr["tpy"].mean()),
            "dd_mean_pct": float(np.mean(dd)), "n_tickers": len(ser), "by_year": by_year}


def _md(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def _opyt_agg(op):
    g = op.groupby(["variant", "mode"])
    return g.agg(n=("params_changed", "size"), params=("params_changed", "sum"), sets=("set_changed", "sum"),
                 crit=("criterion_changed", "sum"), eq=("clean_equals_full", "all"))


def verdict(agg):
    """Год Y входит в отбор базы: порча Y меняет критерий везде, порча Y+1 — нигде; в do_goda_Y порча Y не меняет ничего."""
    b, c, d = agg.loc[("baza", "corrupt_Y")], agg.loc[("baza", "control_Y1")], agg.loc[("do_goda_Y", "corrupt_Y")]
    yes = bool(b["crit"] == b["n"] and c["crit"] == 0 and c["params"] == 0 and d["crit"] == 0 and d["params"] == 0)
    return yes, b, c, d


def render():
    """(A_SPRAV.md, svod.csv) целиком из выходов; ставка — SL.kr_series('macro') (ряд репозитория, не ряд диссертации)."""
    V, kr = list(VARIANTS), SL.kr_series("macro")
    pos = {v: pd.read_parquet(OUT / v / "daily_positions.parquet") for v in V}
    par = {v: pd.read_csv(OUT / v / "params.csv", float_precision="round_trip") for v in V}
    man = {v: json.loads((OUT / v / "manifest.json").read_text()) for v in V}
    op = pd.read_csv(OUT / "opyt.csv")
    om = json.loads((OUT / "opyt_meta.json").read_text())
    agg = _opyt_agg(op)
    yes, b, c, d = verdict(agg)
    M = {(v, s): metrics(pos[v], s, kr) for v in V for s in STRATS}
    chg = {v: param_changes(par["baza"], par[v]) for v in V}
    same = {v: pos_share_same(pos["baza"], pos[v]) for v in V}
    st5 = pd.read_csv(ROOT / "docs/plany/trend/sharpe_pech/variants_c22a.csv")
    f3 = lambda x: f"{x:.3f}"  # noqa: E731
    L = ["# Л9. Подход A (S3, S4, daily): выбранные параметры и справочные перезапуски", ""]
    L += [f"**Год Y {'ВХОДИТ' if yes else 'НЕ подтверждённо входит'} в отбор параметров A у S3 и S4 (код коммита {COMMIT}).** "
             f"Код: `strategies_walkforward_v4.py:494` `_, train_end = _year_bounds(dates, test_year)`; `_year_bounds(dates, Y)` "
             f"(`strategies_walkforward.py:1753`) возвращает (индекс 1 января Y, индекс 1 января Y+1), поэтому `train_end` — "
             f"конец года Y, а `train_mask[WARMUP:train_end] = True` (строка 503; бэктест отбора `WARMUP, train_end`, строки 535/562/590) "
             f"включает все бары года Y. Опыт: порча цен второго полугодия Y меняет критерий отбора в {b['crit']} из {b['n']} "
             f"(бумага, год, стратегия), параметры — в {b['params']}; порча года Y+1 — в {c['crit']} из {c['n']}; "
             f"в `do_goda_Y` порча Y — в {d['crit']} из {d['n']}. "
             + ("`INVENTAR.md` п. 2 и п. 5 содержали ошибку («обучение — всё до 1 января года теста»; для S3/S4 в коде — до 31 декабря года теста включительно); "
                "исправлено в `INVENTAR.md` (Л10), там же — окна B, C, D (по чтению кода, без счёта)."
                if yes else "Опыт не даёт чистого результата — см. таблицу."), ""]
    L += ["Статус: справочные расчёты, ничего не подбиралось; результат записан как есть. Данные позже 27.02.2026 не читались (цены кончаются 2026-02-03). "
          "Код — копия `moex_volatility/scripts` коммита c22a4b367 во временном каталоге с заплатой (`a_sprav/<вариант>/kod.diff`); `moex_volatility/**` не менялся "
          f"(sha каталога `walkforward_v4/` до == после каждого прогона: {all(m['walkforward_v4_digest'] == man['baza']['walkforward_v4_digest'] for m in man.values())}). "
          "Считался только подход A (B, C, D не считались: `approach_a_v4` не зависит от них; база побитно равна сохранённым позициям A — "
          f"{man['baza']['equals_saved_bitwise']['n_both']} строк, расхождений позиций {man['baza']['equals_saved_bitwise']['diff_pos']}, доходностей {man['baza']['equals_saved_bitwise']['diff_ret']}).", ""]
    L += ["## 1. Опыт с порчей цен (SBER, LKOH, MTLR; годы 2023, 2025; 2 стратегии = 12 случаев на режим)", "",
          f"Порча: open/high/low/close бумаги умножены на один множитель дня exp({om['sigma']}·N(0,1)), seed {om['seed']}, только в памяти. "
          "`corrupt_Y` — дни 1 июля — 31 декабря Y; `control_Y1` — год Y+1 (для 2023: июль–декабрь 2024; для 2025: все бары 2026, кроме первого); "
          "`boundary_Y1` — только первый бар Y+1; `boundary_Y` — только первый бар Y. Сравнение — с эталоном того же варианта (расчёт одного года Y, "
          "совпал с записью полного прогона: " + str(bool(agg["eq"].all())) + "). «Параметры» — список из 10 наборов по рангу; «критерий» — значения Шарпа обучения.", ""]
    L += _md(["вариант", "режим", "случаев", "параметры изменились", "набор из 10 изменился", "критерий изменился"],
             [(v, m, r["n"], r["params"], r["sets"], r["crit"]) for (v, m), r in agg.iterrows()])
    L += ["", "Граничный эффект (не отбор по году): доходность последнего бара обучения использует close следующего бара "
          "(`log_ret[i] = log(close[i+1]/close[i])`, позиция i зарабатывает i→i+1). Поэтому в базе меняет критерий первый бар Y+1, а в `do_goda_Y` — первый бар Y "
          "(`boundary_Y`): один день доходности, а не год в отборе.", ""]
    L += ["## 2. Границы обучения (последний бар обучения, `params.csv`, rank 1)", ""]
    ly = {v: par[v][par[v]["rank"] == 1].groupby("test_year")["train_last_date"].agg(["min", "max"]) for v in V}
    L += _md(["test_year"] + [f"{v}: последняя дата обучения" for v in V],
             [(y, *[ly[v].loc[y, "min"] if ly[v].loc[y, "min"] == ly[v].loc[y, "max"] else f"{ly[v].loc[y, 'min']}..{ly[v].loc[y, 'max']}" for v in V]) for y in YEARS])
    L += ["", "**Январь–февраль 2026** (строки test_year=2026): как в `run_v4_2026_fix.py` — позиции массива года 2025 с баров 2026. В базе это параметры "
          "test_year=2025, последний бар обучения 30.12.2025 (как в `A_ITOG.md`; вне выборки, кроме одного бара: доходность 30.12.2025 использует close 05.01.2026, раздел 1). В `do_goda_Y` это параметры test_year=2025, обученные до 1 января 2025 (последний бар обучения "
          f"{ly['do_goda_Y'].loc[2025, 'max']}); параметры не пересматривались за 2025 год.", ""]
    L += ["## 3. Результаты (ALL/EW по 17 бумагам, 2022–2025, комиссия оценки 0,05 %, подход A)", "",
          "Торговый Шарп — `metriki_lib.sharpe_plain` от равновзвешенной net-доходности (net = gross − 0,0005·|Δпозиции|); избыточный Шарп — "
          "`sharpe_pech_lib.pech_excess_sharpe` (ФДР на свободный капитал, ставка — ряд репозитория `moex_discovery/.../key_rate_cbr.parquet`, "
          "**не ряд диссертации**; итоговую таблицу со ставкой диссертации собирает Л8 из `daily_positions.parquet`). Доходность — mean(net)·252, %/год. "
          "Экспозиция — средний |pos|. **Сделок/год — основное определение, одно с `A_ITOG.md`: `compute_per_ticker_stats` (`stage5_msp.py:137-138,163`: вход из нуля, "
          "со второй строки, округление 0,1 по бумаге, среднее по 17 бумагам)**; рядом, с подписью, — второе определение: по сериям ненулевой позиции в ячейках "
          "бумага×год (`sharpe_pech_lib.trade_stats`, среднее по ячейкам) — оно даёт больше "
          f"({M[('baza', STRATS[0])]['trades_per_year_cells']:.2f} / {M[('baza', STRATS[1])]['trades_per_year_cells']:.2f} против "
          f"{M[('baza', STRATS[0])]['trades_per_year']:.2f} / {M[('baza', STRATS[1])]['trades_per_year']:.2f} у базы), потому что серия, перешедшая через границу года, "
          "разрезается на две, а серия с первого дня окна считается. Просадка — `max_dd_cumsum` net по бумаге, среднее по бумагам. "
          "«Как в базе» — доля строк (бумага, дата) 2022–2025 с той же позицией. Доходность, экспозиция и просадка здесь — определения Л9 (портфель ALL/EW на объединении дат / среднее "
          "по бумагам без округления); они отличаются от определений кода диссертации в третьем знаке — таблица шести показателей по определениям кода, в том числе для "
          "вариантов (б)–(г), — `A_ITOG.md`, раздел 1 (справочные строки).", "",
          f"**Комиссия отбора:** параметры подбираются при `COMM_DAILY = 0.0040` (0,40 % за сторону, `strategies_walkforward_v4.py:115`), оценка — при 0,05 %; "
          "в вариантах `kom_005`, `do_goda_Y_kom_005` отбор тоже при 0,05 % (заплата `comm_005`). База и `do_goda_Y` — 0,40 % при отборе.", ""]
    rows = []
    for v in V:
        for s in STRATS:
            m, ch = M[(v, s)], chg[v][chg[v]["strategy"] == s]
            rows.append((v, s[:2], f3(m["sharpe_trading"]), f3(m["sharpe_excess"]), f"{m['ret_pct']:.2f}", f"{m['expo_pct']:.1f}",
                         f"{m['trades_per_year']:.2f}", f"{m['trades_per_year_cells']:.2f}", f"{m['dd_mean_pct']:.1f}", f"{same[v][0]:.4f}",
                         f"{int(ch['set_changed'].sum())} из {len(ch)}"))
    L += _md(["вариант", "страт.", "Шарп торговый (после комиссии)", "Шарп избыточный", "доходность, %/год", "экспозиция, %",
              "сделок/год (основное: `compute_per_ticker_stats`)", "сделок/год (второе: серии в ячейках бумага×год)",
              "просадка средняя, %", "позиции как в базе", "пар сменили параметры"], rows)
    L += ["", "«Пар сменили параметры» — пары (бумага, год) из 17×4 = 68 на стратегию, у которых набор из 10 параметров отличается от базы "
          f"(ранг 1 отличается: " + "; ".join(f"{v} {s[:2]} {int(chg[v][chg[v]['strategy'] == s]['top1_changed'].sum())}" for v in V[1:] for s in STRATS) + ").", ""]
    L += ["## 4. Шарп по годам (торговый / избыточный)", ""]
    L += _md(["вариант", "страт."] + [str(y) for y in YEARS],
             [(v, s[:2], *[f"{M[(v, s)]['by_year'][y][0]:.3f} / {M[(v, s)]['by_year'][y][1]:.3f}" for y in YEARS]) for v in V for s in STRATS])
    L += ["", "## 5. Какой проход отбора сработал (пар (бумага, год) на стратегию — 68)", ""]
    pr, sm = [], []
    for v in V:
        info = AI.top10_info(par[v])
        row, row2 = [v], [v]
        for s in STRATS:
            x = [i for (ss, _, _), i in info.items() if SL.V4NAME[s] == ss]
            res = sum(i["pass"] == "reserve" for i in x)
            k = np.array([i["n_same"] for i in x])
            row += [f"{res} из {len(x)}", f"{len(x) - res}"]
            row2 += [f"{k.mean():.1f} ({k.min()}–{k.max()}); все 10 — {int((k == 10).sum())}"]
        pr.append(tuple(row))
        sm.append(tuple(row2))
    L += _md(["вариант", "S3: резерв (основной фильтр не пропустил ни одной комбинации)", "S3: основной фильтр", "S4: резерв", "S4: основной фильтр"], pr)
    L += ["", "Основной фильтр: Шарп > 0, просадка > −30 %, экспозиция > 5 на обучении; иначе берутся 10 лучших по Шарпу (строки 542–545). "
          "Считается по rank 1 каждой пары (проход один на все 10 наборов пары).", "",
          "Сколько из 10 наборов ансамбля имеют тот же критерий обучения, что ранг 1 (точное равенство; среднее по 68 парам (мин–макс); число пар, где все 10). "
          "Выбранный набор ранга 1 — один из 10; позиции строятся голосованием большинства всех 10 наборов (`:627-631`).", ""]
    L += _md(["вариант", "S3: наборов с критерием ранга 1", "S4: наборов с критерием ранга 1"], sm)
    L += [""]
    s5 = st5[(st5["approach"] == "A") & (st5["selection"] == "ALL") & (st5["weight_scheme"] == "EW") & (st5["comm_label"] == "inst")].set_index("strategy")
    L += ["## 6. Сверка базы с цепочкой Л4 (`sharpe_pech/variants_c22a.csv`, ALL/EW, inst)", ""]
    L += _md(["страт.", "торговый после комиссии (Л9)", "торговый до комиссии (Л9)", "торговый (stage5c, `sharpe_trading`)", "избыточный (Л9)", "избыточный (stage5c)"],
             [(s[:2], f3(M[("baza", s)]["sharpe_trading"]), f3(M[("baza", s)]["sharpe_trading_gross"]), f"{s5.loc[s[:2], 'sharpe_trading']:.3f}",
               f3(M[("baza", s)]["sharpe_excess"]), f"{s5.loc[s[:2], 'sharpe_excess']:.3f}") for s in STRATS]
             )
    gaps = {s: int((pos["baza"][(pos["baza"]["strategy"] == s) & (pos["baza"]["test_year"] <= 2025)].groupby("date")["ticker"].nunique() < len(TICKERS)).sum())
            for s in STRATS}
    L += ["", "**Причина расхождения торгового Шарпа (1,055 / 1,268 Л9 против 1,084 / 1,295 stage5c).** В `stage5c` `sharpe_trading` считается по валовой "
          "доходности портфеля до комиссии: `trad_ret_arr = test_gross @ w` (`stage5c_extended_portfolio.py:430`), `sharpe_trading = mean·√252/std` от неё (:259-260); "
          "комиссия 0,05 % входит только в `port_ret_arr` (:429) и дальше в избыточный Шарп. Л9 (`metriki_lib.sharpe_plain`) считает по net после комиссии. "
          "Проверка счётом: торговый Шарп Л9 до комиссии (столбец 3) равен `sharpe_trading` stage5c (столбец 4) с точностью "
          + f"{max(abs(M[('baza', s)]['sharpe_trading_gross'] - s5.loc[s[:2], 'sharpe_trading']) for s in STRATS):.1e} (в csv stage5c — три знака, предел округления 5e-04); после комиссии он ниже на "
          + ", ".join(f"{M[('baza', s)]['sharpe_trading_gross'] - M[('baza', s)]['sharpe_trading']:.3f} ({s[:2]})" for s in STRATS) + ". "
          "Избыточный Шарп не зависит от этого различия — он совпадает с stage5c. Определения Л9 — `metriki_lib` и `pech_excess_sharpe`. "
          "Ряд Σw·net stage5c после комиссии отличается от ряда Л9 только в третьем знаке (A_ITOG, раздел 1, справочный блок (а)): дни, где у одной бумаги нет строки "
          f"(S3: {gaps[STRATS[0]]}, S4: {gaps[STRATS[1]]} дат с числом бумаг < 17), stage5c строит таблицу на объединении дат, заполняя позицию и доходность нулями (`:340-346`), "
          "и берёт комиссию за |Δпозиции| по заполненному ряду (`:356-360`), в том числе за «выход» и «вход» вокруг пропуска, если у бумаги была позиция; "
          "`metriki_lib` считает Δпозиции по собственным строкам бумаги, пропуск — нулевая доходность без комиссии.", ""]
    L += ["## 7. Время прогонов (2 процесса)", ""]
    L += _md(["прогон", "стенное, с", "сумма по бумагам, с", "бумага: мин–макс, с"],
             [(v, man[v]["wall_sec"], round(sum(man[v]["sec_by_ticker"].values()), 1),
               f"{min(man[v]['sec_by_ticker'].values())}–{max(man[v]['sec_by_ticker'].values())}") for v in V]
             + [(f"опыт: {v}", om["sec"][v], "", "") for v in om["sec"]])
    L += ["", "## 8. Файлы и ограничения", "",
          "- `a_sprav/<вариант>/`: `daily_positions.parquet`, `params.csv` (10 наборов по рангу, критерий обучения, проход отбора, последняя дата обучения), `kod.diff`, `manifest.json` (sha кода, данных, выходов, время); `a_sprav/opyt.csv`, `opyt_meta.json`, `svod.csv`.",
          "- Каждый вариант считался независимым перезапуском; результаты разных вариантов не сравнивались с напечатанными числами и не подбирались.",
          "- «Год Y в отборе» установлен для S3/S4 подхода A; B, C, D не считались (по заданию).",
          "- Опыт — 3 бумаги, 2 года, один seed и один размер порчи; это проверка включения года в отбор, не оценка размера эффекта.", ""]
    cols = ["variant", "strategy", "sharpe_trading", "sharpe_excess", "ret_pct", "expo_pct", "trades_per_year", "trades_per_year_cells", "dd_mean_pct",
            "share_same_base", "pairs_set_changed", "pairs_top1_changed"] + [f"{k}_{y}" for y in YEARS for k in ("sh_trading", "sh_excess")]
    sv = []
    for v in V:
        for s in STRATS:
            m, ch = M[(v, s)], chg[v][chg[v]["strategy"] == s]
            sv.append([v, s, m["sharpe_trading"], m["sharpe_excess"], m["ret_pct"], m["expo_pct"], m["trades_per_year"], m["trades_per_year_cells"], m["dd_mean_pct"],
                       same[v][0], int(ch["set_changed"].sum()), int(ch["top1_changed"].sum())]
                      + [x for y in YEARS for x in m["by_year"][y]])
    return "\n".join(L) + "\n", pd.DataFrame(sv, columns=cols).to_csv(index=False, float_format="%.6f")
