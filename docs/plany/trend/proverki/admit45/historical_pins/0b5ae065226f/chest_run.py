"""Л12: прогон вариантов — пул из ≤ 2 процессов, группы вариантов с общим отбором, общие параметры, запись выходов и реестра."""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a_sprav_lib as AS  # noqa: E402
import chest_lib as CL  # noqa: E402
import chest_sel as CS  # noqa: E402

PL = AS.PL
OUTS = ("daily_positions.parquet", "params.csv")
_G = {}


def _init(sd):
    _G["swf"], _G["v4"] = PL.load_modules(sd)
    _G["daily"] = AS.load_daily()
    _G["kr"] = CS.AI.L.kr_series("macro")                      # ставка репозитория для критерия круга 3; обрезка date <= 2026-02-27 при чтении
    _G["ctx"] = {}


def ctx_of(ticker):
    if ticker not in _G["ctx"]:
        _G["ctx"][ticker] = CS.Ctx(_G["swf"], _G["v4"], _G["daily"], ticker, _G.get("kr"))
    return _G["ctx"][ticker]


def t_stage1(a):
    ticker, cfg, kinds = a
    t, ctx = time.time(), ctx_of(ticker)
    sel, arrs = CS.stage1(ctx, cfg, kinds)
    rows = {k: CS.final_rows(ctx, arrs[k]) for k in kinds} if not cfg.common else {}
    return ticker, sel, rows, CS.param_records(ctx, sel), round(time.time() - t, 1), CS.diag_records(ctx, sel)


def t_eval(a):
    ticker, cfg, union = a
    t, ctx = time.time(), ctx_of(ticker)
    dates = {sy: CS.eval_dates(ctx, sy[1], cfg) for sy in union} if cfg.common == "port" else {}
    return ticker, {sy: CS.eval_sets(ctx, sy[0], sets, cfg, sy[1]) for sy, sets in union.items()}, round(time.time() - t, 1), dates


def t_pos(a):
    ticker, cfg, chosen = a
    t, ctx = time.time(), ctx_of(ticker)
    arrs = {sid: {} for sid in CS.SIDS}
    for (sid, Y), sets in chosen.items():
        te = ctx.swf._year_bounds(ctx.dates, Y + 1)[1]
        arrs[sid][Y] = CS.positions(ctx, sid, sets, [cfg.ensemble], te)[cfg.ensemble]
    return ticker, CS.final_rows(ctx, arrs), round(time.time() - t, 1)


def make_pool(workers, sd=None):
    if workers > 2:
        raise SystemExit("не более 2 процессов счёта")
    return mp.get_context("fork").Pool(workers, initializer=_init, initargs=(sd or CS.code_dir(),))


def _skey(sp, rm, ep):
    return (tuple(sorted(sp.items())), str(sorted(rm.items())), tuple(sorted(ep.items())))


def rank_stat(mat, how="mean"):
    """Сводка рангов набора по столбцам (бумагам или ячейкам): ранг 1 — наибольшее значение в столбце; NaN (нет окна) пропускается.
    how: mean — средний ранг; median — медианный; p80 — 80-й процентиль рангов (линейная интерполяция numpy/pandas)."""
    r = pd.DataFrame(mat).rank(axis=0, ascending=False, method="average")
    return {"mean": r.mean(axis=1, skipna=True), "median": r.median(axis=1, skipna=True), "p80": r.quantile(0.8, axis=1)}[how].to_numpy()


def mean_rank(mat):
    """Средний ранг набора по бумагам: ранг 1 — наибольшее значение в столбце (бумаге); NaN (нет окна) пропускается."""
    return rank_stat(mat, "mean")


def port_sharpe(evals, dates, tickers, sy, n_sets):
    """Шарп (√252, ddof=1) портфеля с равными весами по ВСЕМ бумагам списка на обучении: сумма дневных net набора по бумагам / число бумаг;
    день, где у бумаги нет бара (или окна), — ноль (как в stage5c). Возвращает массив по наборам объединённого пула."""
    have = [t for t in tickers if evals[t][sy] is not None]
    D = np.unique(np.concatenate([dates[t][sy] for t in have]))
    acc = np.zeros((n_sets, len(D)))
    for t in have:
        acc[:, np.searchsorted(D, dates[t][sy])] += np.array([e[3] for e in evals[t][sy]])
    acc /= len(tickers)
    sd = acc.std(axis=1, ddof=1)
    return np.where(sd > 1e-12, acc.mean(axis=1) * np.sqrt(252) / np.where(sd > 1e-12, sd, 1.0), 0.0)


RANK_F = {"rank": lambda r: r[0], "rank_ret": lambda r: float(r[1].sum()), "rank_rr": lambda r: float(r[1].sum()) / max(-r[2], 1e-9),
          "rankx": lambda r: r[3], "rankw": lambda r: r[3], "rank_med": lambda r: r[0], "rank_p80": lambda r: r[0], "sector": lambda r: r[0],
          "rank_medx": lambda r: r[3],                       # круг 5: избыточный Шарп (как rankx), медианный ранг (как rank_med)
          "rank_mede": lambda r: r[3]}                       # круг 6: доходность на единицу экспозиции (4-й элемент записи), медианный ранг
RANK_HOW = {"rank_med": "median", "rank_p80": "p80", "rank_medx": "median", "rank_mede": "median"}


def _mat(ev, n, f):
    return np.array([[np.nan if e is None else f(e[i]) for e in ev] for i in range(n)])


def _cells(ev, n):
    """Матрица (наборы × ячейки «бумага × календарный год обучения»): Шарпы ячеек (4-й элемент записи) по бумагам подряд; бумага без окна пропускается."""
    return np.hstack([np.array([e[i][3] for i in range(n)]) for e in ev if e is not None])


def _top(union, crit, npick):
    order = np.argsort(crit, kind="mergesort")
    return [(*union[i], float(crit[i])) for i in order[:npick]]


def choose_common(cfg, pools, evals, tickers, dates=None):
    """Общие параметры на 17 бумаг. pools[t][(sid,Y)] — запись отбора бумаги; evals[t][(sid,Y)] — критерии объединённого пула
    ((Шарп, суммы net по годам, просадка[, 4-й элемент])); dates[t][(sid,Y)] — даты рядов net (только для port).
    rank — наименьший средний ранг по Шарпу на обучении; ust — наибольшая доля прибыльных пар (бумага, год), при равенстве — средний Шарп;
    port — наибольший Шарп портфеля с равными весами по всем бумагам; rank_ret — средний ранг по доходности (сумма net); rank_rr — средний ранг по
    отношению доходности к просадке. Круг 3: rankx — средний ранг по избыточному Шарпу; cell — средний ранг по ячейкам (бумага × год), Шарп ячейки;
    rank_med, rank_p80 — медианный и 80-й процентиль рангов по бумагам; rankw — средний ранг по Шарпу с экспоненциальными весами дней;
    sector — средний ранг внутри отраслевой группы (результат — словарь {группа: наборы}).
    Возвращает {(sid,Y): [(sp, rm, ep, критерий)] × 10 (30 при голосовании 30, 100 при голосовании 100)}."""
    out, npick = {}, CS.NSETS.get(cfg.ensemble, 10)
    for sy in next(iter(pools.values())):
        union = union_sets(pools, sy, tickers)
        ev = [evals[t][sy] for t in tickers]
        n = len(union)
        if cfg.common == "sector":
            m = _mat(ev, n, RANK_F["sector"])
            cols = {g: [i for i, t in enumerate(tickers) if t in ts] for g, ts in CL.GROUPS.items()}
            out[sy] = {g: _top(union, rank_stat(m[:, c]), npick) for g, c in cols.items() if c}
        elif cfg.common in RANK_F:
            out[sy] = _top(union, rank_stat(_mat(ev, n, RANK_F[cfg.common]), RANK_HOW.get(cfg.common, "mean")), npick)
        elif cfg.common == "cell":
            out[sy] = _top(union, mean_rank(_cells(ev, n)), npick)
        elif cfg.common == "port":
            crit = port_sharpe(evals, dates, tickers, sy, n)
            out[sy] = [(*union[i], float(crit[i])) for i in np.argsort(-crit, kind="mergesort")[:npick]]
        else:
            sh = _mat(ev, n, lambda r: r[0])
            pairs = np.array([[0 if e is None else len(e[i][1]) for e in ev] for i in range(n)])
            win = np.array([[0 if e is None else int((e[i][1] > 0).sum()) for e in ev] for i in range(n)])
            crit = win.sum(axis=1) / np.maximum(pairs.sum(axis=1), 1)
            order = np.lexsort((-np.nanmean(sh, axis=1), -crit))
            out[sy] = [(*union[i], float(crit[i])) for i in order[:npick]]
    return out


def chosen_for(cfg, chosen, ticker):
    """Наборы бумаги из результата choose_common: у отраслевых общих параметров — наборы её группы, у остальных — общие."""
    if cfg.common != "sector":
        return chosen
    g = CL.group_of(ticker)
    return {sy: v[g] for sy, v in chosen.items()}


def union_sets(pools, sy, tickers):
    seen, out = set(), []
    for t in tickers:
        rec = pools[t][sy]
        for sp, rm, ep, _ in (rec["pool"] if rec else []):
            k = _skey(sp, rm, ep)
            if k not in seen:
                seen.add(k)
                out.append((sp, rm, ep))
    return out


def run_group(cfgs, workers=2, tickers=None, pool=None):
    """Один отбор (общий sel_key) → позиции для каждого варианта группы. Возвращает {имя: (позиции, params, секунды, wall)}."""
    tickers = tickers or AS.TICKERS
    kinds = sorted({c.ensemble for c in cfgs})
    cfg0, t0 = cfgs[0], time.time()
    own = pool is None
    pool = pool or make_pool(workers)
    try:
        r1 = sorted(pool.imap_unordered(t_stage1, [(t, cfg0, kinds) for t in tickers]), key=lambda x: x[0])
        secs = sum(x[4] for x in r1)
        params = {k: [p for x in r1 for p in x[3]] for k in kinds}
        rows = {k: [r for x in r1 for r in x[2].get(k, [])] for k in kinds}
        common = {c.name: run_common(pool, c, r1, tickers) for c in cfgs} if cfg0.common else {}
    finally:
        if own:
            pool.close()
            pool.join()
    wall = round(time.time() - t0, 1)
    out = {}
    for c in cfgs:
        rw, pr, extra = common[c.name] if c.common else (rows[c.ensemble], params[c.ensemble], 0.0)
        out[c.name] = (to_pos(rw), pr, secs + extra, wall, pd.DataFrame([d for x in r1 for d in x[5]]))
    return out


def run_common(pool, cfg, r1, tickers):
    """Общие параметры одного варианта по готовым пулам r1 (отбор по бумагам): оценка объединённого пула → выбор → позиции.
    Возвращает (строки позиций, params, секунды счёта сверх отбора)."""
    pools = {x[0]: x[1] for x in r1}
    union = {sy: union_sets(pools, sy, tickers) for sy in next(iter(pools.values()))}
    r2 = sorted(pool.imap_unordered(t_eval, [(t, cfg, union) for t in tickers]), key=lambda x: x[0])
    chosen = choose_common(cfg, pools, {x[0]: x[1] for x in r2}, tickers, {x[0]: x[3] for x in r2})
    r3 = sorted(pool.imap_unordered(t_pos, [(t, cfg, chosen_for(cfg, chosen, t)) for t in tickers]), key=lambda x: x[0])
    params = [(sn, t, Y, False, last, chosen_for(cfg, chosen, t)[(sn[:2], Y)]) for x in r1 for (sn, t, Y, _, last, _) in x[3]]
    return [r for x in r3 for r in x[1]], params, sum(x[2] for x in r2) + sum(x[2] for x in r3)


def to_pos(rows):
    return PL.to_frame(rows).sort_values(["strategy", "ticker", "date"]).reset_index(drop=True)


def params_frame(cfg, params):
    """params.csv: формат a_sprav (критерий — Шарп обучения; для критерия «доля прибыльных лет» — доля в `criterion_share`;
    для общих параметров по рангу критерий — средний ранг, по доле пар — доля пар)."""
    conv, share = [], []
    for sn, t, Y, res, last, top in params:
        tt = []
        for sp, rm, ep, key in top:
            share.append(key[0] if isinstance(key, tuple) else np.nan)
            tt.append((sp, rm, ep, key[1] if isinstance(key, tuple) else key))
        conv.append((sn, t, Y, res, last, tt))
    df = AS.params_frame(conv)
    if cfg.criterion == "ust" or cfg.common:
        df = AS.params_frame(conv).assign(criterion_share=share) if len(share) == len(df) else df
    if not cfg.main_filter:
        df["selection_pass"] = "nofilter"
    return df.sort_values(["strategy", "ticker", "test_year", "rank"]).reset_index(drop=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_out(cfg, pos, params, secs, wall, workers, diag, out=None):
    d = (out or CL.OUT) / cfg.name
    d.mkdir(parents=True, exist_ok=True)
    pos.to_parquet(d / OUTS[0], index=False)
    params_frame(cfg, params).to_csv(d / OUTS[1], index=False)
    if len(diag):
        diag.sort_values(["strategy", "ticker", "test_year"]).to_csv(d / "diag.csv", index=False)
    man = {"name": cfg.name, "num": cfg.num, "config": cfg.describe(), "cfg": {k: str(v) for k, v in cfg.__dict__.items()},
           "commit": CS.COMMIT, "cutoff": str(PL.CUTOFF.date()), "workers": workers, "wall_sec": wall, "sum_sec": round(secs, 1),
           "started": time.strftime("%Y-%m-%d %H:%M:%S"), "sha256": {n: sha(d / n) for n in OUTS + (("diag.csv",) if len(diag) else ())},
           "code_sha256": {"strategies_walkforward_v4.py@" + CS.COMMIT: hashlib.sha256(AS.source_at_commit().encode()).hexdigest()},
           "data_sha256": {"ohlcv_daily_full.parquet": sha(AS.DATA / "ohlcv_daily_full.parquet")}}
    (d / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))
    return d
