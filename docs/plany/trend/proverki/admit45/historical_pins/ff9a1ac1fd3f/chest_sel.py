"""Л12: движок отбора A (S3, S4, daily). Обвязка `approach_a_v4` (коммит c22a4b367) с конфигурируемым окном, комиссией, критерием,
фильтром, ансамблем; примитивы (сигналы, управление риском, исполнение, сетки, Шарп) — из копии кода коммита, не переписаны.
moex_volatility/** не правится; цены читаются с обрезкой date <= 2026-02-27.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a_itog_lib as AI  # noqa: E402
import a_sprav_lib as AS  # noqa: E402
import chest_lib as CL  # noqa: E402
import perezapusk_lib as PL  # noqa: E402

ROOT, COMMIT, YEARS = PL.ROOT, AS.COMMIT, AS.YEARS
SIDS = ("S3", "S4")
STEP = {"vote10": 10, "mean5": 5, "mean10": 10, "mean30": 30}
NSETS = {"vote30": 30, "vote100": 100, "mean30": 30, "single": 1}              # сколько наборов в ансамбле (по умолчанию 10)
NARROW = {"S3": {"dc_window": [15, 20, 25]}, "S4": {"atr_period": [10, 14], "multiplier": [2.5, 3.0, 3.5]}}
LIT_SP = {"S3": {"dc_window": 20}, "S4": {"atr_period": 10, "multiplier": 3.0}}
RATE_COMMON = ("rankx", "rank_medx")                                            # способы выбора общих параметров с избыточным Шарпом (нужна ставка до 1 января Y)
GATE = {"g7": 7, "g10": 10}                                                     # круг 6: порог голосования — не менее k из 10 наборов за одну сторону
UGOL_SP = {"S3": {"dc_window": 25}, "S4": {"atr_period": 20, "multiplier": 3.5}}   # круг 7, № 75, 76: «медленный угол» сетки сигнала
TRAIL_OFF = 99.0                                                                # trail_atr_mult, отключающий трейлинг (сетка кода: «OFF max_hold variants: disable trail»)
SLOW_SIG = {"S3": lambda sp: sp["dc_window"] >= 20, "S4": lambda sp: sp["multiplier"] >= 3}   # круг 7, № 78: «медленная» половина сетки сигнала


def code_dir():
    """Копия scripts/ коммита c22a4b367 без заплат во временном каталоге."""
    d = Path(tempfile.mkdtemp(prefix="chest_code_"))
    p = subprocess.run(f"git archive {COMMIT} moex_volatility/scripts | tar -x -C {d}", shell=True, cwd=ROOT, capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(f"git archive: {p.stderr}")
    return d / "moex_volatility" / "scripts"


class Ctx:
    """Данные и кэши одной бумаги (как в a_sprav_lib.run_a)."""

    def __init__(self, swf, v4, daily, ticker, kr=None):
        self.swf, self.v4, self.ticker, self.kr = swf, v4, ticker, kr      # kr — ряд ключевой ставки репозитория (круг 3), доля годовых
        t = daily[daily["ticker"] == ticker].sort_values("date").reset_index(drop=True)
        self.close, self.high, self.low, self.open = (t[c].values.astype(np.float64) for c in ("close", "high", "low", "open"))
        self.volume = t["volume"].values.astype(np.float64)
        self.dates = pd.to_datetime(t["date"].values)
        self.n = n = len(self.close)
        self.lr = np.zeros(n)
        self.lr[:-1] = np.log(self.close[1:] / np.maximum(self.close[:-1], 1e-12))
        self.years = self.dates.year.values
        self.ind = swf.compute_base(self.close, self.high, self.low, self.open, self.volume, False)
        sg = swf.SIGNAL_GRIDS
        self.sma = swf.precompute_sma_cache(self.close, sorted(set(sg["S1"].get("ma_window", []) + sg["S2"].get("bb_window", []))))
        self.dc = swf.precompute_donchian_cache(self.high, self.low, sg["S3"].get("dc_window", []))
        self.st = swf.precompute_supertrend_cache(self.high, self.low, self.close, sg["S4"].get("atr_period", []), sg["S4"].get("multiplier", []))
        self.vw = swf.precompute_vwap_cache(self.close, self.high, self.low, self.volume, sg["S6"].get("vwap_window", []))
        self.pivot = {"classic": swf.calc_pivot_daily(self.high, self.low, self.close, "classic")}
        self._sig, self._str = {}, {}

    def sig(self, sid, sp):
        k = (sid, tuple(sorted(sp.items())))
        if k not in self._sig:
            self._sig[k] = self.swf.dispatch_signals(sid, self.close, self.high, self.low, self.volume, self.ind, self.sma, self.dc, self.st,
                                                     self.vw, self.pivot, None, sp)
        return self._sig[k]

    def strength(self, sid, sp):
        k = (sid, tuple(sorted(sp.items())))
        if k not in self._str:
            self._str[k] = self.v4.dispatch_strength(sid, self.close, self.ind, self.sma, self.dc, self.st, self.vw, self.pivot, sp)
        return self._str[k]

    def bt(self, sid, sp, rm, end, log=0):
        sig, ex = self.sig(sid, sp)
        return self.swf.dispatch_bt_atr_v3(sid, sig, ex, self.close, self.high, self.low, self.ind, rm, self.swf.WARMUP, end, log)[0]

    def exec_(self, sid, sp, pos_raw, ep):
        return self.v4.execution_layer(pos_raw, self.strength(sid, sp), ep["consec_entry"], ep["min_hold"], ep["cooldown_bars"], ep["min_strength"])


def window(ctx, Y, cfg):
    """Окно обучения для года Y → (старт, конец backtest, конец маски) или None. Маска — [старт, конец маски)."""
    yb, W = ctx.swf._year_bounds, ctx.swf.WARMUP
    if cfg.window == "code":
        te = me = yb(ctx.dates, Y)[1]
    else:
        te = yb(ctx.dates, 2022 if cfg.window == "fixed" else Y)[0]
        me = te - 1 if cfg.bar == "excl" else te
    start = max(W, yb(ctx.dates, Y - cfg.K)[0]) if cfg.window == "lastK" else W
    if te <= W or te >= ctx.n or me - start < 2:
        return None
    return start, te, me


def make_mask(n, start, me):
    m = np.zeros(n, dtype=bool)
    m[start:me] = True
    return m


def year_sums(ctx, pos, mask, comm):
    """Сумма net по календарным годам внутри маски (net = pos·lr − |Δpos|·comm; Δpos — внутри маски, как calc_sharpe_v4)."""
    p, r = pos[mask], ctx.lr[mask]
    net = p * r - np.abs(np.diff(p, prepend=0.0)) * comm
    y = ctx.years[mask]
    return np.bincount(y - y.min(), weights=net)


def train_rate(ctx, start, me, Y):
    """Ставка и календарные дни на днях обучения [start, me) для года Y: ряд ставки обрезан датами < 1 января Y (ничего из года Y и позже), дальше
    протянут вперёд на даты торгов; календарные дни — как stage5c (первая строка 1, далее дни с предыдущей строки)."""
    if ctx.kr is None or Y is None:
        raise ValueError("критерию «избыточный Шарп» нужны ряд ставки и год Y")
    kr = ctx.kr[ctx.kr.index < pd.Timestamp(year=int(Y), month=1, day=1)]
    d = pd.DatetimeIndex(ctx.dates[start:me])
    rf = kr.reindex(kr.index.union(d)).ffill().reindex(d).to_numpy(float)
    if np.isnan(rf).any():
        raise ValueError("ряд ставки не покрывает окно обучения")
    return rf, AI.cal_days(d)


def excess_sharpe(pos, lr, comm, rf, cd):
    """Избыточный Шарп одной бумаги (формула stage5c, вес 1, √252, ddof = 1): net = pos·lr − |Δpos|·comm (Δpos — внутри окна, от нуля);
    total = net + (1−E)⁺·rf/365·cd − (E−1)⁺·(rf+0,02)/365; excess = total − rf/365·cd; Шарп = mean(excess)/std(total). std < 1e-12 → 0."""
    pos = np.asarray(pos, float)
    net = pos * lr - np.abs(np.diff(pos, prepend=0.0)) * comm
    e, rfd = np.abs(pos), rf / 365.0
    total = net + np.maximum(0.0, 1.0 - e) * rfd * cd - np.maximum(0.0, e - 1.0) * (rf + 0.02) / 365.0
    sd = np.std(total, ddof=1)
    return 0.0 if sd < 1e-12 else float(np.mean(total - rfd * cd) / sd * sqrt(252))


def weighted_sharpe(net, half_life=CL.HALF_LIFE):
    """Шарп (√252) ряда net с экспоненциальными весами дней: вес дня j = 0,5^((T−1−j)/half_life), последний день — 1. Среднее и дисперсия — взвешенные;
    дисперсия с поправкой V1 − V2/V1 (при равных весах = ddof 1). std < 1e-12 → 0."""
    x = np.asarray(net, float)
    w = 0.5 ** ((len(x) - 1 - np.arange(len(x))) / half_life)
    v1, v2 = w.sum(), (w ** 2).sum()
    mu = (w * x).sum() / v1
    sd = sqrt((w * (x - mu) ** 2).sum() / (v1 - v2 / v1))
    return 0.0 if sd < 1e-12 else float(mu / sd * sqrt(252))


def cell_sharpes(net, years):
    """Шарп (√252, ddof = 1) ячеек «календарный год обучения» внутри окна: массив по возрастанию года; ячейка с < 2 днями — NaN."""
    out = []
    for y in np.unique(years):
        x = net[years == y]
        sd = np.std(x, ddof=1) if len(x) > 1 else np.nan
        out.append(np.nan if np.isnan(sd) else (0.0 if sd < 1e-12 else float(np.mean(x) / sd * sqrt(252))))
    return np.array(out)


def score_fn(ctx, cfg, mask, rate=None):
    """Критерий отбора по позициям: возвращает (ключ сортировки, Шарп). Шарп — calc_sharpe_v4 (примитив); для критерия «excess» — избыточный Шарп
    (rate = (ставка, календарные дни) на днях маски, `train_rate`)."""
    ann = sqrt(252)
    if cfg.criterion == "excess":
        lr, (rf, cd) = ctx.lr[mask], rate

        def g(pos):
            sh = excess_sharpe(pos[mask], lr, cfg.comm, rf, cd)
            return sh, sh
        return g

    def f(pos):
        sh = ctx.v4.calc_sharpe_v4(pos, ctx.lr, mask, ann, cfg.comm)
        if cfg.criterion == "sharpe":
            return sh, sh
        return (float((year_sums(ctx, pos, mask, cfg.comm) > 0).mean()), sh), sh
    return f


def coarse_rm_of(v4):
    """Грубая сетка управления риском фазы 1 кода (:522-546): каждая 3-я комбинация (118 из 352)."""
    rm_grid = v4.TREND_RM_GRID_V4
    return rm_grid[::3] if len(rm_grid) > 200 else (rm_grid[::2] if len(rm_grid) > 20 else rm_grid)


def select(ctx, sid, cfg, start, te, me, Y=None):  # xtask: длинная — три фазы approach_a_v4 подряд, порядок сортировок и id() соседей должен совпадать с кодом диссертации
    """Фазы 1–3 approach_a_v4 (грубая сетка → соседи → исполнение) с критерием/фильтром/сеткой конфигурации.
    Возвращает {top10: [(sp, rm, ep, ключ)], reserve, pool: 30 лучших комбинаций фазы 3, mask_end}. Y нужен только критерию «excess» (ставка до 1 января Y)."""
    v4, swf = ctx.v4, ctx.swf
    mask = make_mask(ctx.n, start, me)
    score = score_fn(ctx, cfg, mask, train_rate(ctx, start, me, Y) if cfg.criterion == "excess" else None)
    grid = swf.SIGNAL_GRIDS[sid] if cfg.sig == "full" else NARROW[sid]
    sig_grid = swf.expand_grid(grid)
    rm_grid = v4.TREND_RM_GRID_V4
    coarse_rm = [rm for rm in coarse_rm_of(v4) if is_off(rm)] if cfg.trail_off else coarse_rm_of(v4)       # круг 7, № 80: пул только из наборов без трейлинга
    coarse = []
    for sp in sig_grid:
        for rm in coarse_rm:
            pos = ctx.bt(sid, sp, rm, te)
            key, _ = score(pos)
            coarse.append((sp, rm, key, v4.compute_max_dd(pos, ctx.lr, mask, cfg.comm), v4.compute_exposure(pos, mask)))
    reserve = False
    shv = (lambda k: k[1]) if cfg.criterion == "ust" else (lambda k: k)             # Шарп из ключа критерия
    diag = {"n_coarse": len(coarse), "n_sh_pos": sum(shv(r[2]) > 0 for r in coarse), "n_dd_ok": sum(r[3] > -0.30 for r in coarse),
            "n_expo_ok": sum(r[4] > 5 for r in coarse), "n_sig": len(sig_grid), "n_coarse_rm": len(coarse_rm), "n_rm": len(rm_grid)}
    if cfg.main_filter:
        passing = [r for r in coarse if r[2] > 0 and r[3] > -0.30 and r[4] > 5]
        diag["n_pass"] = len(passing)
        reserve = not passing
        if reserve:
            passing = sorted(coarse, key=lambda x: x[2], reverse=True)[:10]
    else:
        passing = sorted(coarse, key=lambda x: x[2], reverse=True)[:10]
    top50 = sorted(passing, key=lambda x: x[2], reverse=True)[:50]
    fine, seen = [], set()
    for sp, rm, key, mdd, ex in top50:
        seen.add((tuple(sorted(sp.items())), id(rm)))
        for rm_n in (n for n in v4.get_rm_neighbors(rm, rm_grid) if not cfg.trail_off or is_off(n)):
            ck =(tuple(sorted(sp.items())), id(rm_n))
            if ck in seen:
                continue
            seen.add(ck)
            fine.append((sp, rm_n, score(ctx.bt(sid, sp, rm_n, te))[0], 0.0, 0.0))
    dedup = {}
    for sp, rm, key, mdd, ex in top50 + fine:
        k = (tuple(sorted(sp.items())), str(sorted(rm.items())))
        if k not in dedup or key > dedup[k][2]:
            dedup[k] = (sp, rm, key, mdd, ex)
    top20 = sorted(dedup.values(), key=lambda x: x[2], reverse=True)[:20]
    exec_grid = swf.expand_grid(v4.EXEC_GRID_DAILY)
    combos = []
    for sp, rm, key, mdd, ex in top20:
        pos_raw = ctx.bt(sid, sp, rm, te)
        for ep in exec_grid:
            combos.append((sp, rm, ep, score(ctx.exec_(sid, sp, pos_raw, ep))[0]))
    ranked = sorted(combos, key=lambda x: x[3], reverse=True)
    diag.update({"n_fine": len(fine), "n_exec": len(combos), "start": start, "mask_end": me})
    return {"top10": ranked[:10], "reserve": reserve, "pool": ranked[:30], "mask_end": me, "diag": diag}


def is_off(rm):
    """Управление риском без трейлинга: в сетке кода трейлинг отключает trail_atr_mult = 99."""
    return rm["trail_atr_mult"] == TRAIL_OFF


def trail_off_rm(v4):
    """Первый элемент сетки кода с отключённым трейлингом, начальный стоп — как у первого элемента сетки (круг 7, № 76, 77)."""
    g = v4.TREND_RM_GRID_V4
    return next(rm for rm in g if is_off(rm) and rm["initial_sl_mult"] == g[0]["initial_sl_mult"])


def lit_sets(ctx, sid, cfg=None):
    """Фиксированная точка без отбора. По умолчанию — литературная (вариант 17): сигнал — канал 20 / ATR 10 × 3; RM и исполнение — первые элементы сеток кода.
    cfg.point = ugol — «медленный угол» (канал 25; ATR 20 × 3,5); cfg.trail_off — RM с отключённым трейлингом. Данных обучения точка не читает."""
    sp = (UGOL_SP if cfg is not None and cfg.point == "ugol" else LIT_SP)[sid]
    rm = trail_off_rm(ctx.v4) if cfg is not None and cfg.trail_off else ctx.v4.TREND_RM_GRID_V4[0]
    return [(dict(sp), rm, ctx.swf.expand_grid(ctx.v4.EXEC_GRID_DAILY)[0], 0.0)]


def gate_vote(s, k):
    """Порог голосования (круг 6): позиция открыта (+1 / −1), только если за неё не менее k наборов матрицы s (наборы × бары); иначе ноль. k должно быть больше половины
    наборов — тогда обе стороны пройти порог не могут (простое большинство из 10 — это 6, а не 7)."""
    if 2 * k <= len(s) or len(s) < k:
        raise ValueError(f"порог {k} из {len(s)} наборов: нужно k > n/2 и k ≤ n")
    return (np.sum(s > 0, axis=0) >= k).astype(float) - (np.sum(s < 0, axis=0) >= k).astype(float)


def ret_per_exposure(net, pos):
    """Доходность на единицу экспозиции (круг 6, № 67): Σ net / Σ |позиции| внутри окна; позиции нет (Σ |позиции| = 0) — 0."""
    e = float(np.abs(pos).sum())
    return float(np.sum(net)) / e if e > 0 else 0.0


def combine(stack, k):
    """Ансамбль матрицы позиций (наборы × бары). Голосование большинства — как в коде (:627-631): доля наборов в позиции > 0,5, знак — по сумме."""
    if k in GATE:
        return gate_vote(stack[:10], GATE[k])
    if k in ("vote10", "vote30", "vote100", "gridvote"):
        n = {"vote10": 10, "vote30": 30, "vote100": 100}.get(k, len(stack))
        s = stack[:n]
        return np.where(np.mean(np.abs(s), axis=0) > 0.5, 1.0, 0.0) * np.sign(np.sum(s, axis=0))
    if k == "single":
        return stack[0]
    return np.mean(stack if k == "gridmean" else stack[:STEP[k]], axis=0)


def positions(ctx, sid, sets, kinds, test_end):
    """Позиции ансамбля по наборам (бэктест до test_end, как approach_a_v4): {вид ансамбля: массив}. Голосование — как в коде (:627-631)."""
    tp = []
    for sp, rm, ep, _ in sets[:max(NSETS.get(k, 10) for k in kinds)]:
        sig, ex = ctx.sig(sid, sp)
        raw, _ = ctx.swf.dispatch_bt_atr_v3(sid, sig, ex, ctx.close, ctx.high, ctx.low, ctx.ind, rm, ctx.swf.WARMUP, test_end, 1)
        tp.append(ctx.exec_(sid, sp, raw, ep))
    stack = np.array(tp)
    return {k: combine(stack, k) for k in kinds}


def grid_positions(ctx, sid, kinds, slow=False):
    """Без отбора (круг 2, № 35–36): все комбинации грубой сетки (сигналы × каждая 3-я комбинация риска), исполнение — первый элемент сетки (как LIT).
    Ничто не зависит от обучения, комиссии и года; бэктест причинный, поэтому один прогон до конца данных годен для всех лет.
    slow (круг 7, № 78): только «медленная» половина сигналов (`SLOW_SIG`: S3 — канал ≥ 20; S4 — множитель ATR ≥ 3)."""
    swf, v4 = ctx.swf, ctx.v4
    ep0 = swf.expand_grid(v4.EXEC_GRID_DAILY)[0]
    sigs = [sp for sp in swf.expand_grid(swf.SIGNAL_GRIDS[sid]) if not slow or SLOW_SIG[sid](sp)]
    stack = np.array([ctx.exec_(sid, sp, ctx.bt(sid, sp, rm, ctx.n), ep0) for sp in sigs for rm in coarse_rm_of(v4)])
    return {k: combine(stack, k) for k in kinds}


def eval_sets(ctx, sid, sets, cfg, Y):
    """Критерии наборов (sp, rm, ep) на обучающем окне бумаги: [(Шарп, суммы net по календарным годам, максимальная просадка)] или None, если окна нет.
    Для критерия «Шарп портфеля» (cfg.common == "port") четвёртым элементом — дневной ряд net внутри маски (даты — `eval_dates`)."""
    w = window(ctx, Y, cfg)
    if w is None:
        return None
    start, te, me = w
    mask = make_mask(ctx.n, start, me)
    rate = train_rate(ctx, start, me, Y) if cfg.common in RATE_COMMON else None
    raw, out = {}, []
    for sp, rm, ep in sets:
        k = (tuple(sorted(sp.items())), str(sorted(rm.items())))
        if k not in raw:
            raw[k] = ctx.bt(sid, sp, rm, te)
        pos = ctx.exec_(sid, sp, raw[k], ep)
        rec = (ctx.v4.calc_sharpe_v4(pos, ctx.lr, mask, sqrt(252), cfg.comm), year_sums(ctx, pos, mask, cfg.comm),
               ctx.v4.compute_max_dd(pos, ctx.lr, mask, cfg.comm))
        x = extra_of(ctx, cfg, pos, mask, rate)
        out.append(rec if x is None else rec + (x,))
    return out


def extra_of(ctx, cfg, pos, mask, rate):
    """Четвёртый элемент записи критериев набора — то, что нужно способу выбора общих параметров: port — ряд net; rankx — избыточный Шарп (ставка до
    1 января Y); rankw — Шарп с экспоненциальными весами дней; cell — Шарпы календарных лет обучения. Остальным способам — None."""
    c = cfg.common
    if c == "port":
        return net_series(ctx, pos, mask, cfg.comm)
    if c == "rank_mede":
        return ret_per_exposure(net_series(ctx, pos, mask, cfg.comm), pos[mask])
    if c in RATE_COMMON:
        return excess_sharpe(pos[mask], ctx.lr[mask], cfg.comm, *rate)
    if c == "rankw":
        return weighted_sharpe(net_series(ctx, pos, mask, cfg.comm))
    if c == "cell":
        return cell_sharpes(net_series(ctx, pos, mask, cfg.comm), ctx.years[mask])
    return None


def net_series(ctx, pos, mask, comm):
    """Дневной net внутри маски: pos·lr − |Δpos|·comm (Δpos — внутри маски, как calc_sharpe_v4)."""
    p = pos[mask]
    return p * ctx.lr[mask] - np.abs(np.diff(p, prepend=0.0)) * comm


def eval_dates(ctx, Y, cfg):
    """Даты (int64) дней маски обучения бумаги для года Y — ось рядов net критерия «Шарп портфеля»."""
    w = window(ctx, Y, cfg)
    return None if w is None else ctx.dates[w[0]:w[2]].values.astype("datetime64[ns]").astype("int64")


def grid_pool(ctx, sid):
    """Пул общих параметров № 52 (OBW): вся грубая сетка — сигналы × каждая 3-я комбинация управления риском, исполнение — первый элемент сетки
    (как в LIT и VSE). Без отбора по бумагам; критерий в записи — 0."""
    swf, v4 = ctx.swf, ctx.v4
    ep0 = swf.expand_grid(v4.EXEC_GRID_DAILY)[0]
    return [(sp, rm, ep0, 0.0) for sp in swf.expand_grid(swf.SIGNAL_GRIDS[sid]) for rm in coarse_rm_of(v4)]


def rows_for(ctx, sid, arrs):
    """Строки формата daily_positions: arrs {год: массив позиций}; 2026 — массив 2025, как run_v4_2026_fix."""
    swf, sname, rows = ctx.swf, ctx.swf.STRATEGY_NAMES[sid], []
    ys26 = swf._year_bounds(ctx.dates, 2026)[0]
    for y in sorted(arrs):
        s, e = swf._year_bounds(ctx.dates, y)[0], swf._year_bounds(ctx.dates, y + 1)[0]
        rows.extend(PL._rows(ctx.dates, sname, ctx.ticker, "A", y, arrs[y], ctx.lr, s, e))
    if 2025 in arrs and ys26 < ctx.n:
        rows.extend(PL._rows(ctx.dates, sname, ctx.ticker, "A", 2026, arrs[2025], ctx.lr, ys26, ctx.n))
    return rows


def stage1(ctx, cfg, kinds):
    """Отбор по бумаге для всех (стратегия, год). Возвращает {sel: {(sid, Y): запись}, rows: {вид: строки}, params: [...]}.
    Для общих параметров (cfg.common) позиции не строятся — только пулы."""
    sel, arrs = {}, {k: {sid: {} for sid in SIDS} for k in kinds}
    years = cfg.years or YEARS
    for sid in SIDS:
        if cfg.vse:
            g = grid_positions(ctx, sid, kinds, cfg.slow)
            for Y in years:
                sel[(sid, Y)] = {"top10": [], "reserve": False, "pool": [], "mask_end": None}
                for k, a in g.items():
                    arrs[k][sid][Y] = a
            continue
        for Y in years:
            if cfg.window == "fixed" and Y != years[0]:
                sel[(sid, Y)] = sel.get((sid, years[0]))
            elif cfg.lit:
                sel[(sid, Y)] = {"top10": lit_sets(ctx, sid, cfg), "reserve": False, "pool": [], "mask_end": None}
            elif cfg.pool == "grid":
                w = window(ctx, Y, cfg)
                sel[(sid, Y)] = None if w is None else {"top10": [], "reserve": False, "pool": grid_pool(ctx, sid), "mask_end": w[2]}
            else:
                w = window(ctx, Y, cfg)
                sel[(sid, Y)] = None if w is None else select(ctx, sid, cfg, *w, Y=Y)
            rec = sel[(sid, Y)]
            if rec is None or cfg.common:
                continue
            te = ctx.swf._year_bounds(ctx.dates, Y + 1)[1] if Y < 2026 else ctx.n
            for k, a in positions(ctx, sid, rec["top10"], ["single"] if cfg.lit else kinds, te).items():
                arrs[k if not cfg.lit else kinds[0]][sid][Y] = a
    return sel, arrs


def final_rows(ctx, arrs_k):
    return [r for sid in SIDS for r in rows_for(ctx, sid, arrs_k[sid])]


def diag_records(ctx, sel):
    """Диагностика отбора по (бумага, стратегия, год): размеры сеток, сколько комбинаций прошли каждое условие фильтра, окно обучения."""
    out = []
    for (sid, Y), rec in sel.items():
        if rec is None or "diag" not in rec:
            continue
        d = dict(rec["diag"])
        d.update({"ticker": ctx.ticker, "strategy": sid, "test_year": Y, "reserve": rec["reserve"],
                  "first_train_date": str(ctx.dates[d.pop("start")].date()), "last_train_date": str(ctx.dates[d.pop("mask_end") - 1].date())})
        out.append(d)
    return out


def param_records(ctx, sel):
    """Записи для params.csv: (стратегия, бумага, год, резерв, дата последнего бара обучения, top10)."""
    out = []
    for (sid, Y), rec in sel.items():
        if rec is None or rec["mask_end"] is None:
            continue
        out.append((ctx.swf.STRATEGY_NAMES[sid], ctx.ticker, Y, rec["reserve"], str(ctx.dates[rec["mask_end"] - 1].date()), rec["top10"]))
    return out
