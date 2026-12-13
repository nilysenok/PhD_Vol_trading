"""Л15: устойчивость лучшего из 56 — движковые части: наборы из params.csv, сдвиг параметров сигнала на шаг сетки, «без бумаги» с повторным отбором общих
параметров. Тот же движок (`chest_run`, `chest_sel`), тот же отбор; ничего не подбирается. Данные позже 27.02.2026 не читаются."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a_itog_lib as AI  # noqa: E402
import chest_lib as CL  # noqa: E402
import chest_run as CR  # noqa: E402
import chest_sel as CS  # noqa: E402


def norm(rows):
    """Строки движка (список кортежей) → позиции формата `read_pos` (2022–2025, A, S3/S4)."""
    q = AI._norm_v4(CR.to_pos(rows))
    return q[q["date"] <= min(AI.END1, AI.L.CUTOFF)].reset_index(drop=True)


def _clean(d):
    return {k: v for k, v in d.items() if v is not None and not (isinstance(v, float) and np.isnan(v))}


def same_set(a, b):
    """Равенство наборов параметров без учёта отсутствующих значений (None ≡ NaN ≡ нет ключа); 25 == 25.0."""
    a, b = _clean(a), _clean(b)
    return a.keys() == b.keys() and all(a[k] == b[k] for k in a)


def restore(path, swf, v4):
    """{(стратегия, бумага): {(sid, Y): [(sp, rm, ep, критерий)] по рангу}} — наборы params.csv, восстановленные из сеток кода: значения берутся из сеток
    (типы как в коде), а не из csv (там int превращается в float). Набор, которого нет в сетках, — ошибка."""
    d = pd.read_csv(path, float_precision="round_trip")
    sig = {sid: swf.expand_grid(swf.SIGNAL_GRIDS[sid]) for sid in CS.SIDS}
    rm_g, ep_g = v4.TREND_RM_GRID_V4, swf.expand_grid(v4.EXEC_GRID_DAILY)

    def pick(row, pre, cands):
        want = {c[len(pre):]: row[c] for c in d.columns if c.startswith(pre) and pd.notna(row[c])}
        hit = [x for x in cands if same_set(x, want)]
        if not hit:
            raise ValueError(f"набор {pre}{want} не найден в сетках кода")
        return hit[0]
    out = {}
    for _, r in d.sort_values(["strategy", "ticker", "test_year", "rank"]).iterrows():
        sid = r["strategy"][:2]
        out.setdefault(r["ticker"], {}).setdefault((sid, int(r["test_year"])), []).append(
            (pick(r, "sp_", sig[sid]), pick(r, "rm_", rm_g), pick(r, "ep_", ep_g), float(r["criterion_train"])))
    return out


def positions_from(pool, cfg, chosen, tickers):
    """Позиции по наборам: chosen {бумага: {(sid, Y): наборы}} → позиции формата `read_pos` (стратегии — только те, что есть в chosen)."""
    r3 = sorted(pool.imap_unordered(CR.t_pos, [(t, cfg, chosen[t]) for t in tickers]), key=lambda x: x[0])
    return norm([r for x in r3 for r in x[1]])


def shift_sets(sets, vals, param, step):
    """Сдвиг параметра сигнала `param` каждого набора на `step` шагов (±1) по отсортированным значениям сетки; у края сетки сдвига нет — набор остаётся
    как был. Возвращает (наборы, сколько сдвинуто)."""
    out, moved = [], 0
    for sp, rm, ep, k in sets:
        i = vals.index(sp[param]) + step
        if 0 <= i < len(vals):
            out.append((dict(sp, **{param: vals[i]}), rm, ep, k))
            moved += 1
        else:
            out.append((sp, rm, ep, k))
    return out, moved


def shifted(chosen, sid, grid_vals, param, step):
    """chosen со сдвигом параметра `param` стратегии sid во всех наборах всех бумаг и лет; другая стратегия из chosen убрана. Возвращает (chosen', сдвинуто, всего)."""
    res, moved, total = {}, 0, 0
    for t, byk in chosen.items():
        res[t] = {}
        for (s, Y), sets in byk.items():
            if s == sid:
                res[t][(s, Y)], m = shift_sets(sets, grid_vals, param, step)
                moved, total = moved + m, total + len(sets)
    return res, moved, total


def scenarios(swf):
    """Сдвиги сигнала: по каждому параметру сетки каждой стратегии ±1 шаг при прочих равных (S3: канал; S4: период ATR, множитель)."""
    return [(sid, p, sorted(vals), st) for sid in CS.SIDS for p, vals in swf.SIGNAL_GRIDS[sid].items() for st in (-1, 1)]


def reindex_evals(evals, union_full, union_sub):
    """Критерии наборов подмножества пула: evals — список по наборам `union_full` (одна бумага, один (sid, Y)) → список по наборам `union_sub` (по ключу набора)."""
    pos = {CR._skey(*s): i for i, s in enumerate(union_full)}
    return [evals[pos[CR._skey(*s)]] for s in union_sub]


def selection_state(pool, cfg, tickers):
    """Один раз: отбор по бумагам (пулы) и оценка объединённого пула на обучении каждой бумаги — как в `chest_run.run_common`."""
    r1 = sorted(pool.imap_unordered(CR.t_stage1, [(t, cfg, [cfg.ensemble]) for t in tickers]), key=lambda x: x[0])
    pools = {x[0]: x[1] for x in r1}
    union = {sy: CR.union_sets(pools, sy, tickers) for sy in next(iter(pools.values()))}
    r2 = sorted(pool.imap_unordered(CR.t_eval, [(t, cfg, union) for t in tickers]), key=lambda x: x[0])
    return {"pools": pools, "union": union, "evals": {x[0]: x[1] for x in r2}, "dates": {x[0]: x[3] for x in r2}}


def choose_without(cfg, st, excluded):
    """Общие наборы, выбранные без бумаги `excluded` (None — все 17: контроль): пул — объединение пулов остальных бумаг, ранги — по остальным бумагам.
    Возвращает ({(sid, Y): наборы}, список оставшихся бумаг)."""
    rest = [t for t in st["pools"] if t != excluded]
    pools = {t: st["pools"][t] for t in rest}
    ev = {}
    for t in rest:
        ev[t] = {sy: (None if st["evals"][t][sy] is None else reindex_evals(st["evals"][t][sy], st["union"][sy], CR.union_sets(pools, sy, rest)))
                 for sy in st["union"]}
    return CR.choose_common(cfg, pools, ev, rest, {t: st["dates"][t] for t in rest}), rest


def positions_without_selection(pool, cfg, st, excluded):
    """Позиции остальных бумаг, когда `excluded` исключена и из отбора общих наборов (способ 2 «без бумаги»)."""
    chosen, rest = choose_without(cfg, st, excluded)
    return positions_from(pool, cfg, {t: CR.chosen_for(cfg, chosen, t) for t in rest}, rest)


if __name__ == "__main__":
    s, m = shift_sets([({"w": 15}, {}, {}, 0.0), ({"w": 25}, {}, {}, 0.0)], [10, 15, 20, 25], "w", 1)
    assert [x[0]["w"] for x in s] == [20, 25] and m == 1                   # у края сетки (25) сдвига нет
    assert same_set({"a": 1.0, "b": None}, {"a": 1}) and not same_set({"a": 1}, {"a": 2})
    print("OK")
