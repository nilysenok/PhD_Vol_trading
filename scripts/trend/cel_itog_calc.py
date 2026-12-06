"""Т-004, Л26: счёт на барах ворот ТОЛЬКО для пары открытия 13 (правило V — двойной моментум): воспроизведение сохранённых рядов, «без каждой бумаги», сдвиг параметров на шаг.
Бары ворот читаются внутри `D.gate()` одной загрузкой рынка `cel_dannye3.load_market3("vorota")` (до 03.02.2026; позже 27.02.2026 не читается никогда).
Каждый сдвиг параметра — «просмотр устойчивости»: строка в `cel/ustoj_prosmotry.csv` (только дописывание); в счёт открытий ворот просмотр не входит.
Результат счёта — `cel/itog/gate_calc.json`; документ и `--check` читают его и сохранённые ряды, к барам ворот не возвращаются."""
from __future__ import annotations

import csv
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_itog_lib as L  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run2 as R2  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402

MOM = 63                                          # окно относительного моментума пары 13 (`cel_sel5.MOM`)
JCOLS = ["time", "strat", "param", "from", "to", "name", "sharpe", "ret", "expo", "tpy", "dd", "wr_t", "mera_t", "sharpe_next", "ret_next"]
# сдвиги на один шаг по одному параметру: (параметр, значения, поле точки / аргумент)
SHIFTS = {"S3": [("N канала (M = N)", (25, 100), "a"), ("число бумаг", (3,), "n"), ("окно отбора", (42, 126), "mom"), ("окно абсолютного фильтра", (126,), "la")],
          "S4": [("период ATR p", (20, 80), "a"), ("множитель m", (2, 4), "b"), ("число бумаг", (3,), "n"), ("окно отбора", (42, 126), "mom"), ("окно абсолютного фильтра", (63, 252), "la")]}


def spec_of(pt):
    """Параметры правила V точки: число бумаг, окно отбора, окно абсолютного фильтра."""
    return {"n": pt.o("top"), "mom": MOM, "la": pt.la}


def select_v(mk, n, mom, la, excl=(), flags=None):
    """{месяц: булев вектор 17}: N сильнейших за `mom` сессий (по закрытиям до прошлой сессии), прошедшие абсолютный фильтр за `la` сессий; бумаги `excl` (индексы) не участвуют;
    не прошедшая фильтр не заменяется. При excl = () и mom = 63 совпадает с `cel_sel5.select_v`."""
    flags = SEL4.abs_flags(mk, la) if flags is None else flags
    out = {}
    for key, f in SEL4.first_sessions(mk.cal["D"], "M").items():
        sc = SEL4.mom_scores(mk, f, mom)
        for j in excl:
            sc[j] = -np.inf
        out[key] = SEL4.combine_abs(sc, SEL4.abs_pass(mk, f, flags), n)
    return out


def v_wides(mk, pt, n, mom, la, excl=(), cache=None):
    """Пара Wide (close, next) и отбор для правила V: состояние базы × маска отбора × k (k = 17/N, веса 1/N). `pt` — точка кругов 5 (P5) либо её копия со сдвинутыми a, b."""
    st = R4.states(mk, pt, cache)
    sel = select_v(mk, n, mom, la, excl)
    k = R2.weight_k(n, "1/N")
    ser = {t: M.bar_series(mk.bars[pt.tf][t], s * SEL4.bar_mask(mk.bars[pt.tf][t], sel, D.TICKERS.index(t), "M") * k) for t, s in st.items()}
    wc, wn = M.to_wide(mk, pt.tf, ser, "close"), M.to_wide(mk, pt.tf, ser, "next")
    wc.scale = wn.scale = k
    return wc, wn, sel


def shifted_variants(strat, pt):
    """Точки сдвига: [(параметр, было, стало, точка, n, mom, la)] — на один шаг по одному параметру."""
    base = {**spec_of(pt), "a": pt.a, "b": pt.b}
    out = []
    for label, vals, key in SHIFTS[strat]:
        for v in vals:
            kw = {**spec_of(pt)}
            p2 = pt
            if key in ("a", "b"):
                p2 = replace(pt, **{key: v})
            else:
                kw[key] = v
            out.append((label, base[key], v, p2, kw["n"], kw["mom"], kw["la"]))
    return out


def append_journal(path, rows):
    """Дописать строки журнала просмотров устойчивости (создаёт файл с заголовком; прежние строки не меняются)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=JCOLS)
        if new:
            w.writeheader()
        w.writerows(rows)


L33_TAG = "Л33:"            # метка в столбце `param` строк итога 2 (Л33, `cel_itog2_gate`): журнал общий, итог Т-004 (`CEL_ITOG.md`, `--check`, тесты Л26) эти строки не видит
L35_TAG = "Л35:"            # метка просмотров итога 3 (Л35, `cel_itog3`): журнал Т-004 их тоже не видит


def read_journal_all(path):
    """Все строки журнала просмотров устойчивости (Т-004 и Л33)."""
    p = Path(path)
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_journal(path):
    """Строки журнала просмотров итога Т-004 (без строк Л33, метка `L33_TAG` в `param`)."""
    return [r for r in read_journal_all(path) if not r["param"].startswith((L33_TAG, L35_TAG))]


def run_shifts(mk, kr, pts, journal, now=None, cache=None):
    """Сдвиги параметров пары (pts = {S3: точка, S4: точка}): счёт на рынке `mk`, все строки — в журнал `journal` ДО возврата. Возвращает список строк (то же, что в журнале)."""
    rows = []
    t = (now or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    for strat in ("S3", "S4"):
        for label, was, to, p2, n, mom, la in shifted_variants(strat, pts[strat]):
            wc, wn, _ = v_wides(mk, p2, n, mom, la, cache=cache)
            r = L.full_ind(wc, wn, kr, strat)
            rows.append({"time": t, "strat": strat, "param": label, "from": was, "to": to, "name": pts[strat].name, **{k: r[k] for k in JCOLS[6:]}})
    append_journal(journal, rows)
    return rows


def run_without(mk, kr, pts, cache=None):
    """«Без каждой бумаги»: бумага исключена из отбора и из портфеля (её ряд — нули, остальные бумаги отобраны из 16): {S3: {бумага: показатели}, S4: …}."""
    out = {}
    for strat in ("S3", "S4"):
        pt, sp = pts[strat], spec_of(pts[strat])
        out[strat] = {}
        for j, t in enumerate(D.TICKERS):
            wc, wn, _ = v_wides(mk, pt, sp["n"], sp["mom"], sp["la"], excl=(j,), cache=cache)
            r = L.full_ind(wc, wn, kr, strat)
            out[strat][t] = {k: r[k] for k in ("sharpe", "ret", "mera_t", "sharpe_next", "ret_next")}
    return out


def same_wide(a, b):
    """Максимум |разности| по позициям, доходностям, комиссии и входам: `a` (счёт на рынке) — на днях окна ворот, `b` (сохранённый ряд) — целиком; календари и маски бумаг обязаны совпасть."""
    r = M.rows_of(a, *L.WIN)
    if int(r.sum()) != len(b.dates) or (a.dates[r] != b.dates).any() or (a.M[r] != b.M).any():
        return float("inf")
    return float(max(np.abs(x[r] - y).max() for x, y in ((a.P, b.P), (a.G, b.G), (a.C, b.C), (a.E, b.E))))


def run_gate(mk, kr, pts, saved, journal, now=None):
    """Весь счёт на барах ворот: воспроизведение сохранённых рядов пары 13 (иначе отказ), доли месяцев в отборе, «без каждой бумаги», сдвиги (журнал). Возвращает словарь для JSON."""
    cache, base, shares, diff = {}, {}, {}, {}
    for strat in ("S3", "S4"):
        sp = spec_of(pts[strat])
        wc, wn, sel = v_wides(mk, pts[strat], sp["n"], sp["mom"], sp["la"], cache=cache)
        diff[strat] = max(same_wide(wc, saved[strat][0]), same_wide(wn, saved[strat][1]))
        if not diff[strat] <= 1e-9:
            raise SystemExit(f"{strat}: пересчёт не воспроизводит сохранённый ряд открытия 13 (максимум |Δ| = {diff[strat]})")
        base[strat] = L.full_ind(wc, wn, kr, strat)
        s, n = SEL4.shares(sel, "M", *L.WIN)
        shares[strat] = {"share": s, "months": n}
    return {"bars_last": str(mk.last.date()), "reproduce_maxdiff": diff, "base": base, "shares": shares, "without": run_without(mk, kr, pts, cache),
            "shifts": run_shifts(mk, kr, pts, journal, now, cache)}
