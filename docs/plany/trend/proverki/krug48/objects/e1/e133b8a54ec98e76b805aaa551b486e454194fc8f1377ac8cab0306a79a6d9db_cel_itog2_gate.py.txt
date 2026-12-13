"""Т-005, Л33: счёт на барах ворот ТОЛЬКО для пары открытия 29 (выход перед дивидендной отсечкой `exd` под отбором трёх сильнейших за 63 сессии) и её сдвигов: воспроизведение сохранённых рядов,
«без каждой бумаги», сдвиг параметров на шаг, вариант «дивиденд получен» (`dv`), вариант без выхода (то же, но позиция через отсечку держится), счёт отсечек на позицию, доли дней в отборе.
Бары ворот читаются внутри `D.gate()` одной загрузкой (`cel_dannye3.load_market3("vorota")` и свод дивидендов `Bundle`); счёт — на загруженном рынке. Каждый просмотр — строка в `cel/ustoj_prosmotry.csv`
(только дописывание, метка «Л33:» в столбце `param`) ДО возврата; в открытия ворот просмотры не входят и в `vorota.csv` не пишутся. Журнал Т-004 (`cel_itog_calc.read_journal`) строки Л33 не видит."""
from __future__ import annotations

import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_div as DIV  # noqa: E402
import cel_grid10 as G10  # noqa: E402
import cel_itog2_calc as C2  # noqa: E402
import cel_itog_calc as CALC  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run2 as R2  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run10 as R10  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402

JOURNAL = R.CEL / "ustoj_prosmotry.csv"
TAG = CALC.L33_TAG + " "
SHIFTS = {"S3": [("N канала (M = N)", "a", (25, 100)), ("число бумаг", "top", (2, 4)), ("окно отбора", "lm", (42, 126))],
          "S4": [("период ATR p", "a", (20, 80)), ("множитель m", "b", (2, 4)), ("число бумаг", "top", (2, 4)), ("окно отбора", "lm", (42, 126))]}


def strip_events(mk):
    """Тот же рынок без дивидендов и без масок отсечки: сигнал и отбор — на скорректированном ряду, позиция через отсечку держится, дивиденд не зачисляется."""
    return replace(mk, bars={tf: {t: replace(b, div=None, cm=None, xc=None) for t, b in per.items()} for tf, per in mk.bars.items()})


def select_excl(mk, pt, excl):
    """{месяц: булев вектор 17}: N сильнейших за `pt.lm` сессий (по закрытиям до прошлой сессии); бумаги `excl` (индексы) не участвуют и не заменяются «следующими»: отбор из остальных."""
    out = {}
    for key, f in SEL4.first_sessions(mk.cal["D"], pt.per).items():
        sc = SEL4.mom_scores(mk, f, pt.lm)
        for j in excl:
            sc[j] = -np.inf
        out[key] = SEL4.top_mask(sc, pt.o("top"))
    return out


def variant_wides(mk, pt, excl=(), cache=None):
    """Пара Wide (close, next) точки круга 4 (`pt` — основа `src` точки с дивидендным правилом) на рынке `mk` (с масками отсечки — выход перед отсечкой) и позиции баров до масок отсечки {бумага: массив}.
    excl — индексы бумаг, исключённых из отбора и из портфеля (их ряд — нули). При excl = () пара равна `cel_run4.wides4`."""
    st = R4.states(mk, pt, cache)
    sel = select_excl(mk, pt, excl) if excl else SEL4.select4(mk, pt)
    k = R2.weight_k(pt.o("top"), pt.wts)
    pos = {t: s * SEL4.bar_mask(mk.bars[pt.tf][t], sel, D.TICKERS.index(t), pt.per) * k for t, s in st.items()}
    ser = {t: M.bar_series(mk.bars[pt.tf][t], s) for t, s in pos.items()}
    wc, wn = M.to_wide(mk, pt.tf, ser, "close"), M.to_wide(mk, pt.tf, ser, "next")
    wc.scale = wn.scale = k
    return wc, wn, pos


def shifted_points(strat, src):
    """[(параметр, было, стало, точка)] — сдвиг на шаг по одному параметру (`SHIFTS`)."""
    out = []
    for label, key, vals in SHIFTS[strat]:
        for v in vals:
            if key == "top":
                p2, was = replace(src, opts=tuple((k, v if k == "top" else x) for k, x in src.opts)), src.o("top")
            else:
                p2, was = replace(src, **{key: v}), getattr(src, key)
            out.append((label, was, v, p2))
    return out


def journal_row(now, strat, param, was, to, name, cp):
    """Строка журнала просмотров (столбцы Т-004; `ret`, `tpy` — календарная шкала, `mera_t` — мера `mera_k` основного периода) по `compact`."""
    c, n = cp[C2.MAIN]["c"], cp[C2.MAIN]["n"]
    return {"time": now, "strat": strat, "param": TAG + param, "from": was, "to": to, "name": name, "sharpe": c["sharpe"], "ret": c["ret_k"], "expo": c["expo"], "tpy": c["tpy_k"], "dd": c["dd"],
            "wr_t": c["wr_t"], "mera_t": c["mera_k"], "sharpe_next": n["sharpe"], "ret_next": n["ret_k"]}


def log_view(journal, rows, now, strat, param, was, to, name, wc, wn, kr):
    """Один просмотр: показатели по рядам, строка — в журнал СРАЗУ (до следующего просмотра); возвращает compact."""
    cp = C2.compact(wc, wn, kr, strat)
    row = journal_row(now, strat, param, was, to, name, cp)
    CALC.append_journal(journal, [row])
    rows.append(row)
    return cp


def day_shares(mk, sel, key, per="M"):
    """Доля дней окна `key` (сессии календаря), в которые бумага отобрана: {бумага: доля}."""
    _, start, end, _ = next(p for p in K.PERIODS if p[0] == key)
    cal = mk.cal["D"]
    keys = SEL4.period_key(cal[(cal >= np.datetime64(start)) & (cal <= np.datetime64(end))], per)
    return {t: float(np.mean([bool(sel[x][j]) if x in sel else False for x in keys])) for j, t in enumerate(D.TICKERS)}


def event_stats(bundle, mk, pos, tf, key=C2.MAIN):
    """Отсечки окна: сколько всего (день отсечки — первый день бумаги после последнего дня с дивидендом — в окне), на сколько пришлась позиция точки (до масок: состояние × отбор на закрытии последнего
    дня с дивидендом ненулевое), доля падения цены от позиции портфеля (Σ вес позиции / 17 × дивиденд / закрытие накануне, п.п. за период и в год), средняя доходность выплаты на такую позицию, %."""
    _, start, end, years = next(p for p in K.PERIODS if p[0] == key)
    tot = held = 0
    pp, ys = 0.0, []
    for t, e in bundle.ev.items():
        db, b = mk.bars["D"].get(t), mk.bars[tf].get(t)
        if db is None or b is None:
            continue
        g, ok = DIV.gap_index(db.days, e["cum"].values)
        last = DIV.last_of_day(b)
        rc = db.c if db.rc is None else db.rc
        for gi, dps in zip(g[ok], e["dps"].values[ok]):
            gap = db.days[gi]
            if not (np.datetime64(start) <= gap <= np.datetime64(end)):
                continue
            idx = np.flatnonzero(last & (b.day == db.days[gi - 1]))
            if not len(idx):
                continue
            tot += 1
            w = abs(float(pos[t][idx[0]]))
            if w > 0:
                held += 1
                y = float(dps / rc[gi - 1])
                pp += w / M.NT * y * 100
                ys.append(y * 100)
    return {"events": tot, "held": held, "avoid_pp": pp, "avoid_pp_year": pp / years, "yield_held": float(np.mean(ys)) if ys else None}


def months_differ(mk_raw, mk_adj, pt, key=C2.MAIN):
    """П19: месяцы окна, в которых отбор на скорректированных закрытиях (под `exd`) отличается от отбора на сырых (основа): (месяцев, отличающихся)."""
    _, start, end, _ = next(p for p in K.PERIODS if p[0] == key)
    k0, k1 = (int(SEL4.period_key(np.array([x], "datetime64[D]"), pt.per)[0]) for x in (start, end))
    a, b = SEL4.select4(mk_raw, pt), SEL4.select4(mk_adj, pt)
    keys = [k for k in a if k0 <= k <= k1]
    return {"months": len(keys), "differ": sum(bool((a[k] != b[k]).any()) for k in keys)}


def run_gate(bundle, kr, pts, saved, journal=JOURNAL, now=None, log=print):
    """Весь счёт на барах ворот для пары `pts` ({S3: точка, S4: точка} с дивидендным правилом `exd`; `saved` — сохранённые ряды открытия). Воспроизведение сохранённых рядов обязано быть точным (иначе отказ).
    Возвращает словарь для JSON: base, without, shifts, B (без выхода), dv, shares, events, sel_months, views (строки журнала)."""
    t0 = (now or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    mk, cache, rows = bundle.market("exd"), bundle.cache("exd"), []
    out = {"bars_last": str(bundle.mk.last.date()), "reproduce_maxdiff": {}, "base": {}, "without": {}, "shifts": [], "B": {}, "dv": {}, "shares": {C2.MAIN: {}, C2.P25: {}}, "events": {}, "sel_months": {}}
    all_pts = G10.all_by_name10()
    for s in C2.STRATS:
        pt, src = pts[s], all_pts[pts[s].src]
        wc, wn, pos = variant_wides(mk, src, (), cache)
        out["reproduce_maxdiff"][s] = None if saved is None else max(CALC.same_wide(wc, saved[s][0]), CALC.same_wide(wn, saved[s][1]))      # None — сухой прогон на разработке (сохранённых рядов нет)
        if saved is not None and not out["reproduce_maxdiff"][s] <= 1e-9:
            raise SystemExit(f"{s}: пересчёт не воспроизводит сохранённый ряд открытия (максимум |Δ| = {out['reproduce_maxdiff'][s]})")
        out["base"][s] = log_view(journal, rows, t0, s, "воспроизведение пары", "", "", pt.name, wc, wn, kr)
        sel = SEL4.select4(mk, src)
        for key in out["shares"]:
            out["shares"][key][s] = day_shares(mk, sel, key)
        out["events"][s] = event_stats(bundle, mk, pos, src.tf)
        out["sel_months"][s] = months_differ(bundle.mk, mk, src)
        bc, bn, _ = variant_wides(strip_events(mk), src, (), cache)
        out["B"][s] = log_view(journal, rows, t0, s, "без выхода перед отсечкой (скорректированные сигнал и отбор, дивиденд не зачислен)", "", "", src.name, bc, bn, kr)
        log(f"  {s}: воспроизведено, отсечки и вариант без выхода посчитаны")
    for s in C2.STRATS:
        src = all_pts[pts[s].src]
        for label, was, to, p2 in shifted_points(s, src):
            wc, wn, _ = variant_wides(mk, p2, (), cache)
            cp = log_view(journal, rows, t0, s, label, was, to, pts[s].name, wc, wn, kr)
            out["shifts"].append({"strat": s, "param": label, "from": was, "to": to, "name": pts[s].name, "cp": cp})
        out["without"][s] = {}
        for j, t in enumerate(D.TICKERS):
            wc, wn, _ = variant_wides(mk, src, (j,), cache)
            out["without"][s][t] = log_view(journal, rows, t0, s, "без бумаги", "", t, pts[s].name, wc, wn, kr)
        log(f"  {s}: сдвиги и «без бумаги» посчитаны")
    out["views"] = rows
    return out


def run_dv(bundle, kr, name, strat, journal=JOURNAL, now=None):
    """Вариант «дивиденд получен» (`dv`) точки `name` (точка круга 9–10), когда такой точки нет среди открытий: просмотр по барам ворот, строка в журнал. Возвращает (compact, строка журнала)."""
    t0, pt, rows = (now or datetime.now()).strftime("%Y-%m-%d %H:%M:%S"), G10.all_by_name10()[name], []
    wc, wn = R10.wides10(bundle, pt)
    cp = log_view(journal, rows, t0, strat, "дивиденд получен (dv) вместо выхода перед отсечкой", "exd", "dv", name, wc, wn, kr)
    return cp, rows[0]


if __name__ == "__main__":
    assert shifted_points("S4", G10.all_by_name10()["S4-H4-p40-m3-L-f0+lm63top3wNu"])[0][:3] == ("период ATR p", 40, 20)
    print("OK")
