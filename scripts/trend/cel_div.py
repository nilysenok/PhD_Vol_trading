"""Т-005, Л30: дивиденды круга 9 — загрузка свода, последний день с дивидендом, дивиденд в доходности, прямо скорректированный ряд сигнала, маски отсечки как события (exd, runA, runB).

Правило проекта (`fastbt/dividendy.py`, только чтение; код `fastbt/` не импортируется, правило повторено и сверено на трёх выплатах в тесте): последний день с дивидендом — торговый день на 2 раньше последнего
торгового дня ≤ даты реестра (T+2 по барам; для реестров с 31.07.2023 — на 1, T+1); календарь — дневные бары, собранные из часовых (`mk.cal["D"]`, объединение дней 17 бумаг); день гэпа g — первый день бумаги
после него. Дивиденд после налога (× 0,87) зачисляется тому, кто держал бумагу на закрытии последнего дня с дивидендом (`cel_metr.div_extra`). Ряд сигнала — прямая корректировка: цены всех баров с дня g
делятся на (1 − D / закрытие накануне g) с полным D; прошлое не меняется, будущие выплаты на ряд до выплаты не влияют; корректируются open, high, low, close (объём — нет).
Свод `docs/issledovaniya/div_sverka_svod.csv`: строки режима режутся по дате реестра сразу при чтении (разработка ≤ 2021-12-30; ворота — только внутри `D.gate()`, ≤ 2026-02-03), в память строка позже границы
не попадает; берутся строки `godna_korr` = 1 (для runA, runB — ещё `godna` = 1: дата объявления подтверждена)."""
from __future__ import annotations

import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402

DIV_NALOG = 0.87                                           # доля дивиденда после НДФЛ 13 %
SVOD = D.ROOT / "docs" / "issledovaniya" / "div_sverka_svod.csv"
T1_FROM = np.datetime64("2023-07-31")                      # реестры с этой даты — расчёты T+1
RUN_B_AFTER = 20                                           # runB: сессий после дня отсечки
COLS = ["ticker", "record", "dps", "announce", "godna", "godna_korr"]
# Единицы дивиденда: у VTBR цены ряда приведены поставщиком к единицам после обратного сплита 5000:1 (`data/corporate_actions.csv`, строка VTBR, 2024-07-15, `provider_adjusted`: «цены 2022 г. ~100 руб. уже
# ретроспективно скорректированы»), а размер дивиденда в своде — в прежних единицах: у выплат с датой реестра раньше даты события он умножается на коэффициент (иначе доходность выплаты 0,0003 % вместо 1,3–6 %).
UNIT_FIX = {"VTBR": (np.datetime64("2024-07-15"), 5000.0)}
PLAUS = (0.0005, 0.40)                                     # допустимое отношение дивиденд / закрытие накануне дня отсечки: 0,05 % … 40 %


def cut_date(mode):
    """Последняя дата реестра режима: разработка ≤ 30.12.2021; ворота — 03.02.2026 (только внутри `D.gate()`: иначе PermissionError)."""
    return D.last_day(mode)


def read_svod(mode, path=None):
    """Строки свода с датой реестра ≤ границы режима: строка позже границы отбрасывается при чтении и нигде не сохраняется."""
    last, rows = cut_date(mode), []
    with open(SVOD if path is None else path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rec = pd.Timestamp(r["record_date"])
            if rec > last:
                continue
            rows.append((r["ticker"], rec, float(r["dps_rub"]) * unit_mult(r["ticker"], rec), pd.Timestamp(r["announce_pit"]) if r["announce_pit"] else pd.NaT, int(r["godna"]), int(r["godna_korr"])))
    return pd.DataFrame(rows, columns=COLS)


def unit_mult(ticker, record):
    """Множитель единиц дивиденда (`UNIT_FIX`): у бумаги с обратным сплитом — коэффициент для выплат с датой реестра раньше даты события, иначе 1."""
    fix = UNIT_FIX.get(ticker)
    return fix[1] if fix is not None and np.datetime64(record, "D") < fix[0] else 1.0


def check_events(mk, ev):
    """Проверка правдоподобия при загрузке: дивиденд / закрытие накануне дня отсечки в пределах `PLAUS` (0,05 % … 40 %), иначе явная ошибка с именем бумаги и датой реестра (не подавляется).
    Выплаты, чей день отсечки вне ряда бумаги, не проверяются (в доходность они не входят)."""
    for t, e in ev.items():
        db = mk.bars["D"].get(t)
        if db is None:
            continue
        g, ok = gap_index(db.days, e["cum"].values)
        for gi, dps, rec in zip(g[ok], e["dps"].values[ok], e["record"][ok]):
            r = dps / db.c[gi - 1]
            if not PLAUS[0] <= r <= PLAUS[1]:
                raise ValueError(f"{t}: дивиденд {dps:g} при закрытии накануне {db.c[gi - 1]:g} — {100 * r:.4g} % вне {100 * PLAUS[0]:g} … {100 * PLAUS[1]:g} % (реестр {rec.date()}); проверить единицы свода")


def last_cum(record, cal):
    """Последний день с дивидендом по датам реестра (массив datetime64[D]) на календаре cal: T+2 по барам, с 2023-07-31 — T+1; реестр позже последнего дня календаря или раньше начала — NaT."""
    rec = np.asarray(record, "datetime64[D]")
    i = np.searchsorted(cal, rec, side="right") - 1
    lag = np.where(rec >= T1_FROM, 1, 2)
    ok = (i - lag >= 0) & (rec <= cal[-1])
    out = np.full(len(rec), np.datetime64("NaT"), "datetime64[D]")
    out[ok] = cal[i[ok] - lag[ok]]
    return out


def events_by_ticker(df, cal):
    """{бумага: события} из строк свода: `godna_korr` = 1, дивиденд > 0, бумага из 17; столбцы cum (последний день с дивидендом), dps, announce, godna. Строки вне календаря (cum = NaT) не входят."""
    d = df[(df["godna_korr"] == 1) & (df["dps"] > 0) & df["ticker"].isin(D.TICKERS)].copy()
    d["cum"] = last_cum(d["record"].values.astype("datetime64[D]"), cal)
    d = d[d["cum"].notna()].sort_values(["ticker", "cum"])
    return {t: g[["cum", "dps", "announce", "godna", "record"]].reset_index(drop=True) for t, g in d.groupby("ticker")}


def gap_index(days, cum):
    """Индексы дней гэпа в днях бумаги (первый день после cum) и признак «в ряду» (0 < g < число дней)."""
    g = np.searchsorted(days, np.asarray(cum, "datetime64[D]"), side="right")
    return g, (g > 0) & (g < len(days))


def adjust_factor(n, gaps, dps, cprev):
    """Множитель цен по дням бумаги: с дня гэпа g цены делятся на (1 − D/закрытие накануне) (полный дивиденд D); до первого гэпа множитель 1 — прошлое не меняется."""
    f = np.ones(n)
    for g, d, c in zip(gaps, dps, cprev):
        m = 1.0 - d / c
        if not m > 0:
            raise ValueError(f"дивиденд {d} не меньше цены {c}")
        f[g:] /= m
    return f


def stats(df, ev, mk):
    """Сколько выплат вошло и сколько отброшено (для документа): {всего в своде, godna_korr = 0, вне календаря, гэп вне ряда бумаги, вошло}."""
    tot, korr = len(df), int((df["godna_korr"] != 1).sum())
    ok = df[(df["godna_korr"] == 1) & (df["dps"] > 0) & df["ticker"].isin(D.TICKERS)]
    inside = 0
    for t, e in ev.items():
        inside += int(gap_index(mk.bars["D"][t].days, e["cum"].values)[1].sum()) if t in mk.bars["D"] else 0
    n_cal = sum(len(e) for e in ev.values())
    return {"всего": tot, "не годна (godna_korr = 0)": korr, "вне календаря баров": len(ok) - n_cal, "гэп вне ряда бумаги": n_cal - inside, "вошло": inside,
            "годна с датой объявления (godna = 1)": int((ok["godna"] == 1).sum())}


def by_year(df, ev, mk):
    """{год реестра: [выплат в своде, вошло]} (вошло — день отсечки в ряду бумаги)."""
    out = {int(y): [int(n), 0] for y, n in df.groupby(df["record"].dt.year).size().items()}
    for t, e in ev.items():
        ok = gap_index(mk.bars["D"][t].days, e["cum"].values)[1]
        for y in e["record"].dt.year[ok]:
            out[int(y)][1] += 1
    return out


def _day_idx(b, days):
    """Индекс дня бумаги (последний день ряда ≤ дня бара) для каждого бара."""
    return np.searchsorted(days, b.day, side="right") - 1


def with_dividends(mk, ev, adjust, tax=None):
    """Рынок с дивидендом в доходности (`div` на первом баре дня гэпа каждой выплаты, после налога); adjust — сигнал на прямо скорректированном ряду (o, h, l, c ÷ множитель; реальные цены — в rc, ro)."""
    k = DIV_NALOG if tax is None else tax
    bars = {tf: {} for tf in mk.bars}
    for tf, per in mk.bars.items():
        for t, b in per.items():
            e, db = ev.get(t), mk.bars["D"].get(t)
            if e is None or db is None:
                bars[tf][t] = b
                continue
            g, ok = gap_index(db.days, e["cum"].values)
            g, dps = g[ok], e["dps"].values[ok]
            f = adjust_factor(len(db.days), g, dps, db.c[g - 1]) if adjust else None
            dv = np.zeros(len(b.c))
            first = np.searchsorted(b.day, db.days[g], side="left")
            okb = first < len(b.c)
            okb[okb] = b.day[first[okb]] == db.days[g][okb]                       # в таймфрейме есть бар этого дня (иначе дивиденд не ставится на чужой день)
            np.add.at(dv, first[okb], (dps * k)[okb])
            if adjust:
                fb = f[np.maximum(_day_idx(b, db.days), 0)]
                bars[tf][t] = replace(b, o=b.o * fb, h=b.h * fb, l=b.l * fb, c=b.c * fb, rc=b.c, ro=b.o, div=dv)       # fb = ∏ 1/(1 − D/c): цены делятся на (1 − D/закрытие накануне)
            else:
                bars[tf][t] = replace(b, div=dv)
    return replace(mk, bars=bars)


def last_of_day(b):
    return np.r_[b.day[1:] != b.day[:-1], True]


def event_masks(mk, ev, kind):
    """Рынок с масками отсечки как события (поверх `with_dividends` с корректировкой): exd — состояние на последнем баре последнего дня с дивидендом и на всех барах, кроме последнего, дня отсечки равно 0
    (закрытие по последнему бару в обоих исполнениях; вновь вход — не раньше закрытия дня отсечки); runA — торгуется только от первой сессии после даты объявления до закрытия последнего дня с дивидендом
    (выход по закрытию); runB — от первой сессии после объявления до 20 сессий после дня отсечки включительно (выход по закрытию; дивиденд зачисляется). Для runA, runB — события с `godna` = 1; бумага без события
    не торгует. Л31а: у runA закрытие последнего дня с дивидендом каждой выплаты — вне позиции и при перекрытии окон (объявление следующей выплаты раньше этого дня), иначе дивиденд зачислялся."""
    bars = {tf: {} for tf in mk.bars}
    for tf, per in mk.bars.items():
        for t, b in per.items():
            days = mk.bars["D"][t].days if t in mk.bars["D"] else b.days
            e = ev.get(t)
            cm, xc, last = (np.ones(len(b.c)) if kind == "exd" else np.zeros(len(b.c))), np.zeros(len(b.c)), last_of_day(b)
            cut = np.zeros(len(b.c), dtype=bool)                                    # runA: закрытие последнего дня с дивидендом каждой выплаты — вне позиции, даже если его захватило окно соседней выплаты
            if e is not None:
                g, ok = gap_index(days, e["cum"].values)
                for gi, ann, godna in zip(g[ok], e["announce"].values[ok], e["godna"].values[ok]):
                    cum_d, gap_d = days[gi - 1], days[gi]
                    if kind == "exd":
                        stop = (last & (b.day == cum_d)) | ((b.day == gap_d) & ~last)
                        cm[stop] = 0.0
                        xc[last & (b.day == cum_d)] = 1.0
                        continue
                    if godna != 1 or pd.isna(ann):
                        continue
                    end = cum_d if kind == "runA" else days[min(gi + RUN_B_AFTER, len(days) - 1)]
                    win = (b.day > ann.astype("datetime64[D]")) & (b.day <= end)
                    cm[win & ~(last & (b.day == end))] = 1.0
                    xc[last & (b.day == end) & (cm == 0)] = 1.0
                    cut |= last & (b.day == end) & (kind == "runA")
            cm[cut], xc[cut] = 0.0, 1.0
            bars[tf][t] = replace(b, cm=cm, xc=xc * (cm == 0))
    return replace(mk, bars=bars)
