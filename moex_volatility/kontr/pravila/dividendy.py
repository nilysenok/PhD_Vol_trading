"""K16: дивиденды. Таблица `dividendy.csv` (источник и проверка — `docs/plany/kontr/pravila/DIVIDENDY.md`), загрузка с обрезкой по границе
периода и поправка ряда баров бумаги.

`zagruzit(konec)` отдаёт только выплаты, у которых последний день с дивидендом строго раньше `konec` (отсечка — первый день без дивиденда — не
позже `konec`): разработка — 2021-12-30, ворота — 2026-02-03. Строки с датой ≥ 2026-03-02 не читаются ни при каких аргументах.
`korrektirovka` — по баровому ряду бумаги: поправочные множители цен назад и поправка дохода бара отсечки для автомата.
Определения — `DVIZHOK.md`, «Дополнение K16».
"""
from pathlib import Path

import numpy as np
import pandas as pd

CSV = Path(__file__).with_name("dividendy.csv")
GRANICA_ZAPRET = pd.Timestamp("2026-03-02")      # данные с этой даты не читаются
POLYA = ("ticker", "record_date", "last_cum_date", "dps_rub", "mnozhitel_ceny", "dps_v_cenah", "godna_korr")


def zagruzit(konec, put=None):
    """{тикер: [(последний день с дивидендом, дивиденд в ценах данных), ...]} по возрастанию даты; только строки godna_korr = 1 (Д8)
    и last_cum_date < konec. Строки с датой реестра или last_cum_date >= 2026-03-02 отбрасываются сразу после чтения."""
    konec = pd.Timestamp(konec)
    if konec >= GRANICA_ZAPRET:
        raise ValueError(f"граница {konec.date()}: данные с {GRANICA_ZAPRET.date()} не читаются")
    df = pd.read_csv(put or CSV, dtype=str)
    lc, rec = pd.to_datetime(df["last_cum_date"]), pd.to_datetime(df["record_date"])
    df = df[(lc < GRANICA_ZAPRET) & (rec < GRANICA_ZAPRET)]
    lc = pd.to_datetime(df["last_cum_date"])
    df = df[(df["godna_korr"] == "1") & (lc < konec)].assign(_lc=lc)
    out = {}
    for t, g in df.sort_values(["_lc", "record_date"]).groupby("ticker", sort=False):
        out[t] = [(np.datetime64(d, "D"), float(x)) for d, x in zip(g["_lc"].dt.strftime("%Y-%m-%d"), g["dps_v_cenah"])]
    return out


def bar_otsechki(dni, last_cum):
    """Индекс первого бара ряда с датой строго позже последнего дня с дивидендом (день отсечки). dni — datetime64[D] баров ряда."""
    return int(np.searchsorted(dni, last_cum, side="right"))


def korrektirovka(dni, c, sobytiya):
    """(F, dv) по ряду бумаги: dni — даты баров (datetime64[D]), c — закрытия без поправки, sobytiya — [(last_cum, дивиденд)].

    g — бар отсечки; x = D/c[g−1] (D — сумма выплат этого бара, c[g−1] — закрытие предыдущего бара ряда). Цены баров раньше g умножаются на (1 − x)
    (поправка назад, мультипликативно, по всем выплатам): разрыв отсечки в скорректированном ряду исчезает. F — множитель цен каждого бара.
    dv[g] = ln(1 + x) + ln(1 − x): автомат считает доход бара по скорректированным ценам (в нём разрыв уже даёт −ln(1 − x)); поправка заменяет
    его определением дохода «ln цен без поправки + ln(1 + x)»; доход бара g получает позиция, удерживавшаяся с конца бара g−1 (знак — у позиции).
    Выплаты вне ряда (g = 0 или нет бара после) пропускаются. (None, None) — выплат в ряду нет."""
    n = len(c)
    summa = {}
    for lc, d in sobytiya:
        g = bar_otsechki(dni, lc)
        if 0 < g < n:
            summa[g] = summa.get(g, 0.0) + float(d)
    if not summa:
        return None, None
    F, dv = np.ones(n), np.zeros(n)
    for g in sorted(summa):
        x = summa[g] / c[g - 1]
        if not 0.0 < x < 1.0:
            raise ValueError(f"дивиденд {summa[g]} не меньше цены закрытия {c[g - 1]} перед отсечкой ({dni[g]})")
        F[:g] *= 1.0 - x
        dv[g] = np.log1p(x) + np.log1p(-x)
    return F, dv
