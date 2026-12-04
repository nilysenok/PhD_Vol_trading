"""Чтение и проверка файла прогнозов волатильности (K2).

Формат: колонки `date, ticker, sigma_h1, sigma_h5, sigma_h22`, σ — дневная √RV (не дисперсия, не годовая).
Порядок проверок: колонки → дата → граница дат (сразу, функцией K1) → остальное. Содержимое строк
с датой >= 2026-03-02 не читается дальше обрезки и не печатается; их число идёт в отчёт о входе.

NaN в σ допускается как «нет прогноза на дату» (в исходном файле: h1 — 4, h5 — 72, h22 — 361 строка);
их число считается и пишется в манифест. Нули, отрицательные, бесконечные значения — отказ.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import dannye

KOLONKI = ["date", "ticker", "sigma_h1", "sigma_h5", "sigma_h22"]
SIGMA = KOLONKI[2:]
MASHTAB = (0.002, 0.2)         # допустимая медиана дневной σ (защита от дисперсии и годовой σ)
CHISLO_BUMAG = 17
MAKS_SESSIJ_BEZ_SIGMY = 5      # порог дыр (К-010): больше — отказ до счёта; в исходном файле максимум 1
ISHODNYJ_SHA256 = "8906a88bd9c1f9e38f0c40af0310fa7bcee54903679a91df62544b222def0e1d"


class PrognozyOtkaz(Exception):
    """Вход не принят: сообщение называет причину."""


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _prochitat(path):
    p = Path(path)
    if not p.is_file():
        raise PrognozyOtkaz(f"нет файла прогнозов: {p}")
    return pd.read_csv(p) if p.suffix.lower() == ".csv" else pd.read_parquet(p)


def proverit(df, bumagi):
    """Проверка таблицы прогнозов (после обрезки по границе дат). Возвращает df с нормализованным `date`."""
    miss = [c for c in KOLONKI if c not in df.columns]
    if miss:
        raise PrognozyOtkaz(f"нет колонок: {miss}")
    df = df[KOLONKI].copy()
    for c in SIGMA:
        if not pd.api.types.is_numeric_dtype(df[c]):
            raise PrognozyOtkaz(f"колонка {c} не числовая")
    if df.empty:
        raise PrognozyOtkaz("после обрезки по границе дат строк нет")
    if (df["date"] != df["date"].dt.normalize()).any():
        raise PrognozyOtkaz("в date есть время суток: нужны даты сессий")
    est, nuzhno = set(df["ticker"].unique()), set(bumagi)
    if len(nuzhno) != CHISLO_BUMAG:
        raise PrognozyOtkaz(f"список бумаг кода: {len(nuzhno)} вместо {CHISLO_BUMAG}")
    if est != nuzhno:
        raise PrognozyOtkaz(f"бумаги не те: нет {sorted(nuzhno - est)}, лишние {sorted(est - nuzhno)}")
    if df.duplicated(["date", "ticker"]).any():
        k = int(df.duplicated(["date", "ticker"]).sum())
        raise PrognozyOtkaz(f"дубли (date, ticker): {k}")
    for c in SIGMA:
        x = df[c].to_numpy(dtype=float)
        if np.isinf(x).any():
            raise PrognozyOtkaz(f"{c}: есть бесконечные значения")
        if (x[~np.isnan(x)] <= 0).any():
            raise PrognozyOtkaz(f"{c}: есть σ <= 0")
        if np.isnan(x).all():
            raise PrognozyOtkaz(f"{c}: нет ни одного значения")
        med = float(np.nanmedian(x))
        if not (MASHTAB[0] <= med <= MASHTAB[1]):
            raise PrognozyOtkaz(f"{c}: медиана {med:.6g} вне [{MASHTAB[0]}; {MASHTAB[1]}] — "
                                f"на входе, похоже, дисперсия или годовая σ, нужна дневная √RV")
    return df.sort_values(["ticker", "date"]).reset_index(drop=True)


def chitat(path, bumagi):
    """Прочитать файл, сразу обрезать по границе дат, проверить. Возвращает (df, сведения для манифеста)."""
    sirye = _prochitat(path)
    if "date" not in sirye.columns:
        raise PrognozyOtkaz("нет колонок: ['date']")
    sirye["date"] = pd.to_datetime(sirye["date"])
    n0 = len(sirye)
    df = dannye.obrezat_granitsu(sirye)
    del sirye
    df = proverit(df, bumagi)
    sved = {"strok_v_fajle": n0, "strok_otbrosheno_po_granice_dat": n0 - len(df),
            "granica_dat": str(dannye.GRANITSA.date()), "strok_posle_obrezki": len(df),
            "pervaya_data": str(df["date"].min().date()), "poslednyaya_data": str(df["date"].max().date()),
            "nan_po_gorizontam": {c: int(df[c].isna().sum()) for c in SIGMA},
            "mediana_sigma": {c: float(np.nanmedian(df[c])) for c in SIGMA}}
    return df, sved


def pokrytie(prog, ceny):
    """По бумагам: сессий периода оценки в ценах, из них без строки прогноза, и NaN σ на сессиях периода."""
    a, b = dannye.OCENKA_START, dannye.OCENKA_KONEC
    rows = []
    for t, g in ceny[(ceny["date"] >= a) & (ceny["date"] <= b)].groupby("ticker"):
        p = prog[(prog["ticker"] == t) & (prog["date"] >= a) & (prog["date"] <= b)]
        est = set(p["date"])
        if p.empty:
            raise PrognozyOtkaz(f"{t}: нет ни одной строки прогноза в периоде оценки")
        row = {"ticker": t, "sessij_perioda": len(g), "bez_stroki_prognoza": int(sum(d not in est for d in g["date"]))}
        for c in SIGMA:
            row["nan_" + c] = int(p[p["date"].isin(set(g["date"]))][c].isna().sum())
        rows.append(row)
    return pd.DataFrame(rows)


def dyry(prog, ceny):
    """Дыры σ: по (бумага, горизонт) сессии периода оценки без действующего значения — нет строки ровно на дату
    сессии либо NaN. Возвращает таблицу (ticker, gorizont, sessij, pervaya, poslednyaya) только для горизонтов с дырами."""
    a, b = dannye.OCENKA_START, dannye.OCENKA_KONEC
    rows = []
    for t, g in ceny[(ceny["date"] >= a) & (ceny["date"] <= b)].groupby("ticker"):
        sessii = sorted(set(g["date"]))
        p = prog[prog["ticker"] == t]
        for c in SIGMA:
            est = set(p.loc[p[c].notna(), "date"])
            net = [d for d in sessii if d not in est]
            if net:
                rows.append({"ticker": t, "gorizont": c.replace("sigma_", ""), "sessij": len(net),
                             "pervaya": str(net[0].date()), "poslednyaya": str(net[-1].date())})
    return pd.DataFrame(rows, columns=["ticker", "gorizont", "sessij", "pervaya", "poslednyaya"])


def proverit_dyry(prog, ceny, maks=None):
    """Отказ, если у какой-либо бумаги по какому-либо горизонту дыр больше порога. Возвращает таблицу дыр."""
    maks = MAKS_SESSIJ_BEZ_SIGMY if maks is None else maks
    d = dyry(prog, ceny)
    plohie = d[d["sessij"] > maks]
    if not plohie.empty:
        r = plohie.sort_values("sessij", ascending=False).iloc[0]
        raise PrognozyOtkaz(f"дыры σ: {r.ticker}, {r.gorizont}: {r.sessij} сессий периода без действующего значения "
                            f"(порог {maks}), с {r.pervaya} по {r.poslednyaya}; всего бумаг×горизонтов выше порога {len(plohie)}")
    return d
