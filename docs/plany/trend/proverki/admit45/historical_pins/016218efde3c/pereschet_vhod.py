"""Л6: проверка входа пересчёта (файл прогнозов формата vpred_aligned). Ничего не пишет.

Отказ (VhodError, все сообщения сразу): столбцы и типы; 17 бумаг; покрытие не уже исходного файла
на периоде 2020-01-01 … 27.02.2026 (ключ (date, ticker) и непустое значение в каждом из трёх столбцов);
σ > 0 и не больше SIGMA_MAX; медиана по бумаге и столбцу — как у дневной σ (дисперсия и годовая σ
не проходят); дублей (date, ticker) нет. Строки после 27.02.2026 отрезаются при чтении (фильтр parquet),
считаются по метаданным файла; их значения не читаются. Пропуски не заполняются: NaN допустим только
там, где он есть и в исходном файле (код конвейера NaN не заполняет — см. PERESCHET.md).
Л7б: диагностика выравнивания (alignment): корреляция σ²[d] с r²[d+k] по ценам ≤ 27.02.2026; отказ, если максимум
при k ≥ 0 у большинства бумаг (у исходного файла — при k = −1).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT / "moex_volatility" / "results" / "final" / "strategies" / "data" / "vpred_aligned.parquet"
CUT = pd.Timestamp("2026-02-27")
VAL_START = pd.Timestamp("2020-01-01")
SIGMA_COLS = ["sigma_h1", "sigma_h5", "sigma_h22"]
TICKERS = ["AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR",
           "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR"]
SIGMA_MAX = 0.5               # дневная σ выше 50 % за день — не σ (в исходном максимум 0,134)
MEDIAN_RANGE = (0.004, 0.06)  # исходный: медианы 0,0168 / 0,0179 / 0,0178; дисперсия ≈ 3·10⁻⁴, годовая σ ≈ 0,3
MAX_LINES = 40
PRICES = ROOT / "moex_volatility" / "results" / "final" / "strategies" / "data" / "ohlcv_daily_full.parquet"
LAG_MIN, LAG_MAX = -4, 2      # k: σ²[d] против r²[d+k]; у исходного максимум при k = −1 (h1: 15 из 17 бумаг, h5: 14, h22: 1)
LATE_FROM = 0                 # k ≥ 0 — σ строки d уже «знает» день d: сдвиг прогноза вперёд на день даёт максимум при k = 0
LATE_MIN = 9                  # отказ, если «поздний» максимум у большинства из 17 бумаг (у исходного: h1 2, h5 0, h22 0)
MIN_OBS = 200


class VhodError(Exception):
    def __init__(self, messages):
        self.messages = list(messages)
        super().__init__("; ".join(self.messages))


def _schema_errors(schema):
    err = []
    for c in ("date", "ticker", *SIGMA_COLS):
        if c not in schema.names:
            err.append(f"нет столбца {c}")
    if err:
        return err
    if not pa.types.is_timestamp(schema.field("date").type) or schema.field("date").type.tz:
        err.append(f"date: нужен timestamp без часового пояса, а не {schema.field('date').type}")
    if not (pa.types.is_string(schema.field("ticker").type) or pa.types.is_large_string(schema.field("ticker").type)):
        err.append(f"ticker: нужна строка, а не {schema.field('ticker').type}")
    for c in SIGMA_COLS:
        if not pa.types.is_floating(schema.field(c).type):
            err.append(f"{c}: нужен float, а не {schema.field(c).type}")
    return err


def read_clipped(path, cut=None):
    """Чтение с обрезкой date <= CUT на уровне фильтра parquet. Возвращает (df, n_всего, n_отрезано)."""
    cut = CUT if cut is None else cut
    path = Path(path)
    if not path.is_file():
        raise VhodError([f"нет файла {path}"])
    try:
        schema = pq.read_schema(path)
    except Exception as e:  # не parquet — отказ с причиной, не подавление
        raise VhodError([f"не читается как parquet: {e}"])
    err = _schema_errors(schema)
    if err:
        raise VhodError(err)
    total = pq.ParquetFile(path).metadata.num_rows
    df = pq.read_table(path, columns=["date", "ticker", *SIGMA_COLS], filters=[("date", "<=", cut)]).to_pandas()
    return df, total, total - len(df)


def _fmt(dates, n=5):
    d = sorted(pd.Timestamp(x).date().isoformat() for x in dates)
    return ", ".join(d[:n]) + (f" … (+{len(d) - n})" if len(d) > n else "")


def _window(df, cut):
    return df[(df["date"] >= VAL_START) & (df["date"] <= cut)]


def _coverage_errors(new, ref, cut):
    err, info = [], {}
    r, n = _window(ref, cut), _window(new, cut)
    m = r.merge(n, on=["date", "ticker"], how="left", suffixes=("", "_n"), indicator=True)
    for t, g in m.groupby("ticker"):
        gone = g[g["_merge"] == "left_only"]
        if len(gone):
            err.append(f"{t}: нет {len(gone)} дат, которые есть в исходном: {_fmt(gone['date'])}")
        both = g[g["_merge"] == "both"]
        for c in SIGMA_COLS:
            bad = both[both[c].notna() & both[c + "_n"].isna()]
            if len(bad):
                err.append(f"{t}.{c}: NaN в {len(bad)} днях, где в исходном есть значение: {_fmt(bad['date'])}")
            ok = both[both[c].isna() & both[c + "_n"].isna()]
            if len(ok):
                info[f"{t}.{c}"] = len(ok)
    return err, info


def _value_errors(w):
    err = []
    for c in SIGMA_COLS:
        v = w[c].dropna()
        bad = w.loc[v.index][(v <= 0) | (v > SIGMA_MAX)]
        if len(bad):
            err.append(f"{c}: {len(bad)} значений вне (0; {SIGMA_MAX}] (σ не дневная или не положительная), "
                       f"бумаги {sorted(bad['ticker'].unique())[:5]}")
        med = w.groupby("ticker")[c].median()
        off = med[(med < MEDIAN_RANGE[0]) | (med > MEDIAN_RANGE[1])]
        if len(off):
            err.append(f"{c}: медиана вне {MEDIAN_RANGE} у {len(off)} бумаг (дисперсия или годовая σ?): "
                       + ", ".join(f"{t}={x:.5g}" for t, x in off.head(3).items()))
    return err


def validate(new, ref, cut=None):
    """Возвращает (ошибки, info). ref — исходный файл прогнозов, уже обрезанный по cut."""
    cut = CUT if cut is None else cut
    err = []
    miss = [t for t in TICKERS if t not in set(new["ticker"])]
    if miss:
        err.append(f"нет бумаг: {miss}")
    dup = new[new.duplicated(["date", "ticker"], keep=False)]
    if len(dup):
        err.append(f"дубли (date, ticker): {len(dup)} строк, например {sorted(set(dup['ticker']))[:3]} "
                   f"{_fmt(dup['date'], 3)}")
    if (new["date"] != new["date"].dt.normalize()).any():
        err.append("date со временем суток: нужны даты без времени")
    ce, nan_ok = _coverage_errors(new, ref, cut)
    err += ce + _value_errors(_window(new, cut))
    info = {"nan_как_в_исходном": nan_ok, "лишние_бумаги": sorted(set(new["ticker"]) - set(TICKERS)),
            "строк_до_2020_у_нового": int((new["date"] < VAL_START).sum()),
            "строк_до_2020_у_исходного": int((ref["date"] < VAL_START).sum())}
    return err, info


def read_prices(cut=None, path=None):
    """Цены закрытия (date, ticker, close) ≤ cut; фильтр при чтении parquet."""
    cut = CUT if cut is None else cut
    t = pq.read_table(path or PRICES, columns=["date", "ticker", "close"], filters=[("date", "<=", cut)])
    d = t.to_pandas()
    d["date"] = pd.to_datetime(d["date"])
    return d


def alignment(new, prices, cut=None):
    """Диагностика выравнивания: по бумаге и столбцу — лаг k∈[LAG_MIN; LAG_MAX], на котором корреляция σ²[d] с r²[d+k]
    (r — лог-доходность закрытия) максимальна. Возвращает {столбец: {"лаги": {k: число бумаг}, "поздних": n, "по_бумагам": {...}}}."""
    cut = CUT if cut is None else cut
    out = {}
    px = {t: g.sort_values("date").set_index("date")["close"] for t, g in prices.groupby("ticker")}
    for c in SIGMA_COLS:
        peaks = {}
        for t in TICKERS:
            if t not in px:
                continue
            r2 = np.log(px[t]).diff() ** 2
            s = new[new["ticker"] == t].sort_values("date").set_index("date")[c] ** 2
            s = s[(s.index >= VAL_START) & (s.index <= cut)]
            corr = {}
            for k in range(LAG_MIN, LAG_MAX + 1):
                x = r2.shift(-k).reindex(s.index)
                m = s.notna() & x.notna()
                if m.sum() >= MIN_OBS:
                    corr[k] = float(np.corrcoef(s[m], x[m])[0, 1])
            if corr:
                peaks[t] = max(corr, key=corr.get)
        counts = pd.Series(peaks, dtype=int).value_counts().sort_index()
        out[c] = {"лаги": {int(k): int(v) for k, v in counts.items()}, "по_бумагам": peaks,
                  "поздних": int(sum(1 for k in peaks.values() if k >= LATE_FROM)), "бумаг": len(peaks)}
    return out


def alignment_errors(al):
    err = []
    for c, a in al.items():
        if a["бумаг"] and a["поздних"] >= LATE_MIN:
            err.append(f"{c}: выравнивание — максимум корреляции σ²[d] с r²[d+k] при k ≥ {LATE_FROM} у {a['поздних']} из "
                       f"{a['бумаг']} бумаг (порог {LATE_MIN}; у исходного файла максимум при k = −1: прогноз знает день d "
                       f"или позже). Распределение максимумов по k: {a['лаги']}")
    return err


def proverit(path, ref=None, cut=None, prices="auto"):
    """Полная проверка входа. Бросает VhodError; иначе (df, info) — df обрезан, без лишних бумаг.
    prices: "auto" — цены из репозитория, если ref не задан (исходный файл), иначе проверка выравнивания пропускается
    (info["выравнивание"] = None); DataFrame (date, ticker, close) — использовать его."""
    cut = CUT if cut is None else cut
    new, total, n_cut = read_clipped(path, cut)
    if ref is None:
        ref = read_clipped(ORIGINAL, cut)[0]
        if isinstance(prices, str):
            prices = read_prices(cut)
    err, info = validate(new, ref, cut)
    info["выравнивание"] = None
    if not err and isinstance(prices, pd.DataFrame):
        info["выравнивание"] = alignment(new, prices, cut)
        err += alignment_errors(info["выравнивание"])
    if err:
        shown = err[:MAX_LINES] + ([f"… ещё {len(err) - MAX_LINES} сообщений"] if len(err) > MAX_LINES else [])
        raise VhodError(shown)
    info.update({"строк_всего": total, "строк_после_границы_отрезано": n_cut, "строк_принято": len(new)})
    return new[new["ticker"].isin(TICKERS)].reset_index(drop=True), info
