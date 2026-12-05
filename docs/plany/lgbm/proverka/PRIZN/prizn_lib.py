"""В17-PRIZN: общая библиотека проверяющего. Только чтение; только dev (≤ 2021-12-31): отказ в коде при чтении.

Независимая пересборка 211 внешних признаков из СЫРЬЯ (не импортирует построитель проекта `m0_pit_lib` / `ExternalFeatureBuilder`).
Два набора правил доступности:
  П (правило проекта, прочитано в `m0_pit_lib.macro_pit` / `asof` и переписано здесь): yahoo — последнее закрытие США строго до t; месячные макро —
    метка + конец месяца + 30 дн (≤ t); key_rate_cbr — метка ≤ t; fed_rate, si_fut — метка < t; индексы — бары с begin ≤ 18:50.
  Я (правило проверяющего, нижние границы реальной публикации; «щедрые»): US-закрытие даты X известно с X+1 (календарный день); месячные макро — по MY_LAG.
T1: пересборка по П из полного сырья = матрица. T2: пересборка по П из сырья, усечённого по Я на дату d, = пересборка из полного сырья на d.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as pads

REPO = Path(__file__).resolve().parents[5]          # корень копии gl3v_lgbm
R = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")  # data-root (features_pit_v3, features_all)
DISC = REPO / "moex_discovery/data"
OUT = REPO / "data/regen/gl3v_lgbm/prizn"
DOC = REPO / "docs/plany/lgbm/proverka/PRIZN"
VNESH = REPO / "data/regen/gl3v_lgbm/vneshnie"
CUT = pd.Timestamp("2021-12-31")
BAN = ("full", "fwd", "OTL", "PROTOKOL_OTLOZH", "_add_", "VOROTA_REZULTAT", "itog/", "srav/")  # запрет
CONFIG = REPO / "moex_volatility/data/prepared/config.json"
OWN = ("rv", "rsv_pos", "rsv_neg", "rv_morning", "rv_midday", "rv_evening", "volume", "close", "bv", "jump", "rskew", "rkurt",
       "rv_annualized", "bv_annualized", "jump_annualized", "rv_d", "rv_w", "rv_2w", "rv_m", "rv_q", "jump_lag1", "jump_lag5", "jump_lag22")
INDICES = ["MOEXMM", "IMOEX", "MOEXTL", "MOEXEU", "CNYRUB_TOM", "RVI", "MOEXCH", "MOEXFN", "MOEXCN", "RGBI", "MOEXOG"]
YAHOO = {"brent": "BZ_F", "vix": "VIX", "sp500": "GSPC", "gold": "GC_F", "dxy": "DX_Y_NYB", "eem": "EEM", "wti": "CL_F",
         "tbill_3m": "IRX", "treasury_10y": "TNX", "treasury_5y": "FVX"}
MACRO = {"cpi_ru": "cpi_russia", "cpi_us": "cpi_usa", "unemp_us": "unemployment_usa", "m2_ru": "m2_russia", "pmi_ru": "pmi_russia",
         "key_rate_cbr": "key_rate_cbr", "fed_rate": "fed_rate", "si_fut": "si_fut_daily"}
MONTHLY = ("cpi_ru", "cpi_us", "unemp_us", "m2_ru", "pmi_ru")
CLOSE_T = pd.Timedelta(hours=18, minutes=50)
# правило Я: (от чего считать, дней): «monthend» — от конца месяца метки; «label» — от метки. Нижние границы публикации (БУДУЩЕЕ НЕ ЗНАЕМ РАНЬШЕ).
MY_LAG = {"cpi_ru": ("monthend", 7), "cpi_us": ("monthend", 9), "unemp_us": ("monthend", 1), "pmi_ru": ("monthend", 1),
          "m2_ru": ("label", 7), "key_rate_cbr": ("label", 0), "fed_rate": ("label", 1), "si_fut": ("label", 1)}


# --- признаки, признанные заглядывающими (итог G3/G3b/G4; обоснование — VERIFY_PRIZN.md и PRIZNAKI_234.csv) ---
FLAGGED_OWN = ["rv", "rsv_pos", "rsv_neg", "volume", "close", "bv", "jump", "rskew", "rkurt", "rv_annualized", "bv_annualized", "jump_annualized"]  # вечер дня d (с 22.06.2020)
_SFX = ("", "_rv_annualized_ret1", "_rv_annualized_ret5", "_rv_annualized_ret22", "_rv_annualized_ma5", "_rv_annualized_ma22", "_rv_annualized_vol22")
FLAGGED_EXT = ([f"rv_{t}" for t in ("RVI", "CNYRUB_TOM")] + [f"close_{t}" for t in ("RVI", "CNYRUB_TOM")]
               + [f"idx_{t}{s}" for t in ("RVI", "CNYRUB_TOM") for s in _SFX[1:]]  # вечер d в строках patched / n<10
               + ["eem"] + [f"yahoo_eem_{k}" for k in ("lag1", "ret1", "ret5", "ret22", "ma5", "ma22", "vol22")])  # EEM: auto_adjust=True (дивиденды после d)
FLAGGED_ALL = FLAGGED_OWN + FLAGGED_EXT
UNCLEAR = [f"{b}{s}" for b in ("cpi_ru", "unemp_us", "m2_ru", "pmi_ru", "fed_rate") for s in ("", "_lag1", "_diff1", "_diff22")]  # 20 «неясных» AUDIT_S0.csv (вердикт_pit_v3)


def check_path(p) -> None:
    s = str(p)
    if any(b in s for b in BAN):
        raise SystemExit(f"отказ: запрещённый вход {s}")


def guard(df: pd.DataFrame, col: str, what: str) -> pd.DataFrame:
    """Отказ, если в данных есть дата позже 2021-12-31 (в т.ч. строки ≥ 2026-03-02)."""
    if len(df) and pd.to_datetime(df[col]).max() >= CUT + pd.Timedelta(days=1):
        raise SystemExit(f"отказ: {what}: дата {pd.to_datetime(df[col]).max()} позже {CUT.date()}")
    return df


def read_dev(path, date_col: str = "date", columns: list | None = None) -> pd.DataFrame:
    """Чтение parquet с фильтром `date_col ≤ 2021-12-31 23:59:59` НА УРОВНЕ ЧТЕНИЯ (строки позже не загружаются)."""
    check_path(path)
    cols = None if columns is None else sorted(set(columns) | {date_col})
    dset = pads.dataset(str(path))
    f = pads.field(date_col) <= (CUT + pd.Timedelta(hours=23, minutes=59, seconds=59)).to_pydatetime()
    try:
        t = dset.to_table(columns=cols, filter=f).to_pandas()
    except Exception:  # столбец-дата типа date32 / string: фильтр не применим — читаем только нужные столбцы, режем сразу
        t = dset.to_table(columns=cols).to_pandas()
        t = t[pd.to_datetime(t[date_col]) < CUT + pd.Timedelta(days=1)]
    t[date_col] = pd.to_datetime(t[date_col])
    return guard(t, date_col, str(path))


def csv_dev(path, date_col: str) -> pd.DataFrame:
    """Независимые ряды (csv отсортированы по дате): читаются порциями, останов, как только порция целиком позже 2021-12-31."""
    check_path(path)
    parts = []
    for ch in pd.read_csv(path, chunksize=250):
        ch[date_col] = pd.to_datetime(ch[date_col])
        if ch[date_col].iloc[0] > CUT:
            break
        parts.append(ch[ch[date_col] <= CUT])
    return guard(pd.concat(parts), date_col, str(path))


def feature_cols() -> list:
    cols = json.loads(CONFIG.read_text())["feature_cols"]
    assert len(cols) == 234
    return cols


def calendar() -> pd.DatetimeIndex:
    c = read_dev(DISC / "dataset_final/02_external/yahoo.parquet", "date", ["date"])
    return pd.DatetimeIndex(sorted(c["date"].unique()))


def bars(t: str) -> pd.DataFrame:
    b = read_dev(DISC / f"dataset_final/02_external/candles_10m/{t}.parquet", "begin", ["begin", "close"])
    b["date"] = b["begin"].dt.normalize()
    b["tod"] = b["begin"] - b["date"]
    return b.sort_values("begin")


def idx_daily(b: pd.DataFrame, nocut: bool = False) -> pd.DataFrame:
    """Дневной РВ индекса из 10-минутных баров: бары с begin ≤ 18:50; РВ = сумма (Δ ln close)² внутри дня; дни < 10 баров пропущены."""
    x = b if nocut else b[b["tod"] <= CLOSE_T]
    g = x.groupby("date")["close"]
    rv = g.apply(lambda c: float(np.sum(np.diff(np.log(c.values)) ** 2)))
    out = pd.DataFrame({"rv_daily": rv, "close": g.last(), "n": g.size()})
    return out[out["n"] >= 10]


def load_raw() -> dict:
    return {"bars": {t: bars(t) for t in INDICES},
            "yahoo": {n: read_dev(DISC / f"external/yahoo/raw/{v}.parquet", "date", ["date", "close"]).dropna().sort_values("date")
                      for n, v in YAHOO.items()},
            "macro": {n: read_dev(DISC / f"external/macro/raw/{v}.parquet", "date", ["date", "close" if n == "si_fut" else "value"])
                      .rename(columns={"close": "value"}).dropna().sort_values("date") for n, v in MACRO.items()}}


def truncate(raw: dict, d: pd.Timestamp, lag_scale: float = 1.0) -> dict:
    """Сырьё, известное на закрытии основной сессии дня d по правилу Я: бары до d (день d — до 18:50 — это уже правило среза), US-закрытия с датой < d,
    макро — с avail_Я ≤ d."""
    out = {"bars": {t: b[(b["date"] < d) | ((b["date"] == d) & (b["tod"] <= CLOSE_T))] for t, b in raw["bars"].items()},
           "yahoo": {n: y[y["date"] < d] for n, y in raw["yahoo"].items()}, "macro": {}}
    for n, m in raw["macro"].items():
        kind, k = MY_LAG[n]
        base = m["date"] + pd.offsets.MonthEnd(0) if kind == "monthend" else m["date"]
        out["macro"][n] = m[(base + pd.to_timedelta(int(round(k * lag_scale)), unit="D")) <= d]
    return out


def factor_feats(s: pd.Series, kind: str) -> dict:
    """Трейлинг-производные ряда на календаре (по строкам календаря)."""
    o = {"lag1": s.shift(1)}
    if kind == "macro":
        o["diff1"], o["diff22"] = s - s.shift(1), s - s.shift(22)
        return o
    o["ret1"], o["ret5"], o["ret22"] = (np.log(s / s.shift(k)) for k in (1, 5, 22))
    o["ma5"], o["ma22"] = s.rolling(5, min_periods=1).mean(), s.rolling(22, min_periods=1).mean()
    o["vol22"] = s.rolling(22, min_periods=5).std()
    return o


def asof(cal, avail, values, strict: bool) -> pd.Series:
    o = pd.DataFrame({"date": pd.to_datetime(avail).values, "v": np.asarray(values)}).sort_values("date")
    m = pd.merge_asof(pd.DataFrame({"date": cal}), o, on="date", allow_exact_matches=not strict)
    return pd.Series(m["v"].values, index=cal)


def rebuild(cal, raw: dict, mutant: str | None = None) -> pd.DataFrame:
    """Пересборка 211 внешних признаков по правилу П на календаре cal из сырья raw (полного или усечённого).
    Мутанты (подложенные ошибки): 'yahoo_noshift' — US-закрытие даты t используется в t; 'idx_nocut' — бары индексов без среза 18:50;
    'macro_label' — месячные макро по метке без +30 дн."""
    out = {}
    for t in INDICES:
        d = idx_daily(raw["bars"][t], nocut=(mutant == "idx_nocut")).reindex(cal).ffill()  # пропущенный день: протягивание ПРОШЛОГО значения (как 'filled' в rv_moex)
        ra = np.sqrt(d["rv_daily"] * 252)
        out[f"rv_{t}"], out[f"close_{t}"] = ra, d["close"]
        for k, v in factor_feats(ra, "idx").items():
            out[f"idx_{t}_rv_annualized_{k}"] = v
    for n in YAHOO:
        y = raw["yahoo"][n]
        s = asof(cal, y["date"], y["close"], strict=(mutant != "yahoo_noshift"))
        out[n] = s
        for k, v in factor_feats(s, "yahoo").items():
            out[f"yahoo_{n}_{k}"] = v
    for n in MACRO:
        m = raw["macro"][n]
        if n in MONTHLY and mutant != "macro_label":
            av, strict = m["date"] + pd.offsets.MonthEnd(0) + pd.Timedelta(days=30), False
        else:
            av, strict = m["date"], (n in ("fed_rate", "si_fut"))
        s = asof(cal, av, m["value"], strict)
        out[n] = s
        for k, v in factor_feats(s, "macro").items():
            out[f"{n}_{k}"] = v
    return pd.DataFrame(out, index=cal).ffill()  # as-of: протягивание по календарю (только прошлое), как asof_ext проекта


def matrix_ext(cols: list, tickers: list | None = None) -> pd.DataFrame:
    """Внешние 211 из features_pit_v3 (dev), по одной строке на дату (значения одинаковы у всех бумаг — проверяется)."""
    pit = read_dev(R / "data/regen/features_pit_v3.parquet", "date", ["date", "ticker"] + cols)
    g = pit.groupby("date")[cols].nunique(dropna=False).max()
    assert (g <= 1).all(), f"внешние признаки различаются между бумагами на одну дату: {g[g > 1].index.tolist()[:5]}"
    return pit.drop_duplicates("date").set_index("date").sort_index()[cols]


if __name__ == "__main__":  # самопроверка: запрет чтения 2022+ и запрещённых имён
    bad = pd.DataFrame({"date": pd.to_datetime(["2021-12-30", "2026-03-02"])})
    try:
        guard(bad, "date", "тест"); raise AssertionError("guard не отказал")
    except SystemExit:
        pass
    try:
        check_path(DISC / "x_full.parquet"); raise AssertionError("check_path не отказал")
    except SystemExit:
        pass
    c = calendar()
    assert c.max() <= CUT and len(c) == 1855, (c.max(), len(c))
    print("OK: guard / check_path / календарь", len(c), c.min().date(), c.max().date())
