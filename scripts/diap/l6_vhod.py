"""L6: входы подхода A — чтение позиций, цен и ставки с жёсткой границей 03.02.2026.

Читается только то, что уже есть: позиции walk-forward (П1, источник печати), позиции L4 (П2),
цены, ставка. Строки с датой позже LAST не читаются (фильтр при чтении) и в расчёт не попадают
(proverit_daty отказывает на любом входе с такой датой).
"""
import hashlib
import sys
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l2_yadro as Y  # noqa: E402

ROOT = Y.ROOT
LAST = Y.LAST  # 03.02.2026
START = pd.Timestamp("2022-01-03")
P1_END = pd.Timestamp("2025-12-30")  # последняя дата wf_positions_A (источник печати)
PERIODS = {"P1": (START, P1_END), "P2": (START, LAST)}
STRAT = {"S5": "S5_PivotPoints", "S6": "S6_VWAP"}
F_WF = Y.STR / "walkforward/wf_positions_A.parquet"
F_POZ = ROOT / "docs/plany/diap/vyhod/l4/pozicii_S5S6_daily.parquet"
F_OHLCV = Y.STR / "data/ohlcv_daily_full.parquet"  # data/ohlcv_daily_full.parquet в корне копии нет
F_MSP_POS = Y.STR / "msp/msp_positions.parquet"
F_STAVKA = ROOT / "docs/issledovaniya/2026-10-30_kluchevaya_stavka_2025_2026.csv"
F_PTK = Y.STR / "descriptive/per_ticker_stats.csv"
F_MSP = Y.STR / "msp/msp_results.csv"
F_PERSTRAT = Y.STR / "msp/perstrat_results.csv"
F_USTOJ = ROOT / "docs/plany/diap/tables/l2_ustojch_bumagi.csv"
F_FIG = ROOT / "moex_volatility/scripts/fig_4_1_4_2.py"
COLS = ["date", "ticker", "position", "daily_gross_return"]


def proverit_daty(d, imya):
    """G5: вход с датой позже 03.02.2026 — отказ, а не молчаливая обрезка."""
    dates = d["date"] if "date" in d.columns else d.index  # дата бывает индексом (msp_positions)
    if len(d) and pd.Timestamp(dates.max()) > LAST:
        raise ValueError(f"{imya}: есть даты после {LAST.date()} ({pd.Timestamp(dates.max()).date()}) — расчёт отказан")
    return d


def chitat(path, columns=None, extra=None):
    """Чтение parquet. Файл со строкой позже LAST отвергается целиком (ValueError → код 2), без молчаливой обрезки:
    сначала число таких строк считает pyarrow по метаданным и фильтру, сами строки не загружаются."""
    pozdnih = ds.dataset(str(path), format="parquet").count_rows(filter=ds.field("date") > LAST.to_pydatetime())
    if pozdnih:
        raise ValueError(f"{Path(path).name}: {pozdnih} строк с датой после {LAST.date()} — расчёт отказан")
    flt = [("date", "<=", LAST)] + (extra or [])
    return proverit_daty(pd.read_parquet(path, columns=columns, filters=flt), Path(path).name)


def vybrat_period(d, period):
    a, b = PERIODS[period]
    return d[(d["date"] >= a) & (d["date"] <= b)].sort_values(["ticker", "date"]).reset_index(drop=True)


def pozicii_p1():
    """П1: wf_positions_A.parquet, S5 и S6 (источник напечатанного)."""
    w = chitat(F_WF)
    return {s: vybrat_period(w[w["strategy"] == s][COLS], "P1") for s in STRAT}


def pozicii_p2():
    """П2: pozicii_S5S6_daily.parquet, approach A, test_year 2022–2026 (SHA-256 09622b8d…)."""
    p = chitat(F_POZ, extra=[("approach", "==", "A")])
    p = p[p["test_year"] >= 2022]
    return {s: vybrat_period(p[p["strategy"] == v][COLS], "P2") for s, v in STRAT.items()}


def ceny():
    return chitat(F_OHLCV)


def stavka_vstuplenie(path=F_STAVKA):
    """Ставка по датам вступления в силу, ступенчатая, доля годовых (csv: data_vstupleniya, stavka_pct).
    Календарь проекта (F_STAVKA) содержит шаги после LAST (16.02.2026): они отбрасываются явно, с сообщением в stderr
    (отступление от «вход с поздней датой — отказ»: календарь ступенчатый, шаг после LAST на расчёт до LAST не влияет).
    Файл владельца (--stavka) так не читается: stavka_iz_faila отказывает."""
    f = pd.read_csv(path, usecols=["data_vstupleniya", "stavka_pct"], parse_dates=["data_vstupleniya"])
    pozdnih = int((f["data_vstupleniya"] > LAST).sum())
    if pozdnih:
        print(f"ставка {Path(path).name}: {pozdnih} шагов позже {LAST.date()} не используются", file=sys.stderr)
    f = f[f["data_vstupleniya"] <= LAST]
    s = f.set_index("data_vstupleniya")["stavka_pct"].sort_index() / 100.0
    return s.reindex(pd.date_range(s.index[0], LAST)).ffill()


def stavka_hranimaya():
    """rf_daily·365 из msp_positions.parquet (S5_A_inst) — ряд, по которому считалась печать."""
    m = chitat(F_MSP_POS, columns=["date", "rf_daily", "variant"])
    m = m if "date" in m.columns else m.rename_axis("date").reset_index()
    x = m[m["variant"] == "S5_A_inst"].set_index("date")["rf_daily"] * 365.0
    return x.sort_index()


def stavka_umolchanie():
    """П1 — как в печати; даты после последней сохранённой (после 30.12.2025) — по датам вступления."""
    s = stavka_hranimaya()
    v = stavka_vstuplenie()
    return pd.concat([s, v[v.index > s.index.max()]])


def stavka_diagnostika():
    """Диагностика: до 2025 — как в печати; с 01.01.2025 — по датам вступления в силу."""
    s = stavka_hranimaya()
    v = stavka_vstuplenie()
    return pd.concat([s[s.index < "2025-01-01"], v[v.index >= "2025-01-01"]])


def stavka_iz_faila(path):
    """--stavka: parquet или csv; столбцы даты и ставки в % (data_vstupleniya/date, stavka_pct/stavka/rate).
    Отказ (ValueError → код 2): есть дата позже LAST; ряд начинается позже начала расчёта START (иначе l2_yadro.finish
    молча подставил бы первое значение на все более ранние даты — bfill)."""
    p = Path(path)
    f = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    f = f.reset_index() if f.index.name else f
    dc = next(c for c in f.columns if c in ("data_vstupleniya", "date", "data"))
    rc = next(c for c in f.columns if c in ("stavka_pct", "stavka", "rate", "key_rate"))
    s = f.assign(**{dc: pd.to_datetime(f[dc])}).set_index(dc)[rc].sort_index().astype(float) / 100.0
    prichiny = []
    if s.index.max() > LAST:
        prichiny.append(f"есть даты после {LAST.date()} (уберите строки позже границы)")
    if s.index[0] > START:
        prichiny.append(f"ряд начинается {s.index[0].date()}, период расчёта — с {START.date()}: ставка до начала файла "
                        "не определена, подставлять первое значение нельзя")
    if prichiny:
        raise ValueError(f"--stavka {p.name}: " + "; ".join(prichiny) + " — расчёт отказан")
    return s.reindex(pd.date_range(s.index[0], LAST)).ffill()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blok in iter(lambda: fh.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()
