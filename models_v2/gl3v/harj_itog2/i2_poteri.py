"""HARJ-ITOG2: дневные потери QLIKE базовой K11.Jl15 — `docs/plany/harj/ITOG2/ryady/HARJ_K11.Jl15_POTERI_{full,T2019}_h{1,5,22}.parquet|csv` (блок 8, п. 5). Строка — (бумага, дата прогноза); строки и порядок — как в файле ряда прогнозов.
Столбцы: `ticker, date, tp, f, rv, step, repl` (как у ряда) + `loss, god, v_m17, tp_le_2025` (у T2019 ещё `rol` последним). `loss` — QLIKE строки по функции проекта `common.evalq.qlike` (NaN при `rv` ≤ 0);
`god` — год ДАТЫ прогноза; `v_m17` — строка входит в каноническое М17 (чтение А: full — год даты 2017–2025 и `rv` > 0; T2019 — `rol` = test2019 и `rv` > 0); `tp_le_2025` — дата цели не позже 31.12.2025 (чтение Б чата XGBoost).
М17 = среднее по 17 бумагам среднего `loss` бумаги по строкам `v_m17` (функции проекта `common.m17`); чтение Б — те же строки, где `tp_le_2025`."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17 as P17

from . import i2_metr as M, i2_ryady as X, i2_spec as S

CUT = pd.Timestamp("2025-12-31")
EXTRA = ["loss", "god", "v_m17", "tp_le_2025"]
COLS = X.COLS + EXTRA
COLS_T = COLS + ["rol"]
KINDS = ("full", "T2019")


def name(kind: str, h: int, ext: str, vid: str = None) -> str:
    return f"HARJ_{vid or S.SEL_ID}_POTERI_{kind}_h{h}.{ext}"


def cols(kind: str) -> list:
    return COLS_T if kind == "T2019" else COLS


def loss_col(rv, f) -> np.ndarray:
    """QLIKE строк (`evalq.qlike`); NaN при rv ≤ 0 (строка в метрике не участвует). На строках rv > 0 прогноз обязан быть конечным и > 0 — как требует `evalq.align`."""
    rv, f = np.asarray(rv, dtype=float), np.asarray(f, dtype=float)
    pos = rv > 0
    if not (np.isfinite(f[pos]).all() and (f[pos] > 0).all()):
        raise ValueError("прогноз не конечен или ≤ 0 на строке с rv > 0")
    out = np.full(len(rv), np.nan)
    out[pos] = evalq.qlike(rv[pos], f[pos])
    return out


def frame(rows: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Файл потерь из ряда прогнозов `rows` (`X.frame` для full, `X.frame_t` для T2019); порядок строк сохраняется."""
    d = rows.copy()
    pos = d["rv"].to_numpy(dtype=float) > 0
    d["loss"] = loss_col(d["rv"], d["f"])
    d["god"] = d["date"].dt.year.astype("int64")
    d["v_m17"] = pos & (d["god"].between(S.YEARS[0], S.YEARS[-1]).to_numpy() if kind == "full" else (d["rol"] == "test2019").to_numpy())
    d["tp_le_2025"] = d["tp"] <= CUT
    return d[cols(kind)]


def m17_mask(d: pd.DataFrame, mask) -> float:
    """М17 по строкам `mask`: функции проекта (`m17.per_ticker`, `m17.m17`); отказ — не 17 бумаг или нечисловая потеря."""
    sub = d[np.asarray(mask, dtype=bool)]
    L = pd.DataFrame({"ticker": sub["ticker"].to_numpy(), "year": sub["god"].to_numpy(), "a": sub["loss"].to_numpy()})
    return float(P17.m17(P17.per_ticker(L, ["a"], sorted(set(L["year"]))))["a"])


def m17_a(d: pd.DataFrame) -> float:
    """Чтение А (каноническое): строки `v_m17`."""
    return m17_mask(d, d["v_m17"])


def m17_b(d: pd.DataFrame) -> float:
    """Чтение Б (чат XGBoost): строки `v_m17` с датой цели не позже 31.12.2025."""
    return m17_mask(d, d["v_m17"] & d["tp_le_2025"])


def rows_of(kind: str, fr: pd.DataFrame) -> pd.DataFrame:
    return X.frame_t(fr) if kind == "T2019" else X.frame(fr)


def write(Zf: dict, Zt: dict, folder=None, vid: str = None) -> dict:
    """Пишет двенадцать файлов (parquet и csv; csv — полная точность, даты ГГГГ-ММ-ДД); возвращает {имя: sha256}; `vid` — версия (по умолчанию базовая)."""
    folder = folder or S.RYADY
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for kind, Z in (("full", Zf), ("T2019", Zt)):
        for h in S.HORIZONS:
            d = frame(rows_of(kind, Z[h]), kind)
            d.to_parquet(folder / name(kind, h, "parquet", vid), index=False)
            d.to_csv(folder / name(kind, h, "csv", vid), index=False, date_format="%Y-%m-%d")
            out |= {n: X.sha(folder / n) for n in (name(kind, h, "parquet", vid), name(kind, h, "csv", vid))}
    return out


def read(kind: str, h: int, ext: str, folder=None, vid: str = None) -> pd.DataFrame:
    p = (folder or S.RYADY) / name(kind, h, ext, vid)
    return X.read_csv(p) if ext == "csv" else pd.read_parquet(p)


def _m17_bad(fname: str, d: pd.DataFrame, kind: str, Zh: pd.DataFrame) -> list:
    """М17 из столбца `loss` равно М17 функциями проекта по рядам движка: чтение А — все строки окна, чтение Б — строки с целью не позже 31.12.2025 (1e-12)."""
    if kind == "full":
        want = (M.m17(Zh), M.m17(Zh[pd.to_datetime(Zh["tp"]) <= CUT]))
    else:
        want = (M.m17(Zh, years=[S.TEST_YEAR]),) * 2
    try:
        got = (m17_a(d), m17_b(d))
    except Exception as e:  # noqa: BLE001 — любой отказ функции проекта (не 17 бумаг, нечисловая потеря) = файл неверен
        return [f"{fname}: М17 из loss не считается: {e}"]
    return [f"{fname}: М17 из loss, чтение {r}, расходится с движком" for r, g, w in zip("АБ", got, want) if abs(g - w) > S.TOL]


def bad_files(Zf: dict, Zt: dict, folder=None) -> list:
    """Только чтение: файлы потерь существуют, равны пересборке из рядов движка (1e-15), ключи и значения рядов — файлу ряда прогнозов на диске, csv = parquet, М17 из `loss` = движок в обоих чтениях."""
    bad, folder = [], folder or S.RYADY
    for kind, Z in (("full", Zf), ("T2019", Zt)):
        for h in S.HORIZONS:
            src = frame(rows_of(kind, Z[h]), kind)
            ser = pd.read_parquet(S.RYADY / (X.name_t(h, "parquet") if kind == "T2019" else X.name(h, "parquet")))
            for ext in ("parquet", "csv"):
                p = folder / name(kind, h, ext)
                if not p.exists():
                    bad.append(f"нет файла {p.name}")
                    continue
                d, c = read(kind, h, ext, folder), ext == "parquet"
                try:
                    pd.testing.assert_frame_equal(d[cols(kind)].reset_index(drop=True), src[cols(kind)], check_exact=False, rtol=1e-15, atol=0, check_dtype=c)
                    pd.testing.assert_frame_equal(d[ser.columns].reset_index(drop=True), ser, check_exact=False, rtol=1e-15, atol=0, check_dtype=c)
                except (AssertionError, KeyError) as e:
                    bad.append(f"{p.name}: {str(e).splitlines()[0]}")
                    continue
                bad += _m17_bad(p.name, d, kind, Z[h])
    return bad
