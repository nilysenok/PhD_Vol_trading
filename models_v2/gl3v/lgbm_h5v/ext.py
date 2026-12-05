"""Внешние ряды и признаки блоков RVI / внешних рядов (карточки H5-25, H5-26): чтение с предикатом даты, сдвиг PIT, таблица признаков по датам панели.

Чтение: csv построчно, строка с датой позже границы dev (2021-12-31) отбрасывается до разбора значений; дата не формата ГГГГ-ММ-ДД — отказ (иначе предикат обходится); строки ≥ 2026-03-02 не читаются никогда.
Сдвиг 0 (RVI, IMOEX, курс ЦБ): значение строки с датой d на дату d; нет строки — пропуск (подстановок нет). Сдвиг 1 (VIX, OVX, Brent): значение последней строки источника СТРОГО раньше d (`shift1`);
давность значения в днях — `staleness` (отметка Д4: пропуск праздников США покрывается последним значением, сам ряд не заполняется).
Оконные признаки (средние 5 / 22, изменения за 5 / 22 строки) считаются по собственным строкам источника до выравнивания: окно не заглядывает правее строки.
Швы для мутантов в тестах: `shift1` (мутант берёт последнюю строку ≤ d) и `own_rows` (мутант центрирует окно).
"""
from __future__ import annotations

import csv
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5b import market
from models_v2.gl3v.lgbm_h5v import spec

ISO = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _num(s: str) -> float:
    s = (s or "").strip()
    return float("nan") if s in ("", ".", "nan", "NaN") else float(s)


def read_series(name: str, ext: Path = spec.EXT, cut: pd.Timestamp = spec.CUT, log: list | None = None) -> pd.DataFrame:
    """Ряд источника: индекс — дата (по возрастанию, без дублей), столбцы значений; только даты ≤ cut (≤ границы dev; строки после отбрасываются при чтении); чтение — в журнал `log`."""
    if cut >= spec.NEVER:
        raise SystemExit(f"отказ: граница чтения {cut.date()} не раньше {spec.NEVER.date()}")
    fn, dcol, vcols, _ = spec.SERIES[name]
    lim, rows = cut.strftime("%Y-%m-%d"), []
    with open(Path(ext) / fn, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = r[dcol]
            if not ISO.match(d):
                raise SystemExit(f"отказ: {fn}: дата {d!r} не в формате ГГГГ-ММ-ДД")
            if d > lim:
                continue
            rows.append((d, *[_num(r[c]) for c in vcols]))
    df = pd.DataFrame(rows, columns=["date", *vcols])
    df["date"] = pd.to_datetime(df["date"])
    if df["date"].duplicated().any():
        raise SystemExit(f"отказ: {fn}: дубли дат")
    if len(df) and df["date"].max() > cut:
        raise SystemExit(f"отказ: {fn}: прочитана дата позже {cut.date()}")
    df = df.set_index("date").sort_index()
    if ((df.to_numpy(float) <= 0) & np.isfinite(df.to_numpy(float))).any():
        raise SystemExit(f"отказ: {fn}: значение ≤ 0 (ln не определён)")
    if log is not None:
        log.append({"file": str(Path(ext) / fn), "bound": f"date ≤ {lim} (предикат при чтении)", "rows": int(len(df))})
    return df


def sums(ext: Path = spec.EXT) -> dict:
    """{файл: sha256} из SHA256SUMS.txt (первый токен — sha, второй — имя файла; остальное — пометки)."""
    out = {}
    for line in (Path(ext) / "SHA256SUMS.txt").read_text().splitlines():
        t = line.split()
        if len(t) >= 2 and re.fullmatch(r"[0-9a-f]{64}", t[0]):
            out[t[1]] = t[0]
    return out


def sha_problems(ext: Path = spec.EXT) -> list:
    """Файлы листа (по таблице SERIES) против SHA256SUMS.txt: расхождение или отсутствие — строка проблемы."""
    ref, bad = sums(ext), []
    for name, (fn, *_r) in spec.SERIES.items():
        p = Path(ext) / fn
        if fn not in ref:
            bad.append(f"{fn}: нет в SHA256SUMS.txt")
        elif not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != ref[fn]:
            bad.append(f"{fn}: sha256 не совпал")
    return bad


def sha_files(ext: Path = spec.EXT) -> str:
    """Д5: хэш внешних файлов листа."""
    h = hashlib.sha256()
    for fn, *_r in spec.SERIES.values():
        h.update(hashlib.sha256((Path(ext) / fn).read_bytes()).hexdigest().encode())
    return h.hexdigest()


def own_rows(s: pd.Series, k: int, how: str) -> pd.Series:
    """Оконный признак по собственным строкам источника: diff — s − s(k строк назад); mean — среднее k строк по текущую включительно (min_periods = k)."""
    return s - s.shift(k) if how == "diff" else s.rolling(k, min_periods=k).mean()


def same_day(s: pd.Series, dates: pd.DatetimeIndex) -> np.ndarray:
    """Сдвиг 0: значение строки с датой d; нет строки — NaN."""
    return s.reindex(dates).to_numpy(float)


def asof_le(s: pd.Series, dates: pd.DatetimeIndex) -> np.ndarray:
    """Курс ЦБ: значение последней строки с датой ≤ d (курс действует до следующей строки: курс на понедельник стоит в файле под субботой, установлен в пятницу); нет — NaN."""
    v = s.dropna()
    pos = v.index.searchsorted(dates, side="right") - 1
    return np.where(pos >= 0, v.to_numpy(float)[np.clip(pos, 0, None)] if len(v) else np.nan, np.nan)


def shift1(s: pd.Series, dates: pd.DatetimeIndex) -> np.ndarray:
    """Сдвиг 1 сессия: значение последней непустой строки источника строго раньше d (нет — NaN)."""
    v = s.dropna()
    pos = v.index.searchsorted(dates, side="left") - 1
    return np.where(pos >= 0, v.to_numpy(float)[np.clip(pos, 0, None)] if len(v) else np.nan, np.nan)


def staleness(s: pd.Series, dates: pd.DatetimeIndex) -> np.ndarray:
    """Давность в календарных днях значения, взятого `shift1` (d − дата строки источника); нет значения — NaN."""
    v = s.dropna()
    pos = v.index.searchsorted(dates, side="left") - 1
    ok = pos >= 0
    src = v.index.to_numpy()[np.clip(pos, 0, None)]
    return np.where(ok, (dates.to_numpy() - src) / np.timedelta64(1, "D"), np.nan)


def source_features(R: dict) -> dict:
    """{признак: ряд по строкам источника} из прочитанных рядов R = {имя: кадр}: ln RVI и его изменения, диапазон IMOEX, |Δ5| курса ЦБ, ln VIX, ln OVX, |Δ5| Brent."""
    lr = np.log(R["RVI"]["close"])
    rng = np.log(R["IMOEX"]["high"] / R["IMOEX"]["low"])
    lu, lb = np.log(R["USD"]["rub_per_usd"]), np.log(R["BRENT"]["value"].dropna())
    return {"lnrvi": lr, "drvi5": own_rows(lr, 5, "diff"), "drvi22": own_rows(lr, 22, "diff"),
            "imx_r1": rng, "imx_r5": own_rows(rng, 5, "mean"), "imx_r22": own_rows(rng, 22, "mean"),
            "usd5": own_rows(lu, 5, "diff").abs(), "vix1": np.log(R["VIX"]["value"].dropna()), "ovx1": np.log(R["OVX"]["value"].dropna()),
            "brent5": own_rows(lb, 5, "diff").abs()}


def feature_table(P: pd.DataFrame, R: dict | None = None, ext: Path = spec.EXT, log: list | None = None) -> pd.DataFrame:
    """Таблица признаков по датам панели P (все даты ≤ границы dev): столбцы `spec.FEATS_ALL` (в блоки входят не все — `spec.BLOCKS`); премия prem_w = ln RVI − ln(годовая реализованная волатильность рынка за w сессий, %) в единицах RVI.

    Реализованная волатильность рынка — M_w (`lgbm_h5b.market`: среднее по бумагам ln скользящего среднего rv_pit за w сессий, бумаг ≥ 12): σ_w = exp(0,5·M_w + ln(100·√252)). Пустое остаётся пустым.
    """
    R = R or {n: read_series(n, ext, log=log) for n in spec.SERIES}
    dates = pd.DatetimeIndex(sorted(P["date"].unique()))
    sf, out = source_features(R), {}
    for f, s in sf.items():
        src = spec.FEAT_SRC[f]
        out[f] = (shift1 if spec.SERIES[src][3] == 1 else asof_le if src in spec.ASOF else same_day)(s, dates)
    T = pd.DataFrame(out, index=dates)
    S = market.level_frame(P)[1]
    for w, c in ((5, "M5"), (22, "M22")):
        T[f"prem{w}"] = T["lnrvi"] - (0.5 * S[c].reindex(dates).to_numpy(float) + spec.ANN)
    return T[list(spec.FEATS_ALL)]


def attach(pr: pd.DataFrame, T: pd.DataFrame, names: tuple) -> np.ndarray:
    """Матрица (len(pr), len(names)): признаки даты строки d пары (по `date`, не по t⁺); пустые остаются пустыми."""
    m = pr[["date"]].merge(T[list(names)], left_on="date", right_index=True, how="left", validate="many_to_one")
    if len(m) != len(pr):
        raise ValueError("подключение признаков изменило число строк")
    return m[list(names)].to_numpy(float)
