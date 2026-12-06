"""Т-006, Л29: календарная шкала «в год» («Уточнения 5» карточки) и таблицы открытий в двух периодах рядом.

Шкала: доходность в год = сумма дневных доходностей периода / число календарных лет; сделок в год = число сделок / число календарных лет (по бумаге, затем среднее по бумагам, как у `ret`, `tpy`).
Число лет: целые календарные годы плюс доля неполного года (дней от 1 января по конец периода включительно / дней в году): разработка 2015–2021 — 7; 2022–2025 — 4; 2022 — 03.02.2026 — 4 + 34/365.
Шарп — прежняя формула (`cel_metr.sharpe`, √252); справочно Шарп на календарной шкале = Шарп × √(сессий / лет / 252). Просадка, экспозиция, доля прибыльных дней от шкалы не зависят.
Реестр (`--kal`): столбцы ret_k, tpy_k, mera_k, K_k дописываются во все строки (прежние не меняются); `ret` и `tpy` реестра — среднее по бумагам значений «сумма / (число дней бумаги / 252)»,
поэтому пересчёт — множитель (среднее по бумагам число дней / 252) / 7; у IRAO в разработке на 10 дней меньше, множитель — не точный, отклонение от пересчёта по рядам проверяется (`--check`).
Открытия (`--kal-vorota`): `cel/vorota_k.csv` — по открытию три строки period ∈ {2022_2026, 2022_2025, 2026}; всё — из СОХРАНЁННЫХ рядов `cel/vorota/<№>/` (бары ворот не читаются).
Строка 2026 (27 сессий): Шарп, отставания, мера, планка и показатели «в год» пусты; доходность за период (не в год) и число сделок — столбцы ret_per и ntr.
Л31а: вход в первый день окна считается, если окно начинается не с первого дня ряда бумаги (2026); у окон с начала ряда первый день не считается (как в основном показателе, `E[1:]`).
`--kal-vorota` пересобирает файл целиком из сохранённых рядов (`rebuild_k`) и печатает изменившиеся ячейки прежних строк."""
from __future__ import annotations

import calendar
import csv
import sys
import warnings
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a_itog_lib as AI  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_wrt as W  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*encountered in matmul")     # известные ложные предупреждения Accelerate (как в cel.py)
NAME = "vorota_k.csv"
DEV_YEARS = 7.0                                   # разработка 2015–2021
STRATS = ("S3", "S4")
KEYS = ["sharpe", "sharpe_kal", "ret_k", "expo", "tpy_k", "dd", "dd_port", "wr_t", "lag_sharpe", "lag_ret_k", "lag_dd", "lag_wr_t", "mera_k", "ret_per", "ntr"]
HEAD = ["num", "time", "s3", "s4", "period", "n_ses", "years"] + [f"{s}_{k}" for s in STRATS for k in KEYS] + ["mera_pair_k", "planka_k"]
TOL = 1e-9


def cal_years(y0, y1, partial_end=None):
    """Число календарных лет: годы y0…y1 целиком; с `partial_end` (последняя дата периода в году y1) — годы y0…y1−1 плюс (день года partial_end) / (дней в году y1)."""
    if partial_end is None:
        return float(y1 - y0 + 1)
    p = pd.Timestamp(partial_end)
    if p.year != y1:
        raise ValueError(f"{p.date()} не в {y1} году")
    return float(y1 - y0) + p.dayofyear / (366 if calendar.isleap(y1) else 365)


# (ключ, начало, конец, число лет; None — доходность за период, не в год). Конец 2022_2025 — 31.12 (последняя сессия 30.12.2025), начало 2026 — 01.01.
PERIODS = [("2022_2026", "2022-01-03", "2026-02-03", cal_years(2022, 2026, "2026-02-03")), ("2022_2025", "2022-01-03", "2025-12-31", cal_years(2022, 2025)), ("2026", "2026-01-01", "2026-02-03", None)]
MAIN = "2022_2026"


def r10(x):
    return float(f"{x:.10g}")


def isnan(x):
    return x is None or (isinstance(x, float) and x != x)


def stats_kal(w, rows, years, min_n=30):
    """Показатели окна `rows` по бумагам (≥ min_n дней): определения `cel_metr.ticker_rows`/`a_itog_lib.ticker_stats`, но доходность и сделки — на `years` календарных лет (None — не в год).
    Возвращает словарь или None (нет бумаг). ret_per — сумма дневных доходностей, %, среднее по бумагам; ntr — число входов, среднее по бумагам; wr_t — только бумаги с днями в позиции."""
    per = []
    for j in range(len(D.TICKERS)):
        m = rows & w.M[:, j]
        if not m.any() or int(m.sum()) < min_n:
            continue
        pos = w.P[m, j]
        dp = np.abs(np.diff(pos, prepend=0.0))
        gross = w.G[m, j] - w.Ct[m, j] + M.COMM * dp
        st = AI.ticker_stats(pos, gross)
        if w.scale != 1.0:                                                       # веса 1/N: просадка единичной позиции (как `cel_metr.ticker_rows`)
            st["max_dd_pct"] = AI.ticker_stats(pos / w.scale, gross / w.scale)["max_dd_pct"]
        lo = 1 if int(np.flatnonzero(m)[0]) == int(np.argmax(w.M[:, j])) else 0   # Л31а: первый день ряда бумаги не считается входом (как в основном показателе, `E[1:]`); у окна внутри ряда (2026) вход первого дня окна — вход
        per.append({"ret": float((gross - dp * M.COMM).sum()) * 100, "ntr": float(w.E[m, j][lo:].sum()), "expo": st["exposure"], "dd": st["max_dd_pct"], "wr": st["win_rate"],
                    "inpos": bool((np.abs(pos) > 0).any())})
    if not per:
        return None
    got = [p["wr"] for p in per if p["inpos"]]
    out = {"ret_per": float(np.mean([p["ret"] for p in per])), "ntr": float(np.mean([p["ntr"] for p in per])), "expo": float(np.mean([p["expo"] for p in per])),
           "dd": 0.0 - float(np.mean([p["dd"] for p in per])), "wr_t": float(np.mean(got)) if got else 0.0, "ret_k": None, "tpy_k": None}
    if years is not None:
        out["ret_k"] = float(np.mean([round(p["ret"] / years, 2) for p in per]))
        out["tpy_k"] = float(np.mean([round(p["ntr"] / years, 1) for p in per]))
    return out


def strat_values(w, kr, strat, key):
    """Показатели одной стратегии в периоде `key` по сохранённому ряду: словарь KEYS (нет данных — пустые), число сессий окна."""
    _, start, end, years = next(p for p in PERIODS if p[0] == key)
    rows = M.rows_of(w, start, end)
    ses = int(rows.sum())
    st = stats_kal(w, rows, years, 30 if years is not None else 1)
    out = dict.fromkeys(KEYS)
    if st is None:
        return out, ses
    out.update({k: st[k] for k in ("ret_k", "expo", "tpy_k", "dd", "wr_t", "ret_per", "ntr")})
    out["dd_port"] = M.dd_port(w, rows)
    if years is None:
        return out, ses                                                          # январь–февраль 2026: Шарп, отставания, мера не считаются
    sh = M.sharpe(w, rows, kr)
    if isnan(sh):
        return out, ses
    lg = M.lags(strat, {"sharpe": sh, "ret": st["ret_k"], "dd": st["dd"], "wr": st["wr_t"]})
    out.update({"sharpe": sh, "sharpe_kal": round(sh * sqrt(ses / years / 252), 3), "lag_sharpe": lg["sharpe"], "lag_ret_k": lg["ret"], "lag_dd": lg["dd"], "lag_wr_t": lg["wr"],
                "mera_k": max(lg.values())})
    return out, ses


def opening_rows(row, series_dir, kr):
    """Три строки `vorota_k.csv` открытия (строка `vorota.csv`) по сохранённым рядам `series_dir/<имя>.parquet`."""
    ws = {s: R.load_series(Path(series_dir) / f"{row[s.lower()]}.parquet")[0] for s in STRATS}
    out = []
    for key, _, _, years in PERIODS:
        vals = {s: strat_values(ws[s], kr, s, key) for s in STRATS}
        r = {"num": row["num"], "time": row["time"], "s3": row["s3"], "s4": row["s4"], "period": key, "n_ses": vals["S3"][1], "years": years, "mera_pair_k": None, "planka_k": None}
        for s in STRATS:
            r.update({f"{s}_{k}": v for k, v in vals[s][0].items()})
        if not isnan(r["S3_mera_k"]) and not isnan(r["S4_mera_k"]):
            r["mera_pair_k"] = max(r["S3_mera_k"], r["S4_mera_k"])
            r["planka_k"] = M.planka(r["mera_pair_k"], r["S3_sharpe"], r["S4_sharpe"])
        out.append(r)
    return out


def fmt(x):
    return "" if isnan(x) else format(x, ".12g") if isinstance(x, (float, np.floating)) else str(x)


def read_csv_rows(path):
    p = Path(path)
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def backfill_k(vorota, kfile=None, series_root=None, kr=None):
    """Дописать в `vorota_k.csv` три строки каждому открытию `vorota.csv`, которого там ещё нет (прежние строки файла не меняются; `vorota.csv` не трогается). Возвращает число дописанных открытий."""
    vorota = Path(vorota)
    kfile = Path(kfile) if kfile is not None else vorota.parent / NAME
    root = Path(series_root) if series_root is not None else vorota.parent / "vorota"
    done = {r["num"] for r in read_csv_rows(kfile)}
    new = [r for r in read_csv_rows(vorota) if r["num"] not in done]
    if kr is None:
        import chest_lib as CL
        kr = CL.kr_diss()
    fresh = not kfile.exists()
    with open(kfile, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HEAD, restval="")
        if fresh:
            w.writeheader()
        for r in new:
            w.writerows([{k: fmt(v) for k, v in x.items()} for x in opening_rows(r, root / r["num"], kr)])
    return len(new)


def rebuild_k(vorota, kfile=None, series_root=None, kr=None):
    """Пересобрать `vorota_k.csv` целиком из сохранённых рядов (файл производный от них; Л31а — после правки счёта сделок). Строки открытий, которых в файле ещё нет, дописываются. Возвращает
    список изменившихся ячеек [(№, период, столбец, было, стало)] у прежних строк; значения сравниваются как текст файла."""
    vorota = Path(vorota)
    kfile = Path(kfile) if kfile is not None else vorota.parent / NAME
    root = Path(series_root) if series_root is not None else vorota.parent / "vorota"
    if kr is None:
        import chest_lib as CL
        kr = CL.kr_diss()
    old = {(r["num"], r["period"]): r for r in read_csv_rows(kfile)}
    new = [{k: fmt(v) for k, v in x.items()} for r in read_csv_rows(vorota) for x in opening_rows(r, root / r["num"], kr)]
    changed = [(x["num"], x["period"], c, old[(x["num"], x["period"])].get(c, ""), x[c]) for x in new if (x["num"], x["period"]) in old for c in HEAD
               if old[(x["num"], x["period"])].get(c, "") != x[c]]
    with open(kfile, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HEAD, restval="")
        w.writeheader()
        w.writerows(new)
    return changed


def cmd_kal_vorota():
    """`--kal-vorota`: пересборка `vorota_k.csv` из сохранённых рядов; печатает изменившиеся ячейки прежних строк."""
    changed = rebuild_k(R.CEL / "vorota.csv", R.CEL / NAME)
    print(f"vorota_k.csv пересобран из сохранённых рядов; изменено ячеек прежних строк: {len(changed)}")
    for num, period, col, was, now in changed:
        print(f"  открытие {num} {period} {col}: {was} -> {now}")


# ───────────── реестр разработки ─────────────
def dev_days():
    """Число дней каждой бумаги в окне разработки по первому сохранённому ряду (одно и то же у всех сохранённых рядов — проверяет `--check`)."""
    for d in sorted(p for p in R.CEL.iterdir() if (p / "daily.parquet").exists()):
        q = pd.read_parquet(d / "daily.parquet", columns=["ticker"])
        return q.groupby("ticker").size().reindex(D.TICKERS).to_numpy(float)
    raise SystemExit("нет сохранённых рядов разработки")


def dev_factor(days=None):
    """Множитель реестра: (среднее по бумагам число дней / 252) / 7 лет."""
    return float(np.mean(dev_days() if days is None else days)) / 252 / DEV_YEARS


def kal_values(df, m):
    """{столбец: {имя точки: значение}} для ret_k, tpy_k, mera_k, K_k по столбцам реестра и множителю m; значения — как их запишет `add_columns` (10 значащих цифр)."""
    tgt = [M.TARGETS[s]["ret"] for s in df["strat"]]
    ret_k, tpy_k = [r10(v * m) for v in df["ret"]], [r10(v * m) for v in df["tpy"]]
    lag = [max(0.0, (t - r) / t) for t, r in zip(tgt, ret_k)]
    mera_k = [r10(max(a, b, c, d)) for a, b, c, d in zip(df["lag_sharpe"], lag, df["lag_dd"], df["lag_wr_t"])]
    mk = dict(zip(df["name"], mera_k))
    krug = df["krug"].fillna(1).astype(int)
    kk = W.k_t(mk, {n: W.neighbours_of(n, int(k)) for n, k in zip(df["name"], krug)})
    nm = list(df["name"])
    return {"ret_k": dict(zip(nm, ret_k)), "tpy_k": dict(zip(nm, tpy_k)), "mera_k": mk, "K_k": {n: r10(v) for n, v in kk.items()}}


def cmd_kal():
    """`--kal`: столбцы ret_k, tpy_k, mera_k, K_k — во все строки реестра (прежние столбцы и значения не меняются)."""
    df = R.read_reestr(last_krug=9)
    if "ret_k" in df:
        raise SystemExit(f"{R.REESTR}: столбец ret_k уже есть")
    days = dev_days()
    W.add_columns(R.REESTR, kal_values(df, dev_factor(days)))
    print(f"ret_k, tpy_k, mera_k, K_k добавлены в {len(df)} строк; сессий {int(days.max())} (у {int((days < days.max()).sum())} бумаг меньше), среднее {days.mean():.4f}, "
          f"множитель = среднее / 252 / {DEV_YEARS:g} = {dev_factor(days):.8f}")
